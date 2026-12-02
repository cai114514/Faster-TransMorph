"""Fast 3x3x3 Conv3d kernels for TransMorph channels_last_3d (NDHWC) BF16 hotspots.

All kernels are 100% deterministic (fixed Split-K reduction buffers, no atomicAdd).

Switches:
- TM_FAST_CONV3D=1:
  * up4.conv1 (64->16, 160x192x224): Split-K Triton TC 3-kw wgrad (9.46ms -> 6.17ms) + native aten dgrad.
  * up3.conv1 (144->48, 80x96x112): Split-K Triton TC 3-kw wgrad (4.98ms -> 4.57ms) + native aten dgrad.
  * up4.conv2 (16->16, 160x192x224): Triton TC 16x16 fprop & dgrad + native aten wgrad.
- TM_FAST_CONV3D_CUDA=1:
  * Custom shared-memory CUDA kernels where cuDNN falls back to SIMT + padding:
    - c2 (2->16, 160x192x224): fwd + wgrad
    - c1 (2->48, 80x96x112): fwd (+ native aten wgrad)
    - reg_head (16->3, 160x192x224): fwd + dgrad + ring-buffered wgrad
"""

import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# =============================================================================
# 1. Triton TC 3x3x3 Conv3d fprop (up4.conv2 16->16) & Split-K wgrad (up4.c1, up3.c1)
# =============================================================================

@triton.jit
def _conv3d_16x16_tc_fwd_kernel(
    x_ptr, w_ptr, y_ptr,
    D, H, W,
    BLOCK_W: tl.constexpr,
):
    """3x3x3 Conv3d (C_in=16, C_out=16, stride=1, pad=1, NDHWC, bf16) using BF16 Tensor Cores.
    w_ptr: (27, 16, 16) bf16 contiguous.
    """
    bdh = tl.program_id(0)
    w_tile = tl.program_id(1)

    dh = bdh % (D * H)
    b = bdh // (D * H)
    d = dh // H
    h = dh % H

    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    wm = w_offs < W
    c_offs = tl.arange(0, 16)

    stride_xb = D * H * W * 16
    stride_xd = H * W * 16
    stride_xh = W * 16
    xb = b.to(tl.int64) * stride_xb

    acc = tl.zeros([BLOCK_W, 16], dtype=tl.float32)
    for kd in tl.static_range(3):
        di = d + (kd - 1)
        if (di >= 0) and (di < D):
            d_base = xb + di.to(tl.int64) * stride_xd
            for kh in tl.static_range(3):
                hi = h + (kh - 1)
                if (hi >= 0) and (hi < H):
                    dh_base = d_base + hi.to(tl.int64) * stride_xh
                    for kw in tl.static_range(3):
                        wi = w_offs + (kw - 1)
                        wmk = wm & (wi >= 0) & (wi < W)
                        k_idx = kd * 9 + kh * 3 + kw
                        xv = tl.load(
                            x_ptr + dh_base + wi[:, None].to(tl.int64) * 16 + c_offs[None, :],
                            mask=wmk[:, None], other=0.0,
                        )
                        wv = tl.load(w_ptr + (k_idx * 16 + c_offs[:, None]) * 16 + c_offs[None, :])
                        acc = tl.dot(xv, wv, acc=acc)

    y_base = ((b.to(tl.int64) * D + d) * H + h) * W * 16
    tl.store(y_ptr + y_base + w_offs[:, None].to(tl.int64) * 16 + c_offs[None, :], acc, mask=wm[:, None])


@triton.jit
def _conv3d_wgrad_tc_3kw_kernel(
    x_ptr, dy_ptr, part_dw_ptr,
    B, D, H, W,
    C_in: tl.constexpr, C_out: tl.constexpr,
    num_splits,
    BLOCK_W: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    SINGLE_W: tl.constexpr,
):
    """Deterministic Split-K Tensor-Core 3-kw wgrad for 3x3x3 Conv3d (NDHWC bf16).
    Grid: (9 * cdiv(C_out, BLOCK_CO) * cdiv(C_in, BLOCK_CI), num_splits)
    """
    pid0 = tl.program_id(0)
    sp = tl.program_id(1)

    num_ci_tiles = tl.cdiv(C_in, BLOCK_CI)
    num_co_tiles = tl.cdiv(C_out, BLOCK_CO)
    ci_tile = pid0 % num_ci_tiles
    rem = pid0 // num_ci_tiles
    co_tile = rem % num_co_tiles
    kdh = rem // num_co_tiles
    kd = kdh // 3
    kh = kdh % 3

    co_offs = co_tile * BLOCK_CO + tl.arange(0, BLOCK_CO)
    ci_offs = ci_tile * BLOCK_CI + tl.arange(0, BLOCK_CI)
    com = co_offs < C_out
    cim = ci_offs < C_in

    total_dh = B * D * H
    chunk = (total_dh + num_splits - 1) // num_splits
    dh_start = sp * chunk
    dh_end = tl.minimum(dh_start + chunk, total_dh)

    acc0 = tl.zeros([BLOCK_CO, BLOCK_CI], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_CO, BLOCK_CI], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_CO, BLOCK_CI], dtype=tl.float32)

    stride_xb = D * H * W * C_in
    stride_xd = H * W * C_in
    stride_xh = W * C_in
    stride_yb = D * H * W * C_out
    stride_yd = H * W * C_out
    stride_yh = W * C_out

    if SINGLE_W:
        w_offs = tl.arange(0, BLOCK_W)
        wm = w_offs < W
        wm1 = wm & (w_offs > 0)
        wp1 = wm & (w_offs < (W - 1))
        for bdh in range(dh_start, dh_end):
            dh = bdh % (D * H)
            b = bdh // (D * H)
            d = dh // H
            h = dh % H
            di = d + (kd - 1)
            hi = h + (kh - 1)
            if (di >= 0) and (di < D) and (hi >= 0) and (hi < H):
                x_row = b.to(tl.int64) * stride_xb + di.to(tl.int64) * stride_xd + hi.to(tl.int64) * stride_xh
                y_row = b.to(tl.int64) * stride_yb + d.to(tl.int64) * stride_yd + h.to(tl.int64) * stride_yh

                dy_t = tl.load(
                    dy_ptr + y_row + w_offs[None, :].to(tl.int64) * C_out + co_offs[:, None],
                    mask=wm[None, :] & com[:, None], other=0.0,
                )
                xm1 = tl.load(
                    x_ptr + x_row + (w_offs - 1)[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                    mask=wm1[:, None] & cim[None, :], other=0.0,
                )
                acc0 = tl.dot(dy_t, xm1, acc=acc0)
                x0 = tl.load(
                    x_ptr + x_row + w_offs[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                    mask=wm[:, None] & cim[None, :], other=0.0,
                )
                acc1 = tl.dot(dy_t, x0, acc=acc1)
                xp1 = tl.load(
                    x_ptr + x_row + (w_offs + 1)[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                    mask=wp1[:, None] & cim[None, :], other=0.0,
                )
                acc2 = tl.dot(dy_t, xp1, acc=acc2)
    else:
        for bdh in range(dh_start, dh_end):
            dh = bdh % (D * H)
            b = bdh // (D * H)
            d = dh // H
            h = dh % H
            di = d + (kd - 1)
            hi = h + (kh - 1)
            if (di >= 0) and (di < D) and (hi >= 0) and (hi < H):
                x_row = b.to(tl.int64) * stride_xb + di.to(tl.int64) * stride_xd + hi.to(tl.int64) * stride_xh
                y_row = b.to(tl.int64) * stride_yb + d.to(tl.int64) * stride_yd + h.to(tl.int64) * stride_yh

                w_start = 0
                while w_start < W:
                    w_offs = w_start + tl.arange(0, BLOCK_W)
                    wm = w_offs < W
                    dy_t = tl.load(
                        dy_ptr + y_row + w_offs[None, :].to(tl.int64) * C_out + co_offs[:, None],
                        mask=wm[None, :] & com[:, None], other=0.0,
                    )
                    wm1 = wm & (w_offs > 0)
                    xm1 = tl.load(
                        x_ptr + x_row + (w_offs - 1)[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                        mask=wm1[:, None] & cim[None, :], other=0.0,
                    )
                    acc0 = tl.dot(dy_t, xm1, acc=acc0)
                    x0 = tl.load(
                        x_ptr + x_row + w_offs[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                        mask=wm[:, None] & cim[None, :], other=0.0,
                    )
                    acc1 = tl.dot(dy_t, x0, acc=acc1)
                    wp1 = wm & (w_offs < (W - 1))
                    xp1 = tl.load(
                        x_ptr + x_row + (w_offs + 1)[:, None].to(tl.int64) * C_in + ci_offs[None, :],
                        mask=wp1[:, None] & cim[None, :], other=0.0,
                    )
                    acc2 = tl.dot(dy_t, xp1, acc=acc2)
                    w_start += BLOCK_W

    sp_base = sp.to(tl.int64) * 27 * C_out * C_in
    k0 = kdh * 3
    out_off = co_offs[:, None].to(tl.int64) * C_in + ci_offs[None, :]
    om = com[:, None] & cim[None, :]
    tl.store(part_dw_ptr + sp_base + (k0 + 0) * C_out * C_in + out_off, acc0, mask=om)
    tl.store(part_dw_ptr + sp_base + (k0 + 1) * C_out * C_in + out_off, acc1, mask=om)
    tl.store(part_dw_ptr + sp_base + (k0 + 2) * C_out * C_in + out_off, acc2, mask=om)


def _triton_conv3d_16x16_fwd(x: torch.Tensor, w_bf16: torch.Tensor) -> torch.Tensor:
    B, C_in, D, H, W = x.shape
    w_re = w_bf16.permute(2, 3, 4, 1, 0).contiguous().view(27, 16, 16)
    y = torch.empty_like(x)
    BLOCK_W = 64
    _conv3d_16x16_tc_fwd_kernel[(B * D * H, triton.cdiv(W, BLOCK_W))](
        x, w_re, y, D, H, W, BLOCK_W=BLOCK_W, num_warps=4, num_stages=2,
    )
    return y


def _triton_conv3d_wgrad(
    x: torch.Tensor,
    grad_out: torch.Tensor,
    weight: torch.Tensor,
    num_splits: int,
    block_w: int,
    block_co: int,
    block_ci: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    B, C_in, D, H, W = x.shape
    C_out = weight.shape[0]
    single_w = (W <= block_w)
    part_dw = torch.empty((num_splits, 27, C_out, C_in), dtype=torch.float32, device=x.device)
    g0 = 9 * triton.cdiv(C_out, block_co) * triton.cdiv(C_in, block_ci)
    _conv3d_wgrad_tc_3kw_kernel[(g0, num_splits)](
        x, grad_out, part_dw,
        B, D, H, W, C_in, C_out,
        num_splits,
        BLOCK_W=block_w, BLOCK_CO=block_co, BLOCK_CI=block_ci,
        SINGLE_W=single_w,
        num_warps=num_warps, num_stages=num_stages,
    )
    dw = part_dw.sum(dim=0).view(3, 3, 3, C_out, C_in).permute(3, 4, 0, 1, 2).to(weight.dtype)
    if weight.is_contiguous(memory_format=torch.channels_last_3d):
        return dw.contiguous(memory_format=torch.channels_last_3d)
    return dw.contiguous()


def _aten_conv3d_bwd(
    grad_out: torch.Tensor,
    x: torch.Tensor,
    w_bf16: torch.Tensor,
    need_dx: bool,
    need_dw: bool,
):
    return torch.ops.aten.convolution_backward(
        grad_out, x, w_bf16, None,
        [1, 1, 1], [1, 1, 1], [1, 1, 1],
        False, [0, 0, 0], 1,
        [need_dx, need_dw, False],
    )


class _FastConv3dTritonFn(torch.autograd.Function):
    """Selective Triton TC fprop/dgrad (16->16) or Split-K wgrad (64->16, 144->48),
    delegating all other legs to native aten::convolution_backward (fast cuDNN).
    mode:
      0: up4.c1 (64->16): cuDNN fprop + aten dgrad + Triton Split-K wgrad
      1: up3.c1 (144->48): cuDNN fprop + aten dgrad + Triton Split-K wgrad
      2: up4.c2 (16->16): Triton TC fprop & dgrad + aten wgrad
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, mode: int):
        w_bf16 = weight.to(x.dtype)
        if mode == 2:
            y = _triton_conv3d_16x16_fwd(x, w_bf16)
        else:
            y = F.conv3d(x, w_bf16, None, stride=1, padding=1)
        ctx.save_for_backward(x, weight)
        ctx.meta = (x.requires_grad, mode)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        needs_x_grad, mode = ctx.meta
        if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
        w_bf16 = weight.to(grad_out.dtype)

        if mode == 2:
            dx = None
            if needs_x_grad:
                w_flip = w_bf16.transpose(0, 1).flip(2, 3, 4).contiguous(memory_format=torch.channels_last_3d)
                dx = _triton_conv3d_16x16_fwd(grad_out, w_flip)
            dw = _aten_conv3d_bwd(grad_out, x, w_bf16, False, True)[1].to(weight.dtype)
            if weight.is_contiguous(memory_format=torch.channels_last_3d):
                dw = dw.contiguous(memory_format=torch.channels_last_3d)
            return dx, dw, None

        dx = _aten_conv3d_bwd(grad_out, x, w_bf16, True, False)[0] if needs_x_grad else None
        if mode == 0:
            dw = _triton_conv3d_wgrad(
                x, grad_out, weight,
                num_splits=96, block_w=128, block_co=16, block_ci=64,
                num_warps=4, num_stages=3,
            )
        else:  # mode == 1 (144->48, W=112)
            dw = _triton_conv3d_wgrad(
                x, grad_out, weight,
                num_splits=16, block_w=128, block_co=64, block_ci=64,
                num_warps=4, num_stages=2,
            )
        return dx, dw, None



# =============================================================================
# 2. Custom Shared-Memory CUDA Extension (hosted in fast_cuda_ext.py)
# =============================================================================

def _get_cuda_ext():
    from fast_cuda_ext import get_cuda_ext
    return get_cuda_ext()


class _FastConv3dCin2CudaFn(torch.autograd.Function):
    """Custom CUDA fwd for C_in=2, C_out%16==0 (c2: 2->16, c1: 2->48),
    plus custom CUDA wgrad for C_out=16 (c2) or native aten wgrad for C_out=48 (c1).
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor):
        ext = _get_cuda_ext()
        B, C_in, D, H, W = x.shape
        C_out = weight.shape[0]
        w_bf16 = weight.to(x.dtype)
        w_re = w_bf16.view(C_out // 16, 16, 2, 3, 3, 3).permute(0, 3, 4, 5, 2, 1).contiguous()
        y = torch.empty((B, C_out, D, H, W), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
        ext.launch_cin2_fwd(x, w_re, y)
        ctx.save_for_backward(x, weight)
        ctx.needs_x_grad = x.requires_grad
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        x, weight = ctx.saved_tensors
        C_out = weight.shape[0]
        if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)

        if C_out == 16 and x.shape[4] <= 224:
            num_splits = 256
            part_dw = torch.empty((num_splits, 27, 2, 16), dtype=torch.float32, device=x.device)
            ext.launch_c2_wgrad(x, grad_out, part_dw)
            dw = part_dw.sum(dim=0).view(3, 3, 3, 2, 16).permute(4, 3, 0, 1, 2).to(weight.dtype)
            dx = None
            if ctx.needs_x_grad:
                dx = _aten_conv3d_bwd(grad_out, x, weight.to(grad_out.dtype), True, False)[0]
        else:
            dx, dw_bf16, _ = _aten_conv3d_bwd(grad_out, x, weight.to(grad_out.dtype), ctx.needs_x_grad, True)
            dw = dw_bf16.to(weight.dtype)

        if weight.is_contiguous(memory_format=torch.channels_last_3d):
            dw = dw.contiguous(memory_format=torch.channels_last_3d)
        else:
            dw = dw.contiguous()
        return dx, dw


class _FastConv3dRegHeadCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        ext = _get_cuda_ext()
        B, C_in, D, H, W = x.shape
        w_bf16 = weight.to(x.dtype)
        b_bf16 = bias.to(x.dtype)
        w_re = w_bf16.permute(2, 3, 4, 0, 1).contiguous().view(27, 3, 16)
        y = torch.empty((B, 3, D, H, W), dtype=x.dtype, device=x.device, memory_format=torch.channels_last_3d)
        ext.launch_reg_fwd(x, w_re, b_bf16, y)
        ctx.save_for_backward(x, weight, w_re)
        ctx.bias_dtype = bias.dtype
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ext = _get_cuda_ext()
        x, weight, w_re = ctx.saved_tensors
        B, _, D, H, W = x.shape
        if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
        dx = torch.empty_like(x)
        ext.launch_reg_dgrad(grad_out, w_re, dx)

        num_d_splits = min(160, B * D)
        num_w_tiles = (W + 111) // 112
        part_dw = torch.empty((num_d_splits * num_w_tiles, 27, 3, 16), dtype=torch.float32, device=x.device)
        ext.launch_reg_wgrad(x, grad_out, part_dw, num_d_splits)
        dw = part_dw.sum(dim=0).view(3, 3, 3, 3, 16).permute(3, 4, 0, 1, 2).to(weight.dtype)
        if weight.is_contiguous(memory_format=torch.channels_last_3d):
            dw = dw.contiguous(memory_format=torch.channels_last_3d)
        else:
            dw = dw.contiguous()

        db = grad_out.float().sum(dim=(0, 2, 3, 4)).to(ctx.bias_dtype)
        return dx, dw, db


def fast_conv3d_3x3x3(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None):
    """Dispatcher for fast NDHWC BF16 3x3x3 Conv3d (stride=1, padding=1). Returns None to fall back."""
    if not x.is_cuda:
        return None
    if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16:
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
    if x.dtype != torch.bfloat16:
        return None
    if not x.is_contiguous(memory_format=torch.channels_last_3d):
        return None
    B, C_in, D, H, W = x.shape
    C_out = weight.shape[0]

    use_cuda = (os.environ.get("TM_FAST_CONV3D_CUDA") == "1")
    if use_cuda:
        if bias is None and C_in == 2 and (C_out % 16 == 0) and not x.requires_grad:
            return _FastConv3dCin2CudaFn.apply(x, weight)
        if bias is not None and C_in == 16 and C_out == 3:
            return _FastConv3dRegHeadCudaFn.apply(x, weight, bias)

    if os.environ.get("TM_FAST_CONV3D") == "1" and bias is None:
        vol = D * H * W
        if C_in == 64 and C_out == 16 and vol >= 160 * 192 * 224:
            return _FastConv3dTritonFn.apply(x, weight, 0)
        if C_in == 144 and C_out == 48 and vol >= 80 * 96 * 112:
            return _FastConv3dTritonFn.apply(x, weight, 1)
        if C_in == 16 and C_out == 16 and vol >= 160 * 192 * 224:
            return _FastConv3dTritonFn.apply(x, weight, 2)
    return None
