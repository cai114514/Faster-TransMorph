"""Fast Triton kernels for TransMorph 3D MRI registration (each gated by env switches)."""

import os
import math
import torch
import triton
import triton.language as tl


# =============================================================================
# 1. Fast Fused Separable 3D Box-Sum NCC_vxm (TM_FAST_NCC=1)
# =============================================================================

@triton.jit
def _ncc_fwd_pass_w_kernel(
    I_ptr, J_ptr,
    out0_ptr, out1_ptr, out2_ptr, out3_ptr, out4_ptr,
    W,
    BLOCK_W: tl.constexpr,
    HALF_W: tl.constexpr,
):
    """Pass 1 along contiguous W: compute I, J, I^2, J^2, I*J and sum over [-HALF_W, +HALF_W]."""
    row_idx = tl.program_id(0)
    w_tile = tl.program_id(1)
    base = row_idx * W
    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    out_mask = w_offs < W

    sI = tl.zeros([BLOCK_W], dtype=tl.float32)
    sJ = tl.zeros([BLOCK_W], dtype=tl.float32)
    sI2 = tl.zeros([BLOCK_W], dtype=tl.float32)
    sJ2 = tl.zeros([BLOCK_W], dtype=tl.float32)
    sIJ = tl.zeros([BLOCK_W], dtype=tl.float32)

    for k in tl.static_range(-HALF_W, HALF_W + 1):
        wk = w_offs + k
        m = (wk >= 0) & (wk < W)
        iv = tl.load(I_ptr + base + wk, mask=m, other=0.0).to(tl.float32)
        jv = tl.load(J_ptr + base + wk, mask=m, other=0.0).to(tl.float32)
        sI += iv
        sJ += jv
        sI2 += iv * iv
        sJ2 += jv * jv
        sIJ += iv * jv

    tl.store(out0_ptr + base + w_offs, sI, mask=out_mask)
    tl.store(out1_ptr + base + w_offs, sJ, mask=out_mask)
    tl.store(out2_ptr + base + w_offs, sI2, mask=out_mask)
    tl.store(out3_ptr + base + w_offs, sJ2, mask=out_mask)
    tl.store(out4_ptr + base + w_offs, sIJ, mask=out_mask)


@triton.jit
def _box_sum_1d_axis_kernel(
    inp_ptr, out_ptr,
    outer_stride, axis_stride, axis_len, W,
    num_w_tiles, num_axis_chunks,
    CHUNK_A: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HALF_A: tl.constexpr,
):
    """Generic coalesced 1D box-sum along an axis (H or D) for a (C_total, ...) tensor.
    Grid: (num_outer, num_axis_chunks * num_w_tiles)
    Uses direct 9-tap sum over L1-cached rows/slices (zero subtraction drift).
    """
    outer_id = tl.program_id(0)
    tile_id = tl.program_id(1)
    w_tile = tile_id % num_w_tiles
    a_chunk = tile_id // num_w_tiles

    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W
    a_start = a_chunk * CHUNK_A
    base_ptr = outer_id * outer_stride + w_offs

    for da in range(CHUNK_A):
        a = a_start + da
        if a < axis_len:
            acc = tl.zeros([BLOCK_W], dtype=tl.float32)
            for k in tl.static_range(-HALF_A, HALF_A + 1):
                ak = a + k
                m = w_mask & (ak >= 0) & (ak < axis_len)
                val = tl.load(inp_ptr + base_ptr + ak * axis_stride, mask=m, other=0.0)
                acc += val
            tl.store(out_ptr + base_ptr + a * axis_stride, acc, mask=w_mask)


@triton.jit
def _ncc_fwd_pass_d_fuse_kernel(
    in0_ptr, in1_ptr, in2_ptr, in3_ptr, in4_ptr,
    gI_ptr, gI2_ptr, gIJ_ptr,
    partial_cc_ptr,
    D, H, W,
    win_size_f, inv_win_size, neg_inv_N,
    num_w_tiles, num_d_chunks,
    CHUNK_D: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Pass 3 along D: finish 9-tap box sum for all 5 channels, compute CC & backward seeds,
    and write deterministic per-program partial sum of CC."""
    bc_h = tl.program_id(0)  # bc * H + h
    tile_id = tl.program_id(1)
    w_tile = tile_id % num_w_tiles
    d_chunk = tile_id // num_w_tiles

    bc = bc_h // H
    h = bc_h % H
    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W

    d_stride = H * W
    bc_stride = D * d_stride
    base = bc * bc_stride + h * W + w_offs

    d_start = d_chunk * CHUNK_D
    cc_acc = tl.zeros([BLOCK_W], dtype=tl.float64)

    for dd in range(CHUNK_D):
        d = d_start + dd
        if d < D:
            I_sum = tl.zeros([BLOCK_W], dtype=tl.float32)
            J_sum = tl.zeros([BLOCK_W], dtype=tl.float32)
            I2_sum = tl.zeros([BLOCK_W], dtype=tl.float32)
            J2_sum = tl.zeros([BLOCK_W], dtype=tl.float32)
            IJ_sum = tl.zeros([BLOCK_W], dtype=tl.float32)

            for k in tl.static_range(-HALF_D, HALF_D + 1):
                dk = d + k
                m = w_mask & (dk >= 0) & (dk < D)
                off = base + dk * d_stride
                I_sum += tl.load(in0_ptr + off, mask=m, other=0.0)
                J_sum += tl.load(in1_ptr + off, mask=m, other=0.0)
                I2_sum += tl.load(in2_ptr + off, mask=m, other=0.0)
                J2_sum += tl.load(in3_ptr + off, mask=m, other=0.0)
                IJ_sum += tl.load(in4_ptr + off, mask=m, other=0.0)

            u_I = I_sum * inv_win_size
            u_J = J_sum * inv_win_size

            cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size_f
            I_var = I2_sum - 2.0 * u_I * I_sum + u_I * u_I * win_size_f
            J_var = J2_sum - 2.0 * u_J * J_sum + u_J * u_J * win_size_f

            denom = I_var * J_var + 1e-5
            inv_denom = 1.0 / denom
            cc = cross * cross * inv_denom
            cc_acc += tl.where(w_mask, cc.to(tl.float64), 0.0)

            # Backward seeds for g = -1/N (scaled by grad_out in backward)
            d_cross = (2.0 * neg_inv_N) * cross * inv_denom
            d_denom = (-neg_inv_N) * cc * inv_denom
            d_Ivar = d_denom * J_var

            g_IJ = d_cross
            g_I2 = d_Ivar
            g_I = -d_cross * u_J - 2.0 * d_Ivar * u_I

            out_off = base + d * d_stride
            tl.store(gI_ptr + out_off, g_I, mask=w_mask)
            tl.store(gI2_ptr + out_off, g_I2, mask=w_mask)
            tl.store(gIJ_ptr + out_off, g_IJ, mask=w_mask)

    prog_flat = bc_h * (num_d_chunks * num_w_tiles) + tile_id
    tl.store(partial_cc_ptr + prog_flat, tl.sum(cc_acc, axis=0))


@triton.jit
def _ncc_bwd_pass_w_fuse_kernel(
    s0_ptr, s1_ptr, s2_ptr,
    I_ptr, J_ptr,
    grad_I_ptr,
    grad_out_ptr,
    W,
    BLOCK_W: tl.constexpr,
    HALF_W: tl.constexpr,
):
    """Backward Pass 3 along W: finish 9-tap box sum for (gI, gI2, gIJ) and fuse grad_I."""
    row_idx = tl.program_id(0)
    w_tile = tl.program_id(1)
    base = row_idx * W
    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    out_mask = w_offs < W

    b0 = tl.zeros([BLOCK_W], dtype=tl.float32)
    b1 = tl.zeros([BLOCK_W], dtype=tl.float32)
    b2 = tl.zeros([BLOCK_W], dtype=tl.float32)

    for k in tl.static_range(-HALF_W, HALF_W + 1):
        wk = w_offs + k
        m = (wk >= 0) & (wk < W)
        off = base + wk
        b0 += tl.load(s0_ptr + off, mask=m, other=0.0)
        b1 += tl.load(s1_ptr + off, mask=m, other=0.0)
        b2 += tl.load(s2_ptr + off, mask=m, other=0.0)

    iv = tl.load(I_ptr + base + w_offs, mask=out_mask, other=0.0).to(tl.float32)
    jv = tl.load(J_ptr + base + w_offs, mask=out_mask, other=0.0).to(tl.float32)
    go = tl.load(grad_out_ptr).to(tl.float32)

    grad_i = go * (b0 + 2.0 * iv * b1 + jv * b2)
    tl.store(grad_I_ptr + base + w_offs, grad_i, mask=out_mask)


def _box_sum_axis_h(inp: torch.Tensor, out: torch.Tensor, half_h: int):
    # inp, out: (C_tot, D, H, W) contiguous
    C_tot, D, H, W = inp.shape
    BLOCK_W = 64
    CHUNK_H = 32
    num_w_tiles = triton.cdiv(W, BLOCK_W)
    num_h_chunks = triton.cdiv(H, CHUNK_H)
    grid = (C_tot * D, num_h_chunks * num_w_tiles)
    _box_sum_1d_axis_kernel[grid](
        inp, out,
        H * W, W, H, W,
        num_w_tiles, num_h_chunks,
        CHUNK_A=CHUNK_H, BLOCK_W=BLOCK_W, HALF_A=half_h,
        num_warps=4,
    )


def _box_sum_axis_d(inp: torch.Tensor, out: torch.Tensor, half_d: int):
    # inp, out: (C_tot, D, H, W) contiguous
    C_tot, D, H, W = inp.shape
    BLOCK_W = 64
    CHUNK_D = 32
    num_w_tiles = triton.cdiv(W, BLOCK_W)
    num_d_chunks = triton.cdiv(D, CHUNK_D)
    # outer_id = c * H + h -> needs offset c * (D*H*W) + h * W, which is NOT linear in outer_id!
    # Wait: let's reshape/use a dedicated D kernel or pass (C_tot, D, H, W) cleanly.
    raise NotImplementedError


@triton.jit
def _box_sum_1d_d_kernel(
    inp_ptr, out_ptr,
    D, H, W,
    num_w_tiles, num_d_chunks,
    CHUNK_D: tl.constexpr,
    BLOCK_W: tl.constexpr,
    HALF_D: tl.constexpr,
):
    """Coalesced 1D box-sum along D for (C_tot, D, H, W) contiguous tensor."""
    c_h = tl.program_id(0)
    tile_id = tl.program_id(1)
    w_tile = tile_id % num_w_tiles
    d_chunk = tile_id // num_w_tiles

    c = c_h // H
    h = c_h % H
    w_offs = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W

    d_stride = H * W
    base = c * (D * d_stride) + h * W + w_offs
    d_start = d_chunk * CHUNK_D

    for dd in range(CHUNK_D):
        d = d_start + dd
        if d < D:
            acc = tl.zeros([BLOCK_W], dtype=tl.float32)
            for k in tl.static_range(-HALF_D, HALF_D + 1):
                dk = d + k
                m = w_mask & (dk >= 0) & (dk < D)
                acc += tl.load(inp_ptr + base + dk * d_stride, mask=m, other=0.0)
            tl.store(out_ptr + base + d * d_stride, acc, mask=w_mask)


class _FastNCC3DFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, Ii: torch.Tensor, Ji: torch.Tensor, win_d: int, win_h: int, win_w: int):
        I_c = Ii.contiguous()
        J_c = Ji.contiguous()
        B, C, D, H, W = I_c.shape
        BC = B * C
        half_d = win_d // 2
        half_h = win_h // 2
        half_w = win_w // 2

        # Allocate workspace (5 channels) for Pass 1 and Pass 2
        buf_w = torch.empty((5, BC, D, H, W), dtype=torch.float32, device=I_c.device)
        buf_h = torch.empty((5, BC, D, H, W), dtype=torch.float32, device=I_c.device)

        # Pass 1: along W
        BLOCK_W1 = 256
        grid_w = (BC * D * H, triton.cdiv(W, BLOCK_W1))
        _ncc_fwd_pass_w_kernel[grid_w](
            I_c, J_c,
            buf_w[0], buf_w[1], buf_w[2], buf_w[3], buf_w[4],
            W,
            BLOCK_W=BLOCK_W1, HALF_W=half_w,
            num_warps=4,
        )

        # Pass 2: along H (5*BC channels independently)
        _box_sum_axis_h(buf_w.view(5 * BC, D, H, W), buf_h.view(5 * BC, D, H, W), half_h)
        del buf_w

        # Pass 3: along D fused with NCC formula + backward seeds
        g_seeds = torch.empty((3, BC, D, H, W), dtype=torch.float32, device=I_c.device)
        BLOCK_W3 = 64
        CHUNK_D3 = 32
        num_w_tiles = triton.cdiv(W, BLOCK_W3)
        num_d_chunks = triton.cdiv(D, CHUNK_D3)
        partial_cc = torch.empty((BC * H * num_d_chunks * num_w_tiles,), dtype=torch.float64, device=I_c.device)

        win_size_f = float(win_d * win_h * win_w)
        inv_win_size = 1.0 / win_size_f
        N_tot = float(BC * D * H * W)
        neg_inv_N = -1.0 / N_tot

        grid_d = (BC * H, num_d_chunks * num_w_tiles)
        _ncc_fwd_pass_d_fuse_kernel[grid_d](
            buf_h[0], buf_h[1], buf_h[2], buf_h[3], buf_h[4],
            g_seeds[0], g_seeds[1], g_seeds[2],
            partial_cc,
            D, H, W,
            win_size_f, inv_win_size, neg_inv_N,
            num_w_tiles, num_d_chunks,
            CHUNK_D=CHUNK_D3, BLOCK_W=BLOCK_W3, HALF_D=half_d,
            num_warps=4,
        )
        del buf_h

        loss = -(partial_cc.sum() / N_tot).to(I_c.dtype)
        ctx.save_for_backward(I_c, J_c, g_seeds)
        ctx.win = (half_d, half_h, half_w)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        I_c, J_c, g_seeds = ctx.saved_tensors
        half_d, half_h, half_w = ctx.win
        B, C, D, H, W = I_c.shape
        BC = B * C
        C3 = 3 * BC

        # Pass 1: along H
        buf1 = torch.empty_like(g_seeds)
        _box_sum_axis_h(g_seeds.view(C3, D, H, W), buf1.view(C3, D, H, W), half_h)

        # Pass 2: along D
        buf2 = torch.empty_like(g_seeds)
        BLOCK_WD = 64
        CHUNK_DD = 32
        num_w_tiles = triton.cdiv(W, BLOCK_WD)
        num_d_chunks = triton.cdiv(D, CHUNK_DD)
        _box_sum_1d_d_kernel[(C3 * H, num_d_chunks * num_w_tiles)](
            buf1.view(C3, D, H, W), buf2.view(C3, D, H, W),
            D, H, W,
            num_w_tiles, num_d_chunks,
            CHUNK_D=CHUNK_DD, BLOCK_W=BLOCK_WD, HALF_D=half_d,
            num_warps=4,
        )
        del buf1

        # Pass 3: along W fused with grad_I = grad_out * (b0 + 2*I*b1 + J*b2)
        grad_I = torch.empty_like(I_c)
        go_t = grad_out.contiguous()
        BLOCK_W3 = 256
        _ncc_bwd_pass_w_fuse_kernel[(BC * D * H, triton.cdiv(W, BLOCK_W3))](
            buf2[0], buf2[1], buf2[2],
            I_c, J_c,
            grad_I,
            go_t,
            W,
            BLOCK_W=BLOCK_W3, HALF_W=half_w,
            num_warps=4,
        )
        return grad_I, None, None, None, None


def fast_ncc_3d(Ii: torch.Tensor, Ji: torch.Tensor, win):
    """Fast separable 3D NCC_vxm forward+backward. Returns None to signal fallback."""
    if not (Ii.is_cuda and Ji.is_cuda):
        return None
    if Ii.ndim != 5 or Ji.ndim != 5 or Ii.shape != Ji.shape:
        return None
    if Ji.requires_grad:
        return None
    wd, wh, ww = int(win[0]), int(win[1]), int(win[2])
    if (wd % 2 == 0) or (wh % 2 == 0) or (ww % 2 == 0):
        return None
    return _FastNCC3DFunction.apply(Ii, Ji, wd, wh, ww)


# =============================================================================
# 2. Fast Multi-Block Fused InstanceNorm3d + LeakyReLU (TM_FAST_INORM=1)
#    Supports both contiguous NCDHW and channels_last_3d (NDHWC), fp32 & bf16.
# =============================================================================

@triton.jit
def _inorm_nchw_stats_part_kernel(
    x_ptr, part_sum_ptr, part_sq_ptr,
    M, num_splits,
    BLOCK_N: tl.constexpr,
):
    """Stage 1 (NCDHW): compute partial sum and sum-of-squares per (bc, split)."""
    bc = tl.program_id(0)
    sp = tl.program_id(1)

    chunk = (M + num_splits - 1) // num_splits
    start = sp * chunk
    end = tl.minimum(start + chunk, M)
    base = bc.to(tl.int64) * M

    acc_s = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_N], dtype=tl.float32)

    offs = start + tl.arange(0, BLOCK_N)
    while start < end:
        m = offs < end
        v = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        acc_s += v
        acc_sq += v * v
        start += BLOCK_N
        offs += BLOCK_N

    out_idx = bc * num_splits + sp
    tl.store(part_sum_ptr + out_idx, tl.sum(acc_s.to(tl.float64), axis=0))
    tl.store(part_sq_ptr + out_idx, tl.sum(acc_sq.to(tl.float64), axis=0))


@triton.jit
def _inorm_stats_reduce_kernel(
    part_sum_ptr, part_sq_ptr, mean_ptr, rstd_ptr,
    M_f64, eps_f64,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Stage 2: merge partial sums -> mean (fp32) and rstd (fp32) deterministically."""
    bc = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    m = offs < NUM_SPLITS
    base = bc * NUM_SPLITS
    s = tl.sum(tl.load(part_sum_ptr + base + offs, mask=m, other=0.0), axis=0)
    sq = tl.sum(tl.load(part_sq_ptr + base + offs, mask=m, other=0.0), axis=0)
    mu = s / M_f64
    var = sq / M_f64 - mu * mu
    var = tl.maximum(var, 0.0)
    rstd = 1.0 / tl.sqrt(var + eps_f64)
    tl.store(mean_ptr + bc, mu.to(tl.float32))
    tl.store(rstd_ptr + bc, rstd.to(tl.float32))


@triton.jit
def _inorm_nchw_fwd_apply_kernel(
    x_ptr, y_ptr, mean_ptr, rstd_ptr,
    M, slope,
    BLOCK_N: tl.constexpr,
    ELEMS_PER_PROG: tl.constexpr,
):
    """Stage 3 (NCDHW): fused normalize + LeakyReLU."""
    bc = tl.program_id(0)
    blk = tl.program_id(1)

    mu = tl.load(mean_ptr + bc)
    rstd = tl.load(rstd_ptr + bc)
    base = bc.to(tl.int64) * M

    start = blk * ELEMS_PER_PROG
    end = tl.minimum(start + ELEMS_PER_PROG, M)
    offs = start + tl.arange(0, BLOCK_N)
    while start < end:
        m = offs < end
        xv = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        xhat = (xv - mu) * rstd
        yv = tl.where(xhat > 0.0, xhat, xhat * slope)
        tl.store(y_ptr + base + offs, yv, mask=m)
        start += BLOCK_N
        offs += BLOCK_N


@triton.jit
def _inorm_nchw_bwd_reduce_part_kernel(
    dy_ptr, x_ptr, mean_ptr, rstd_ptr,
    part_g1_ptr, part_g2_ptr,
    M, slope, num_splits,
    BLOCK_N: tl.constexpr,
):
    """Backward Stage 1 (NCDHW): partial sums of g_hat and g_hat * xhat in fp64."""
    bc = tl.program_id(0)
    sp = tl.program_id(1)

    mu = tl.load(mean_ptr + bc)
    rstd = tl.load(rstd_ptr + bc)
    chunk = (M + num_splits - 1) // num_splits
    start = sp * chunk
    end = tl.minimum(start + chunk, M)
    base = bc.to(tl.int64) * M

    acc1 = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_N], dtype=tl.float32)

    offs = start + tl.arange(0, BLOCK_N)
    while start < end:
        m = offs < end
        xv = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        xhat = (xv - mu) * rstd
        ghat = tl.where(xhat > 0.0, dyv, dyv * slope)
        g = tl.where(m, ghat, 0.0)
        acc1 += g
        acc2 += g * xhat
        start += BLOCK_N
        offs += BLOCK_N

    out_idx = bc * num_splits + sp
    tl.store(part_g1_ptr + out_idx, tl.sum(acc1.to(tl.float64), axis=0))
    tl.store(part_g2_ptr + out_idx, tl.sum(acc2.to(tl.float64), axis=0))


@triton.jit
def _inorm_bwd_reduce_merge_kernel(
    part_g1_ptr, part_g2_ptr, s1_ptr, s2_ptr,
    M_f64,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Backward Stage 2: merge partial sums -> s1, s2 (fp32)."""
    bc = tl.program_id(0)
    offs = tl.arange(0, BLOCK_S)
    m = offs < NUM_SPLITS
    base = bc * NUM_SPLITS
    g1 = tl.sum(tl.load(part_g1_ptr + base + offs, mask=m, other=0.0), axis=0)
    g2 = tl.sum(tl.load(part_g2_ptr + base + offs, mask=m, other=0.0), axis=0)
    tl.store(s1_ptr + bc, (g1 / M_f64).to(tl.float32))
    tl.store(s2_ptr + bc, (g2 / M_f64).to(tl.float32))


@triton.jit
def _inorm_nchw_bwd_apply_kernel(
    dy_ptr, x_ptr, dx_ptr,
    mean_ptr, rstd_ptr, s1_ptr, s2_ptr,
    M, slope,
    BLOCK_N: tl.constexpr,
    ELEMS_PER_PROG: tl.constexpr,
):
    """Backward Stage 3 (NCDHW): compute dx = rstd * (ghat - s1 - xhat * s2)."""
    bc = tl.program_id(0)
    blk = tl.program_id(1)

    mu = tl.load(mean_ptr + bc)
    rstd = tl.load(rstd_ptr + bc)
    s1 = tl.load(s1_ptr + bc)
    s2 = tl.load(s2_ptr + bc)
    base = bc.to(tl.int64) * M

    start = blk * ELEMS_PER_PROG
    end = tl.minimum(start + ELEMS_PER_PROG, M)
    offs = start + tl.arange(0, BLOCK_N)
    while start < end:
        m = offs < end
        xv = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
        xhat = (xv - mu) * rstd
        ghat = tl.where(xhat > 0.0, dyv, dyv * slope)
        dxv = rstd * (ghat - s1 - xhat * s2)
        tl.store(dx_ptr + base + offs, dxv, mask=m)
        start += BLOCK_N
        offs += BLOCK_N


# --- NDHWC (channels_last_3d) fused InstanceNorm3d + LeakyReLU kernels ---
# Memory layout is (B, M, C) contiguous!

@triton.jit
def _inorm_nhwc_stats_part_kernel(
    x_ptr, part_sum_ptr, part_sq_ptr,
    M, C, num_splits,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Stage 1 (NDHWC): each program handles (b, c_tile, split) with coalesced C loads."""
    b_ct = tl.program_id(0)
    sp = tl.program_id(1)
    num_c_tiles = (C + BLOCK_C - 1) // BLOCK_C
    b = b_ct // num_c_tiles
    c_tile = b_ct % num_c_tiles

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    chunk = (M + num_splits - 1) // num_splits
    start = sp * chunk
    end = tl.minimum(start + chunk, M)
    b_base = b.to(tl.int64) * M * C

    acc_s = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
    acc_sq = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)

    m_offs = start + tl.arange(0, BLOCK_M)
    while start < end:
        mm = (m_offs[:, None] < end) & c_mask[None, :]
        ptrs = x_ptr + b_base + m_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        v = tl.load(ptrs, mask=mm, other=0.0).to(tl.float32)
        acc_s += v
        acc_sq += v * v
        start += BLOCK_M
        m_offs += BLOCK_M

    # Store as (B*C, num_splits)
    bc_offs = b * C + c_offs
    out_ptrs = bc_offs * num_splits + sp
    tl.store(part_sum_ptr + out_ptrs, tl.sum(acc_s.to(tl.float64), axis=0), mask=c_mask)
    tl.store(part_sq_ptr + out_ptrs, tl.sum(acc_sq.to(tl.float64), axis=0), mask=c_mask)


@triton.jit
def _inorm_nhwc_fwd_apply_kernel(
    x_ptr, y_ptr, mean_ptr, rstd_ptr,
    M, C, slope,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    b_ct = tl.program_id(0)
    blk = tl.program_id(1)
    num_c_tiles = (C + BLOCK_C - 1) // BLOCK_C
    b = b_ct // num_c_tiles
    c_tile = b_ct % num_c_tiles

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    bc_offs = b * C + c_offs
    mu = tl.load(mean_ptr + bc_offs, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + bc_offs, mask=c_mask, other=1.0)

    start = blk * ROWS_PER_PROG
    end = tl.minimum(start + ROWS_PER_PROG, M)
    b_base = b.to(tl.int64) * M * C

    m_offs = start + tl.arange(0, BLOCK_M)
    while start < end:
        mm = (m_offs[:, None] < end) & c_mask[None, :]
        ptrs = b_base + m_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        xv = tl.load(x_ptr + ptrs, mask=mm, other=0.0).to(tl.float32)
        xhat = (xv - mu[None, :]) * rstd[None, :]
        yv = tl.where(xhat > 0.0, xhat, xhat * slope)
        tl.store(y_ptr + ptrs, yv, mask=mm)
        start += BLOCK_M
        m_offs += BLOCK_M


@triton.jit
def _inorm_nhwc_bwd_reduce_part_kernel(
    dy_ptr, x_ptr, mean_ptr, rstd_ptr,
    part_g1_ptr, part_g2_ptr,
    M, C, slope, num_splits,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b_ct = tl.program_id(0)
    sp = tl.program_id(1)
    num_c_tiles = (C + BLOCK_C - 1) // BLOCK_C
    b = b_ct // num_c_tiles
    c_tile = b_ct % num_c_tiles

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    bc_offs = b * C + c_offs
    mu = tl.load(mean_ptr + bc_offs, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + bc_offs, mask=c_mask, other=1.0)

    chunk = (M + num_splits - 1) // num_splits
    start = sp * chunk
    end = tl.minimum(start + chunk, M)
    b_base = b.to(tl.int64) * M * C

    acc1 = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK_M, BLOCK_C], dtype=tl.float32)

    m_offs = start + tl.arange(0, BLOCK_M)
    while start < end:
        mm = (m_offs[:, None] < end) & c_mask[None, :]
        ptrs = b_base + m_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        xv = tl.load(x_ptr + ptrs, mask=mm, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + ptrs, mask=mm, other=0.0).to(tl.float32)
        xhat = (xv - mu[None, :]) * rstd[None, :]
        ghat = tl.where(xhat > 0.0, dyv, dyv * slope)
        g = tl.where(mm, ghat, 0.0)
        acc1 += g
        acc2 += g * xhat
        start += BLOCK_M
        m_offs += BLOCK_M

    out_ptrs = bc_offs * num_splits + sp
    tl.store(part_g1_ptr + out_ptrs, tl.sum(acc1.to(tl.float64), axis=0), mask=c_mask)
    tl.store(part_g2_ptr + out_ptrs, tl.sum(acc2.to(tl.float64), axis=0), mask=c_mask)


@triton.jit
def _inorm_nhwc_bwd_apply_kernel(
    dy_ptr, x_ptr, dx_ptr,
    mean_ptr, rstd_ptr, s1_ptr, s2_ptr,
    M, C, slope,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
):
    b_ct = tl.program_id(0)
    blk = tl.program_id(1)
    num_c_tiles = (C + BLOCK_C - 1) // BLOCK_C
    b = b_ct // num_c_tiles
    c_tile = b_ct % num_c_tiles

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    bc_offs = b * C + c_offs
    mu = tl.load(mean_ptr + bc_offs, mask=c_mask, other=0.0)
    rstd = tl.load(rstd_ptr + bc_offs, mask=c_mask, other=1.0)
    s1 = tl.load(s1_ptr + bc_offs, mask=c_mask, other=0.0)
    s2 = tl.load(s2_ptr + bc_offs, mask=c_mask, other=0.0)

    start = blk * ROWS_PER_PROG
    end = tl.minimum(start + ROWS_PER_PROG, M)
    b_base = b.to(tl.int64) * M * C

    m_offs = start + tl.arange(0, BLOCK_M)
    while start < end:
        mm = (m_offs[:, None] < end) & c_mask[None, :]
        ptrs = b_base + m_offs[:, None].to(tl.int64) * C + c_offs[None, :]
        xv = tl.load(x_ptr + ptrs, mask=mm, other=0.0).to(tl.float32)
        dyv = tl.load(dy_ptr + ptrs, mask=mm, other=0.0).to(tl.float32)
        xhat = (xv - mu[None, :]) * rstd[None, :]
        ghat = tl.where(xhat > 0.0, dyv, dyv * slope)
        dxv = rstd[None, :] * (ghat - s1[None, :] - xhat * s2[None, :])
        tl.store(dx_ptr + ptrs, dxv, mask=mm)
        start += BLOCK_M
        m_offs += BLOCK_M


def _choose_splits(num_groups: int, M: int, min_elems_per_split: int = 8192) -> int:
    target_blocks = 432  # 4 waves on 108 SMs
    splits = max(1, (target_blocks + num_groups - 1) // num_groups)
    max_splits = max(1, M // min_elems_per_split)
    splits = min(splits, max_splits, 256)
    # Round to power of 2 <= 256 for clean compile specialization
    p = 1
    while p * 2 <= splits:
        p *= 2
    return p


def _choose_nhwc_block_c(C: int) -> int:
    if C <= 16:
        return 16
    if C <= 32:
        return 32
    return 64


class _FastInstanceNorm3dLeakyReLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, slope: float):
        B, C, D, H, W = x.shape
        M = D * H * W
        BC = B * C
        is_cl = x.is_contiguous(memory_format=torch.channels_last_3d)
        if not is_cl and not x.is_contiguous():
            x = x.contiguous()

        mean = torch.empty((BC,), dtype=torch.float32, device=x.device)
        rstd = torch.empty((BC,), dtype=torch.float32, device=x.device)

        if is_cl:
            BLOCK_C = _choose_nhwc_block_c(C)
            BLOCK_M = 1024 // BLOCK_C  # 64 for C=16, 32 for C=32, 16 for C>=64
            num_c_tiles = triton.cdiv(C, BLOCK_C)
            num_splits = _choose_splits(B * num_c_tiles, M, min_elems_per_split=4096)
            part_sum = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            part_sq = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)

            _inorm_nhwc_stats_part_kernel[(B * num_c_tiles, num_splits)](
                x, part_sum, part_sq,
                M, C, num_splits,
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            _inorm_stats_reduce_kernel[(BC,)](
                part_sum, part_sq, mean, rstd,
                float(M), float(eps),
                NUM_SPLITS=num_splits, BLOCK_S=max(16, num_splits),
                num_warps=1,
            )
            y = torch.empty_like(x)
            rows_per_prog = BLOCK_M * 8
            _inorm_nhwc_fwd_apply_kernel[(B * num_c_tiles, triton.cdiv(M, rows_per_prog))](
                x, y, mean, rstd,
                M, C, float(slope),
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, ROWS_PER_PROG=rows_per_prog,
                num_warps=4,
            )
        else:
            num_splits = _choose_splits(BC, M, min_elems_per_split=8192)
            part_sum = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            part_sq = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            _inorm_nchw_stats_part_kernel[(BC, num_splits)](
                x, part_sum, part_sq,
                M, num_splits,
                BLOCK_N=1024,
                num_warps=4,
            )
            _inorm_stats_reduce_kernel[(BC,)](
                part_sum, part_sq, mean, rstd,
                float(M), float(eps),
                NUM_SPLITS=num_splits, BLOCK_S=max(16, num_splits),
                num_warps=1,
            )
            y = torch.empty_like(x)
            elems_per_prog = 8192
            _inorm_nchw_fwd_apply_kernel[(BC, triton.cdiv(M, elems_per_prog))](
                x, y, mean, rstd,
                M, float(slope),
                BLOCK_N=1024, ELEMS_PER_PROG=elems_per_prog,
                num_warps=4,
            )

        ctx.save_for_backward(x, mean, rstd)
        ctx.slope = float(slope)
        ctx.is_cl = is_cl
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, mean, rstd = ctx.saved_tensors
        slope = ctx.slope
        is_cl = ctx.is_cl
        B, C, D, H, W = x.shape
        M = D * H * W
        BC = B * C

        if is_cl:
            if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
                grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
            BLOCK_C = _choose_nhwc_block_c(C)
            BLOCK_M = 1024 // BLOCK_C
            num_c_tiles = triton.cdiv(C, BLOCK_C)
            num_splits = _choose_splits(B * num_c_tiles, M, min_elems_per_split=4096)
            part_g1 = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            part_g2 = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            s1 = torch.empty((BC,), dtype=torch.float32, device=x.device)
            s2 = torch.empty((BC,), dtype=torch.float32, device=x.device)

            _inorm_nhwc_bwd_reduce_part_kernel[(B * num_c_tiles, num_splits)](
                grad_out, x, mean, rstd,
                part_g1, part_g2,
                M, C, slope, num_splits,
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            _inorm_bwd_reduce_merge_kernel[(BC,)](
                part_g1, part_g2, s1, s2,
                float(M),
                NUM_SPLITS=num_splits, BLOCK_S=max(16, num_splits),
                num_warps=1,
            )
            dx = torch.empty_like(x)
            rows_per_prog = BLOCK_M * 8
            _inorm_nhwc_bwd_apply_kernel[(B * num_c_tiles, triton.cdiv(M, rows_per_prog))](
                grad_out, x, dx,
                mean, rstd, s1, s2,
                M, C, slope,
                BLOCK_M=BLOCK_M, BLOCK_C=BLOCK_C, ROWS_PER_PROG=rows_per_prog,
                num_warps=4,
            )
        else:
            if not grad_out.is_contiguous():
                grad_out = grad_out.contiguous()
            num_splits = _choose_splits(BC, M, min_elems_per_split=8192)
            part_g1 = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            part_g2 = torch.empty((BC, num_splits), dtype=torch.float64, device=x.device)
            s1 = torch.empty((BC,), dtype=torch.float32, device=x.device)
            s2 = torch.empty((BC,), dtype=torch.float32, device=x.device)

            _inorm_nchw_bwd_reduce_part_kernel[(BC, num_splits)](
                grad_out, x, mean, rstd,
                part_g1, part_g2,
                M, slope, num_splits,
                BLOCK_N=1024,
                num_warps=4,
            )
            _inorm_bwd_reduce_merge_kernel[(BC,)](
                part_g1, part_g2, s1, s2,
                float(M),
                NUM_SPLITS=num_splits, BLOCK_S=max(16, num_splits),
                num_warps=1,
            )
            dx = torch.empty_like(x)
            elems_per_prog = 8192
            _inorm_nchw_bwd_apply_kernel[(BC, triton.cdiv(M, elems_per_prog))](
                grad_out, x, dx,
                mean, rstd, s1, s2,
                M, slope,
                BLOCK_N=1024, ELEMS_PER_PROG=elems_per_prog,
                num_warps=4,
            )
        return dx, None, None


def fast_instancenorm3d_leaky_relu(x: torch.Tensor, eps: float = 1e-5, slope: float = 0.01):
    """Fused multi-block InstanceNorm3d (affine=False) + LeakyReLU."""
    return _FastInstanceNorm3dLeakyReLUFn.apply(x, eps, slope)
