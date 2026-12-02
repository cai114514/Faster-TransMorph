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
            num_splits = _choose_splits(B * num_c_tiles, M, min_elems_per_split=1024)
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
            num_splits = _choose_splits(B * num_c_tiles, M, min_elems_per_split=1024)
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


# =============================================================================
# 3. Fast Fused Trilinear Upsample (2x, align_corners=False) + Skip Cat
#    (TM_FAST_UPSAMPLE=1) — supports channels_last_3d (NDHWC) and NCDHW, fp32/bf16
# =============================================================================

@triton.jit
def _upsample2x_cat_nhwc_fwd_kernel(
    x_ptr, skip_ptr, out_ptr,
    D_in, H_in, W_in,
    D_out, H_out, W_out,
    C_x, C_skip, C_out,
    has_skip: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused 2x trilinear upsample (align_corners=False) + channel concat in NDHWC.
    Grid: (B * D_out * H_out, num_w_tiles * num_c_tiles)
    Each c_tile is aligned with C_x (when C_x % BLOCK_C == 0) or handles boundary via mask.
    """
    bdh = tl.program_id(0)
    wc_id = tl.program_id(1)
    num_c_tiles = (C_out + BLOCK_C - 1) // BLOCK_C
    c_tile = wc_id % num_c_tiles
    w_tile = wc_id // num_c_tiles

    dh = bdh % (D_out * H_out)
    b = bdh // (D_out * H_out)
    d_o = dh // H_out
    h_o = dh % H_out

    w_o = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_o < W_out
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_out

    out_base = ((b.to(tl.int64) * D_out + d_o) * H_out + h_o) * W_out * C_out
    out_ptrs = out_ptr + out_base + w_o[:, None].to(tl.int64) * C_out + c_offs[None, :]
    omask = w_mask[:, None] & c_mask[None, :]

    c_start = c_tile * BLOCK_C
    if has_skip and c_start >= C_x:
        # Pure skip copy tile
        sc_offs = c_offs - C_x
        smask = w_mask[:, None] & (sc_offs[None, :] < C_skip)
        s_base = ((b.to(tl.int64) * D_out + d_o) * H_out + h_o) * W_out * C_skip
        s_ptrs = skip_ptr + s_base + w_o[:, None].to(tl.int64) * C_skip + sc_offs[None, :]
        sval = tl.load(s_ptrs, mask=smask, other=0.0)
        tl.store(out_ptrs, sval, mask=omask)
    else:
        # Upsample x tile (C_x must be divisible by BLOCK_C for pure split, guarded in host)
        d0 = d_o >> 1
        d1 = tl.where((d_o & 1) == 0, tl.maximum(d0 - 1, 0), tl.minimum(d0 + 1, D_in - 1))
        h0 = h_o >> 1
        h1 = tl.where((h_o & 1) == 0, tl.maximum(h0 - 1, 0), tl.minimum(h0 + 1, H_in - 1))
        w0 = w_o >> 1
        w1 = tl.where((w_o & 1) == 0, tl.maximum(w0 - 1, 0), tl.minimum(w0 + 1, W_in - 1))

        xmask = w_mask[:, None] & (c_offs[None, :] < C_x)
        stride_b = (D_in * H_in * W_in * C_x)
        stride_d = H_in * W_in * C_x
        stride_h = W_in * C_x
        xb = b.to(tl.int64) * stride_b

        # Precompute 4 (d, h) base offsets
        b00 = xb + d0.to(tl.int64) * stride_d + h0.to(tl.int64) * stride_h
        b01 = xb + d0.to(tl.int64) * stride_d + h1.to(tl.int64) * stride_h
        b10 = xb + d1.to(tl.int64) * stride_d + h0.to(tl.int64) * stride_h
        b11 = xb + d1.to(tl.int64) * stride_d + h1.to(tl.int64) * stride_h

        w0_off = w0[:, None].to(tl.int64) * C_x + c_offs[None, :]
        w1_off = w1[:, None].to(tl.int64) * C_x + c_offs[None, :]

        # Trilinear combination with exact weights 0.75 (primary) and 0.25 (neighbor)
        v00 = 0.75 * tl.load(x_ptr + b00 + w0_off, mask=xmask, other=0.0).to(tl.float32) + \
              0.25 * tl.load(x_ptr + b00 + w1_off, mask=xmask, other=0.0).to(tl.float32)
        v01 = 0.75 * tl.load(x_ptr + b01 + w0_off, mask=xmask, other=0.0).to(tl.float32) + \
              0.25 * tl.load(x_ptr + b01 + w1_off, mask=xmask, other=0.0).to(tl.float32)
        v10 = 0.75 * tl.load(x_ptr + b10 + w0_off, mask=xmask, other=0.0).to(tl.float32) + \
              0.25 * tl.load(x_ptr + b10 + w1_off, mask=xmask, other=0.0).to(tl.float32)
        v11 = 0.75 * tl.load(x_ptr + b11 + w0_off, mask=xmask, other=0.0).to(tl.float32) + \
              0.25 * tl.load(x_ptr + b11 + w1_off, mask=xmask, other=0.0).to(tl.float32)

        v0 = 0.75 * v00 + 0.25 * v01
        v1 = 0.75 * v10 + 0.25 * v11
        uval = 0.75 * v0 + 0.25 * v1
        tl.store(out_ptrs, uval, mask=xmask)


@triton.jit
def _upsample2x_nhwc_bwd_w_kernel(
    dout_ptr, tmp_ptr,
    D_out, H_out, W_in, W_out,
    C_x, C_out,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Pass 1 of separable 2x trilinear backward (NDHWC): contract W_out -> W_in."""
    bdh = tl.program_id(0)
    wc_id = tl.program_id(1)
    num_c_tiles = (C_x + BLOCK_C - 1) // BLOCK_C
    c_tile = wc_id % num_c_tiles
    w_tile = wc_id // num_c_tiles

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W_in
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_x
    omask = w_mask[:, None] & c_mask[None, :]

    ww_m1 = tl.where(w > 0, 0.25, 0.0)
    ww_0 = tl.where(w == 0, 1.0, 0.75)
    ww_1 = tl.where(w == (W_in - 1), 1.0, 0.75)
    ww_2 = tl.where(w < (W_in - 1), 0.25, 0.0)

    wo_m1 = 2 * w - 1
    wo_0 = 2 * w
    wo_1 = 2 * w + 1
    wo_2 = 2 * w + 2

    m_m1 = (wo_m1 >= 0) & w_mask
    m_2 = (wo_2 < W_out) & w_mask

    base_in = bdh.to(tl.int64) * W_out * C_out
    acc = tl.load(dout_ptr + base_in + wo_m1[:, None].to(tl.int64) * C_out + c_offs[None, :], mask=m_m1[:, None] & c_mask[None, :], other=0.0).to(tl.float32) * ww_m1[:, None]
    acc += tl.load(dout_ptr + base_in + wo_0[:, None].to(tl.int64) * C_out + c_offs[None, :], mask=omask, other=0.0).to(tl.float32) * ww_0[:, None]
    acc += tl.load(dout_ptr + base_in + wo_1[:, None].to(tl.int64) * C_out + c_offs[None, :], mask=omask, other=0.0).to(tl.float32) * ww_1[:, None]
    acc += tl.load(dout_ptr + base_in + wo_2[:, None].to(tl.int64) * C_out + c_offs[None, :], mask=m_2[:, None] & c_mask[None, :], other=0.0).to(tl.float32) * ww_2[:, None]

    base_out = bdh.to(tl.int64) * W_in * C_x
    tl.store(tmp_ptr + base_out + w[:, None].to(tl.int64) * C_x + c_offs[None, :], acc, mask=omask)


@triton.jit
def _upsample2x_nhwc_bwd_dh_kernel(
    tmp_ptr, dx_ptr,
    D_in, H_in, W_in,
    D_out, H_out,
    C_x,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Pass 2 of separable 2x trilinear backward (NDHWC): contract D_out, H_out -> D_in, H_in."""
    bdh = tl.program_id(0)
    wc_id = tl.program_id(1)
    num_c_tiles = (C_x + BLOCK_C - 1) // BLOCK_C
    c_tile = wc_id % num_c_tiles
    w_tile = wc_id // num_c_tiles

    dh = bdh % (D_in * H_in)
    b = bdh // (D_in * H_in)
    d = dh // H_in
    h = dh % H_in

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W_in
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C_x
    omask = w_mask[:, None] & c_mask[None, :]

    stride_b = D_out * H_out * W_in * C_x
    stride_d = H_out * W_in * C_x
    stride_h = W_in * C_x
    ob = b.to(tl.int64) * stride_b
    wc_off = w[:, None].to(tl.int64) * C_x + c_offs[None, :]

    acc = tl.zeros([BLOCK_W, BLOCK_C], dtype=tl.float32)
    for id_ in tl.static_range(4):
        do = 2 * d + (id_ - 1)
        if id_ == 0:
            wd = 0.25 if d > 0 else 0.0
        elif id_ == 1:
            wd = 1.0 if d == 0 else 0.75
        elif id_ == 2:
            wd = 1.0 if d == (D_in - 1) else 0.75
        else:
            wd = 0.25 if d < (D_in - 1) else 0.0
        if wd > 0.0:
            d_base = ob + do.to(tl.int64) * stride_d
            for ih_ in tl.static_range(4):
                ho = 2 * h + (ih_ - 1)
                if ih_ == 0:
                    wh = 0.25 if h > 0 else 0.0
                elif ih_ == 1:
                    wh = 1.0 if h == 0 else 0.75
                elif ih_ == 2:
                    wh = 1.0 if h == (H_in - 1) else 0.75
                else:
                    wh = 0.25 if h < (H_in - 1) else 0.0
                if wh > 0.0:
                    dh_base = d_base + ho.to(tl.int64) * stride_h
                    acc += (wd * wh) * tl.load(tmp_ptr + dh_base + wc_off, mask=omask, other=0.0).to(tl.float32)

    dx_base = ((b.to(tl.int64) * D_in + d) * H_in + h) * W_in * C_x
    tl.store(dx_ptr + dx_base + wc_off, acc, mask=omask)


@triton.jit
def _copy_skip_grad_nhwc_kernel(
    dout_ptr, dskip_ptr,
    M, C_x, C_skip, C_out,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Extract dout[..., C_x:C_x+C_skip] into contiguous NDHWC dskip."""
    m_tile = tl.program_id(0)
    c_tile = tl.program_id(1)
    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (m_offs[:, None] < M) & (c_offs[None, :] < C_skip)

    src_ptrs = dout_ptr + m_offs[:, None].to(tl.int64) * C_out + (C_x + c_offs[None, :])
    dst_ptrs = dskip_ptr + m_offs[:, None].to(tl.int64) * C_skip + c_offs[None, :]
    val = tl.load(src_ptrs, mask=mask, other=0.0)
    tl.store(dst_ptrs, val, mask=mask)


# --- Contiguous NCDHW version of 2x trilinear upsample + cat ---

@triton.jit
def _upsample2x_nchw_fwd_kernel(
    x_ptr, out_ptr,
    D_in, H_in, W_in,
    D_out, H_out, W_out,
    BLOCK_W: tl.constexpr,
):
    """Fast 2x trilinear upsample (align_corners=False) in NCDHW, writes into out[:, :C_x]."""
    bcdh = tl.program_id(0)
    w_tile = tl.program_id(1)

    dh = bcdh % (D_out * H_out)
    bc = bcdh // (D_out * H_out)
    d_o = dh // H_out
    h_o = dh % H_out

    w_o = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_o < W_out

    d0 = d_o >> 1
    d1 = tl.where((d_o & 1) == 0, tl.maximum(d0 - 1, 0), tl.minimum(d0 + 1, D_in - 1))
    h0 = h_o >> 1
    h1 = tl.where((h_o & 1) == 0, tl.maximum(h0 - 1, 0), tl.minimum(h0 + 1, H_in - 1))
    w0 = w_o >> 1
    w1 = tl.where((w_o & 1) == 0, tl.maximum(w0 - 1, 0), tl.minimum(w0 + 1, W_in - 1))

    in_bc = bc.to(tl.int64) * (D_in * H_in * W_in)
    sd = H_in * W_in
    b00 = in_bc + d0.to(tl.int64) * sd + h0.to(tl.int64) * W_in
    b01 = in_bc + d0.to(tl.int64) * sd + h1.to(tl.int64) * W_in
    b10 = in_bc + d1.to(tl.int64) * sd + h0.to(tl.int64) * W_in
    b11 = in_bc + d1.to(tl.int64) * sd + h1.to(tl.int64) * W_in

    v00 = 0.75 * tl.load(x_ptr + b00 + w0, mask=w_mask, other=0.0).to(tl.float32) + \
          0.25 * tl.load(x_ptr + b00 + w1, mask=w_mask, other=0.0).to(tl.float32)
    v01 = 0.75 * tl.load(x_ptr + b01 + w0, mask=w_mask, other=0.0).to(tl.float32) + \
          0.25 * tl.load(x_ptr + b01 + w1, mask=w_mask, other=0.0).to(tl.float32)
    v10 = 0.75 * tl.load(x_ptr + b10 + w0, mask=w_mask, other=0.0).to(tl.float32) + \
          0.25 * tl.load(x_ptr + b10 + w1, mask=w_mask, other=0.0).to(tl.float32)
    v11 = 0.75 * tl.load(x_ptr + b11 + w0, mask=w_mask, other=0.0).to(tl.float32) + \
          0.25 * tl.load(x_ptr + b11 + w1, mask=w_mask, other=0.0).to(tl.float32)

    val = 0.75 * (0.75 * v00 + 0.25 * v01) + 0.25 * (0.75 * v10 + 0.25 * v11)
    out_off = (bc.to(tl.int64) * D_out * H_out + d_o * H_out + h_o) * W_out + w_o
    tl.store(out_ptr + out_off, val, mask=w_mask)


@triton.jit
def _upsample2x_nchw_bwd_kernel(
    dout_ptr, dx_ptr,
    D_in, H_in, W_in,
    D_out, H_out, W_out,
    BLOCK_W: tl.constexpr,
):
    bcdh = tl.program_id(0)
    w_tile = tl.program_id(1)

    dh = bcdh % (D_in * H_in)
    bc = bcdh // (D_in * H_in)
    d = dh // H_in
    h = dh % H_in

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W_in

    ww_m1 = tl.where(w > 0, 0.25, 0.0)
    ww_0 = tl.where(w == 0, 1.0, 0.75)
    ww_1 = tl.where(w == (W_in - 1), 1.0, 0.75)
    ww_2 = tl.where(w < (W_in - 1), 0.25, 0.0)

    wo_m1 = 2 * w - 1
    wo_0 = 2 * w
    wo_1 = 2 * w + 1
    wo_2 = 2 * w + 2

    m_m1 = (wo_m1 >= 0) & w_mask
    m_2 = (wo_2 < W_out) & w_mask

    out_bc = bc.to(tl.int64) * (D_out * H_out * W_out)
    sd = H_out * W_out
    acc = tl.zeros([BLOCK_W], dtype=tl.float32)

    for id_ in tl.static_range(4):
        do = 2 * d + (id_ - 1)
        if id_ == 0:
            wd = 0.25 if d > 0 else 0.0
        elif id_ == 1:
            wd = 1.0 if d == 0 else 0.75
        elif id_ == 2:
            wd = 1.0 if d == (D_in - 1) else 0.75
        else:
            wd = 0.25 if d < (D_in - 1) else 0.0
        if wd > 0.0:
            d_base = out_bc + do.to(tl.int64) * sd
            for ih_ in tl.static_range(4):
                ho = 2 * h + (ih_ - 1)
                if ih_ == 0:
                    wh = 0.25 if h > 0 else 0.0
                elif ih_ == 1:
                    wh = 1.0 if h == 0 else 0.75
                elif ih_ == 2:
                    wh = 1.0 if h == (H_in - 1) else 0.75
                else:
                    wh = 0.25 if h < (H_in - 1) else 0.0
                if wh > 0.0:
                    dh_base = d_base + ho.to(tl.int64) * W_out
                    row_acc = tl.load(dout_ptr + dh_base + wo_m1, mask=m_m1, other=0.0).to(tl.float32) * ww_m1
                    row_acc += tl.load(dout_ptr + dh_base + wo_0, mask=w_mask, other=0.0).to(tl.float32) * ww_0
                    row_acc += tl.load(dout_ptr + dh_base + wo_1, mask=w_mask, other=0.0).to(tl.float32) * ww_1
                    row_acc += tl.load(dout_ptr + dh_base + wo_2, mask=m_2, other=0.0).to(tl.float32) * ww_2
                    acc += (wd * wh) * row_acc

    dx_off = (bc.to(tl.int64) * D_in * H_in + d * H_in + h) * W_in + w
    tl.store(dx_ptr + dx_off, acc, mask=w_mask)


class _FastUpsample2xCatFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, skip: torch.Tensor | None):
        B, C_x, D_in, H_in, W_in = x.shape
        D_out, H_out, W_out = D_in * 2, H_in * 2, W_in * 2
        has_skip = skip is not None
        C_skip = skip.shape[1] if has_skip else 0
        C_out = C_x + C_skip

        is_cl = x.is_contiguous(memory_format=torch.channels_last_3d)
        if is_cl and (C_x % 16 == 0):
            if has_skip:
                if skip.dtype != x.dtype:
                    skip = skip.to(x.dtype)
                if not skip.is_contiguous(memory_format=torch.channels_last_3d):
                    skip = skip.contiguous(memory_format=torch.channels_last_3d)
            out = torch.empty(
                (B, C_out, D_out, H_out, W_out),
                dtype=x.dtype, device=x.device,
                memory_format=torch.channels_last_3d,
            )
            BLOCK_C = 16 if (C_x % 32 != 0 or (has_skip and C_skip % 32 != 0)) else 32
            BLOCK_W = 32 if BLOCK_C == 16 else 16
            num_w_tiles = triton.cdiv(W_out, BLOCK_W)
            num_c_tiles = triton.cdiv(C_out, BLOCK_C)
            _upsample2x_cat_nhwc_fwd_kernel[(B * D_out * H_out, num_w_tiles * num_c_tiles)](
                x, skip if has_skip else x, out,
                D_in, H_in, W_in, D_out, H_out, W_out,
                C_x, C_skip, C_out,
                has_skip=has_skip,
                BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            ctx.meta = (B, C_x, C_skip, D_in, H_in, W_in, True, x.dtype)
            return out
        else:
            if not x.is_contiguous():
                x = x.contiguous()
            out = torch.empty((B, C_out, D_out, H_out, W_out), dtype=x.dtype, device=x.device)
            # Note: for B == 1, out[:, :C_x] is a contiguous prefix!
            if B == 1:
                BLOCK_W = 128
                _upsample2x_nchw_fwd_kernel[(C_x * D_out * H_out, triton.cdiv(W_out, BLOCK_W))](
                    x, out[:, :C_x],
                    D_in, H_in, W_in, D_out, H_out, W_out,
                    BLOCK_W=BLOCK_W, num_warps=4,
                )
                if has_skip:
                    out[:, C_x:].copy_(skip.to(x.dtype) if skip.dtype != x.dtype else skip)
            else:
                up = torch.empty((B, C_x, D_out, H_out, W_out), dtype=x.dtype, device=x.device)
                BLOCK_W = 128
                _upsample2x_nchw_fwd_kernel[(B * C_x * D_out * H_out, triton.cdiv(W_out, BLOCK_W))](
                    x, up,
                    D_in, H_in, W_in, D_out, H_out, W_out,
                    BLOCK_W=BLOCK_W, num_warps=4,
                )
                if has_skip:
                    out[:, :C_x].copy_(up)
                    out[:, C_x:].copy_(skip.to(x.dtype) if skip.dtype != x.dtype else skip)
                else:
                    out = up
            ctx.meta = (B, C_x, C_skip, D_in, H_in, W_in, False, x.dtype)
            return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        B, C_x, C_skip, D_in, H_in, W_in, is_cl, x_dtype = ctx.meta
        D_out, H_out, W_out = D_in * 2, H_in * 2, W_in * 2
        C_out = C_x + C_skip

        if is_cl:
            if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
                grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
            dx = torch.empty(
                (B, C_x, D_in, H_in, W_in),
                dtype=x_dtype, device=grad_out.device,
                memory_format=torch.channels_last_3d,
            )
            BLOCK_C = 16 if (C_x % 32 != 0) else 32
            BLOCK_W = 32 if BLOCK_C == 16 else 16
            num_w_tiles = triton.cdiv(W_in, BLOCK_W)
            num_c_tiles = triton.cdiv(C_x, BLOCK_C)
            tmp_w = torch.empty(
                (B, D_out, H_out, W_in, C_x),
                dtype=x_dtype, device=grad_out.device,
            )
            _upsample2x_nhwc_bwd_w_kernel[(B * D_out * H_out, num_w_tiles * num_c_tiles)](
                grad_out, tmp_w,
                D_out, H_out, W_in, W_out,
                C_x, C_out,
                BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            _upsample2x_nhwc_bwd_dh_kernel[(B * D_in * H_in, num_w_tiles * num_c_tiles)](
                tmp_w, dx,
                D_in, H_in, W_in, D_out, H_out,
                C_x,
                BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C,
                num_warps=4,
            )
            del tmp_w
            if C_skip > 0:
                dskip = torch.empty(
                    (B, C_skip, D_out, H_out, W_out),
                    dtype=x_dtype, device=grad_out.device,
                    memory_format=torch.channels_last_3d,
                )
                M = B * D_out * H_out * W_out
                BC_S = 16 if C_skip <= 16 else 32
                BM_S = 1024 // BC_S
                _copy_skip_grad_nhwc_kernel[(triton.cdiv(M, BM_S), triton.cdiv(C_skip, BC_S))](
                    grad_out, dskip,
                    M, C_x, C_skip, C_out,
                    BLOCK_M=BM_S, BLOCK_C=BC_S,
                    num_warps=4,
                )
            else:
                dskip = None
            return dx, dskip
        else:
            if not grad_out.is_contiguous():
                grad_out = grad_out.contiguous()
            dx = torch.empty((B, C_x, D_in, H_in, W_in), dtype=x_dtype, device=grad_out.device)
            dout_x = grad_out[:, :C_x] if B == 1 else grad_out[:, :C_x].contiguous()
            BLOCK_W = 64
            _upsample2x_nchw_bwd_kernel[(B * C_x * D_in * H_in, triton.cdiv(W_in, BLOCK_W))](
                dout_x, dx,
                D_in, H_in, W_in, D_out, H_out, W_out,
                BLOCK_W=BLOCK_W, num_warps=4,
            )
            dskip = grad_out[:, C_x:] if C_skip > 0 else None
            return dx, dskip


def fast_upsample2x_cat(x: torch.Tensor, skip: torch.Tensor | None):
    """Fused 2x trilinear upsample (align_corners=False) + optional channel cat."""
    return _FastUpsample2xCatFn.apply(x, skip)


# =============================================================================
# 4. Fast Fused SpatialTransformer 3D Grid Normalize + Channel Flip (TM_FAST_STN=1)
#    Eliminates self.grid read, 3 in-place normalizations, permute, and [..., [2,1,0]]
#    (_index_put_impl_ backward = 7.9 ms/iter -> ~0.25 ms/iter total).
# =============================================================================

@triton.jit
def _stn_grid_3d_fwd_kernel(
    flow_ptr, locs_ptr,
    D, H, W,
    inv_Dm1, inv_Hm1, inv_Wm1,
    is_cl: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Compute normalized, channel-reversed grid_sample coordinates (B, D, H, W, 3)
    directly from flow (B, 3, D, H, W) in either NCDHW or NDHWC layout."""
    bdh = tl.program_id(0)
    w_tile = tl.program_id(1)

    dh = bdh % (D * H)
    b = bdh // (D * H)
    d = dh // H
    h = dh % H

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W

    if is_cl:
        # flow layout: (B, D, H, W, 3) contiguous
        fbase = ((b.to(tl.int64) * D + d) * H + h) * W * 3 + w.to(tl.int64) * 3
        fd = tl.load(flow_ptr + fbase + 0, mask=w_mask, other=0.0).to(tl.float32)
        fh = tl.load(flow_ptr + fbase + 1, mask=w_mask, other=0.0).to(tl.float32)
        fw = tl.load(flow_ptr + fbase + 2, mask=w_mask, other=0.0).to(tl.float32)
    else:
        # flow layout: (B, 3, D, H, W) contiguous
        vol = D * H * W
        spatial = (d.to(tl.int64) * H + h) * W + w
        b_base = b.to(tl.int64) * 3 * vol
        fd = tl.load(flow_ptr + b_base + 0 * vol + spatial, mask=w_mask, other=0.0).to(tl.float32)
        fh = tl.load(flow_ptr + b_base + 1 * vol + spatial, mask=w_mask, other=0.0).to(tl.float32)
        fw = tl.load(flow_ptr + b_base + 2 * vol + spatial, mask=w_mask, other=0.0).to(tl.float32)

    # Exact upstream formula: 2 * ((coord + flow) / (size - 1) - 0.5), reversed [w, h, d]
    gw = 2.0 * ((w.to(tl.float32) + fw) / (W - 1) - 0.5)
    gh = 2.0 * ((h.to(tl.float32) + fh) / (H - 1) - 0.5)
    gd = 2.0 * ((d.to(tl.float32) + fd) / (D - 1) - 0.5)

    lbase = ((b.to(tl.int64) * D + d) * H + h) * W * 3 + w.to(tl.int64) * 3
    tl.store(locs_ptr + lbase + 0, gw, mask=w_mask)
    tl.store(locs_ptr + lbase + 1, gh, mask=w_mask)
    tl.store(locs_ptr + lbase + 2, gd, mask=w_mask)


@triton.jit
def _stn_grid_3d_bwd_kernel(
    glocs_ptr, gflow_ptr,
    D, H, W,
    scale_d, scale_h, scale_w,
    is_cl: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bdh = tl.program_id(0)
    w_tile = tl.program_id(1)

    dh = bdh % (D * H)
    b = bdh // (D * H)
    d = dh // H
    h = dh % H

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W

    lbase = ((b.to(tl.int64) * D + d) * H + h) * W * 3 + w.to(tl.int64) * 3
    ggw = tl.load(glocs_ptr + lbase + 0, mask=w_mask, other=0.0).to(tl.float32)
    ggh = tl.load(glocs_ptr + lbase + 1, mask=w_mask, other=0.0).to(tl.float32)
    ggd = tl.load(glocs_ptr + lbase + 2, mask=w_mask, other=0.0).to(tl.float32)

    gfd = ggd * scale_d
    gfh = ggh * scale_h
    gfw = ggw * scale_w

    if is_cl:
        fbase = lbase
        tl.store(gflow_ptr + fbase + 0, gfd, mask=w_mask)
        tl.store(gflow_ptr + fbase + 1, gfh, mask=w_mask)
        tl.store(gflow_ptr + fbase + 2, gfw, mask=w_mask)
    else:
        vol = D * H * W
        spatial = (d.to(tl.int64) * H + h) * W + w
        b_base = b.to(tl.int64) * 3 * vol
        tl.store(gflow_ptr + b_base + 0 * vol + spatial, gfd, mask=w_mask)
        tl.store(gflow_ptr + b_base + 1 * vol + spatial, gfh, mask=w_mask)
        tl.store(gflow_ptr + b_base + 2 * vol + spatial, gfw, mask=w_mask)


class _FastSTNGrid3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flow: torch.Tensor):
        B, C, D, H, W = flow.shape
        is_cl = flow.is_contiguous(memory_format=torch.channels_last_3d)
        if not is_cl and not flow.is_contiguous():
            flow = flow.contiguous()
        locs = torch.empty((B, D, H, W, 3), dtype=torch.float32, device=flow.device)
        BLOCK_W = 256
        _stn_grid_3d_fwd_kernel[(B * D * H, triton.cdiv(W, BLOCK_W))](
            flow, locs,
            D, H, W,
            1.0 / (D - 1), 1.0 / (H - 1), 1.0 / (W - 1),
            is_cl=is_cl, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        ctx.meta = (B, D, H, W, is_cl, flow.dtype)
        return locs

    @staticmethod
    def backward(ctx, grad_locs: torch.Tensor):
        B, D, H, W, is_cl, flow_dtype = ctx.meta
        if not grad_locs.is_contiguous():
            grad_locs = grad_locs.contiguous()
        if is_cl:
            gflow = torch.empty(
                (B, 3, D, H, W), dtype=flow_dtype, device=grad_locs.device,
                memory_format=torch.channels_last_3d,
            )
        else:
            gflow = torch.empty((B, 3, D, H, W), dtype=flow_dtype, device=grad_locs.device)
        BLOCK_W = 256
        _stn_grid_3d_bwd_kernel[(B * D * H, triton.cdiv(W, BLOCK_W))](
            grad_locs, gflow,
            D, H, W,
            2.0 / (D - 1), 2.0 / (H - 1), 2.0 / (W - 1),
            is_cl=is_cl, BLOCK_W=BLOCK_W,
            num_warps=4,
        )
        return gflow


def fast_stn_grid_3d(flow: torch.Tensor) -> torch.Tensor:
    return _FastSTNGrid3DFn.apply(flow)


# =============================================================================
# 5. Fast Fused Grad3d (penalty='l2') Triton Kernel (TM_FAST_GRAD3D=1)
#    Single-pass fwd + single-pass 7-point Laplacian bwd, NCDHW & NDHWC.
# =============================================================================

@triton.jit
def _grad3d_l2_nchw_fwd_kernel(
    f_ptr, partial_ptr,
    D, H, W,
    wd, wh, ww,
    CHUNK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    bc_d = tl.program_id(0)
    hc = tl.program_id(1)
    bc = bc_d // D
    d = bc_d % D
    h_start = hc * CHUNK_H

    sd = H * W
    bc_base = bc.to(tl.int64) * D * sd
    d_base = bc_base + d.to(tl.int64) * sd
    has_d1 = d < (D - 1)
    d1_base = d_base + sd

    acc = tl.zeros([BLOCK_W], dtype=tl.float64)
    w = tl.arange(0, BLOCK_W)
    # Process W in tiles of BLOCK_W (for W=224, BLOCK_W=256 does entire row in 1 step!)
    w_mask = w < W
    w1_mask = w < (W - 1)

    for dh in range(CHUNK_H):
        h = h_start + dh
        if h < H:
            row = d_base + h.to(tl.int64) * W
            v = tl.load(f_ptr + row + w, mask=w_mask, other=0.0).to(tl.float32)

            # W diff
            vw1 = tl.load(f_ptr + row + w + 1, mask=w1_mask, other=0.0).to(tl.float32)
            dw = tl.where(w1_mask, vw1 - v, 0.0)
            acc += (dw * dw).to(tl.float64) * ww

            # H diff
            if h < (H - 1):
                vh1 = tl.load(f_ptr + row + W + w, mask=w_mask, other=0.0).to(tl.float32)
                dhv = tl.where(w_mask, vh1 - v, 0.0)
                acc += (dhv * dhv).to(tl.float64) * wh

            # D diff
            if has_d1:
                vd1 = tl.load(f_ptr + d1_base + h.to(tl.int64) * W + w, mask=w_mask, other=0.0).to(tl.float32)
                ddv = tl.where(w_mask, vd1 - v, 0.0)
                acc += (ddv * ddv).to(tl.float64) * wd

    num_hc = (H + CHUNK_H - 1) // CHUNK_H
    tl.store(partial_ptr + bc_d * num_hc + hc, tl.sum(acc, axis=0))


@triton.jit
def _grad3d_l2_nchw_bwd_kernel(
    f_ptr, gf_ptr, go_ptr,
    D, H, W,
    cd, ch, cw,
    BLOCK_W: tl.constexpr,
):
    bc_dh = tl.program_id(0)
    w_tile = tl.program_id(1)
    dh = bc_dh % (D * H)
    bc = bc_dh // (D * H)
    d = dh // H
    h = dh % H

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W

    sd = H * W
    row = bc.to(tl.int64) * D * sd + (d.to(tl.int64) * H + h) * W
    v = tl.load(f_ptr + row + w, mask=w_mask, other=0.0).to(tl.float32)

    g = tl.zeros([BLOCK_W], dtype=tl.float32)

    # W neighbors
    m_wm = (w > 0) & w_mask
    m_wp = (w < (W - 1)) & w_mask
    vwm = tl.load(f_ptr + row + w - 1, mask=m_wm, other=0.0).to(tl.float32)
    vwp = tl.load(f_ptr + row + w + 1, mask=m_wp, other=0.0).to(tl.float32)
    g += tl.where(m_wm, (v - vwm) * cw, 0.0)
    g += tl.where(m_wp, (v - vwp) * cw, 0.0)

    # H neighbors
    if h > 0:
        vhm = tl.load(f_ptr + row - W + w, mask=w_mask, other=0.0).to(tl.float32)
        g += (v - vhm) * ch
    if h < (H - 1):
        vhp = tl.load(f_ptr + row + W + w, mask=w_mask, other=0.0).to(tl.float32)
        g += (v - vhp) * ch

    # D neighbors
    if d > 0:
        vdm = tl.load(f_ptr + row - sd + w, mask=w_mask, other=0.0).to(tl.float32)
        g += (v - vdm) * cd
    if d < (D - 1):
        vdp = tl.load(f_ptr + row + sd + w, mask=w_mask, other=0.0).to(tl.float32)
        g += (v - vdp) * cd

    go = tl.load(go_ptr).to(tl.float32)
    tl.store(gf_ptr + row + w, g * go, mask=w_mask)


@triton.jit
def _grad3d_l2_nhwc_fwd_kernel(
    f_ptr, partial_ptr,
    D, H, W, C,
    wd, wh, ww,
    CHUNK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Fused Grad3d L2 forward for channels_last_3d (B, D, H, W, C), loops over C=3."""
    bd = tl.program_id(0)
    hc = tl.program_id(1)
    b = bd // D
    d = bd % D
    h_start = hc * CHUNK_H

    stride_d = H * W * C
    stride_h = W * C
    b_base = b.to(tl.int64) * D * stride_d
    d_base = b_base + d.to(tl.int64) * stride_d
    has_d1 = d < (D - 1)
    d1_base = d_base + stride_d

    acc = tl.zeros([BLOCK_W], dtype=tl.float64)
    w = tl.arange(0, BLOCK_W)
    w_mask = w < W
    w1_mask = w < (W - 1)
    w_c = w.to(tl.int64) * C

    for dh in range(CHUNK_H):
        h = h_start + dh
        if h < H:
            row = d_base + h.to(tl.int64) * stride_h
            for c in range(C):
                v = tl.load(f_ptr + row + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
                vw1 = tl.load(f_ptr + row + w_c + C + c, mask=w1_mask, other=0.0).to(tl.float32)
                dw = tl.where(w1_mask, vw1 - v, 0.0)
                acc += (dw * dw).to(tl.float64) * ww
                if h < (H - 1):
                    vh1 = tl.load(f_ptr + row + stride_h + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
                    dhv = tl.where(w_mask, vh1 - v, 0.0)
                    acc += (dhv * dhv).to(tl.float64) * wh
                if has_d1:
                    vd1 = tl.load(f_ptr + d1_base + h.to(tl.int64) * stride_h + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
                    ddv = tl.where(w_mask, vd1 - v, 0.0)
                    acc += (ddv * ddv).to(tl.float64) * wd

    num_hc = (H + CHUNK_H - 1) // CHUNK_H
    tl.store(partial_ptr + bd * num_hc + hc, tl.sum(acc, axis=0))


@triton.jit
def _grad3d_l2_nhwc_bwd_kernel(
    f_ptr, gf_ptr, go_ptr,
    D, H, W, C,
    cd, ch, cw,
    BLOCK_W: tl.constexpr,
):
    bdh = tl.program_id(0)
    w_tile = tl.program_id(1)
    dh = bdh % (D * H)
    b = bdh // (D * H)
    d = dh // H
    h = dh % H

    w = w_tile * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w < W
    m_wm = (w > 0) & w_mask
    m_wp = (w < (W - 1)) & w_mask

    stride_d = H * W * C
    stride_h = W * C
    row = (b.to(tl.int64) * D + d) * stride_d + h.to(tl.int64) * stride_h
    w_c = w.to(tl.int64) * C
    go = tl.load(go_ptr).to(tl.float32)

    for c in range(C):
        v = tl.load(f_ptr + row + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
        g = tl.zeros([BLOCK_W], dtype=tl.float32)
        vwm = tl.load(f_ptr + row + w_c - C + c, mask=m_wm, other=0.0).to(tl.float32)
        vwp = tl.load(f_ptr + row + w_c + C + c, mask=m_wp, other=0.0).to(tl.float32)
        g += tl.where(m_wm, (v - vwm) * cw, 0.0)
        g += tl.where(m_wp, (v - vwp) * cw, 0.0)
        if h > 0:
            vhm = tl.load(f_ptr + row - stride_h + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
            g += (v - vhm) * ch
        if h < (H - 1):
            vhp = tl.load(f_ptr + row + stride_h + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
            g += (v - vhp) * ch
        if d > 0:
            vdm = tl.load(f_ptr + row - stride_d + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
            g += (v - vdm) * cd
        if d < (D - 1):
            vdp = tl.load(f_ptr + row + stride_d + w_c + c, mask=w_mask, other=0.0).to(tl.float32)
            g += (v - vdp) * cd
        tl.store(gf_ptr + row + w_c + c, g * go, mask=w_mask)


class _FastGrad3dL2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_pred: torch.Tensor, mult: float):
        B, C, D, H, W = y_pred.shape
        is_cl = y_pred.is_contiguous(memory_format=torch.channels_last_3d)
        if not is_cl and not y_pred.is_contiguous():
            y_pred = y_pred.contiguous()

        wd = mult / (3.0 * B * C * (D - 1) * H * W)
        wh = mult / (3.0 * B * C * D * (H - 1) * W)
        ww = mult / (3.0 * B * C * D * H * (W - 1))

        BLOCK_W = 256  # W=224 fits in 1 tile; guard W <= 256 on entry
        CHUNK_H = 16
        num_hc = triton.cdiv(H, CHUNK_H)

        if is_cl:
            partial = torch.empty((B * D * num_hc,), dtype=torch.float64, device=y_pred.device)
            _grad3d_l2_nhwc_fwd_kernel[(B * D, num_hc)](
                y_pred, partial,
                D, H, W, C,
                wd, wh, ww,
                CHUNK_H=CHUNK_H, BLOCK_W=BLOCK_W,
                num_warps=4,
            )
        else:
            partial = torch.empty((B * C * D * num_hc,), dtype=torch.float64, device=y_pred.device)
            _grad3d_l2_nchw_fwd_kernel[(B * C * D, num_hc)](
                y_pred, partial,
                D, H, W,
                wd, wh, ww,
                CHUNK_H=CHUNK_H, BLOCK_W=BLOCK_W,
                num_warps=4,
            )

        loss = partial.sum().to(y_pred.dtype)
        ctx.save_for_backward(y_pred)
        ctx.meta = (wd * 2.0, wh * 2.0, ww * 2.0, is_cl)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (y_pred,) = ctx.saved_tensors
        cd, ch, cw, is_cl = ctx.meta
        B, C, D, H, W = y_pred.shape
        gf = torch.empty_like(y_pred)
        go_t = grad_out.contiguous()
        BLOCK_W = 256
        if is_cl:
            _grad3d_l2_nhwc_bwd_kernel[(B * D * H, triton.cdiv(W, BLOCK_W))](
                y_pred, gf, go_t,
                D, H, W, C,
                cd, ch, cw,
                BLOCK_W=BLOCK_W, num_warps=4,
            )
        else:
            _grad3d_l2_nchw_bwd_kernel[(B * C * D * H, triton.cdiv(W, BLOCK_W))](
                y_pred, gf, go_t,
                D, H, W,
                cd, ch, cw,
                BLOCK_W=BLOCK_W, num_warps=4,
            )
        return gf, None


def fast_grad3d_l2(y_pred: torch.Tensor, loss_mult=None):
    if not y_pred.is_cuda or y_pred.ndim != 5:
        return None
    B, C, D, H, W = y_pred.shape
    if W > 256 or D < 2 or H < 2 or W < 2:
        return None
    mult = 1.0 if loss_mult is None else float(loss_mult)
    return _FastGrad3dL2Fn.apply(y_pred, mult)


# =============================================================================
# 6. Fast Fused 3D Cyclic-Shift + Window Partition & Reverse (TM_FAST_SWIN=1)
#    Exact N0 permutation replacing 3x torch.roll + permute + contiguous.
# =============================================================================

@triton.jit
def _roll_win_part_3d_kernel(
    x_ptr, out_ptr,
    H, W, T, C,
    wh, ww, wt,
    sh, sw, st,
    nh, nw, nt,
    BLOCK_C: tl.constexpr,
):
    """Fused roll(shifts=(-sh, -sw, -st)) + window_partition(wh, ww, wt).
    x:   (B, H, W, T, C) contiguous
    out: (B * nh * nw * nt, wh * ww * wt, C) contiguous
    Grid: (B * nh * nw * nt * wh * ww * wt, cdiv(C, BLOCK_C))
    """
    tok = tl.program_id(0)
    c_tile = tl.program_id(1)

    win_vol = wh * ww * wt
    win_id = tok // win_vol
    loc = tok % win_vol

    lh = loc // (ww * wt)
    rem_l = loc % (ww * wt)
    lw = rem_l // wt
    lt = rem_l % wt

    nW = nh * nw * nt
    b = win_id // nW
    w_flat = win_id % nW
    ih = w_flat // (nw * nt)
    rem_w = w_flat % (nw * nt)
    iw = rem_w // nt
    it = rem_w % nt

    h_src = (ih * wh + lh + sh) % H
    w_src = (iw * ww + lw + sw) % W
    t_src = (it * wt + lt + st) % T

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    src_off = (((b.to(tl.int64) * H + h_src) * W + w_src) * T + t_src) * C + c_offs
    dst_off = tok.to(tl.int64) * C + c_offs
    val = tl.load(x_ptr + src_off, mask=c_mask, other=0.0)
    tl.store(out_ptr + dst_off, val, mask=c_mask)


@triton.jit
def _win_rev_roll_3d_kernel(
    win_ptr, out_ptr,
    H, W, T, C,
    wh, ww, wt,
    sh, sw, st,
    nh, nw, nt,
    BLOCK_C: tl.constexpr,
):
    """Exact inverse: window_reverse(wh, ww, wt) + roll(shifts=(+sh, +sw, +st)).
    win: (B * nh * nw * nt, wh * ww * wt, C) contiguous
    out: (B, H, W, T, C) contiguous
    Grid: (B * H * W * T, cdiv(C, BLOCK_C))
    """
    pos = tl.program_id(0)
    c_tile = tl.program_id(1)

    vol = H * W * T
    b = pos // vol
    rem = pos % vol
    h_dst = rem // (W * T)
    rem2 = rem % (W * T)
    w_dst = rem2 // T
    t_dst = rem2 % T

    # out[h_dst, w_dst, t_dst] comes from shifted_x[(h_dst - sh) % H, ...]
    h_s = (h_dst - sh + H) % H
    w_s = (w_dst - sw + W) % W
    t_s = (t_dst - st + T) % T

    ih = h_s // wh
    lh = h_s % wh
    iw = w_s // ww
    lw = w_s % ww
    it = t_s // wt
    lt = t_s % wt

    win_id = ((b.to(tl.int64) * nh + ih) * nw + iw) * nt + it
    loc = (lh * ww + lw) * wt + lt
    tok = win_id * (wh * ww * wt) + loc

    c_offs = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    val = tl.load(win_ptr + tok * C + c_offs, mask=c_mask, other=0.0)
    tl.store(out_ptr + pos.to(tl.int64) * C + c_offs, val, mask=c_mask)


class _FastRollWindowPartition3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, wh: int, ww: int, wt: int, sh: int, sw: int, st: int):
        if not x.is_contiguous():
            x = x.contiguous()
        B, H, W, T, C = x.shape
        nh, nw, nt = H // wh, W // ww, T // wt
        out = torch.empty((B * nh * nw * nt, wh * ww * wt, C), dtype=x.dtype, device=x.device)
        BLOCK_C = min(512, triton.next_power_of_2(C))
        _roll_win_part_3d_kernel[(B * H * W * T, triton.cdiv(C, BLOCK_C))](
            x, out, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.meta = (B, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        B, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt = ctx.meta
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        dx = torch.empty((B, H, W, T, C), dtype=grad_out.dtype, device=grad_out.device)
        BLOCK_C = min(512, triton.next_power_of_2(C))
        _win_rev_roll_3d_kernel[(B * H * W * T, triton.cdiv(C, BLOCK_C))](
            grad_out, dx, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dx, None, None, None, None, None, None


class _FastWindowReverseRoll3DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, windows: torch.Tensor, H: int, W: int, T: int, wh: int, ww: int, wt: int, sh: int, sw: int, st: int):
        if not windows.is_contiguous():
            windows = windows.contiguous()
        nWB, N, C = windows.shape
        nh, nw, nt = H // wh, W // ww, T // wt
        B = nWB // (nh * nw * nt)
        out = torch.empty((B, H, W, T, C), dtype=windows.dtype, device=windows.device)
        BLOCK_C = min(512, triton.next_power_of_2(C))
        _win_rev_roll_3d_kernel[(B * H * W * T, triton.cdiv(C, BLOCK_C))](
            windows, out, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.meta = (B, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        B, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt = ctx.meta
        if not grad_out.is_contiguous():
            grad_out = grad_out.contiguous()
        dw = torch.empty((B * nh * nw * nt, wh * ww * wt, C), dtype=grad_out.dtype, device=grad_out.device)
        BLOCK_C = min(512, triton.next_power_of_2(C))
        _roll_win_part_3d_kernel[(B * H * W * T, triton.cdiv(C, BLOCK_C))](
            grad_out, dw, H, W, T, C, wh, ww, wt, sh, sw, st, nh, nw, nt,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dw, None, None, None, None, None, None, None, None, None


def fast_roll_window_partition_3d(x: torch.Tensor, window_size, shift_size):
    return _FastRollWindowPartition3DFn.apply(
        x,
        int(window_size[0]), int(window_size[1]), int(window_size[2]),
        int(shift_size[0]), int(shift_size[1]), int(shift_size[2]),
    )


def fast_window_reverse_roll_3d(windows: torch.Tensor, H: int, W: int, T: int, window_size, shift_size):
    return _FastWindowReverseRoll3DFn.apply(
        windows, int(H), int(W), int(T),
        int(window_size[0]), int(window_size[1]), int(window_size[2]),
        int(shift_size[0]), int(shift_size[1]), int(shift_size[2]),
    )
