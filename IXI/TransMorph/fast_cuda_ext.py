"""Unified lazy-loaded CUDA extension for TransMorph custom Conv3d and Swin V2 kernels.

Compiles a single shared library (sm_80) on first use so PyTorch C++ headers are
parsed only once. All kernels are 100% deterministic (zero atomicAdd).
"""

import os

_CUDA_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <type_traits>

// =========================================================================
// PART A: Custom Shared-Memory Conv3d Kernels (c2, c1, reg_head)
// =========================================================================

__global__ void conv3d_cin2_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,  // (C_out/16, 27, 2, 16)
    __nv_bfloat16* __restrict__ y,
    int B, int D, int H, int W, int C_out
) {
    constexpr int HT = 8;
    constexpr int WT = 32;
    __shared__ float sW[27 * 2 * 16];
    __shared__ __nv_bfloat16 sX[3][HT + 2][WT + 2][2];

    int tid = threadIdx.x;
    int co_blk = blockIdx.z;
    int co_base = co_blk * 16;
    const __nv_bfloat16* w_blk = w + (int64_t)co_blk * (27 * 2 * 16);
    for (int i = tid; i < 27 * 2 * 16; i += 256) {
        sW[i] = __bfloat162float(w_blk[i]);
    }

    int num_w = (W + WT - 1) / WT;
    int num_h = (H + HT - 1) / HT;
    int w_tile = blockIdx.x % num_w;
    int h_tile = (blockIdx.x / num_w) % num_h;
    int bd = blockIdx.y;
    int b = bd / D;
    int d = bd % D;
    int h0 = h_tile * HT;
    int w0 = w_tile * WT;

    const int total_pts = 3 * (HT + 2) * (WT + 2);
    const int64_t sb = (int64_t)D * H * W * 2;
    const int64_t sd = (int64_t)H * W * 2;
    const int64_t sh = (int64_t)W * 2;
    const int64_t xb = (int64_t)b * sb;

    for (int idx = tid; idx < total_pts; idx += 256) {
        int lw = idx % (WT + 2);
        int tmp = idx / (WT + 2);
        int lh = tmp % (HT + 2);
        int ld = tmp / (HT + 2);
        int gd = d + ld - 1;
        int gh = h0 + lh - 1;
        int gw = w0 + lw - 1;
        if (gd >= 0 && gd < D && gh >= 0 && gh < H && gw >= 0 && gw < W) {
            int64_t off = xb + (int64_t)gd * sd + (int64_t)gh * sh + (int64_t)gw * 2;
            *reinterpret_cast<uint32_t*>(&sX[ld][lh][lw][0]) = *reinterpret_cast<const uint32_t*>(x + off);
        } else {
            *reinterpret_cast<uint32_t*>(&sX[ld][lh][lw][0]) = 0;
        }
    }
    __syncthreads();

    int lh = tid / WT;
    int lw = tid % WT;
    int gh = h0 + lh;
    int gw = w0 + lw;
    if (gh >= H || gw >= W) return;

    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

    #pragma unroll
    for (int kd = 0; kd < 3; ++kd) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sX[kd][lh + kh][lw + kw][0]));
                const float* w0p = sW + ((kd * 9 + kh * 3 + kw) * 2 + 0) * 16;
                const float* w1p = sW + ((kd * 9 + kh * 3 + kw) * 2 + 1) * 16;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    acc[c] = fmaf(xv.x, w0p[c], fmaf(xv.y, w1p[c], acc[c]));
                }
            }
        }
    }

    int64_t y_off = ((((int64_t)b * D + d) * H + gh) * W + gw) * C_out + co_base;
    __nv_bfloat16 out_buf[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) out_buf[c] = __float2bfloat16(acc[c]);
    *reinterpret_cast<uint4*>(y + y_off) = *reinterpret_cast<const uint4*>(out_buf);
    *reinterpret_cast<uint4*>(y + y_off + 8) = *reinterpret_cast<const uint4*>(out_buf + 8);
}

__global__ void conv3d_c2_wgrad_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ part_dw,
    int B, int D, int H, int W, int num_splits
) {
    __shared__ __nv_bfloat16 sDY[224 * 16];
    __shared__ __nv_bfloat16 sX[9][226 * 2];

    int tid = threadIdx.x;
    int sp = blockIdx.x;
    int co = tid & 15;
    int rem = tid >> 4;
    int ci = rem & 1;
    int kdh = rem >> 1;

    int total_dh = B * D * H;
    int chunk = (total_dh + num_splits - 1) / num_splits;
    int start = sp * chunk;
    int end = min(start + chunk, total_dh);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    const int64_t sxb = (int64_t)D * H * W * 2;
    const int64_t sxd = (int64_t)H * W * 2;
    const int64_t sxh = (int64_t)W * 2;
    const int64_t syb = (int64_t)D * H * W * 16;
    const int64_t syd = (int64_t)H * W * 16;
    const int64_t syh = (int64_t)W * 16;

    for (int bdh = start; bdh < end; ++bdh) {
        int dh = bdh % (D * H);
        int b = bdh / (D * H);
        int d = dh / H;
        int h = dh % H;

        int64_t y_row = (int64_t)b * syb + (int64_t)d * syd + (int64_t)h * syh;
        int n_u4 = W * 2;
        for (int i = tid; i < n_u4; i += 288) {
            reinterpret_cast<uint4*>(sDY)[i] = reinterpret_cast<const uint4*>(dy + y_row)[i];
        }

        int64_t xb = (int64_t)b * sxb;
        int total_xp = 9 * (W + 2);
        for (int idx = tid; idx < total_xp; idx += 288) {
            int lw = idx % (W + 2);
            int r = idx / (W + 2);
            int gd = d + (r / 3) - 1;
            int gh = h + (r % 3) - 1;
            int gw = lw - 1;
            if (gd >= 0 && gd < D && gh >= 0 && gh < H && gw >= 0 && gw < W) {
                int64_t xoff = xb + (int64_t)gd * sxd + (int64_t)gh * sxh + (int64_t)gw * 2;
                *reinterpret_cast<uint32_t*>(&sX[r][lw * 2]) = *reinterpret_cast<const uint32_t*>(x + xoff);
            } else {
                *reinterpret_cast<uint32_t*>(&sX[r][lw * 2]) = 0;
            }
        }
        __syncthreads();

        const __nv_bfloat16* xrow = sX[kdh];
        for (int w = 0; w < W; ++w) {
            float yv = __bfloat162float(sDY[w * 16 + co]);
            a0 = fmaf(yv, __bfloat162float(xrow[(w + 0) * 2 + ci]), a0);
            a1 = fmaf(yv, __bfloat162float(xrow[(w + 1) * 2 + ci]), a1);
            a2 = fmaf(yv, __bfloat162float(xrow[(w + 2) * 2 + ci]), a2);
        }
        __syncthreads();
    }

    int64_t out_base = (int64_t)sp * 27 * 2 * 16;
    int k0 = kdh * 3;
    part_dw[out_base + ((k0 + 0) * 2 + ci) * 16 + co] = a0;
    part_dw[out_base + ((k0 + 1) * 2 + ci) * 16 + co] = a1;
    part_dw[out_base + ((k0 + 2) * 2 + ci) * 16 + co] = a2;
}

__global__ void conv3d_reg_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ y,
    int B, int D, int H, int W
) {
    constexpr int HT = 8;
    constexpr int WT = 32;
    __shared__ float sW[27 * 3 * 16];
    __shared__ __nv_bfloat16 sX[3][HT + 2][WT + 2][16];

    int tid = threadIdx.x;
    for (int i = tid; i < 27 * 3 * 16; i += 256) {
        sW[i] = __bfloat162float(w[i]);
    }

    int num_w = (W + WT - 1) / WT;
    int num_h = (H + HT - 1) / HT;
    int w_tile = blockIdx.x % num_w;
    int h_tile = (blockIdx.x / num_w) % num_h;
    int bd = blockIdx.y;
    int b = bd / D;
    int d = bd % D;
    int h0 = h_tile * HT;
    int w0 = w_tile * WT;

    const int total_u4 = 3 * (HT + 2) * (WT + 2) * 2;
    const int64_t sb = (int64_t)D * H * W * 16;
    const int64_t sd = (int64_t)H * W * 16;
    const int64_t sh = (int64_t)W * 16;
    const int64_t xb = (int64_t)b * sb;

    for (int idx = tid; idx < total_u4; idx += 256) {
        int half = idx & 1;
        int pt = idx >> 1;
        int lw = pt % (WT + 2);
        int tmp = pt / (WT + 2);
        int lh = tmp % (HT + 2);
        int ld = tmp / (HT + 2);
        int gd = d + ld - 1;
        int gh = h0 + lh - 1;
        int gw = w0 + lw - 1;
        uint4* dst = reinterpret_cast<uint4*>(&sX[ld][lh][lw][half * 8]);
        if (gd >= 0 && gd < D && gh >= 0 && gh < H && gw >= 0 && gw < W) {
            int64_t off = xb + (int64_t)gd * sd + (int64_t)gh * sh + (int64_t)gw * 16 + half * 8;
            *dst = *reinterpret_cast<const uint4*>(x + off);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    int lh = tid / WT;
    int lw = tid % WT;
    int gh = h0 + lh;
    int gw = w0 + lw;
    if (gh >= H || gw >= W) return;

    float a0 = __bfloat162float(bias[0]);
    float a1 = __bfloat162float(bias[1]);
    float a2 = __bfloat162float(bias[2]);

    #pragma unroll
    for (int kd = 0; kd < 3; ++kd) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                const __nv_bfloat162* xp2 = reinterpret_cast<const __nv_bfloat162*>(sX[kd][lh + kh][lw + kw]);
                int k = kd * 9 + kh * 3 + kw;
                const float* w0p = sW + (k * 3 + 0) * 16;
                const float* w1p = sW + (k * 3 + 1) * 16;
                const float* w2p = sW + (k * 3 + 2) * 16;
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    float2 xv = __bfloat1622float2(xp2[c]);
                    a0 = fmaf(xv.x, w0p[2*c], fmaf(xv.y, w0p[2*c+1], a0));
                    a1 = fmaf(xv.x, w1p[2*c], fmaf(xv.y, w1p[2*c+1], a1));
                    a2 = fmaf(xv.x, w2p[2*c], fmaf(xv.y, w2p[2*c+1], a2));
                }
            }
        }
    }
    int64_t y_off = (((int64_t)b * D + d) * H + gh) * W * 3 + (int64_t)gw * 3;
    y[y_off + 0] = __float2bfloat16(a0);
    y[y_off + 1] = __float2bfloat16(a1);
    y[y_off + 2] = __float2bfloat16(a2);
}

__global__ void conv3d_reg_dgrad_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    int B, int D, int H, int W
) {
    constexpr int HT = 8;
    constexpr int WT = 32;
    __shared__ float sW[27 * 3 * 16];
    __shared__ __nv_bfloat16 sY[3][HT + 2][WT + 2][3];

    int tid = threadIdx.x;
    for (int i = tid; i < 27 * 3 * 16; i += 256) {
        sW[i] = __bfloat162float(w[i]);
    }

    int num_w = (W + WT - 1) / WT;
    int num_h = (H + HT - 1) / HT;
    int w_tile = blockIdx.x % num_w;
    int h_tile = (blockIdx.x / num_w) % num_h;
    int bd = blockIdx.y;
    int b = bd / D;
    int d = bd % D;
    int h0 = h_tile * HT;
    int w0 = w_tile * WT;

    const int total_pts = 3 * (HT + 2) * (WT + 2);
    const int64_t sb = (int64_t)D * H * W * 3;
    const int64_t sd = (int64_t)H * W * 3;
    const int64_t sh = (int64_t)W * 3;
    const int64_t yb = (int64_t)b * sb;

    for (int idx = tid; idx < total_pts; idx += 256) {
        int lw = idx % (WT + 2);
        int tmp = idx / (WT + 2);
        int lh = tmp % (HT + 2);
        int ld = tmp / (HT + 2);
        int gd = d + ld - 1;
        int gh = h0 + lh - 1;
        int gw = w0 + lw - 1;
        if (gd >= 0 && gd < D && gh >= 0 && gh < H && gw >= 0 && gw < W) {
            int64_t off = yb + (int64_t)gd * sd + (int64_t)gh * sh + (int64_t)gw * 3;
            sY[ld][lh][lw][0] = dy[off + 0];
            sY[ld][lh][lw][1] = dy[off + 1];
            sY[ld][lh][lw][2] = dy[off + 2];
        } else {
            sY[ld][lh][lw][0] = __float2bfloat16(0.0f);
            sY[ld][lh][lw][1] = __float2bfloat16(0.0f);
            sY[ld][lh][lw][2] = __float2bfloat16(0.0f);
        }
    }
    __syncthreads();

    int lh = tid / WT;
    int lw = tid % WT;
    int gh = h0 + lh;
    int gw = w0 + lw;
    if (gh >= H || gw >= W) return;

    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

    #pragma unroll
    for (int kd = 0; kd < 3; ++kd) {
        #pragma unroll
        for (int kh = 0; kh < 3; ++kh) {
            #pragma unroll
            for (int kw = 0; kw < 3; ++kw) {
                float y0 = __bfloat162float(sY[2 - kd][lh + (2 - kh)][lw + (2 - kw)][0]);
                float y1 = __bfloat162float(sY[2 - kd][lh + (2 - kh)][lw + (2 - kw)][1]);
                float y2 = __bfloat162float(sY[2 - kd][lh + (2 - kh)][lw + (2 - kw)][2]);
                int k = kd * 9 + kh * 3 + kw;
                const float* w0p = sW + (k * 3 + 0) * 16;
                const float* w1p = sW + (k * 3 + 1) * 16;
                const float* w2p = sW + (k * 3 + 2) * 16;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    acc[c] = fmaf(y0, w0p[c], fmaf(y1, w1p[c], fmaf(y2, w2p[c], acc[c])));
                }
            }
        }
    }

    int64_t x_off = (((int64_t)b * D + d) * H + gh) * W * 16 + (int64_t)gw * 16;
    __nv_bfloat16 out_buf[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) out_buf[c] = __float2bfloat16(acc[c]);
    *reinterpret_cast<uint4*>(dx + x_off) = *reinterpret_cast<const uint4*>(out_buf);
    *reinterpret_cast<uint4*>(dx + x_off + 8) = *reinterpret_cast<const uint4*>(out_buf + 8);
}

__global__ void conv3d_reg_wgrad_ring_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ part_dw,
    int B, int D, int H, int W,
    int num_d_splits,
    int num_w_tiles
) {
    constexpr int CW = 112;
    constexpr int THREADS = 144;
    __shared__ __nv_bfloat16 sX[3][CW + 2][16];
    __shared__ float sDY[CW][3];

    int tid = threadIdx.x;
    int ci = tid & 15;
    int rem = tid >> 4;
    int co = rem % 3;
    int kh = rem / 3;

    int kd = blockIdx.x;
    int sp = blockIdx.y;
    int w_tile = sp % num_w_tiles;
    int d_split = sp / num_w_tiles;
    int w0 = w_tile * CW;
    int wlen = min(CW, W - w0);

    int total_bd = B * D;
    int chunk = (total_bd + num_d_splits - 1) / num_d_splits;
    int bd_start = d_split * chunk;
    int bd_end = min(bd_start + chunk, total_bd);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

    const int64_t sxb = (int64_t)D * H * W * 16;
    const int64_t sxd = (int64_t)H * W * 16;
    const int64_t sxh = (int64_t)W * 16;
    const int64_t syb = (int64_t)D * H * W * 3;
    const int64_t syd = (int64_t)H * W * 3;
    const int64_t syh = (int64_t)W * 3;

    const int row_x_u4 = (CW + 2) * 2;
    auto load_x_row = [&](int slot, int64_t xd_base, int gh) {
        if (gh >= 0 && gh < H) {
            int64_t xh_base = xd_base + (int64_t)gh * sxh;
            for (int idx = tid; idx < row_x_u4; idx += THREADS) {
                int half = idx & 1;
                int lw = idx >> 1;
                int gw = w0 + lw - 1;
                uint4* dst = reinterpret_cast<uint4*>(&sX[slot][lw][half * 8]);
                if (gw >= 0 && gw < W) {
                    *dst = *reinterpret_cast<const uint4*>(x + xh_base + (int64_t)gw * 16 + half * 8);
                } else {
                    *dst = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            for (int idx = tid; idx < row_x_u4; idx += THREADS) {
                int half = idx & 1;
                int lw = idx >> 1;
                *reinterpret_cast<uint4*>(&sX[slot][lw][half * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    for (int bd = bd_start; bd < bd_end; ++bd) {
        int b = bd / D;
        int d = bd % D;
        int gd = d + kd - 1;
        if (gd < 0 || gd >= D) continue;

        int64_t xd_base = (int64_t)b * sxb + (int64_t)gd * sxd;
        int64_t yd_base = (int64_t)b * syb + (int64_t)d * syd;

        load_x_row(0, xd_base, -1);
        load_x_row(1, xd_base, 0);

        for (int h = 0; h < H; ++h) {
            int slot_p1 = (h + 2) % 3;
            int my_slot = (h + kh) % 3;
            load_x_row(slot_p1, xd_base, h + 1);

            int64_t yh_base = yd_base + (int64_t)h * syh;
            for (int lw = tid; lw < wlen; lw += THREADS) {
                int64_t off = yh_base + (int64_t)(w0 + lw) * 3;
                sDY[lw][0] = __bfloat162float(dy[off + 0]);
                sDY[lw][1] = __bfloat162float(dy[off + 1]);
                sDY[lw][2] = __bfloat162float(dy[off + 2]);
            }
            __syncthreads();

            float x_prev = __bfloat162float(sX[my_slot][0][ci]);
            float x_curr = __bfloat162float(sX[my_slot][1][ci]);
            for (int lw = 0; lw < wlen; ++lw) {
                float x_next = __bfloat162float(sX[my_slot][lw + 2][ci]);
                float yv = sDY[lw][co];
                a0 = fmaf(yv, x_prev, a0);
                a1 = fmaf(yv, x_curr, a1);
                a2 = fmaf(yv, x_next, a2);
                x_prev = x_curr;
                x_curr = x_next;
            }
            __syncthreads();
        }
    }

    int64_t sp_base = (int64_t)sp * 27 * 3 * 16;
    int k0 = (kd * 3 + kh) * 3;
    part_dw[sp_base + ((k0 + 0) * 3 + co) * 16 + ci] = a0;
    part_dw[sp_base + ((k0 + 1) * 3 + co) * 16 + ci] = a1;
    part_dw[sp_base + ((k0 + 2) * 3 + co) * 16 + ci] = a2;
}

// =========================================================================
// PART B: Custom Swin V2 Kernels (PatchMerging, QKV, AttnOut, RollWin, RPB, LN)
// =========================================================================

template<typename T, bool IS_BWD>
__global__ void patch_merge_cat_kernel(
    T* __restrict__ x,
    T* __restrict__ y,
    int B, int H2, int W2, int T2, int C
) {
    int64_t pid = blockIdx.x;
    int t2 = pid % T2;
    int64_t tmp = pid / T2;
    int w2 = tmp % W2;
    tmp /= W2;
    int h2 = tmp % H2;
    int b = tmp / H2;

    int H = H2 * 2, W = W2 * 2, T_ = T2 * 2;
    int64_t s_t = C;
    int64_t s_w = (int64_t)T_ * s_t;
    int64_t s_h = (int64_t)W * s_w;
    int64_t s_b = (int64_t)H * s_h;

    int64_t xb = (int64_t)b * s_b + (int64_t)(h2 * 2) * s_h + (int64_t)(w2 * 2) * s_w + (int64_t)(t2 * 2) * s_t;
    int64_t yb = pid * (8 * (int64_t)C);

    int64_t offs[8] = {
        0, s_h, s_w, s_t,
        s_h + s_w, s_w + s_t, s_h + s_t, s_h + s_w + s_t
    };

    int n_u4 = (C * (int)sizeof(T)) / 16;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint4* xp = reinterpret_cast<uint4*>(x + xb + offs[k]) + i;
            uint4* yp = reinterpret_cast<uint4*>(y + yb + (int64_t)k * C) + i;
            if constexpr (!IS_BWD) {
                *yp = *xp;
            } else {
                *xp = *yp;
            }
        }
    }
}

template<bool IS_BWD>
__global__ void qkv_split_kernel(
    __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    int B_, int N, int nH, int D
) {
    int bh = blockIdx.x;
    int b = bh / nH;
    int h = bh % nH;
    int C = nH * D;
    int n0 = blockIdx.y * 16;
    int n_end = min(n0 + 16, N);
    int D_u2 = D >> 2;
    int total_u2 = (n_end - n0) * D_u2;
    for (int idx = threadIdx.x; idx < total_u2; idx += blockDim.x) {
        int du = idx % D_u2;
        int dn = idx / D_u2;
        int n = n0 + dn;
        int64_t qkv_off = ((int64_t)b * N + n) * (3 * C) + (int64_t)h * D + du * 4;
        int64_t out_off = ((int64_t)bh * N + n) * D + du * 4;
        if constexpr (!IS_BWD) {
            *reinterpret_cast<uint2*>(q + out_off) = *reinterpret_cast<const uint2*>(qkv + qkv_off);
            *reinterpret_cast<uint2*>(k + out_off) = *reinterpret_cast<const uint2*>(qkv + qkv_off + C);
            *reinterpret_cast<uint2*>(v + out_off) = *reinterpret_cast<const uint2*>(qkv + qkv_off + 2 * C);
        } else {
            *reinterpret_cast<uint2*>(qkv + qkv_off)         = *reinterpret_cast<const uint2*>(q + out_off);
            *reinterpret_cast<uint2*>(qkv + qkv_off + C)     = *reinterpret_cast<const uint2*>(k + out_off);
            *reinterpret_cast<uint2*>(qkv + qkv_off + 2 * C) = *reinterpret_cast<const uint2*>(v + out_off);
        }
    }
}

template<bool IS_BWD>
__global__ void attn_out_merge_kernel(
    __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int B_, int N, int nH, int D
) {
    int bh = blockIdx.x;
    int b = bh / nH;
    int h = bh % nH;
    int C = nH * D;
    int n0 = blockIdx.y * 16;
    int n_end = min(n0 + 16, N);
    int D_u2 = D >> 2;
    int total_u2 = (n_end - n0) * D_u2;
    for (int idx = threadIdx.x; idx < total_u2; idx += blockDim.x) {
        int du = idx % D_u2;
        int dn = idx / D_u2;
        int n = n0 + dn;
        int64_t x_off = ((int64_t)bh * N + n) * D + du * 4;
        int64_t y_off = ((int64_t)b * N + n) * C + (int64_t)h * D + du * 4;
        if constexpr (!IS_BWD) {
            *reinterpret_cast<uint2*>(y + y_off) = *reinterpret_cast<const uint2*>(x + x_off);
        } else {
            *reinterpret_cast<uint2*>(x + x_off) = *reinterpret_cast<const uint2*>(y + y_off);
        }
    }
}

template<typename T, bool REVERSE>
__global__ void roll_win_3d_kernel(
    const T* __restrict__ in_ptr,
    T* __restrict__ out_ptr,
    int B, int H, int W, int T_, int C,
    int Wh, int Ww, int Wt,
    int sh, int sw, int st
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t tok = (int64_t)blockIdx.x * 4 + warp_id;
    int64_t total_tok = (int64_t)B * H * W * T_;
    if (tok >= total_tok) return;

    int nWh = H / Wh, nWw = W / Ww, nWt = T_ / Wt;
    int win_vol = Wh * Ww * Wt;

    int local = tok % win_vol;
    int64_t widx = tok / win_vol;
    int lt = local % Wt;
    int tmp_l = local / Wt;
    int lw = tmp_l % Ww;
    int lh = tmp_l / Ww;

    int wt_i = widx % nWt;
    int64_t tmp_w = widx / nWt;
    int ww_i = tmp_w % nWw;
    tmp_w /= nWw;
    int wh_i = tmp_w % nWh;
    int b = tmp_w / nWh;

    int h_s = wh_i * Wh + lh;
    int w_s = ww_i * Ww + lw;
    int t_s = wt_i * Wt + lt;

    int h_o = h_s + sh; if (h_o >= H) h_o -= H;
    int w_o = w_s + sw; if (w_o >= W) w_o -= W;
    int t_o = t_s + st; if (t_o >= T_) t_o -= T_;

    int64_t orig_tok = (((int64_t)b * H + h_o) * W + w_o) * T_ + t_o;
    int n_u4 = (C * (int)sizeof(T)) / 16;
    const uint4* src = reinterpret_cast<const uint4*>(in_ptr + (REVERSE ? tok : orig_tok) * C);
    uint4* dst = reinterpret_cast<uint4*>(out_ptr + (REVERSE ? orig_tok : tok) * C);
    for (int i = lane; i < n_u4; i += 32) {
        dst[i] = src[i];
    }
}

template<bool HAS_MASK>
__global__ void rpb_mask_fwd_kernel(
    const float* __restrict__ table,
    const int64_t* __restrict__ rpb_idx,
    const __nv_bfloat16* __restrict__ mask,
    __nv_bfloat16* __restrict__ out,
    int B_out, int nH, int N, int N_pad, int nW
) {
    int bh = blockIdx.x;
    int i = blockIdx.y;
    int j = threadIdx.x;
    if (j >= N) return;
    int b = bh / nH;
    int h = bh % nH;
    int p = i * N + j;
    int64_t bkt = rpb_idx[p];
    __nv_bfloat16 val = __float2bfloat16(table[bkt * nH + h]);
    if constexpr (HAS_MASK) {
        int mw = b % nW;
        __nv_bfloat16 mv = mask[((int64_t)mw * N + i) * N + j];
        val = __float2bfloat16(__bfloat162float(val) + __bfloat162float(mv));
    }
    out[((int64_t)bh * N + i) * N_pad + j] = val;
}

__global__ void rpb_add_mask_vec2_kernel(
    const __nv_bfloat16* __restrict__ rpb_tmp,  // (nH, N, N_pad)
    const __nv_bfloat16* __restrict__ mask,     // (nW, N, N) (N even)
    __nv_bfloat16* __restrict__ out,            // (B_out, nH, N, N_pad)
    int B_out, int nH, int N, int N_pad, int nW
) {
    int bh = blockIdx.x;
    int i = blockIdx.y;
    int j2 = threadIdx.x;  // 0 .. N/2 - 1
    int N2 = N >> 1;
    if (j2 >= N2) return;
    int b = bh / nH;
    int h = bh % nH;
    int mw = b % nW;
    __nv_bfloat162 rv = reinterpret_cast<const __nv_bfloat162*>(rpb_tmp + ((int64_t)h * N + i) * N_pad)[j2];
    __nv_bfloat162 mv = reinterpret_cast<const __nv_bfloat162*>(mask + ((int64_t)mw * N + i) * N)[j2];
    float2 rf = __bfloat1622float2(rv);
    float2 mf = __bfloat1622float2(mv);
    reinterpret_cast<__nv_bfloat162*>(out + ((int64_t)bh * N + i) * N_pad)[j2] = __floats2bfloat162_rn(rf.x + mf.x, rf.y + mf.y);
}

__global__ void rpb_bwd_reduce_b_kernel(
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dy_sum,
    int B_out, int nH, int N,
    int64_t s_b, int64_t s_h, int64_t s_i
) {
    int h = blockIdx.x;
    int i = blockIdx.y;
    int j = threadIdx.x;
    if (j >= N) return;
    int64_t base = (int64_t)h * s_h + (int64_t)i * s_i + j;
    float acc = 0.0f;
    for (int b = 0; b < B_out; ++b) {
        acc += __bfloat162float(dy[(int64_t)b * s_b + base]);
    }
    dy_sum[((int64_t)h * N + i) * N + j] = acc;
}

template<typename T, bool IS_FLAT>
__global__ void rpb_bwd_csr_kernel(
    const T* __restrict__ dy,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ pos,
    float* __restrict__ dtable,
    int M, int nH, int N, int64_t s_h, int64_t s_i
) {
    int bkt = blockIdx.x;
    int h = threadIdx.x;
    if (h >= nH) return;
    int start = offsets[bkt];
    int end = offsets[bkt + 1];
    float acc = 0.0f;
    for (int idx = start; idx < end; ++idx) {
        int p = pos[idx];
        int64_t off;
        if constexpr (IS_FLAT) {
            off = (int64_t)h * s_h + p;
        } else {
            int i = p / N;
            int j = p % N;
            off = (int64_t)h * s_h + (int64_t)i * s_i + j;
        }
        if constexpr (std::is_same<T, float>::value) {
            acc += dy[off];
        } else {
            acc += __bfloat162float(dy[off]);
        }
    }
    dtable[(int64_t)bkt * nH + h] = acc;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, mask);
    return v;
}

template<int MAX_E>
__global__ void ln_fwd_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int M, int C, float eps
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= M) return;

    const __nv_bfloat16* xr = x + (int64_t)row * C;
    __nv_bfloat16* yr = y + (int64_t)row * C;
    float vals[MAX_E];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = lane + i * 32;
        if (c < C) {
            float v = __bfloat162float(xr[c]);
            vals[i] = v;
            sum += v;
        }
    }
    float mean = warp_reduce_sum(sum) / (float)C;
    float vsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = lane + i * 32;
        if (c < C) {
            float d = vals[i] - mean;
            vals[i] = d;
            vsum += d * d;
        }
    }
    float rstd = rsqrtf(warp_reduce_sum(vsum) / (float)C + eps);
    if (lane == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = lane + i * 32;
        if (c < C) {
            yr[c] = __float2bfloat16(vals[i] * rstd * w[c] + b[c]);
        }
    }
}

template<int MAX_E>
__global__ void ln_fwd_block_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int M, int C, float eps
) {
    __shared__ float s_buf[8];
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const __nv_bfloat16* xr = x + (int64_t)row * C;
    __nv_bfloat16* yr = y + (int64_t)row * C;
    float vals[MAX_E];
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = tid + i * 256;
        if (c < C) {
            float v = __bfloat162float(xr[c]);
            vals[i] = v;
            sum += v;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_buf[warp_id] = sum;
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < 8) ? s_buf[lane] : 0.0f;
        wv = warp_reduce_sum(wv);
        if (lane == 0) s_buf[0] = wv / (float)C;
    }
    __syncthreads();
    float mean = s_buf[0];

    float vsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = tid + i * 256;
        if (c < C) {
            float d = vals[i] - mean;
            vals[i] = d;
            vsum += d * d;
        }
    }
    vsum = warp_reduce_sum(vsum);
    if (lane == 0) s_buf[warp_id] = vsum;
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane < 8) ? s_buf[lane] : 0.0f;
        wv = warp_reduce_sum(wv);
        if (lane == 0) s_buf[0] = rsqrtf(wv / (float)C + eps);
    }
    __syncthreads();
    float rstd = s_buf[0];
    if (tid == 0) {
        mean_out[row] = mean;
        rstd_out[row] = rstd;
    }
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = tid + i * 256;
        if (c < C) {
            yr[c] = __float2bfloat16(vals[i] * rstd * w[c] + b[c]);
        }
    }
}

template<int MAX_E>
__global__ void ln_bwd_warp_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const float* __restrict__ w,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ part_dw,
    float* __restrict__ part_db,
    int M, int C, int num_splits
) {
    __shared__ float s_dw[8][MAX_E * 32];
    __shared__ float s_db[8][MAX_E * 32];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int sp = blockIdx.x;

    int chunk = (M + num_splits - 1) / num_splits;
    int r_start = sp * chunk;
    int r_end = min(r_start + chunk, M);
    float inv_c = 1.0f / (float)C;

    float wv[MAX_E], adw[MAX_E], adb[MAX_E];
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = lane + i * 32;
        wv[i] = (c < C) ? w[c] : 0.0f;
        adw[i] = 0.0f;
        adb[i] = 0.0f;
    }

    for (int row = r_start + warp_id; row < r_end; row += 8) {
        const __nv_bfloat16* xr = x + (int64_t)row * C;
        const __nv_bfloat16* dyr = dy + (int64_t)row * C;
        __nv_bfloat16* dxr = dx + (int64_t)row * C;
        float mean = mean_in[row];
        float rstd = rstd_in[row];

        float xhat[MAX_E], wdy[MAX_E];
        float s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_E; ++i) {
            int c = lane + i * 32;
            if (c < C) {
                float xh = (__bfloat162float(xr[c]) - mean) * rstd;
                float g = __bfloat162float(dyr[c]);
                xhat[i] = xh;
                adw[i] += g * xh;
                adb[i] += g;
                float wg = g * wv[i];
                wdy[i] = wg;
                s1 += wg;
                s2 += wg * xh;
            }
        }
        float c1 = warp_reduce_sum(s1) * inv_c;
        float c2 = warp_reduce_sum(s2) * inv_c;
        #pragma unroll
        for (int i = 0; i < MAX_E; ++i) {
            int c = lane + i * 32;
            if (c < C) {
                dxr[c] = __float2bfloat16((wdy[i] - c1 - xhat[i] * c2) * rstd);
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = lane + i * 32;
        if (c < C) {
            s_dw[warp_id][c] = adw[i];
            s_db[warp_id][c] = adb[i];
        }
    }
    __syncthreads();
    for (int c = tid; c < C; c += 256) {
        float sw = 0.0f, sb = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sw += s_dw[k][c];
            sb += s_db[k][c];
        }
        part_dw[(int64_t)sp * C + c] = sw;
        part_db[(int64_t)sp * C + c] = sb;
    }
}

template<int MAX_E>
__global__ void ln_bwd_block_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const float* __restrict__ w,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ part_dw,
    float* __restrict__ part_db,
    int M, int C, int num_splits
) {
    __shared__ float s1_buf[8];
    __shared__ float s2_buf[8];
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int sp = blockIdx.x;

    int chunk = (M + num_splits - 1) / num_splits;
    int r_start = sp * chunk;
    int r_end = min(r_start + chunk, M);
    float inv_c = 1.0f / (float)C;

    float wv[MAX_E], adw[MAX_E], adb[MAX_E];
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = tid + i * 256;
        wv[i] = (c < C) ? w[c] : 0.0f;
        adw[i] = 0.0f;
        adb[i] = 0.0f;
    }

    for (int row = r_start; row < r_end; ++row) {
        const __nv_bfloat16* xr = x + (int64_t)row * C;
        const __nv_bfloat16* dyr = dy + (int64_t)row * C;
        __nv_bfloat16* dxr = dx + (int64_t)row * C;
        float mean = mean_in[row];
        float rstd = rstd_in[row];

        float xhat[MAX_E], wdy[MAX_E];
        float s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_E; ++i) {
            int c = tid + i * 256;
            if (c < C) {
                float xh = (__bfloat162float(xr[c]) - mean) * rstd;
                float g = __bfloat162float(dyr[c]);
                xhat[i] = xh;
                adw[i] += g * xh;
                adb[i] += g;
                float wg = g * wv[i];
                wdy[i] = wg;
                s1 += wg;
                s2 += wg * xh;
            }
        }
        s1 = warp_reduce_sum(s1);
        s2 = warp_reduce_sum(s2);
        if (lane == 0) { s1_buf[warp_id] = s1; s2_buf[warp_id] = s2; }
        __syncthreads();
        if (warp_id == 0) {
            float v1 = (lane < 8) ? s1_buf[lane] : 0.0f;
            float v2 = (lane < 8) ? s2_buf[lane] : 0.0f;
            v1 = warp_reduce_sum(v1);
            v2 = warp_reduce_sum(v2);
            if (lane == 0) { s1_buf[0] = v1 * inv_c; s2_buf[0] = v2 * inv_c; }
        }
        __syncthreads();
        float c1 = s1_buf[0];
        float c2 = s2_buf[0];
        #pragma unroll
        for (int i = 0; i < MAX_E; ++i) {
            int c = tid + i * 256;
            if (c < C) {
                dxr[c] = __float2bfloat16((wdy[i] - c1 - xhat[i] * c2) * rstd);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < MAX_E; ++i) {
        int c = tid + i * 256;
        if (c < C) {
            part_dw[(int64_t)sp * C + c] = adw[i];
            part_db[(int64_t)sp * C + c] = adb[i];
        }
    }
}

__global__ void ln_bwd_reduce_kernel(
    const float* __restrict__ part_dw,
    const float* __restrict__ part_db,
    float* __restrict__ dw,
    float* __restrict__ db,
    int num_splits, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float sw = 0.0f, sb = 0.0f;
    for (int sp = 0; sp < num_splits; ++sp) {
        sw += part_dw[(int64_t)sp * C + c];
        sb += part_db[(int64_t)sp * C + c];
    }
    dw[c] = sw;
    db[c] = sb;
}

// =========================================================================
// C++ Launchers: Conv3d
// =========================================================================

void launch_cin2_fwd(torch::Tensor x, torch::Tensor w_re, torch::Tensor y) {
    int B = x.size(0), D = x.size(2), H = x.size(3), W = x.size(4), C_out = y.size(1);
    dim3 grid(((W + 31) / 32) * ((H + 7) / 8), B * D, C_out / 16);
    conv3d_cin2_fwd_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_re.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        B, D, H, W, C_out
    );
}

void launch_c2_wgrad(torch::Tensor x, torch::Tensor dy, torch::Tensor part_dw) {
    int B = x.size(0), D = x.size(2), H = x.size(3), W = x.size(4);
    int ns = part_dw.size(0);
    conv3d_c2_wgrad_kernel<<<ns, 288, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        part_dw.data_ptr<float>(),
        B, D, H, W, ns
    );
}

void launch_reg_fwd(torch::Tensor x, torch::Tensor w_re, torch::Tensor bias, torch::Tensor y) {
    int B = x.size(0), D = x.size(2), H = x.size(3), W = x.size(4);
    dim3 grid(((W + 31) / 32) * ((H + 7) / 8), B * D);
    conv3d_reg_fwd_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_re.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        B, D, H, W
    );
}

void launch_reg_dgrad(torch::Tensor dy, torch::Tensor w_re, torch::Tensor dx) {
    int B = dy.size(0), D = dy.size(2), H = dy.size(3), W = dy.size(4);
    dim3 grid(((W + 31) / 32) * ((H + 7) / 8), B * D);
    conv3d_reg_dgrad_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_re.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
        B, D, H, W
    );
}

void launch_reg_wgrad(torch::Tensor x, torch::Tensor dy, torch::Tensor part_dw, int num_d_splits) {
    int B = x.size(0), D = x.size(2), H = x.size(3), W = x.size(4);
    int nw = (W + 111) / 112;
    conv3d_reg_wgrad_ring_kernel<<<dim3(3, num_d_splits * nw), 144, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        part_dw.data_ptr<float>(),
        B, D, H, W, num_d_splits, nw
    );
}

// =========================================================================
// C++ Launchers: Swin V2
// =========================================================================

torch::Tensor pm_cat_fwd(torch::Tensor x, int H, int W, int T_) {
    int B = x.size(0), C = x.size(2);
    int H2 = H / 2, W2 = W / 2, T2 = T_ / 2;
    auto xc = x.contiguous();
    auto y = torch::empty({B, (int64_t)H2 * W2 * T2, 8 * C}, xc.options());
    int grid = B * H2 * W2 * T2;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (xc.scalar_type() == at::kBFloat16) {
        patch_merge_cat_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(xc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), B, H2, W2, T2, C);
    } else {
        patch_merge_cat_kernel<float, false><<<grid, 128, 0, stream>>>(
            xc.data_ptr<float>(), y.data_ptr<float>(), B, H2, W2, T2, C);
    }
    return y;
}

torch::Tensor pm_cat_bwd(torch::Tensor dy, int B, int H, int W, int T_, int C) {
    int H2 = H / 2, W2 = W / 2, T2 = T_ / 2;
    auto dyc = dy.contiguous();
    auto dx = torch::empty({B, (int64_t)H * W * T_, C}, dyc.options());
    int grid = B * H2 * W2 * T2;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (dyc.scalar_type() == at::kBFloat16) {
        patch_merge_cat_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dyc.data_ptr()), B, H2, W2, T2, C);
    } else {
        patch_merge_cat_kernel<float, true><<<grid, 128, 0, stream>>>(
            dx.data_ptr<float>(), dyc.data_ptr<float>(), B, H2, W2, T2, C);
    }
    return dx;
}

std::vector<torch::Tensor> qkv_split_fwd(torch::Tensor qkv, int nH) {
    auto qc = qkv.contiguous();
    int B_ = qc.size(0), N = qc.size(1), C = qc.size(2) / 3;
    int D = C / nH;
    auto opts = qc.options();
    auto q = torch::empty({B_, nH, N, D}, opts);
    auto k = torch::empty({B_, nH, N, D}, opts);
    auto v = torch::empty({B_, nH, N, D}, opts);
    dim3 grid(B_ * nH, (N + 15) / 16);
    qkv_split_kernel<false><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16*>(qc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(v.data_ptr()),
        B_, N, nH, D);
    return {q, k, v};
}

torch::Tensor qkv_split_bwd(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv) {
    auto dqc = dq.contiguous(), dkc = dk.contiguous(), dvc = dv.contiguous();
    int B_ = dqc.size(0), nH = dqc.size(1), N = dqc.size(2), D = dqc.size(3);
    auto dqkv = torch::empty({B_, N, 3 * nH * D}, dqc.options());
    dim3 grid(B_ * nH, (N + 15) / 16);
    qkv_split_kernel<true><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16*>(dqkv.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dqc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dkc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dvc.data_ptr()),
        B_, N, nH, D);
    return dqkv;
}

torch::Tensor attn_out_merge_fwd(torch::Tensor x) {
    auto xc = x.contiguous();
    int B_ = xc.size(0), nH = xc.size(1), N = xc.size(2), D = xc.size(3);
    auto y = torch::empty({B_, N, nH * D}, xc.options());
    dim3 grid(B_ * nH, (N + 15) / 16);
    attn_out_merge_kernel<false><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16*>(xc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), B_, N, nH, D);
    return y;
}

torch::Tensor attn_out_merge_bwd(torch::Tensor dy, int nH) {
    auto dyc = dy.contiguous();
    int B_ = dyc.size(0), N = dyc.size(1), D = dyc.size(2) / nH;
    auto dx = torch::empty({B_, nH, N, D}, dyc.options());
    dim3 grid(B_ * nH, (N + 15) / 16);
    attn_out_merge_kernel<true><<<grid, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dyc.data_ptr()), B_, N, nH, D);
    return dx;
}

torch::Tensor roll_win_part_fwd(torch::Tensor x, int Wh, int Ww, int Wt, int sh, int sw, int st) {
    auto xc = x.contiguous();
    int B = xc.size(0), H = xc.size(1), W = xc.size(2), T_ = xc.size(3), C = xc.size(4);
    int nW = (H / Wh) * (W / Ww) * (T_ / Wt);
    auto y = torch::empty({B * nW, Wh * Ww * Wt, C}, xc.options());
    int64_t total_tok = (int64_t)B * H * W * T_;
    int grid = (int)((total_tok + 3) / 4);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (xc.scalar_type() == at::kBFloat16) {
        roll_win_3d_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), B, H, W, T_, C, Wh, Ww, Wt, sh, sw, st);
    } else {
        roll_win_3d_kernel<float, false><<<grid, 128, 0, stream>>>(
            xc.data_ptr<float>(), y.data_ptr<float>(), B, H, W, T_, C, Wh, Ww, Wt, sh, sw, st);
    }
    return y;
}

torch::Tensor win_rev_roll_fwd(torch::Tensor win, int H, int W, int T_, int Wh, int Ww, int Wt, int sh, int sw, int st) {
    auto wc = win.contiguous();
    int nW = (H / Wh) * (W / Ww) * (T_ / Wt);
    int B = wc.size(0) / nW, C = wc.size(2);
    auto y = torch::empty({B, H, W, T_, C}, wc.options());
    int64_t total_tok = (int64_t)B * H * W * T_;
    int grid = (int)((total_tok + 3) / 4);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (wc.scalar_type() == at::kBFloat16) {
        roll_win_3d_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), B, H, W, T_, C, Wh, Ww, Wt, sh, sw, st);
    } else {
        roll_win_3d_kernel<float, true><<<grid, 128, 0, stream>>>(
            wc.data_ptr<float>(), y.data_ptr<float>(), B, H, W, T_, C, Wh, Ww, Wt, sh, sw, st);
    }
    return y;
}

torch::Tensor rpb_mask_fwd(torch::Tensor table, torch::Tensor rpb_idx, c10::optional<torch::Tensor> mask, int B_, int N) {
    int nH = table.size(1);
    int N_pad = ((N + 7) / 8) * 8;
    bool has_mask = mask.has_value();
    int B_out = has_mask ? B_ : 1;
    auto buf = torch::empty({B_out, nH, N, N_pad}, table.options().dtype(at::kBFloat16));
    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(B_out * nH, N);
    if (has_mask) {
        auto mc = mask->contiguous();
        int nW = mc.size(0);
        if ((N & 1) == 0 && (N_pad & 1) == 0) {
            auto rpb_tmp = torch::empty({nH, N, N_pad}, table.options().dtype(at::kBFloat16));
            rpb_mask_fwd_kernel<false><<<dim3(nH, N), 256, 0, stream>>>(
                table.data_ptr<float>(), rpb_idx.data_ptr<int64_t>(),
                nullptr, reinterpret_cast<__nv_bfloat16*>(rpb_tmp.data_ptr()),
                1, nH, N, N_pad, 1);
            rpb_add_mask_vec2_kernel<<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(rpb_tmp.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                B_out, nH, N, N_pad, nW);
        } else {
            rpb_mask_fwd_kernel<true><<<grid, 256, 0, stream>>>(
                table.data_ptr<float>(), rpb_idx.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(mc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
                B_out, nH, N, N_pad, nW);
        }
    } else {
        rpb_mask_fwd_kernel<false><<<grid, 256, 0, stream>>>(
            table.data_ptr<float>(), rpb_idx.data_ptr<int64_t>(),
            nullptr, reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()),
            B_out, nH, N, N_pad, 1);
    }
    return buf.slice(3, 0, N);
}

torch::Tensor rpb_bwd(torch::Tensor dy, torch::Tensor csr_offsets, torch::Tensor csr_pos, int M) {
    int B_out = dy.size(0), nH = dy.size(1), N = dy.size(2);
    int64_t s_b = dy.stride(0), s_h = dy.stride(1), s_i = dy.stride(2);
    auto dtable = torch::empty({M, nH}, dy.options().dtype(at::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();
    int thr = 32;
    if (B_out == 1) {
        rpb_bwd_csr_kernel<__nv_bfloat16, false><<<M, thr, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
            csr_offsets.data_ptr<int32_t>(), csr_pos.data_ptr<int32_t>(),
            dtable.data_ptr<float>(), M, nH, N, s_h, s_i);
    } else {
        auto dy_sum = torch::empty({nH, N, N}, dy.options().dtype(at::kFloat));
        rpb_bwd_reduce_b_kernel<<<dim3(nH, N), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
            dy_sum.data_ptr<float>(), B_out, nH, N, s_b, s_h, s_i);
        rpb_bwd_csr_kernel<float, true><<<M, thr, 0, stream>>>(
            dy_sum.data_ptr<float>(),
            csr_offsets.data_ptr<int32_t>(), csr_pos.data_ptr<int32_t>(),
            dtable.data_ptr<float>(), M, nH, N, (int64_t)N * N, 0);
    }
    return dtable;
}

std::vector<torch::Tensor> ln_bf16_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps) {
    auto xc = x.contiguous();
    int C = xc.size(-1);
    int M = xc.numel() / C;
    auto y = torch::empty_like(xc);
    auto mean = torch::empty({M}, xc.options().dtype(at::kFloat));
    auto rstd = torch::empty({M}, xc.options().dtype(at::kFloat));
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
    auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    const float* wp = w.data_ptr<float>();
    const float* bp = b.data_ptr<float>();
    float feps = (float)eps;
    if (C <= 128) {
        ln_fwd_warp_kernel<4><<<(M + 7) / 8, 256, 0, stream>>>(xp, wp, bp, yp, mean.data_ptr<float>(), rstd.data_ptr<float>(), M, C, feps);
    } else if (C <= 256) {
        ln_fwd_warp_kernel<8><<<(M + 7) / 8, 256, 0, stream>>>(xp, wp, bp, yp, mean.data_ptr<float>(), rstd.data_ptr<float>(), M, C, feps);
    } else if (C <= 1024) {
        ln_fwd_block_kernel<4><<<M, 256, 0, stream>>>(xp, wp, bp, yp, mean.data_ptr<float>(), rstd.data_ptr<float>(), M, C, feps);
    } else {
        ln_fwd_block_kernel<12><<<M, 256, 0, stream>>>(xp, wp, bp, yp, mean.data_ptr<float>(), rstd.data_ptr<float>(), M, C, feps);
    }
    return {y, mean, rstd};
}

std::vector<torch::Tensor> ln_bf16_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor w, torch::Tensor mean, torch::Tensor rstd) {
    auto xc = x.contiguous();
    auto dyc = dy.contiguous();
    int C = xc.size(-1);
    int M = xc.numel() / C;
    auto dx = torch::empty_like(xc);
    int num_splits = (C <= 256) ? std::max(1, std::min((M + 7) / 8, 216)) : std::min(M, 216);
    auto part_dw = torch::empty({num_splits, C}, xc.options().dtype(at::kFloat));
    auto part_db = torch::empty({num_splits, C}, xc.options().dtype(at::kFloat));
    auto dw = torch::empty({C}, w.options());
    auto db = torch::empty({C}, w.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
    const auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr());
    auto* dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
    const float* wp = w.data_ptr<float>();
    if (C <= 128) {
        ln_bwd_warp_kernel<4><<<num_splits, 256, 0, stream>>>(xp, dyp, wp, mean.data_ptr<float>(), rstd.data_ptr<float>(), dxp, part_dw.data_ptr<float>(), part_db.data_ptr<float>(), M, C, num_splits);
    } else if (C <= 256) {
        ln_bwd_warp_kernel<8><<<num_splits, 256, 0, stream>>>(xp, dyp, wp, mean.data_ptr<float>(), rstd.data_ptr<float>(), dxp, part_dw.data_ptr<float>(), part_db.data_ptr<float>(), M, C, num_splits);
    } else if (C <= 1024) {
        ln_bwd_block_kernel<4><<<num_splits, 256, 0, stream>>>(xp, dyp, wp, mean.data_ptr<float>(), rstd.data_ptr<float>(), dxp, part_dw.data_ptr<float>(), part_db.data_ptr<float>(), M, C, num_splits);
    } else {
        ln_bwd_block_kernel<12><<<num_splits, 256, 0, stream>>>(xp, dyp, wp, mean.data_ptr<float>(), rstd.data_ptr<float>(), dxp, part_dw.data_ptr<float>(), part_db.data_ptr<float>(), M, C, num_splits);
    }
    ln_bwd_reduce_kernel<<<(C + 255) / 256, 256, 0, stream>>>(part_dw.data_ptr<float>(), part_db.data_ptr<float>(), dw.data_ptr<float>(), db.data_ptr<float>(), num_splits, C);
    return {dx, dw, db};
}

// =========================================================================
// PART C: Vectorized uint4 Decoder Kernels (Upsample2x+SkipCat & INorm3d+LeakyReLU)
// =========================================================================

__device__ __forceinline__ void dh_interp_u4(
    const uint4* __restrict__ xu,
    int64_t d0h0, int64_t d0h1, int64_t d1h0, int64_t d1h1,
    int64_t w_off,
    float out_x[4], float out_y[4]
) {
    uint4 v00 = xu[d0h0 + w_off];
    uint4 v01 = xu[d0h1 + w_off];
    uint4 v10 = xu[d1h0 + w_off];
    uint4 v11 = xu[d1h1 + w_off];
    const __nv_bfloat162* p00 = reinterpret_cast<const __nv_bfloat162*>(&v00);
    const __nv_bfloat162* p01 = reinterpret_cast<const __nv_bfloat162*>(&v01);
    const __nv_bfloat162* p10 = reinterpret_cast<const __nv_bfloat162*>(&v10);
    const __nv_bfloat162* p11 = reinterpret_cast<const __nv_bfloat162*>(&v11);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f00 = __bfloat1622float2(p00[k]);
        float2 f01 = __bfloat1622float2(p01[k]);
        float2 f10 = __bfloat1622float2(p10[k]);
        float2 f11 = __bfloat1622float2(p11[k]);
        out_x[k] = 0.75f * (0.75f * f00.x + 0.25f * f01.x) + 0.25f * (0.75f * f10.x + 0.25f * f11.x);
        out_y[k] = 0.75f * (0.75f * f00.y + 0.25f * f01.y) + 0.25f * (0.75f * f10.y + 0.25f * f11.y);
    }
}

__global__ void upsample2x_cat_fwd_2w_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ skip,
    __nv_bfloat16* __restrict__ y,
    int B, int D, int H, int W, int C_in, int C_skip
) {
    int C_out_u4 = (C_in + C_skip) >> 3;
    int C_in_u4 = C_in >> 3;
    int C_skip_u4 = C_skip >> 3;
    int OD = D * 2, OH = H * 2, OW = W * 2;

    int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= W * C_out_u4) return;
    int iw = lin / C_out_u4;
    int cu = lin % C_out_u4;
    int oh = blockIdx.y;
    int bod = blockIdx.z;
    int b = bod / OD;
    int od = bod % OD;

    int64_t row = ((int64_t)b * OD + od) * OH + oh;
    uint4* yu = reinterpret_cast<uint4*>(y) + row * OW * C_out_u4;

    if (cu >= C_in_u4) {
        int su = cu - C_in_u4;
        const uint4* su_ptr = reinterpret_cast<const uint4*>(skip) + row * OW * C_skip_u4;
        yu[(int64_t)(iw * 2 + 0) * C_out_u4 + cu] = su_ptr[(int64_t)(iw * 2 + 0) * C_skip_u4 + su];
        yu[(int64_t)(iw * 2 + 1) * C_out_u4 + cu] = su_ptr[(int64_t)(iw * 2 + 1) * C_skip_u4 + su];
        return;
    }

    int id0 = od >> 1;
    int id1 = (od & 1) ? min(id0 + 1, D - 1) : max(id0 - 1, 0);
    int ih0 = oh >> 1;
    int ih1 = (oh & 1) ? min(ih0 + 1, H - 1) : max(ih0 - 1, 0);
    int iw_l = max(iw - 1, 0);
    int iw_r = min(iw + 1, W - 1);

    const uint4* xu = reinterpret_cast<const uint4*>(x);
    int64_t s_w = C_in_u4;
    int64_t s_h = (int64_t)W * s_w;
    int64_t s_d = (int64_t)H * s_h;
    int64_t xb = (int64_t)b * D * s_d + cu;

    int64_t d0h0 = xb + (int64_t)id0 * s_d + (int64_t)ih0 * s_h;
    int64_t d0h1 = xb + (int64_t)id0 * s_d + (int64_t)ih1 * s_h;
    int64_t d1h0 = xb + (int64_t)id1 * s_d + (int64_t)ih0 * s_h;
    int64_t d1h1 = xb + (int64_t)id1 * s_d + (int64_t)ih1 * s_h;

    float lx[4], ly[4], mx[4], my[4], rx[4], ry[4];
    dh_interp_u4(xu, d0h0, d0h1, d1h0, d1h1, (int64_t)iw_l * s_w, lx, ly);
    dh_interp_u4(xu, d0h0, d0h1, d1h0, d1h1, (int64_t)iw   * s_w, mx, my);
    dh_interp_u4(xu, d0h0, d0h1, d1h0, d1h1, (int64_t)iw_r * s_w, rx, ry);

    uint4 out0, out1;
    __nv_bfloat162* op0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* op1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        op0[k] = __floats2bfloat162_rn(0.75f * mx[k] + 0.25f * lx[k], 0.75f * my[k] + 0.25f * ly[k]);
        op1[k] = __floats2bfloat162_rn(0.75f * mx[k] + 0.25f * rx[k], 0.75f * my[k] + 0.25f * ry[k]);
    }
    yu[(int64_t)(iw * 2 + 0) * C_out_u4 + cu] = out0;
    yu[(int64_t)(iw * 2 + 1) * C_out_u4 + cu] = out1;
}

__global__ void upsample2x_cat_bwd_w_skip_u4_kernel(
    const __nv_bfloat16* __restrict__ dy,
    __nv_bfloat16* __restrict__ tmp_w,
    __nv_bfloat16* __restrict__ dskip,
    int B, int D, int H, int W, int C_in, int C_skip
) {
    int C_out_u4 = (C_in + C_skip) >> 3;
    int C_in_u4 = C_in >> 3;
    int C_skip_u4 = C_skip >> 3;
    int OD = D * 2, OH = H * 2, OW = W * 2;

    int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= W * C_out_u4) return;
    int iw = lin / C_out_u4;
    int cu = lin % C_out_u4;
    int oh = blockIdx.y;
    int bod = blockIdx.z;
    int64_t row = (int64_t)bod * OH + oh;

    const uint4* dyu = reinterpret_cast<const uint4*>(dy) + row * OW * C_out_u4;

    if (cu >= C_in_u4) {
        int su = cu - C_in_u4;
        uint4* dsu = reinterpret_cast<uint4*>(dskip) + row * OW * C_skip_u4;
        dsu[(int64_t)(iw * 2 + 0) * C_skip_u4 + su] = dyu[(int64_t)(iw * 2 + 0) * C_out_u4 + cu];
        dsu[(int64_t)(iw * 2 + 1) * C_skip_u4 + su] = dyu[(int64_t)(iw * 2 + 1) * C_out_u4 + cu];
        return;
    }

    float w0 = (iw == 0) ? 1.0f : 0.75f;
    float w1 = (iw == W - 1) ? 1.0f : 0.75f;
    uint4 a0 = dyu[(int64_t)(iw * 2 + 0) * C_out_u4 + cu];
    uint4 a1 = dyu[(int64_t)(iw * 2 + 1) * C_out_u4 + cu];
    uint4 am = (iw > 0) ? dyu[(int64_t)(iw * 2 - 1) * C_out_u4 + cu] : make_uint4(0, 0, 0, 0);
    uint4 ap = (iw < W - 1) ? dyu[(int64_t)(iw * 2 + 2) * C_out_u4 + cu] : make_uint4(0, 0, 0, 0);

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&a1);
    const __nv_bfloat162* pm = reinterpret_cast<const __nv_bfloat162*>(&am);
    const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&ap);

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f0 = __bfloat1622float2(p0[k]);
        float2 f1 = __bfloat1622float2(p1[k]);
        float2 fm = __bfloat1622float2(pm[k]);
        float2 fp = __bfloat1622float2(pp[k]);
        float rx = w0 * f0.x + w1 * f1.x + (iw > 0 ? 0.25f * fm.x : 0.0f) + (iw < W - 1 ? 0.25f * fp.x : 0.0f);
        float ry = w0 * f0.y + w1 * f1.y + (iw > 0 ? 0.25f * fm.y : 0.0f) + (iw < W - 1 ? 0.25f * fp.y : 0.0f);
        op[k] = __floats2bfloat162_rn(rx, ry);
    }
    reinterpret_cast<uint4*>(tmp_w)[(row * W + iw) * C_in_u4 + cu] = out_u4;
}

__global__ void upsample2x_bwd_dh_u4_kernel(
    const __nv_bfloat16* __restrict__ tmp_w,
    __nv_bfloat16* __restrict__ dx,
    int B, int D, int H, int W, int C_in
) {
    int C_in_u4 = C_in >> 3;
    int OD = D * 2, OH = H * 2;
    int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= W * C_in_u4) return;
    int iw = lin / C_in_u4;
    int cu = lin % C_in_u4;
    int ih = blockIdx.y;
    int bd = blockIdx.z;
    int b = bd / D;
    int id = bd % D;

    int64_t s_h = (int64_t)W * C_in_u4;
    int64_t s_d = (int64_t)OH * s_h;
    int64_t base = (int64_t)b * OD * s_d + (int64_t)iw * C_in_u4 + cu;
    const uint4* tu = reinterpret_cast<const uint4*>(tmp_w);

    int d_idx[4] = {2 * id - 1, 2 * id, 2 * id + 1, 2 * id + 2};
    float dw[4] = {
        (id > 0) ? 0.25f : 0.0f,
        (id == 0) ? 1.0f : 0.75f,
        (id == D - 1) ? 1.0f : 0.75f,
        (id < D - 1) ? 0.25f : 0.0f
    };
    int h_idx[4] = {2 * ih - 1, 2 * ih, 2 * ih + 1, 2 * ih + 2};
    float hw[4] = {
        (ih > 0) ? 0.25f : 0.0f,
        (ih == 0) ? 1.0f : 0.75f,
        (ih == H - 1) ? 1.0f : 0.75f,
        (ih < H - 1) ? 0.25f : 0.0f
    };

    float acc_x[4] = {0, 0, 0, 0}, acc_y[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int di = 0; di < 4; ++di) {
        if (dw[di] == 0.0f) continue;
        int64_t d_off = base + (int64_t)d_idx[di] * s_d;
        #pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            if (hw[hi] == 0.0f) continue;
            float wgt = dw[di] * hw[hi];
            uint4 v = tu[d_off + (int64_t)h_idx[hi] * s_h];
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(vp[k]);
                acc_x[k] = fmaf(wgt, f.x, acc_x[k]);
                acc_y[k] = fmaf(wgt, f.y, acc_y[k]);
            }
        }
    }
    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
    #pragma unroll
    for (int k = 0; k < 4; ++k) op[k] = __floats2bfloat162_rn(acc_x[k], acc_y[k]);
    int64_t dst_off = (((int64_t)bd * H + ih) * W + iw) * C_in_u4 + cu;
    reinterpret_cast<uint4*>(dx)[dst_off] = out_u4;
}

__global__ void inorm_nhwc_stats_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    double* __restrict__ part_sum,
    double* __restrict__ part_sum2,
    int B, int S, int C, int num_splits
) {
    __shared__ double s_sum[16][16];
    int sp = blockIdx.x;
    int bc = blockIdx.y;
    int c_blocks = C >> 4;
    int b = bc / c_blocks;
    int c_base = (bc % c_blocks) << 4;

    int tid = threadIdx.x;
    int half = tid & 1;
    int v_lane = tid >> 1;

    int chunk = (S + num_splits - 1) / num_splits;
    int s_start = sp * chunk;
    int s_end = min(s_start + chunk, S);

    int C_u4 = C >> 3;
    const uint4* xu = reinterpret_cast<const uint4*>(x) + (int64_t)b * S * C_u4 + (c_base >> 3) + half;

    float a1[8] = {0,0,0,0,0,0,0,0};
    float a2[8] = {0,0,0,0,0,0,0,0};

    for (int s = s_start + v_lane; s < s_end; s += 128) {
        uint4 v = xu[(int64_t)s * C_u4];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(vp[k]);
            a1[2*k]   += f.x; a2[2*k]   = fmaf(f.x, f.x, a2[2*k]);
            a1[2*k+1] += f.y; a2[2*k+1] = fmaf(f.y, f.y, a2[2*k+1]);
        }
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double d1 = (double)a1[k];
        double d2 = (double)a2[k];
        #pragma unroll
        for (int mask = 16; mask >= 2; mask >>= 1) {
            d1 += __shfl_xor_sync(0xffffffff, d1, mask);
            d2 += __shfl_xor_sync(0xffffffff, d2, mask);
        }
        if (lane < 2) {
            s_sum[warp_id * 2 + 0][lane * 8 + k] = d1;
            s_sum[warp_id * 2 + 1][lane * 8 + k] = d2;
        }
    }
    __syncthreads();
    if (tid < 16) {
        double t1 = 0.0, t2 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            t1 += s_sum[w * 2 + 0][tid];
            t2 += s_sum[w * 2 + 1][tid];
        }
        int64_t out_off = ((int64_t)b * num_splits + sp) * C + c_base + tid;
        part_sum[out_off] = t1;
        part_sum2[out_off] = t2;
    }
}

__global__ void inorm_stats_reduce_kernel(
    const double* __restrict__ part_sum,
    const double* __restrict__ part_sum2,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int B, int C, int num_splits, int S, float eps
) {
    int bc = blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= B * C) return;
    int b = bc / C;
    int c = bc % C;
    double s1 = 0.0, s2 = 0.0;
    for (int sp = 0; sp < num_splits; ++sp) {
        int64_t off = ((int64_t)b * num_splits + sp) * C + c;
        s1 += part_sum[off];
        s2 += part_sum2[off];
    }
    double inv_s = 1.0 / (double)S;
    double mean = s1 * inv_s;
    double var = s2 * inv_s - mean * mean;
    if (var < 0.0) var = 0.0;
    mean_out[bc] = (float)mean;
    rstd_out[bc] = (float)(1.0 / sqrt(var + (double)eps));
}

__global__ void inorm_nhwc_fwd_apply_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ y,
    int S, int C, float neg_slope
) {
    int C_u4 = C >> 3;
    int total_b = S * C_u4;
    int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= total_b) return;
    int b = blockIdx.y;
    int cu = lin % C_u4;
    int c0 = cu << 3;
    const float* mp = mean_in + (int64_t)b * C + c0;
    const float* rp = rstd_in + (int64_t)b * C + c0;

    int64_t idx = (int64_t)b * total_b + lin;
    uint4 v = reinterpret_cast<const uint4*>(x)[idx];
    const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(vp[k]);
        float y0 = (f.x - mp[2*k]) * rp[2*k];
        float y1 = (f.y - mp[2*k+1]) * rp[2*k+1];
        y0 = (y0 >= 0.0f) ? y0 : (y0 * neg_slope);
        y1 = (y1 >= 0.0f) ? y1 : (y1 * neg_slope);
        op[k] = __floats2bfloat162_rn(y0, y1);
    }
    reinterpret_cast<uint4*>(y)[idx] = out_u4;
}

__global__ void inorm_nhwc_bwd_reduce_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    double* __restrict__ part_s1,
    double* __restrict__ part_s2,
    int B, int S, int C, int num_splits, float neg_slope
) {
    __shared__ double s_buf[16][16];
    int sp = blockIdx.x;
    int bc = blockIdx.y;
    int c_blocks = C >> 4;
    int b = bc / c_blocks;
    int c_base = (bc % c_blocks) << 4;

    int tid = threadIdx.x;
    int half = tid & 1;
    int v_lane = tid >> 1;

    int chunk = (S + num_splits - 1) / num_splits;
    int s_start = sp * chunk;
    int s_end = min(s_start + chunk, S);

    int C_u4 = C >> 3;
    int64_t b_off = (int64_t)b * S * C_u4 + (c_base >> 3) + half;
    const uint4* xu = reinterpret_cast<const uint4*>(x) + b_off;
    const uint4* dyu = reinterpret_cast<const uint4*>(dy) + b_off;

    int c0 = c_base + half * 8;
    float mv[8], rv[8], a1[8], a2[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        mv[k] = mean_in[(int64_t)b * C + c0 + k];
        rv[k] = rstd_in[(int64_t)b * C + c0 + k];
        a1[k] = 0.0f;
        a2[k] = 0.0f;
    }

    for (int s = s_start + v_lane; s < s_end; s += 128) {
        uint4 xv = xu[(int64_t)s * C_u4];
        uint4 gv = dyu[(int64_t)s * C_u4];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            float2 gf = __bfloat1622float2(gp[k]);
            float xh0 = (xf.x - mv[2*k]) * rv[2*k];
            float xh1 = (xf.y - mv[2*k+1]) * rv[2*k+1];
            float d0 = (xh0 >= 0.0f) ? gf.x : (gf.x * neg_slope);
            float d1 = (xh1 >= 0.0f) ? gf.y : (gf.y * neg_slope);
            a1[2*k]   += d0; a2[2*k]   = fmaf(d0, xh0, a2[2*k]);
            a1[2*k+1] += d1; a2[2*k+1] = fmaf(d1, xh1, a2[2*k+1]);
        }
    }

    int warp_id = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        double d1 = (double)a1[k];
        double d2 = (double)a2[k];
        #pragma unroll
        for (int mask = 16; mask >= 2; mask >>= 1) {
            d1 += __shfl_xor_sync(0xffffffff, d1, mask);
            d2 += __shfl_xor_sync(0xffffffff, d2, mask);
        }
        if (lane < 2) {
            s_buf[warp_id * 2 + 0][lane * 8 + k] = d1;
            s_buf[warp_id * 2 + 1][lane * 8 + k] = d2;
        }
    }
    __syncthreads();
    if (tid < 16) {
        double t1 = 0.0, t2 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            t1 += s_buf[w * 2 + 0][tid];
            t2 += s_buf[w * 2 + 1][tid];
        }
        int64_t out_off = ((int64_t)b * num_splits + sp) * C + c_base + tid;
        part_s1[out_off] = t1;
        part_s2[out_off] = t2;
    }
}

__global__ void inorm_bwd_sum_reduce_kernel(
    const double* __restrict__ part_s1,
    const double* __restrict__ part_s2,
    float* __restrict__ s1_out,
    float* __restrict__ s2_out,
    int B, int C, int num_splits, int S
) {
    int bc = blockIdx.x * blockDim.x + threadIdx.x;
    if (bc >= B * C) return;
    int b = bc / C;
    int c = bc % C;
    double t1 = 0.0, t2 = 0.0;
    for (int sp = 0; sp < num_splits; ++sp) {
        int64_t off = ((int64_t)b * num_splits + sp) * C + c;
        t1 += part_s1[off];
        t2 += part_s2[off];
    }
    double inv_s = 1.0 / (double)S;
    s1_out[bc] = (float)(t1 * inv_s);
    s2_out[bc] = (float)(t2 * inv_s);
}

__global__ void inorm_nhwc_bwd_apply_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dy,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    const float* __restrict__ s1_in,
    const float* __restrict__ s2_in,
    __nv_bfloat16* __restrict__ dx,
    int S, int C, float neg_slope
) {
    int C_u4 = C >> 3;
    int total_b = S * C_u4;
    int lin = blockIdx.x * blockDim.x + threadIdx.x;
    if (lin >= total_b) return;
    int b = blockIdx.y;
    int cu = lin % C_u4;
    int c0 = cu << 3;
    const float* mp = mean_in + (int64_t)b * C + c0;
    const float* rp = rstd_in + (int64_t)b * C + c0;
    const float* p1 = s1_in + (int64_t)b * C + c0;
    const float* p2 = s2_in + (int64_t)b * C + c0;

    int64_t idx = (int64_t)b * total_b + lin;
    uint4 xv = reinterpret_cast<const uint4*>(x)[idx];
    uint4 gv = reinterpret_cast<const uint4*>(dy)[idx];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 xf = __bfloat1622float2(xp[k]);
        float2 gf = __bfloat1622float2(gp[k]);
        float xh0 = (xf.x - mp[2*k]) * rp[2*k];
        float xh1 = (xf.y - mp[2*k+1]) * rp[2*k+1];
        float d0 = (xh0 >= 0.0f) ? gf.x : (gf.x * neg_slope);
        float d1 = (xh1 >= 0.0f) ? gf.y : (gf.y * neg_slope);
        float dx0 = (d0 - p1[2*k] - xh0 * p2[2*k]) * rp[2*k];
        float dx1 = (d1 - p1[2*k+1] - xh1 * p2[2*k+1]) * rp[2*k+1];
        op[k] = __floats2bfloat162_rn(dx0, dx1);
    }
    reinterpret_cast<uint4*>(dx)[idx] = out_u4;
}

torch::Tensor up_cat_fwd(torch::Tensor x, c10::optional<torch::Tensor> skip) {
    int B = x.size(0), C_in = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
    int C_skip = skip.has_value() ? skip->size(1) : 0;
    auto y = torch::empty({B, C_in + C_skip, D * 2, H * 2, W * 2}, x.options().memory_format(at::MemoryFormat::ChannelsLast3d));
    int C_out_u4 = (C_in + C_skip) >> 3;
    dim3 grid((W * C_out_u4 + 255) / 256, H * 2, B * D * 2);
    upsample2x_cat_fwd_2w_u4_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        skip.has_value() ? reinterpret_cast<const __nv_bfloat16*>(skip->data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        B, D, H, W, C_in, C_skip
    );
    return y;
}

std::vector<torch::Tensor> up_cat_bwd(torch::Tensor dy, int C_in, int C_skip) {
    int B = dy.size(0), OD = dy.size(2), OH = dy.size(3), OW = dy.size(4);
    int D = OD / 2, H = OH / 2, W = OW / 2;
    auto tmp_w = torch::empty({B, C_in, OD, OH, W}, dy.options().memory_format(at::MemoryFormat::ChannelsLast3d));
    auto dx = torch::empty({B, C_in, D, H, W}, dy.options().memory_format(at::MemoryFormat::ChannelsLast3d));
    auto dskip = (C_skip > 0) ? torch::empty({B, C_skip, OD, OH, OW}, dy.options().memory_format(at::MemoryFormat::ChannelsLast3d)) : torch::Tensor();
    auto stream = at::cuda::getCurrentCUDAStream();
    int C_out_u4 = (C_in + C_skip) >> 3;
    dim3 grid1((W * C_out_u4 + 255) / 256, OH, B * OD);
    upsample2x_cat_bwd_w_skip_u4_kernel<<<grid1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(tmp_w.data_ptr()),
        (C_skip > 0) ? reinterpret_cast<__nv_bfloat16*>(dskip.data_ptr()) : nullptr,
        B, D, H, W, C_in, C_skip
    );
    dim3 grid2((W * (C_in >> 3) + 255) / 256, H, B * D);
    upsample2x_bwd_dh_u4_kernel<<<grid2, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(tmp_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
        B, D, H, W, C_in
    );
    return {dx, dskip};
}

std::vector<torch::Tensor> inorm_fwd_cuda(torch::Tensor x, double eps, double neg_slope) {
    int B = x.size(0), C = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
    int S = D * H * W;
    int c_blocks = C >> 4;
    int num_splits = std::max(1, std::min((S + 1023) / 1024, (216 + B * c_blocks - 1) / (B * c_blocks)));
    if (S >= 100000 && B * c_blocks <= 6) {
        num_splits = std::max(num_splits, 216 / (B * c_blocks));
    }
    auto part_sum = torch::empty({B, num_splits, C}, x.options().dtype(at::kDouble));
    auto part_sum2 = torch::empty({B, num_splits, C}, x.options().dtype(at::kDouble));
    auto mean = torch::empty({B, C}, x.options().dtype(at::kFloat));
    auto rstd = torch::empty({B, C}, x.options().dtype(at::kFloat));
    auto y = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    inorm_nhwc_stats_u4_kernel<<<dim3(num_splits, B * c_blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        part_sum.data_ptr<double>(), part_sum2.data_ptr<double>(),
        B, S, C, num_splits
    );
    inorm_stats_reduce_kernel<<<(B * C + 255) / 256, 256, 0, stream>>>(
        part_sum.data_ptr<double>(), part_sum2.data_ptr<double>(),
        mean.data_ptr<float>(), rstd.data_ptr<float>(),
        B, C, num_splits, S, (float)eps
    );
    dim3 grid_a((S * (C >> 3) + 255) / 256, B);
    inorm_nhwc_fwd_apply_u4_kernel<<<grid_a, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        mean.data_ptr<float>(), rstd.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
        S, C, (float)neg_slope
    );
    return {y, mean, rstd};
}

torch::Tensor inorm_bwd_cuda(torch::Tensor x, torch::Tensor dy, torch::Tensor mean, torch::Tensor rstd, double neg_slope) {
    int B = x.size(0), C = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
    int S = D * H * W;
    int c_blocks = C >> 4;
    int num_splits = std::max(1, std::min((S + 1023) / 1024, (216 + B * c_blocks - 1) / (B * c_blocks)));
    if (S >= 100000 && B * c_blocks <= 6) {
        num_splits = std::max(num_splits, 216 / (B * c_blocks));
    }
    auto part_s1 = torch::empty({B, num_splits, C}, x.options().dtype(at::kDouble));
    auto part_s2 = torch::empty({B, num_splits, C}, x.options().dtype(at::kDouble));
    auto s1 = torch::empty({B, C}, x.options().dtype(at::kFloat));
    auto s2 = torch::empty({B, C}, x.options().dtype(at::kFloat));
    auto dx = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    inorm_nhwc_bwd_reduce_u4_kernel<<<dim3(num_splits, B * c_blocks), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        mean.data_ptr<float>(), rstd.data_ptr<float>(),
        part_s1.data_ptr<double>(), part_s2.data_ptr<double>(),
        B, S, C, num_splits, (float)neg_slope
    );
    inorm_bwd_sum_reduce_kernel<<<(B * C + 255) / 256, 256, 0, stream>>>(
        part_s1.data_ptr<double>(), part_s2.data_ptr<double>(),
        s1.data_ptr<float>(), s2.data_ptr<float>(),
        B, C, num_splits, S
    );
    dim3 grid_a((S * (C >> 3) + 255) / 256, B);
    inorm_nhwc_bwd_apply_u4_kernel<<<grid_a, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
        mean.data_ptr<float>(), rstd.data_ptr<float>(),
        s1.data_ptr<float>(), s2.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
        S, C, (float)neg_slope
    );
    return dx;
}
"""

_CPP_SRC = """
void launch_cin2_fwd(torch::Tensor x, torch::Tensor w_re, torch::Tensor y);
void launch_c2_wgrad(torch::Tensor x, torch::Tensor dy, torch::Tensor part_dw);
void launch_reg_fwd(torch::Tensor x, torch::Tensor w_re, torch::Tensor bias, torch::Tensor y);
void launch_reg_dgrad(torch::Tensor dy, torch::Tensor w_re, torch::Tensor dx);
void launch_reg_wgrad(torch::Tensor x, torch::Tensor dy, torch::Tensor part_dw, int num_d_splits);

torch::Tensor pm_cat_fwd(torch::Tensor x, int H, int W, int T_);
torch::Tensor pm_cat_bwd(torch::Tensor dy, int B, int H, int W, int T_, int C);
std::vector<torch::Tensor> qkv_split_fwd(torch::Tensor qkv, int nH);
torch::Tensor qkv_split_bwd(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv);
torch::Tensor attn_out_merge_fwd(torch::Tensor x);
torch::Tensor attn_out_merge_bwd(torch::Tensor dy, int nH);
torch::Tensor roll_win_part_fwd(torch::Tensor x, int Wh, int Ww, int Wt, int sh, int sw, int st);
torch::Tensor win_rev_roll_fwd(torch::Tensor win, int H, int W, int T_, int Wh, int Ww, int Wt, int sh, int sw, int st);
torch::Tensor rpb_mask_fwd(torch::Tensor table, torch::Tensor rpb_idx, c10::optional<torch::Tensor> mask, int B_, int N);
torch::Tensor rpb_bwd(torch::Tensor dy, torch::Tensor csr_offsets, torch::Tensor csr_pos, int M);
std::vector<torch::Tensor> ln_bf16_fwd(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps);
std::vector<torch::Tensor> ln_bf16_bwd(torch::Tensor x, torch::Tensor dy, torch::Tensor w, torch::Tensor mean, torch::Tensor rstd);

torch::Tensor up_cat_fwd(torch::Tensor x, c10::optional<torch::Tensor> skip);
std::vector<torch::Tensor> up_cat_bwd(torch::Tensor dy, int C_in, int C_skip);
std::vector<torch::Tensor> inorm_fwd_cuda(torch::Tensor x, double eps, double neg_slope);
torch::Tensor inorm_bwd_cuda(torch::Tensor x, torch::Tensor dy, torch::Tensor mean, torch::Tensor rstd, double neg_slope);
"""


def get_cuda_ext():
    global _CUDA_EXT
    if _CUDA_EXT is None:
        from torch.utils.cpp_extension import load_inline
        if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
            os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
        _CUDA_EXT = load_inline(
            name="tm_fast_cuda_v4",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "launch_cin2_fwd",
                "launch_c2_wgrad",
                "launch_reg_fwd",
                "launch_reg_dgrad",
                "launch_reg_wgrad",
                "pm_cat_fwd",
                "pm_cat_bwd",
                "qkv_split_fwd",
                "qkv_split_bwd",
                "attn_out_merge_fwd",
                "attn_out_merge_bwd",
                "roll_win_part_fwd",
                "win_rev_roll_fwd",
                "rpb_mask_fwd",
                "rpb_bwd",
                "ln_bf16_fwd",
                "ln_bf16_bwd",
                "up_cat_fwd",
                "up_cat_bwd",
                "inorm_fwd_cuda",
                "inorm_bwd_cuda",
            ],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    return _CUDA_EXT
