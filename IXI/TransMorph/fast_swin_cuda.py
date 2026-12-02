"""Fast CUDA autograd functions for Swin Transformer V2 (TM_FAST_SWIN_V2=1).

All kernels are 100% deterministic (zero atomicAdd) and share the single unified
CUDA extension in fast_cuda_ext.py for minimal cold-start compile time and ~8us
C++ kernel launch latency (eliminating Triton's ~130us Python dispatch overhead
on small Swin stages).
"""

import torch
from fast_cuda_ext import get_cuda_ext


class _FastPatchMergingCatCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, H: int, W: int, T: int):
        B, L, C = x.shape
        ctx.meta = (B, H, W, T, C)
        return get_cuda_ext().pm_cat_fwd(x, H, W, T)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        B, H, W, T, C = ctx.meta
        dx = get_cuda_ext().pm_cat_bwd(grad_out, B, H, W, T, C)
        return dx, None, None, None


class _FastQKVSplitCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv: torch.Tensor, num_heads: int):
        q, k, v = get_cuda_ext().qkv_split_fwd(qkv, num_heads)
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        return get_cuda_ext().qkv_split_bwd(dq, dk, dv), None


class _FastAttnOutMergeCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        ctx.num_heads = x.shape[1]
        return get_cuda_ext().attn_out_merge_fwd(x)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return get_cuda_ext().attn_out_merge_bwd(grad_out, ctx.num_heads)


class _FastRollWinPart3DCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, window_size, shift_size):
        B, H, W, T, C = x.shape
        Wh, Ww, Wt = int(window_size[0]), int(window_size[1]), int(window_size[2])
        sh, sw, st = int(shift_size[0]), int(shift_size[1]), int(shift_size[2])
        ctx.meta = (H, W, T, Wh, Ww, Wt, sh, sw, st)
        return get_cuda_ext().roll_win_part_fwd(x, Wh, Ww, Wt, sh, sw, st)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        H, W, T, Wh, Ww, Wt, sh, sw, st = ctx.meta
        dx = get_cuda_ext().win_rev_roll_fwd(grad_out, H, W, T, Wh, Ww, Wt, sh, sw, st)
        return dx, None, None


class _FastWinRevRoll3DCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, windows: torch.Tensor, H: int, W: int, T: int, window_size, shift_size):
        Wh, Ww, Wt = int(window_size[0]), int(window_size[1]), int(window_size[2])
        sh, sw, st = int(shift_size[0]), int(shift_size[1]), int(shift_size[2])
        ctx.meta = (Wh, Ww, Wt, sh, sw, st)
        return get_cuda_ext().win_rev_roll_fwd(windows, H, W, T, Wh, Ww, Wt, sh, sw, st)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        Wh, Ww, Wt, sh, sw, st = ctx.meta
        dx = get_cuda_ext().roll_win_part_fwd(grad_out, Wh, Ww, Wt, sh, sw, st)
        return dx, None, None, None, None, None


class _FastRPBAttnBiasCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table: torch.Tensor, rpb_idx_flat: torch.Tensor, mask, B_: int, N: int, csr_offsets: torch.Tensor, csr_pos: torch.Tensor):
        out = get_cuda_ext().rpb_mask_fwd(table, rpb_idx_flat, mask, B_, N)
        ctx.save_for_backward(csr_offsets, csr_pos)
        ctx.M = table.shape[0]
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        csr_offsets, csr_pos = ctx.saved_tensors
        dtable = get_cuda_ext().rpb_bwd(grad_out, csr_offsets, csr_pos, ctx.M)
        return dtable, None, None, None, None, None, None


class _FastLayerNormBF16CudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float):
        y, mean, rstd = get_cuda_ext().ln_bf16_fwd(x, weight, bias, eps)
        ctx.save_for_backward(x, weight, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, mean, rstd = ctx.saved_tensors
        dx, dw, db = get_cuda_ext().ln_bf16_bwd(x, grad_out, weight, mean, rstd)
        return dx, dw, db, None


def fast_patch_merging_cat(x: torch.Tensor, H: int, W: int, T: int) -> torch.Tensor:
    return _FastPatchMergingCatCudaFn.apply(x, H, W, T)


def fast_qkv_split(qkv: torch.Tensor, num_heads: int):
    return _FastQKVSplitCudaFn.apply(qkv, num_heads)


def fast_attn_out_merge(x: torch.Tensor) -> torch.Tensor:
    return _FastAttnOutMergeCudaFn.apply(x)


def fast_roll_window_partition_3d_cuda(x: torch.Tensor, window_size, shift_size) -> torch.Tensor:
    ws = (int(window_size[0]), int(window_size[1]), int(window_size[2]))
    sh = (int(shift_size[0]), int(shift_size[1]), int(shift_size[2]))
    if sh == (0, 0, 0) and (x.shape[1], x.shape[2], x.shape[3]) == ws:
        return x.reshape(x.shape[0], ws[0] * ws[1] * ws[2], x.shape[4])
    return _FastRollWinPart3DCudaFn.apply(x, ws, sh)


def fast_window_reverse_roll_3d_cuda(windows: torch.Tensor, H: int, W: int, T: int, window_size, shift_size) -> torch.Tensor:
    ws = (int(window_size[0]), int(window_size[1]), int(window_size[2]))
    sh = (int(shift_size[0]), int(shift_size[1]), int(shift_size[2]))
    if sh == (0, 0, 0) and (H, W, T) == ws:
        return windows.reshape(-1, H, W, T, windows.shape[2])
    return _FastWinRevRoll3DCudaFn.apply(windows, H, W, T, ws, sh)


def fast_rpb_attn_bias(table: torch.Tensor, rpb_idx: torch.Tensor, mask, B_: int, N: int, cache_dict: dict) -> torch.Tensor:
    key = (table.device, table.shape[0], N)
    entry = cache_dict.get(key)
    if entry is None:
        idx_flat = rpb_idx.view(-1)
        idx_cpu = idx_flat.detach().cpu()
        order = torch.argsort(idx_cpu, stable=True).to(dtype=torch.int32, device=table.device)
        counts = torch.bincount(idx_cpu, minlength=table.shape[0])
        offsets = torch.zeros(table.shape[0] + 1, dtype=torch.int32)
        offsets[1:] = torch.cumsum(counts, dim=0)
        offsets = offsets.to(table.device)
        entry = (idx_flat.contiguous(), offsets, order)
        cache_dict[key] = entry
    idx_flat, offsets, order = entry
    return _FastRPBAttnBiasCudaFn.apply(table, idx_flat, mask, B_, N, offsets, order)


def fast_layernorm(x: torch.Tensor, norm_layer) -> torch.Tensor:
    if (
        x.is_cuda
        and isinstance(norm_layer, torch.nn.LayerNorm)
        and norm_layer.weight is not None
        and norm_layer.bias is not None
        and norm_layer.weight.dtype == torch.float32
        and x.shape[-1] <= 3072
        and (x.dtype == torch.bfloat16 or (torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16))
    ):
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        return _FastLayerNormBF16CudaFn.apply(x, norm_layer.weight, norm_layer.bias, norm_layer.eps)
    return norm_layer(x)
