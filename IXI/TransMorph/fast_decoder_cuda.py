"""Vectorized uint4 CUDA autograd functions for Decoder Upsample2x+SkipCat and
InstanceNorm3d+LeakyReLU (TM_FAST_DECODER_CUDA=1).

100% deterministic (zero atomicAdd) and hosted in the unified fast_cuda_ext.py.
"""

import torch
from fast_cuda_ext import get_cuda_ext


class _FastUpsample2xCatCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, skip: torch.Tensor | None):
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        if skip is not None:
            if skip.dtype != x.dtype:
                skip = skip.to(x.dtype)
            if not skip.is_contiguous(memory_format=torch.channels_last_3d):
                skip = skip.contiguous(memory_format=torch.channels_last_3d)
        y = get_cuda_ext().up_cat_fwd(x, skip)
        ctx.meta = (x.shape[1], skip.shape[1] if skip is not None else 0, skip is not None)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        C_in, C_skip, has_skip = ctx.meta
        if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
        dx, dskip = get_cuda_ext().up_cat_bwd(grad_out, C_in, C_skip)
        return dx, (dskip if has_skip else None)


class _FastINormLeakyReLUCudaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eps: float, neg_slope: float):
        if not x.is_contiguous(memory_format=torch.channels_last_3d):
            x = x.contiguous(memory_format=torch.channels_last_3d)
        y, mean, rstd = get_cuda_ext().inorm_fwd_cuda(x, eps, neg_slope)
        ctx.save_for_backward(x, mean, rstd)
        ctx.neg_slope = neg_slope
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, mean, rstd = ctx.saved_tensors
        if not grad_out.is_contiguous(memory_format=torch.channels_last_3d):
            grad_out = grad_out.contiguous(memory_format=torch.channels_last_3d)
        dx = get_cuda_ext().inorm_bwd_cuda(x, grad_out, mean, rstd, ctx.neg_slope)
        return dx, None, None


def fast_upsample2x_cat_cuda(x: torch.Tensor, skip: torch.Tensor | None):
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and (x.shape[1] % 8 == 0)
        and (skip is None or (skip.shape[1] % 8 == 0))
    ):
        return _FastUpsample2xCatCudaFn.apply(x, skip)
    from fast_ops import fast_upsample2x_cat
    return fast_upsample2x_cat(x, skip)


def fast_instancenorm3d_leaky_relu_cuda(x: torch.Tensor, eps: float, neg_slope: float):
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous(memory_format=torch.channels_last_3d)
        and (x.shape[1] % 16 == 0)
    ):
        return _FastINormLeakyReLUCudaFn.apply(x, eps, neg_slope)
    from fast_ops import fast_instancenorm3d_leaky_relu
    return fast_instancenorm3d_leaky_relu(x, eps, neg_slope)
