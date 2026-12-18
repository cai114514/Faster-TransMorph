#!/usr/bin/env python3
"""Diagnostic comparing NCC_vxm forward/backward gradients against FP64 ground truth.

Demonstrates Ampere cuDNN TF32 catastrophic cancellation in upstream NCC_vxm's
dense 9x9x9 F.conv3d versus strict FP32 (cudnn.allow_tf32=False) and our
separable Triton FP32/FP64 box-sum kernel (TM_FAST_NCC=1).

Usage:
  ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 \
      $ASSETS/env/bin/python scripts/diagnose_ncc_tf32.py
"""

import argparse
import collections
import collections.abc
import glob
import json
import os
import sys
from pathlib import Path

if not hasattr(collections, "Sequence"):
    collections.Sequence = collections.abc.Sequence
if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable

import numpy as np
import torch
import torch.nn.functional as F

REPO_DIR = Path(__file__).resolve().parent.parent


def load_first_ixi_pair(ixi_root: Path):
    ixi_pkg = str(REPO_DIR / "IXI/TransMorph")
    if ixi_pkg not in sys.path:
        sys.path.insert(0, ixi_pkg)
    from data import datasets, trans
    from torchvision import transforms

    atlas_path = str(ixi_root / "atlas.pkl")
    train_files = sorted(glob.glob(str(ixi_root / "Train/*.pkl")))
    if not train_files:
        raise FileNotFoundError(f"No Train/*.pkl found under {ixi_root}")
    composed = transforms.Compose([trans.NumpyType((np.float32, np.float32))])
    ds = datasets.IXIBrainDataset(train_files, atlas_path, transforms=composed)
    x, y = ds[0]
    x_t = x if isinstance(x, torch.Tensor) else torch.from_numpy(x)
    y_t = y if isinstance(y, torch.Tensor) else torch.from_numpy(y)
    return x_t.unsqueeze(0).cuda(), y_t.unsqueeze(0).cuda()


def ncc_vxm_fp64(y_pred: torch.Tensor, y_true: torch.Tensor, win: int = 9) -> torch.Tensor:
    Ii = y_true.double()
    Ji = y_pred.double()
    sum_filt = torch.ones((1, 1, win, win, win), dtype=torch.float64, device=Ii.device)
    pad = win // 2
    I2, J2, IJ = Ii * Ii, Ji * Ji, Ii * Ji
    I_sum = F.conv3d(Ii, sum_filt, stride=1, padding=pad)
    J_sum = F.conv3d(Ji, sum_filt, stride=1, padding=pad)
    I2_sum = F.conv3d(I2, sum_filt, stride=1, padding=pad)
    J2_sum = F.conv3d(J2, sum_filt, stride=1, padding=pad)
    IJ_sum = F.conv3d(IJ, sum_filt, stride=1, padding=pad)
    win_size = float(win ** 3)
    u_I = I_sum / win_size
    u_J = J_sum / win_size
    cross = IJ_sum - u_J * I_sum - u_I * J_sum + u_I * u_J * win_size
    I_var = I2_sum - 2.0 * u_I * I_sum + u_I * u_I * win_size
    J_var = J2_sum - 2.0 * u_J * J_sum + u_J * u_J * win_size
    cc = cross * cross / (I_var * J_var + 1e-5)
    return -torch.mean(cc)


def eval_variant(fn, x: torch.Tensor, y: torch.Tensor):
    inp = x.detach().clone().requires_grad_(True)
    loss = fn(inp, y)
    loss.backward()
    return float(loss.item()), inp.grad.detach().double().reshape(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", default="", help="Path to transmorph assets dir (defaults to $ASSETS)")
    p.add_argument("--ixi-root", default="", help="Override IXI_data path")
    p.add_argument("--out-json", default="", help="Optional path to save JSON diagnostic")
    args = p.parse_args()

    assets_str = args.assets or os.environ.get("ASSETS", "")
    ixi_root = Path(args.ixi_root) if args.ixi_root else (Path(assets_str) / "data/IXI_unzip/IXI_data")
    x, y = load_first_ixi_pair(ixi_root)

    ixi_pkg = str(REPO_DIR / "IXI/TransMorph")
    if ixi_pkg not in sys.path:
        sys.path.insert(0, ixi_pkg)
    import losses

    # 1. FP64 ground truth
    x64 = x.double().clone().requires_grad_(True)
    y64 = y.double()
    loss_fp64 = ncc_vxm_fp64(x64, y64)
    loss_fp64.backward()
    g_fp64 = x64.grad.detach().reshape(-1)
    fp64_norm = float(g_fp64.norm().item())

    def cosine(g: torch.Tensor) -> float:
        return float(F.cosine_similarity(g, g_fp64, dim=0).item())

    # 2. Upstream NCC_vxm with default cudnn.allow_tf32=True
    os.environ["TM_FAST_NCC"] = "0"
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    ncc_upstream = losses.NCC_vxm()
    loss_tf32_on, g_tf32_on = eval_variant(ncc_upstream, x, y)

    # 3. Upstream NCC_vxm with cudnn.allow_tf32=False (strict FP32)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    loss_tf32_off, g_tf32_off = eval_variant(ncc_upstream, x, y)

    # 4. Triton TM_FAST_NCC=1 (separable FP32 box-sum + FP64 reduction)
    os.environ["TM_FAST_NCC"] = "1"
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    ncc_fast = losses.NCC_vxm()
    loss_triton, g_triton = eval_variant(ncc_fast, x, y)

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "fp64_loss": round(float(loss_fp64.item()), 8),
        "fp64_grad_norm": round(fp64_norm, 6),
        "upstream_cudnn_tf32_true": {
            "loss": round(loss_tf32_on, 8),
            "grad_norm": round(float(g_tf32_on.norm().item()), 6),
            "grad_cosine_vs_fp64": round(cosine(g_tf32_on), 6),
        },
        "upstream_cudnn_tf32_false": {
            "loss": round(loss_tf32_off, 8),
            "grad_norm": round(float(g_tf32_off.norm().item()), 6),
            "grad_cosine_vs_fp64": round(cosine(g_tf32_off), 6),
        },
        "triton_tm_fast_ncc": {
            "loss": round(loss_triton, 8),
            "grad_norm": round(float(g_triton.norm().item()), 6),
            "grad_cosine_vs_fp64": round(cosine(g_triton), 6),
        },
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
