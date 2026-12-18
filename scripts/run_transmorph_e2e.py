#!/usr/bin/env python3
"""End-to-end training + upstream FP32 validation for Faster-TransMorph (IXI 3D brain MRI).

Runs isolated subprocesses per arm on a single GPU in sandwich order:
  ref_a (upstream default, cudnn.allow_tf32=True, seed 42)
  -> opt (configs/r9_decoder_cuda.json 12 flags, seed 42)
  -> ref_b (upstream default, cudnn.allow_tf32=True, seed 43)
  -> ref_bf16_amp (upstream + TM_BF16=1 only, no custom kernels, seed 42)
  -> [optional --include-fp32-notf32] ref_fp32_notf32 (strict IEEE FP32 upstream, allow_tf32=False, seed 42)

Every saved checkpoint is evaluated by a clean subprocess with ALL TM_* flags off
using unmodified upstream FP32 inference (IXI Val, 58 subjects):
  - 30-structure VOI Dice (`utils.dice_val_VOI`)
  - 46-class bilinear one-hot Dice (`infer_TransMorph.py` protocol) + Affine Raw Dice
  - Jacobian folding rate `% |J_phi| <= 0` (`utils.jacobian_determinant_vxm`)

Usage:
  ASSETS=/path/to/transmorph_assets python3 scripts/run_transmorph_e2e.py \
      --gpu 0 --epochs 10 --out-dir runs/e2e_validation --include-fp32-notf32
"""

import argparse
import collections
import collections.abc
import glob
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

if not hasattr(collections, "Sequence"):
    collections.Sequence = collections.abc.Sequence
if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable

REPO_DIR = Path(__file__).resolve().parent.parent
OPT_CONFIG = REPO_DIR / "configs/r9_decoder_cuda.json"

ALL_TM_FLAGS = [
    "TM_FAST_NCC",
    "TM_FAST_INORM",
    "TM_BF16",
    "TM_FAST_UPSAMPLE",
    "TM_CHANNELS_LAST",
    "TM_FAST_STN",
    "TM_FAST_GRAD3D",
    "TM_FAST_SWIN",
    "TM_FAST_CONV3D",
    "TM_FAST_CONV3D_CUDA",
    "TM_FAST_SWIN_V2",
    "TM_FAST_DECODER_CUDA",
]


def resolve_assets(args) -> tuple[Path, Path, Path]:
    assets_str = args.assets or os.environ.get("ASSETS", "")
    if not assets_str:
        raise SystemExit("Please pass --assets /path/to/transmorph_assets or set ASSETS.")
    assets_dir = Path(assets_str).expanduser().resolve()
    ixi_root = Path(args.ixi_root).expanduser().resolve() if args.ixi_root else (assets_dir / "data/IXI_unzip/IXI_data")
    env_python = Path(args.python).expanduser().resolve() if args.python else (assets_dir / "env/bin/python")
    if not env_python.exists():
        env_python = Path(sys.executable)
    return assets_dir, ixi_root, env_python


def seed_all(seed: int):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_train_worker(args):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms

    _, ixi_root, _ = resolve_assets(args)
    ixi_pkg = str(REPO_DIR / "IXI/TransMorph")
    if ixi_pkg not in sys.path:
        sys.path.insert(0, ixi_pkg)

    import losses
    import models.TransMorph as TransMorph
    import utils
    from data import datasets, trans
    from models.TransMorph import CONFIGS as CONFIGS_TM
    from train_TransMorph import adjust_learning_rate

    seed_all(args.seed)
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    arm_dir = Path(args.arm_dir)
    arm_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = arm_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = CONFIGS_TM["TransMorph"]
    model = TransMorph.TransMorph(config).cuda()
    reg_model_near = utils.register_model(config.img_size, "nearest").cuda()

    atlas_path = str(ixi_root / "atlas.pkl")
    train_files = sorted(glob.glob(str(ixi_root / "Train/*.pkl")))
    val_files = sorted(glob.glob(str(ixi_root / "Val/*.pkl")))

    train_composed = transforms.Compose([
        trans.RandomFlip(0),
        trans.NumpyType((np.float32, np.float32)),
    ])
    val_composed = transforms.Compose([
        trans.Seg_norm(),
        trans.NumpyType((np.float32, np.int16)),
    ])

    train_set = datasets.IXIBrainDataset(train_files, atlas_path, transforms=train_composed)
    val_set = datasets.IXIBrainInferDataset(val_files, atlas_path, transforms=val_composed)

    g = torch.Generator()
    g.manual_seed(args.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=1,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        drop_last=False,
    )

    lr = 1e-4
    lr_max_epoch = 500
    weights = [1.0, 1.0]
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0, amsgrad=True)
    criterions = [losses.NCC_vxm(), losses.Grad3d(penalty="l2")]

    use_amp_bf16 = args.amp_bf16_only
    eval_epochs = set(int(x) for x in args.save_epochs.split(",") if x.strip())
    eval_epochs.add(args.epochs - 1)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    total_train_wall = 0.0
    total_val_wall = 0.0
    epoch_records = []

    print(
        f"[{args.arm}] start: epochs={args.epochs}, max_steps={args.max_steps}, "
        f"seed={args.seed}, amp_bf16_only={use_amp_bf16}, disable_tf32={args.disable_tf32}, "
        f"active_TM_flags={sorted(k for k in ALL_TM_FLAGS if os.environ.get(k) == '1')}",
        flush=True,
    )

    for epoch in range(args.epochs):
        model.train()
        adjust_learning_rate(optimizer, epoch, lr_max_epoch, lr)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        loss_sum = 0.0
        ncc_sum = 0.0
        reg_sum = 0.0
        steps = 0

        for data in train_loader:
            x = data[0].cuda(non_blocking=True)
            y = data[1].cuda(non_blocking=True)
            x_in = torch.cat((x, y), dim=1)

            if use_amp_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(x_in)
                output = (out[0].float(), out[1].float())
            else:
                output = model(x_in)

            loss_ncc = criterions[0](output[0], y) * weights[0]
            loss_reg = criterions[1](output[1], y) * weights[1]
            loss = loss_ncc + loss_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.item())
            ncc_sum += float(loss_ncc.item())
            reg_sum += float(loss_reg.item())
            steps += 1
            if args.max_steps > 0 and steps >= args.max_steps:
                break

        torch.cuda.synchronize()
        train_ep_s = time.perf_counter() - t0
        total_train_wall += train_ep_s

        # Fast per-epoch Val VOI Dice (nearest warping, same as train_TransMorph.py)
        model.eval()
        torch.cuda.synchronize()
        tv0 = time.perf_counter()
        dsc_list = []
        with torch.no_grad():
            for v_idx, vdata in enumerate(val_loader):
                x = vdata[0].cuda(non_blocking=True)
                y = vdata[1].cuda(non_blocking=True)
                x_seg = vdata[2].cuda(non_blocking=True)
                y_seg = vdata[3].cuda(non_blocking=True)
                x_in = torch.cat((x, y), dim=1)
                if use_amp_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(x_in)
                    flow = out[1].float()
                else:
                    out = model(x_in)
                    flow = out[1].float()
                def_out = reg_model_near([x_seg.float(), flow])
                dsc = utils.dice_val_VOI(def_out.long(), y_seg.long())
                dsc_list.append(float(dsc.item()))
                if args.max_val_samples > 0 and (v_idx + 1) >= args.max_val_samples:
                    break
        torch.cuda.synchronize()
        val_ep_s = time.perf_counter() - tv0
        total_val_wall += val_ep_s

        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        rec = {
            "epoch": epoch,
            "steps": steps,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": round(loss_sum / steps, 6),
            "ncc_loss": round(ncc_sum / steps, 6),
            "reg_loss": round(reg_sum / steps, 6),
            "val_dice_voi": round(float(np.mean(dsc_list)), 6),
            "train_epoch_s": round(train_ep_s, 3),
            "val_epoch_s": round(val_ep_s, 3),
            "ms_per_iter": round(1000.0 * train_ep_s / steps, 3),
            "peak_mem_gib": round(peak_gib, 3),
        }
        epoch_records.append(rec)
        print(
            f"[{args.arm}] ep {epoch:02d}/{args.epochs - 1:02d} | "
            f"loss={rec['train_loss']:.4f} (ncc={rec['ncc_loss']:.4f}, reg={rec['reg_loss']:.4f}) | "
            f"val_voi_dice={rec['val_dice_voi']:.4f} | "
            f"train={rec['train_epoch_s']:.2f}s ({rec['ms_per_iter']:.2f} ms/it) | "
            f"peak={rec['peak_mem_gib']:.2f} GiB",
            flush=True,
        )

        if epoch in eval_epochs:
            ckpt_path = ckpt_dir / f"epoch_{epoch:02d}.pt"
            state_cpu = {k: v.detach().float().contiguous().cpu() for k, v in model.state_dict().items()}
            torch.save({"epoch": epoch, "state_dict": state_cpu}, ckpt_path)

    steady_eps = [r["train_epoch_s"] for r in epoch_records[1:]] if len(epoch_records) > 1 else [epoch_records[0]["train_epoch_s"]]
    steady_ep2 = [r["train_epoch_s"] for r in epoch_records[2:]] if len(epoch_records) > 2 else steady_eps
    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "epochs": args.epochs,
        "steps_per_epoch": epoch_records[0]["steps"],
        "amp_bf16_only": use_amp_bf16,
        "disable_tf32": args.disable_tf32,
        "active_tm_flags": sorted(k for k in ALL_TM_FLAGS if os.environ.get(k) == "1"),
        "train_wall_s": round(total_train_wall, 3),
        "val_wall_s": round(total_val_wall, 3),
        "epoch0_train_s": epoch_records[0]["train_epoch_s"],
        "steady_epoch_s_mean_ep1_end": round(float(statistics.mean(steady_eps)), 3),
        "steady_epoch_s_mean_ep2_end": round(float(statistics.mean(steady_ep2)), 3),
        "steady_ms_per_iter": round(1000.0 * float(statistics.mean(steady_eps)) / epoch_records[0]["steps"], 3),
        "peak_mem_gib": round(max(r["peak_mem_gib"] for r in epoch_records), 3),
        "final_train_loss": epoch_records[-1]["train_loss"],
        "final_ncc_loss": epoch_records[-1]["ncc_loss"],
        "final_reg_loss": epoch_records[-1]["reg_loss"],
        "final_val_dice_voi": epoch_records[-1]["val_dice_voi"],
        "best_val_dice_voi": round(max(r["val_dice_voi"] for r in epoch_records), 6),
        "epoch_records": epoch_records,
    }
    (arm_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.arm}] train done. train_wall_s={summary['train_wall_s']}s", flush=True)


def run_eval_worker(args):
    """Evaluate saved checkpoint with ALL TM_* flags off (strict upstream FP32 inference)."""
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import transforms

    for k in ALL_TM_FLAGS:
        assert os.environ.get(k, "0") != "1", f"Upstream eval must have {k} disabled"

    _, ixi_root, _ = resolve_assets(args)
    ixi_pkg = str(REPO_DIR / "IXI/TransMorph")
    if ixi_pkg not in sys.path:
        sys.path.insert(0, ixi_pkg)

    import models.TransMorph as TransMorph
    import utils
    from data import datasets, trans
    from models.TransMorph import CONFIGS as CONFIGS_TM

    config = CONFIGS_TM["TransMorph"]
    model = TransMorph.TransMorph(config).cuda()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    reg_model_bilin = utils.register_model(config.img_size, "bilinear").cuda()
    reg_model_near = utils.register_model(config.img_size, "nearest").cuda()

    atlas_path = str(ixi_root / "atlas.pkl")
    val_files = sorted(glob.glob(str(ixi_root / "Val/*.pkl")))
    val_composed = transforms.Compose([
        trans.Seg_norm(),
        trans.NumpyType((np.float32, np.int16)),
    ])
    val_set = datasets.IXIBrainInferDataset(val_files, atlas_path, transforms=val_composed)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=2, pin_memory=True, drop_last=False)

    t0 = time.perf_counter()
    dsc_bilin_46, dsc_raw_46, dsc_voi_30, fold_pcts = [], [], [], []
    with torch.no_grad():
        for idx, data in enumerate(val_loader):
            x = data[0].cuda(non_blocking=True)
            y = data[1].cuda(non_blocking=True)
            x_seg = data[2].cuda(non_blocking=True)
            y_seg = data[3].cuda(non_blocking=True)

            x_in = torch.cat((x, y), dim=1)
            _, flow = model(x_in)

            # 1) infer_TransMorph.py exact protocol: 46-class one-hot bilinear warp + dice_val(46)
            x_seg_oh = nn.functional.one_hot(x_seg.long(), num_classes=46).squeeze(1).permute(0, 4, 1, 2, 3).contiguous()
            x_segs = [reg_model_bilin([x_seg_oh[:, i:i + 1].float(), flow.float()]) for i in range(46)]
            def_out_46 = torch.argmax(torch.cat(x_segs, dim=1), dim=1, keepdim=True)
            del x_segs, x_seg_oh

            dsc_bilin_46.append(float(utils.dice_val(def_out_46.long(), y_seg.long(), 46).item()))
            dsc_raw_46.append(float(utils.dice_val(x_seg.long(), y_seg.long(), 46).item()))

            # 2) train_TransMorph.py VOI 30-structure Dice (nearest warp)
            def_out_near = reg_model_near([x_seg.float(), flow.float()])
            dsc_voi_30.append(float(utils.dice_val_VOI(def_out_near.long(), y_seg.long()).item()))

            # 3) Jacobian folding percentage (|J| <= 0)
            jac_det = utils.jacobian_determinant_vxm(flow.detach().cpu().numpy()[0])
            fold_pcts.append(float(100.0 * np.sum(jac_det <= 0) / jac_det.size))

            if args.max_val_samples > 0 and (idx + 1) >= args.max_val_samples:
                break

    eval_s = time.perf_counter() - t0
    res = {
        "ckpt": str(args.ckpt),
        "epoch": int(ckpt["epoch"]),
        "n_val_subjects": len(dsc_bilin_46),
        "eval_wall_s": round(eval_s, 3),
        "val_dice_46_mean": round(float(np.mean(dsc_bilin_46)), 6),
        "val_dice_46_std": round(float(np.std(dsc_bilin_46)), 6),
        "val_dice_voi30_mean": round(float(np.mean(dsc_voi_30)), 6),
        "val_dice_voi30_std": round(float(np.std(dsc_voi_30)), 6),
        "affine_raw_dice_46_mean": round(float(np.mean(dsc_raw_46)), 6),
        "jacobian_nonpos_pct_mean": round(float(np.mean(fold_pcts)), 6),
        "jacobian_nonpos_pct_std": round(float(np.std(fold_pcts)), 6),
    }
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(
        f"[eval {args.arm} ep{res['epoch']:02d}] n={res['n_val_subjects']} | "
        f"Dice46={res['val_dice_46_mean']:.4f}±{res['val_dice_46_std']:.4f} "
        f"(raw={res['affine_raw_dice_46_mean']:.4f}) | "
        f"VOI30={res['val_dice_voi30_mean']:.4f} | "
        f"%|J<=0|={res['jacobian_nonpos_pct_mean']:.4f}% | {res['eval_wall_s']:.1f}s",
        flush=True,
    )


def build_base_env(assets_dir: Path, gpu: str, cache_dir: Path, cuda_home: str, extra: dict | None = None):
    env = os.environ.copy()
    for k in ALL_TM_FLAGS:
        env.pop(k, None)
    env["ASSETS"] = str(assets_dir)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if cuda_home:
        env["CUDA_HOME"] = cuda_home
        env["PATH"] = f"{assets_dir / 'env/bin'}:{cuda_home}/bin:" + env.get("PATH", "")
    else:
        env["PATH"] = f"{assets_dir / 'env/bin'}:" + env.get("PATH", "")
    env["TORCH_EXTENSIONS_DIR"] = str(cache_dir / "torch_ext")
    env["TRITON_CACHE_DIR"] = str(cache_dir / "triton")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(cache_dir / "inductor")
    env["CUDA_CACHE_PATH"] = str(cache_dir / "nv_cache")
    (cache_dir / "torch_ext").mkdir(parents=True, exist_ok=True)
    (cache_dir / "triton").mkdir(parents=True, exist_ok=True)
    (cache_dir / "inductor").mkdir(parents=True, exist_ok=True)
    (cache_dir / "nv_cache").mkdir(parents=True, exist_ok=True)
    if extra:
        env.update(extra)
    return env


def run_orchestrator(args):
    assets_dir, ixi_root, env_python = resolve_assets(args)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    opt_flags = json.loads(OPT_CONFIG.read_text())["environment"]

    arms_spec = [
        ("ref_a", 42, {}, False, False),
        ("opt", 42, opt_flags, False, False),
        ("ref_b", 43, {}, False, False),
        ("ref_bf16_amp", 42, {"TM_BF16": "1"}, False, False),
    ]
    if args.include_fp32_notf32:
        arms_spec.append(("ref_fp32_notf32", 42, {}, False, True))

    arm_results = {}
    for arm, seed, flags, amp_only, disable_tf32 in arms_spec:
        arm_dir = out_dir / arm
        cache_dir = out_dir / "caches" / arm
        env = build_base_env(assets_dir, args.gpu, cache_dir, args.cuda_home, flags)

        cmd = [
            str(env_python),
            str(Path(__file__).resolve()),
            "--worker", "train",
            "--assets", str(assets_dir),
            "--ixi-root", str(ixi_root),
            "--arm", arm,
            "--arm-dir", str(arm_dir),
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--max-steps", str(args.max_steps),
            "--max-val-samples", str(args.max_val_samples),
            "--save-epochs", str(args.epochs - 1),
        ]
        if amp_only:
            cmd.append("--amp-bf16-only")
        if disable_tf32:
            cmd.append("--disable-tf32")

        print(f"\n=== Launching TransMorph arm: {arm} (GPU {args.gpu}, seed={seed}) ===", flush=True)
        subprocess.run(cmd, env=env, check=True)

        # Clean upstream FP32 evaluation of final checkpoint
        final_ckpt = arm_dir / "checkpoints" / f"epoch_{args.epochs - 1:02d}.pt"
        eval_json = arm_dir / "upstream_val_eval.json"
        eval_env = build_base_env(assets_dir, args.gpu, out_dir / "caches/eval_clean", args.cuda_home, {})
        eval_cmd = [
            str(env_python),
            str(Path(__file__).resolve()),
            "--worker", "eval",
            "--assets", str(assets_dir),
            "--ixi-root", str(ixi_root),
            "--arm", arm,
            "--ckpt", str(final_ckpt),
            "--out-json", str(eval_json),
            "--max-val-samples", str(args.max_val_samples),
        ]
        subprocess.run(eval_cmd, env=eval_env, check=True)

        ts = json.loads((arm_dir / "train_summary.json").read_text())
        es = json.loads(eval_json.read_text())
        ts["upstream_val_eval"] = es
        arm_results[arm] = ts

    ref_a = arm_results["ref_a"]
    ref_b = arm_results["ref_b"]
    opt = arm_results["opt"]
    amp = arm_results["ref_bf16_amp"]

    ref_wall_mean = 0.5 * (ref_a["train_wall_s"] + ref_b["train_wall_s"])
    ref_steady_mean = 0.5 * (ref_a["steady_epoch_s_mean_ep1_end"] + ref_b["steady_epoch_s_mean_ep1_end"])
    ref_steady_ep2_mean = 0.5 * (ref_a["steady_epoch_s_mean_ep2_end"] + ref_b["steady_epoch_s_mean_ep2_end"])
    ref_spread_pct = 100.0 * abs(ref_a["steady_epoch_s_mean_ep1_end"] - ref_b["steady_epoch_s_mean_ep1_end"]) / ref_steady_mean

    comparison = {
        "ref_train_wall_s_arms": [ref_a["train_wall_s"], ref_b["train_wall_s"]],
        "ref_train_wall_s_mean": round(ref_wall_mean, 3),
        "opt_train_wall_s": opt["train_wall_s"],
        "amp_only_train_wall_s": amp["train_wall_s"],
        "whole_e2e_train_wall_speedup": round(ref_wall_mean / opt["train_wall_s"], 4),
        "amp_only_wall_speedup": round(ref_wall_mean / amp["train_wall_s"], 4),
        "ref_steady_epoch_s_arms": [ref_a["steady_epoch_s_mean_ep1_end"], ref_b["steady_epoch_s_mean_ep1_end"]],
        "ref_steady_epoch_s_mean": round(ref_steady_mean, 3),
        "ref_steady_spread_pct": round(ref_spread_pct, 3),
        "opt_steady_epoch_s": opt["steady_epoch_s_mean_ep1_end"],
        "amp_only_steady_epoch_s": amp["steady_epoch_s_mean_ep1_end"],
        "steady_epoch_speedup": round(ref_steady_mean / opt["steady_epoch_s_mean_ep1_end"], 4),
        "amp_only_steady_epoch_speedup": round(ref_steady_mean / amp["steady_epoch_s_mean_ep1_end"], 4),
        "custom_kernels_over_amp_only_steady_speedup": round(
            amp["steady_epoch_s_mean_ep1_end"] / opt["steady_epoch_s_mean_ep1_end"], 4
        ),
        "ref_steady_ep2_9_s_arms": [ref_a["steady_epoch_s_mean_ep2_end"], ref_b["steady_epoch_s_mean_ep2_end"]],
        "ref_steady_ep2_9_s_mean": round(ref_steady_ep2_mean, 3),
        "opt_steady_ep2_9_s": opt["steady_epoch_s_mean_ep2_end"],
        "amp_only_steady_ep2_9_s": amp["steady_epoch_s_mean_ep2_end"],
        "steady_ep2_9_speedup_vs_default_ref": round(ref_steady_ep2_mean / opt["steady_epoch_s_mean_ep2_end"], 4),
        "amp_only_steady_ep2_9_speedup_vs_default_ref": round(ref_steady_ep2_mean / amp["steady_epoch_s_mean_ep2_end"], 4),
        "custom_kernels_over_amp_only_ep2_9_speedup": round(
            amp["steady_epoch_s_mean_ep2_end"] / opt["steady_epoch_s_mean_ep2_end"], 4
        ),
        "peak_mem_gib": {k: v["peak_mem_gib"] for k, v in arm_results.items()},
        "final_train_loss": {k: v["final_train_loss"] for k, v in arm_results.items()},
        "val_dice_46_mean": {
            "affine_raw": ref_a["upstream_val_eval"]["affine_raw_dice_46_mean"],
            **{k: v["upstream_val_eval"]["val_dice_46_mean"] for k, v in arm_results.items()},
        },
        "val_dice_voi30_mean": {k: v["upstream_val_eval"]["val_dice_voi30_mean"] for k, v in arm_results.items()},
        "jacobian_nonpos_pct_mean": {k: v["upstream_val_eval"]["jacobian_nonpos_pct_mean"] for k, v in arm_results.items()},
    }
    if "ref_fp32_notf32" in arm_results:
        fp32 = arm_results["ref_fp32_notf32"]
        comparison["fp32_notf32_train_wall_s"] = fp32["train_wall_s"]
        comparison["fp32_notf32_steady_ep2_9_s"] = fp32["steady_epoch_s_mean_ep2_end"]
        comparison["whole_e2e_wall_speedup_vs_fp32_notf32"] = round(fp32["train_wall_s"] / opt["train_wall_s"], 4)
        comparison["steady_ep2_9_speedup_vs_fp32_notf32"] = round(
            fp32["steady_epoch_s_mean_ep2_end"] / opt["steady_epoch_s_mean_ep2_end"], 4
        )

    summary = {
        "task": "TransMorph 3D brain MRI deformable registration (IXI)",
        "repo": "https://github.com/cai114514/Faster-TransMorph",
        "judged_commit": "dc02661",
        "upstream": "https://github.com/junyuchen245/TransMorph @ 6357a1d7",
        "dataset": "IXI (403 train / 58 val, 160x192x224, atlas-to-subject)",
        "epochs": args.epochs,
        "steps_per_epoch": opt["steps_per_epoch"],
        "gpu": str(args.gpu),
        "smoke": args.max_steps > 0,
        "arms": arm_results,
        "comparison": comparison,
    }
    summary_path = out_dir / "e2e_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print("\n=== TransMorph E2E Summary ===", flush=True)
    print(json.dumps(summary["comparison"], indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=["orchestrator", "train", "eval"], default="orchestrator")
    p.add_argument("--assets", default="", help="Path to transmorph assets dir (defaults to $ASSETS)")
    p.add_argument("--ixi-root", default="", help="Override path to IXI_data (defaults to $ASSETS/data/IXI_unzip/IXI_data)")
    p.add_argument("--python", default="", help="Override Python executable (defaults to $ASSETS/env/bin/python)")
    p.add_argument("--cuda-home", default=os.environ.get("CUDA_HOME", ""), help="Optional CUDA_HOME")
    p.add_argument("--gpu", default="0")
    p.add_argument("--out-dir", default=str(REPO_DIR / "runs/e2e_validation"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="0 = full epoch (403 steps)")
    p.add_argument("--max-val-samples", type=int, default=0, help="0 = full Val (58 subjects)")
    p.add_argument("--include-fp32-notf32", action="store_true", help="Also run strict IEEE FP32 (allow_tf32=False) arm")
    p.add_argument("--arm", default="")
    p.add_argument("--arm-dir", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-epochs", default="9")
    p.add_argument("--amp-bf16-only", action="store_true")
    p.add_argument("--disable-tf32", action="store_true")
    p.add_argument("--ckpt", default="")
    p.add_argument("--out-json", default="")
    args = p.parse_args()

    if args.worker == "train":
        run_train_worker(args)
    elif args.worker == "eval":
        run_eval_worker(args)
    else:
        run_orchestrator(args)


if __name__ == "__main__":
    main()
