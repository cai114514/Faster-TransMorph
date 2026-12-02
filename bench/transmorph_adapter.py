"""numerics adapter for TransMorph 3D brain MRI registration on IXI (160x192x224).

Loads the candidate tree's `IXI/TransMorph` package (`models.TransMorph`, `losses.NCC_vxm`,
`losses.Grad3d`, `data.datasets.IXIBrainDataset`, `train_TransMorph.adjust_learning_rate`),
pre-draws deterministic real IXI brain MRI pairs under an isolated RNG stream, and executes
the exact upstream training step (model forward -> NCC_vxm + Grad3d L2 -> backward -> Adam amsgrad).
"""

import collections
import collections.abc
import glob
import hashlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from numerics.adapter import Adapter, Objects

# Python 3.11 compatibility shim for upstream IXI/TransMorph/data/trans.py:30 (`collections.Sequence`)
if not hasattr(collections, "Sequence"):
    collections.Sequence = collections.abc.Sequence
if not hasattr(collections, "Iterable"):
    collections.Iterable = collections.abc.Iterable

WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_checkpoint_wrapped_module.")


def _strip_wrappers(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
    return model


def _digest_tensor(t: torch.Tensor) -> bytes:
    arr = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(arr)).digest()


def _digest_batch(x: torch.Tensor, y: torch.Tensor) -> str:
    h = hashlib.sha256()
    for tag, t in ((b"x", x), (b"y", y)):
        h.update(tag)
        h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
        h.update(_digest_tensor(t))
    return h.hexdigest()[:16]


def _save_rng_state():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
    )


def _restore_rng_state(state):
    py_s, np_s, th_s, cu_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.set_rng_state(th_s)
    if cu_s is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cu_s)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TransMorphAdapter(Adapter):
    name = "transmorph_ixi_3d_registration"

    def __init__(
        self,
        repo,
        ixi_root="",
        model_variant="TransMorph",
        lr=1e-4,
        max_epochs=500,
        loss_weights=(1.0, 1.0),
        scratch="/tmp",
        variant=None,
        losses_only=False,
    ):
        self.repo = Path(repo).resolve()
        self.ixi_root = Path(ixi_root).resolve()
        self.model_variant = str(model_variant)
        self.lr = float(lr)
        self.max_epochs = int(max_epochs)
        self.loss_weights = [float(w) for w in loss_weights]
        self.scratch = Path(scratch)
        if variant not in (None, "tf32_on", "cudnn_bench", "compile_on", "lr102"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.losses_only = bool(losses_only)

        self.case = {}
        self.model = None
        self.optimizer = None
        self.criterions = None
        self.adjust_lr_fn = None
        self.current_epoch = 0
        self._batches = []
        self._batch_digests = []
        self._last_batch_digest = ""
        self._init_params = None
        self._prev_params = None
        self._last_grad_norm = 0.0
        self._grad_hook_handle = None
        self._last_loss_ncc = 0.0
        self._last_loss_reg = 0.0

    def configure(self, case):
        self.case = dict(case or {})

    def _cleanup_prev(self):
        if self._grad_hook_handle is not None:
            try:
                self._grad_hook_handle.remove()
            except Exception:
                pass
            self._grad_hook_handle = None
        self.model = None
        self.optimizer = None

    def build(self, seed, golden=False):
        self._cleanup_prev()
        if golden:
            raise NotImplementedError("fp64 golden mode is not used for TransMorph 3D")

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if torch.are_deterministic_algorithms_enabled():
            # 3D grid_sample backward uses atomicAdd in CUDA; warn_only=True allows execution
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if self.variant == "tf32_on":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        elif self.variant == "cudnn_bench":
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = True

        ixi_pkg = str(self.repo / "IXI" / "TransMorph")
        if ixi_pkg not in sys.path:
            sys.path.insert(0, ixi_pkg)

        import losses as tm_losses
        import models.TransMorph as tm_mod
        from data import datasets as tm_datasets, trans as tm_trans
        from train_TransMorph import adjust_learning_rate

        self.adjust_lr_fn = adjust_learning_rate
        self.current_epoch = int(self.case.get("start_epoch", 0))
        self.max_epochs = int(self.case.get("max_epochs", self.max_epochs))

        _seed_all(seed)
        cfg = tm_mod.CONFIGS[self.model_variant]
        model = tm_mod.TransMorph(cfg).cuda()
        if self.variant == "compile_on":
            model = torch.compile(model)
        self.model = model
        self.criterions = [tm_losses.NCC_vxm(), tm_losses.Grad3d(penalty="l2")]
        eff_lr = self.lr * (1.02 if self.variant == "lr102" else 1.0)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=eff_lr, weight_decay=0, amsgrad=True)
        self.adjust_lr_fn(self.optimizer, self.current_epoch, self.max_epochs, eff_lr)

        # Pre-draw deterministic real IXI brain MRI pairs under an isolated RNG state
        saved_rng = _save_rng_state()
        prev_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            _seed_all(seed * 100003 + 17)
            train_files = sorted(glob.glob(str(self.ixi_root / "Train" / "*.pkl")))
            atlas_path = str(self.ixi_root / "atlas.pkl")
            train_composed = transforms.Compose([
                tm_trans.RandomFlip(0),
                tm_trans.NumpyType((np.float32, np.float32)),
            ])
            ds = tm_datasets.IXIBrainDataset(train_files, atlas_path, transforms=train_composed)
            num_steps = int(self.case.get("steps", 2))
            order = list(range(len(ds)))
            random.shuffle(order)
            self._batches = []
            self._batch_digests = []
            for s in range(num_steps):
                x_np, y_np = ds[order[s % len(order)]]
                x_t = torch.from_numpy(np.ascontiguousarray(x_np)).unsqueeze(0).clone()
                y_t = torch.from_numpy(np.ascontiguousarray(y_np)).unsqueeze(0).clone()
                self._batches.append((x_t, y_t))
                self._batch_digests.append(_digest_batch(x_t, y_t))
        finally:
            torch.set_num_threads(prev_threads)
            _restore_rng_state(saved_rng)

        self.model.train()

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            self._init_params = [p.detach().float().clone() for p in raw_net.parameters()]
            self._prev_params = [p.detach().float().clone() for p in raw_net.parameters()]

            def _pre_opt_hook(opt, *_):
                sq = torch.zeros((), dtype=torch.float64, device="cuda")
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            gn = p.grad.detach().double()
                            sq = sq + (gn * gn).sum()
                self._last_grad_norm = float(torch.sqrt(sq).cpu())

            self._grad_hook_handle = self.optimizer.register_step_pre_hook(_pre_opt_hook)

    def objects(self):
        raw_net = _unwrap_model(self.model)
        return Objects(
            models={"network": raw_net},
            optimizers={"adam": self.optimizer},
            sync={"network": "replicated"},
            capture_outputs=(),
            count_forwards=False,
        )

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        epoch_every = int(self.case.get("epoch_every", 0) or 0)
        if epoch_every > 0 and step > 0 and step % epoch_every == 0:
            self.current_epoch += 1
        eff_lr = self.lr * (1.02 if self.variant == "lr102" else 1.0)
        self.adjust_lr_fn(self.optimizer, self.current_epoch, self.max_epochs, eff_lr)

    def batch(self, step, rank):
        self._last_batch_digest = self._batch_digests[step]
        return self._batches[step]

    def step(self, step, batch):
        self._last_grad_norm = 0.0
        self.model.train()
        x, y = batch
        x = x.cuda(non_blocking=True)
        y = y.cuda(non_blocking=True)
        x_in = torch.cat((x, y), dim=1)
        output = self.model(x_in)
        loss = 0
        loss_vals = []
        for n, loss_function in enumerate(self.criterions):
            curr_loss = loss_function(output[n], y) * self.loss_weights[n]
            loss_vals.append(curr_loss)
            loss = loss + curr_loss
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self._last_loss_ncc = float(loss_vals[0].detach().cpu())
        self._last_loss_reg = float(loss_vals[1].detach().cpu())
        res = {"loss": loss.detach()}

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            step_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            shift_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            max_step = torch.zeros((), dtype=torch.float64, device="cuda")
            abs_deltas = []
            new_prev = []
            for p, prev_p, init_p in zip(raw_net.parameters(), self._prev_params, self._init_params):
                cur = p.detach().float()
                d_step = (cur - prev_p).double()
                d_init = (cur - init_p).double()
                step_sq = step_sq + (d_step * d_step).sum()
                shift_sq = shift_sq + (d_init * d_init).sum()
                if d_step.numel() > 0:
                    ad = d_step.abs()
                    m_cur = ad.max()
                    max_step = torch.maximum(max_step, m_cur)
                    abs_deltas.append(ad)
                new_prev.append(cur.clone())
            self._prev_params = new_prev
            def _tail_mean(frac: float) -> float:
                th = max_step * frac
                s_v = torch.zeros((), dtype=torch.float64, device="cuda")
                c_v = torch.zeros((), dtype=torch.int64, device="cuda")
                for ad in abs_deltas:
                    m = ad >= th
                    if m.any():
                        s_v = s_v + ad[m].sum()
                        c_v = c_v + m.sum()
                return float((s_v / c_v.clamp_min(1).double()).cpu())

            step_delta_val = float(torch.sqrt(step_sq).cpu())
            shift_val = float(torch.sqrt(shift_sq).cpu())
            max_step_val = float(max_step.cpu())
            res["grad_norm"] = torch.tensor(self._last_grad_norm, dtype=torch.float64)
            res["step_delta_norm"] = torch.tensor(step_delta_val, dtype=torch.float64)
            res["param_shift"] = torch.tensor(shift_val, dtype=torch.float64)
            res["eff_lr_ratio"] = torch.tensor(step_delta_val / max(self._last_grad_norm, 1e-12), dtype=torch.float64)
            res["max_step_delta"] = torch.tensor(max_step_val, dtype=torch.float64)
            res["step_delta_top99"] = torch.tensor(_tail_mean(0.99), dtype=torch.float64)
            res["step_delta_top995"] = torch.tensor(_tail_mean(0.995), dtype=torch.float64)
            res["step_delta_top998"] = torch.tensor(_tail_mean(0.998), dtype=torch.float64)
            res["step_delta_top999"] = torch.tensor(_tail_mean(0.999), dtype=torch.float64)
        return res

    def invariants(self):
        return {
            "batch_digest": self._last_batch_digest,
            "current_epoch": int(self.current_epoch),
            "batch_size": 1,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "loss_weights": list(self.loss_weights),
        }

    def canonical(self, kind, name, tensor):
        clean = _strip_wrappers(name)
        return {clean: tensor.detach().contiguous()}
