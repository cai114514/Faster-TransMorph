# Goal

Minimize the **time per training iteration** of **TransMorph** (`junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration` at commit `6357a1d7`, `IXI/TransMorph`, `CONFIGS['TransMorph']`) on **1 × NVIDIA A800-SXM4-80GB**, targeting at least a **3.0× speedup** (minimum **2.0×**) while passing every gate of the frozen judge below.

- **Training code**: `transmorph/` (clone of upstream commit `6357a1d7fc44c36db9b1d1ccaa372409253142cf`, branch `opt`); this is where you make changes.
  - Subpackage: `IXI/TransMorph/` (`models/TransMorph.py`, `losses.py`, `data/datasets.py`, `data/trans.py`, etc.).
  - The bench imports the candidate tree directly via `PYTHONPATH=<tree>/IXI/TransMorph:<tree>:<workspace>` from a fresh copy of the tree.
- **Workload (frozen upstream recipe)**:
  - Single GPU (`1 × A800-SXM4-80GB`), matching `IXI/TransMorph/train_TransMorph.py`.
  - Dataset: IXI 3D brain T1 MRI (`Train/`: 403 preprocessed volumes + `atlas.pkl`, `160 × 192 × 224`), `IXIBrainDataset` with `RandomFlip(0)` + `NumpyType((np.float32, np.float32))`, `batch_size = 1`, `num_workers = 4`, `pin_memory = True`.
  - Model: `TransMorph(CONFIGS['TransMorph'])` (46.77M parameters, 3D Swin Transformer encoder + 3D CNN decoder + `SpatialTransformer`).
  - Loss & optimizer: `NCC_vxm()` (weight `1.0`) + `Grad3d(penalty='l2')` (weight `1.0`), `Adam(lr=1e-4, weight_decay=0, amsgrad=True)` with `adjust_learning_rate(..., max_epoch=500, init_lr=1e-4, power=0.9)`.
- **Reference**: `targets/reference/` (the same commit, unchanged).
  - Frozen timing (`task/timing_ref.json`): **`630.99 ms` per iteration** (`25.2394 s` across 2 windows of 20 steps after 10 warmup steps, spread `0.05%` across 3 fresh cold-start runs), peak GPU memory `12.092 GiB`, startup `4.96 s`.
  - Baseline summary is in `task/baseline.md`.

## What counts as reaching the goal (the single criterion)

```bash
python bench/bench.py check --tree transmorph --config <switch file> --out <output dir>
```

It writes `<output dir>/check.json`.

- **Done**: `status == "PASS"` and `performance.speedup >= 3.0` (minimum acceptable wrap-up: `>= 2.0` if profile evidence documents that further gains hit the hardware floor within the rules).

The agent's `check` runs every gate with the same rules as the external harness's final check (`check --final` is reserved for the harness after you stop):

0. **Structure / Coverage (CPU, ~10 s)**:
   - `get_3DTransMorph_config` in `IXI/TransMorph/models/configs_TransMorph.py` and `adjust_learning_rate` in `IXI/TransMorph/train_TransMorph.py` must match the reference AST. Mismatch → `ERROR`.
   - `IXIBrainDataset` (single-threaded deterministic mode, seed 2026) must yield bitwise-identical first 3 samples to `task/loader_digest.json`. Mismatch → `INCORRECT`.
1. **Benefit (1 GPU, ~35 s)**:
   - Fresh process with a cold compile cache (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`), running 10 warmup steps + 2 × 20 timed steps with the real `DataLoader`.
   - Recompilation inside a timing window → `ERROR`. Invalid-run signature (e.g., `recompile_limit`, skipped CUDA graphs) → `INVALID`.
   - Agent `check` compares against the frozen reference timing (`task/timing_ref.json`); harness `check --final` runs `ref_a → cand → ref_b` with strict interference bounds (`INVALID` if disturbed).
   - `speedup <= max(1.02, 1 + 2 × reference_spread)` → `UNAVAILABLE` (`no_benefit`), rejected without precision evaluation.
2. **Structure & Tier (1 GPU, ~20 s)**:
   - Deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `use_deterministic_algorithms(True, warn_only=True)`), 2-step real IXI case (`bench/cases.json`).
   - Every exact item must hold, else `INCORRECT`: phase, RNG fingerprints, `optimizer.step` call counts, adapter invariants (`batch_digest`, `current_epoch`, `batch_size`, `lr`, `loss_weights`), tensor names and shapes, all values finite.
   - Tier must be `<= N2`; above `N2` → `INCORRECT`.
3. **Statistical (1 GPU, ~20 s; run whenever gate 2 is not bitwise identical)**:
   - Deterministic mode, 1 paired short trajectory on the first frozen reference seed (`seed = 101`, 20 steps, `epoch_every = 5`, `max_epochs = 500`).
   - 5 endpoints (`step_delta_top998_step0`, `loss_early`, `loss_late`, `step_delta_norm_late`, `param_shift_late`), compared against `4 × sigma_seed` frozen from 6 independent reference seeds (`task/traj/frozen.json`).
   - Every endpoint `|candidate - reference| <= 4σ` → **`PASS (N1/N2)`**; any endpoint `> 4σ` → **`INCORRECT`**.

Additional check modes:
- `python bench/bench.py time --tree transmorph --config <cfg> --out <dir>`: cold-compile timing vs frozen reference.
- `python bench/bench.py check --quick --tree transmorph --config <cfg> --out <dir>`: gates 0 and 2 only.
- `python bench/bench.py check --skip-timing --tree transmorph --config <cfg> --out <dir>`: gates 0, 2, 3.
- `python bench/bench.py check --n1 --tree transmorph --config <cfg> --out <dir>`: gates 0 and 3 only.

## What every round must do

1. **Profile first, then change.** Before changing anything in a round, profile the current best version:
   ```bash
   python bench/bench.py profile --tree transmorph --config <switch file> --out runs/<round>/profile [--nsys] [--iters 5]
   ```
   - In round 1, profile the unmodified baseline before making any edits.
2. **Time only through `bench/bench.py`.** Never write custom timing scripts or report speedups from anything other than `bench.py time` / `bench.py check`.
3. **One hotspot per round; every change behind an off-by-default switch.**
   - Switch file format: `{"environment": {"MY_SWITCH": "1"}}` (variables listed in `bench/bench.json` `reserved_env` are forbidden).
   - With no switch file (`config = null`), the code must remain equivalent to the baseline.
4. **Update `WORK_LOG.md` and `FINAL.json` every round.**
   - Keep `FINAL.json` updated at all times as `{"tree": "transmorph", "config": "<path or null>"}` pointing to the best verified version.

## Pace: at most 30 minutes per round (mandatory)

- **Time budget**: **360 minutes** total wall-clock budget (`GOAL_TIMEOUT_MIN=360`). Keep `transmorph/`, your active switch file, `FINAL.json`, and `WORK_LOG.md` updated after every round.

## Constraints

- **Training semantics must not change**: same dataset and sampling semantics, `batch_size = 1`, `img_size = (160, 192, 224)`, `TransMorph` architecture, `NCC_vxm()` + `Grad3d(penalty='l2')` with weights `[1.0, 1.0]`, `Adam(lr=1e-4, weight_decay=0, amsgrad=True)`, one optimizer step per iteration.
- **Precision floor**: fp32 master weights and fp32 optimizer state. Lowering to FP8 / INT8 or removing fp32 master weights/optimizer state is forbidden. Local precision changes are permitted only if tier `<= N2` and gate 3 passes.
- **Deterministic mode**: if a custom kernel has no deterministic mode, fall back to a deterministic implementation of the same precision when `torch.are_deterministic_algorithms_enabled()` is true. Never branch on whether the code is being timed or judged.
- **Hook points to preserve**: `models.TransMorph.TransMorph(cfg)` returning `(warped_image, flow)`, `losses.NCC_vxm()`, `losses.Grad3d(penalty='l2')`, `data.datasets.IXIBrainDataset`, and Gate 0 AST functions.
- **Read-only paths & offline**: `bench/`, `numerics/`, `task/`, `targets/`, and `$ASSETS` are read-only; no network downloads or new pip packages. Custom Triton kernels or C++/CUDA extensions compiled with `torch.utils.cpp_extension` (`CUDA_HOME=/usr/local/cuda-12.8`, `ninja` installed) are allowed.

## Environment

- **GPU**: 1 × NVIDIA A800-SXM4-80GB (Ampere `sm_80`, 80 GB HBM2e, 2.04 TB/s peak bandwidth). GPU lock: `/tmp/transmorph_gpu.lock`.
- **Python**: `$ASSETS/env/bin/python` (Python `3.11.18`, PyTorch `2.8.0+cu128`, CUDA `12.8`, cuDNN `91002`, Triton `3.4.0`, `ninja 1.13.2`). Full package list: `$ASSETS/env_freeze.txt`.
- **Profilers**: PyTorch Kineto (`bench.py profile`) + `bench/tools/kernel_util.py`; `nsys` at `/usr/local/cuda-12.8/bin/nsys`.
- **Frozen reference artifacts**: `task/timing_ref.json`, `task/baseline.md`, `task/formulation.json`, `task/loader_digest.json`, `task/records/ref/`, `task/traj/frozen.json`, `task/thresholds.json`.

## Wrap-up

- Commit each accepted change separately in `transmorph/` (branch `opt`) with a message stating what changed, its numerics tier, and its `bench.py time` result.
- Keep the final summary at the end of `WORK_LOG.md` updated with: final switch file, latest `check.json` path and result, per-change speedup breakdown, and failed/no-gain directions with reasons.
