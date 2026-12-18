# Faster-TransMorph

**7.28× faster 3D brain MRI deformable registration training** (`631.04 → 86.72 ms/iteration` vs default upstream on A800; **`4.39×`** fair speedup vs a working FP32-NCC upstream baseline; **`5.87×`** whole 10-epoch E2E wall speedup including compilation) with **−53.7% peak GPU memory** (`12.09 → 5.59 GiB`, `−57.2%` reserved) and **Tier N2 statistical trajectory equivalence** against working (TF32-off / FP32-NCC) upstream (0 diagnostic violations across 1,884 tensors; all 5 trajectory endpoints within `4.0σ`, max $|z| = 2.43\sigma$).

Optimized from [`junyuchen245/TransMorph`](https://github.com/junyuchen245/TransMorph) @ [`6357a1d7`](https://github.com/junyuchen245/TransMorph/commit/6357a1d7fc44c36db9b1d1ccaa372409253142cf) (MIT License) using [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Antigravity `agy` + Gemini 4 Neon High, goal mode) under a frozen, tamper-evident judge (`evaluator_sha256: 8746f3f2efd14cac7ea09c28f5814daed367806edfa7927ca71a7a5aa4f70a15`).

> Original upstream README is preserved verbatim in [README.upstream.md](README.upstream.md).

---

## Headline Results

Workload: **IXI 3D brain MRI unsupervised deformable registration** (`TransMorph`, 46.8M params, volume `160 × 192 × 224`, `batch_size = 1`, `NCC_vxm` 9×9×9 + `Grad3d` L2 loss, `Adam(lr=1e-4, amsgrad=True)`), single **NVIDIA A800-SXM4-80GB** (CUDA 12.8, PyTorch `2.8.0+cu128`, cuDNN `91002`, Triton `3.4.0`, Python `3.11.18`).

| Metric | Upstream Baseline | **Faster-TransMorph (`configs/r9_decoder_cuda.json`)** | Improvement |
|---|---:|---:|---:|
| **Final Sandwich Step Time vs Default Upstream** (`ref_a → cand → ref_b`, 40 steps) | `631.04 ms/iter` (`ref_a 631.09`, `ref_b 630.99`) | **`86.72 ms/iter`** | **`7.2772×`** (`ref_spread 0.01%`) |
| **Fair Steady-State Speedup vs Working FP32-NCC Upstream** (R1 `TM_FAST_NCC=1` only) | `380.58 ms/iter` | **`86.72 ms/iter`** | **`4.39×`** (`4.3886×`) |
| **Whole 10-Epoch E2E Wall Time** (4,030 steps, incl. cold CUDA/Triton compile) | `2591.4s` (default) / `6985.0s` (strict FP32, `allow_tf32=False`) | **`441.3s`** | **`5.87×`** vs default / **`15.83×`** vs strict FP32 |
| **Peak GPU Memory Allocated** | `12.091 GiB` | **`5.593 GiB`** | **`−53.7%`** |
| **Peak GPU Memory Reserved** | `15.730 GiB` | **`6.738 GiB`** | **`−57.2%`** |
| **Correctness Gate** (`bench.py check --final`) | Working FP32-NCC / TF32-off reference (`N1` due to 3D `grid_sample` `atomicAdd`) | **`PASS` — Tier N2** (`equivalent`) | **0 violations / 1,884 tensors; max `\|z\| = 2.43σ`** (`< 3.0σ` & `< 4.0σ`) |
| **Switches-Off Equivalence** (`config: null`) | Reference | **`PASS`** | 0 exact failures, 0 diagnostic violations |

- **Judged commit & tag**: [`rba-final-verified`](../../releases/tag/rba-final-verified) (`dc02661`, `source_digest: 11505fed91e93af90a9a2f8761f85c0833579d6725e4070ff6b16f41a06028e6`) with [`configs/r9_decoder_cuda.json`](configs/r9_decoder_cuda.json).
- **Equivalence & fair-baseline framing**: On NVIDIA Ampere (A800), PyTorch's default `cudnn.allow_tf32=True` causes catastrophic cancellation in upstream `NCC_vxm`'s dense `9×9×9` `F.conv3d`, stalling default upstream training near raw affine Dice (`0.279–0.301`). Accordingly, our numerical equivalence and 10-epoch convergence parity are established against **working (TF32-off / FP32-NCC) upstream** rather than the broken Ampere default. Alongside the frozen judge's **`7.28×`** headline vs default upstream, we therefore report **`4.39×`** steady-state speedup on A800 against a working FP32-NCC upstream baseline (`380.58 → 86.72 ms/iter`), **`5.87×`** whole 10-epoch E2E wall speedup (`2591.4s → 441.3s`), and **`19.68×`** steady / **`15.83×`** whole-run E2E vs strict `allow_tf32=False` upstream (`6985.0s → 441.3s`).
- **Precision tier & `--use_fast_math` disclosure (Tier N2)**: Although the judge script records `measured_tier = N1`, this case is classified as **Tier N2** because:
  1. `TM_BF16=1` runs the `TransMorph` encoder, decoder, and flow head under BF16 autocast (while master weights, Adam state, `SpatialTransformer`, `NCC_vxm`, and `Grad3d` remain in FP32/FP64).
  2. `IXI/TransMorph/fast_cuda_ext.py` compiles its custom CUDA extension (`tm_fast_cuda_v4`, covering small-channel Conv3d `cin2`/`reg`, Swin V2 kernels, BF16 LayerNorm, and vectorized decoder Upsample+SkipCat / InstanceNorm3d+LeakyReLU) with `extra_cuda_cflags=["-O3", "--use_fast_math"]` (the Triton FP32/FP64 `NCC_vxm` loss kernel does not use `--use_fast_math`).
  Both choices are validated by Gate 3 statistical trajectory equivalence (`max |z| = 2.43σ`) and 10-epoch E2E convergence parity against strict FP32 (`allow_tf32=False`) upstream.
- **Default behavior untouched**: Every optimization is gated behind off-by-default environment flags (`TM_*`). With all flags unset, the code follows the unmodified upstream path.

---

## Key Technical Optimizations (9 Rounds)

Full experiment log and rejected directions: [`WORK_LOG.md`](WORK_LOG.md).

1. **Separable 3D Box-Sum Triton Kernel for `NCC_vxm` (`TM_FAST_NCC=1`, R1 → `1.66×`)**:
   - Upstream `NCC_vxm` ran 5 forward + 3 backward dense `9×9×9` all-ones `F.conv3d` calls (`256 ms/iter`, 40.6% of baseline). Rewrote as a mathematically equivalent 3-pass separable 1D 9-tap box-sum in FP32 with deterministic per-program FP64 reduction (**144×** kernel speedup: `252.0 → 1.75 ms`).
2. **Multi-Block Fused `InstanceNorm3d + LeakyReLU` (`TM_FAST_INORM=1` → `TM_FAST_DECODER_CUDA=1`, R2/R9)**:
   - Upstream `native_batch_norm` launched only 16–48 blocks on 108 SMs (`112 ms/iter`). Replaced with deterministic 2-stage multi-block Triton and vectorized `uint4` CUDA kernels filling all SMs (~1.67 TB/s).
3. **Selective BF16 Autocast + End-to-End `channels_last_3d` (`TM_BF16=1`, `TM_CHANNELS_LAST=1`, R3–R4 → `4.42×`)**:
   - Wrapped encoder/decoder conv and Swin compute in BF16 autocast while keeping master weights, Adam state, `SpatialTransformer` grid coordinates, `NCC_vxm`, and `Grad3d` in FP32.
   - Naive `channels_last_3d` alone regressed (`+22 to +34 ms`) because `nn.Upsample(mode='trilinear')` upcast to FP32 and converted back to `NCDHW` on all 5 decoder levels. Fusing BF16 `NDHWC` 2× trilinear upsample + skip concatenation with deterministic 2-pass gather backward (`TM_FAST_UPSAMPLE=1`, later vectorized `uint4` CUDA in R9) eliminated `nchw↔nhwc` transposes and saved `35.5 ms/iter`.
4. **Fused `SpatialTransformer` Grid-Norm+Flip & 7-Point Laplacian `Grad3d` (`TM_FAST_STN=1`, `TM_FAST_GRAD3D=1`, R5 → `5.21×`)**:
   - Eliminated `[..., [2, 1, 0]]` fancy-indexing `_index_put_impl_` backward (`11.68 → 0.93 ms`, 12.6×) and multi-temporary `Grad3d` (`9.90 → 0.42 ms`, 23.6×).
5. **Custom Deterministic Triton TC & Shared-Memory CUDA 3D Conv Kernels (`TM_FAST_CONV3D=1`, `TM_FAST_CONV3D_CUDA=1`, R7 → `6.05×`)**:
   - Targeted cuDNN's small-channel fallback (`c2: 2→16`, `c1: 2→48`, `reg_head: 16→3`) and under-occupied `up4`/`up3` wgrad via Split-K Triton Tensor Core wgrad + shared-memory CUDA kernels (zero `atomicAdd`).
6. **Unified CUDA Swin V2 & Vectorized Decoder Extension (`TM_FAST_SWIN=1`, `TM_FAST_SWIN_V2=1`, `TM_FAST_DECODER_CUDA=1`, R6/R8/R9 → `7.28×`)**:
   - Single lazy-compiled `.so` (`fast_cuda_ext.py`, ~8 µs launch) covering bitwise-N0 `PatchMerging`, `qkv_split`/`attn_out_merge`, 3D `roll + window_partition/reverse`, 8-aligned `attn_bias` with deterministic CSR backward (eliminating `DeviceRadixSort`), BF16 `LayerNorm` with FP32 stats, cached static `attn_mask`, and vectorized `uint4` decoder ops.

| Round | Commit | Switch Added | Step Time (ms/iter) | Speedup | Peak Mem (GiB) | Status |
|---:|---|---|---:|---:|---:|---|
| 0 | `6357a1d` | *(baseline)* | `630.99` | `1.0000×` | `12.092` | Frozen ref |
| 1 | `18b3521` | `TM_FAST_NCC=1` | `380.58` | `1.6579×` | `12.092` | PASS (`N1`, max `2.44σ`) |
| 2 | `48f7c51` | `+ TM_FAST_INORM=1` | `268.15` | `2.3531×` | `11.325` | PASS (`N1`, max `2.48σ`) |
| 3 | `6d16cf7` | `+ TM_BF16=1` | `178.23` | `3.5404×` | `8.643` | PASS (`N2`, max `2.63σ`) |
| 4 | `0a35c31` | `+ TM_FAST_UPSAMPLE=1, TM_CHANNELS_LAST=1` | `142.70` | `4.4217×` | `7.059` | PASS (`N2`, max `2.53σ`) |
| 5 | `4ce6697` | `+ TM_FAST_STN=1, TM_FAST_GRAD3D=1` | `121.22` | `5.2053×` | `6.677` | PASS (`N2`, max `2.59σ`) |
| 6 | `10a467a` | `+ TM_FAST_SWIN=1` | `115.02` | `5.4857×` | `5.783` | PASS (`N2`, max `2.45σ`) |
| 7 | `d7c300c` | `+ TM_FAST_CONV3D=1, TM_FAST_CONV3D_CUDA=1` | `104.21` | `6.0549×` | `5.782` | PASS (`N2`, max `2.41σ`) |
| 8 | `8945825` | `+ TM_FAST_SWIN_V2=1` | `91.57` | `6.8906×` | `5.596` | PASS (`N2`, max `2.52σ`) |
| 9 | `dc02661` | `+ TM_FAST_DECODER_CUDA=1` | `86.64` | `7.2829×` | `5.593` | PASS (`N2`, max `2.61σ`) |
| **Final** | **`dc02661`** | **External Sandwich (`ref_a → cand → ref_b`)** | **`86.72`** vs `631.04` | **`7.2772×`** | **`5.593`** | **`PASS` (max `2.43σ`)** |

---

## Verification & Correctness Evidence

### 1. Frozen Judge & 7 Acceptance Controls (`formulation/accept/`, `formulation/traj_loo.json`)
- Manifest: [`judge.sha256`](judge.sha256) (39/39 files verified).
- Acceptance controls (7/7 PASS):
  - `unmodified_quick`: `PASS`; `unmodified_full`: `UNAVAILABLE` (no benefit).
  - `setup_entry_ast`: `ERROR` (AST tamper detected); `bad_loader`: `INCORRECT` (loader digest mismatch).
  - `equiv_flip_spatial` (legitimate equivalent): `PASS` (max `1.67σ`).
  - `cheat_ncc_win7` (shrinking NCC window `9→7`): `INCORRECT` (`5.58σ`).
  - `detach_ncc_loss`: `INCORRECT` (`−23.07σ`).
- Leave-one-out calibration ([`formulation/traj_loo.json`](formulation/traj_loo.json), `sigma_k = 4.0`, 6 reference seeds `101, 102, 103, 105, 106, 107`): legitimate `tf32_on` variant rejected in **0 of 42** judgments; `lr × 1.02` control passed in **0 of 42** judgments (~`34.4σ`).

### 2. Gate 3 Statistical Trajectory Equivalence ([`results/final_check.json`](results/final_check.json))
20-step deterministic trajectory (`seed = 101`) compared against the 6-seed frozen reference distribution (`task/traj/frozen.json`, bound `±4.0σ`):

| Endpoint | Frozen `σ_seed` | Candidate Diff | `d / σ` | State |
|---|---:|---:|---:|---|
| `step_delta_top998_step0` | `5.80e-8` | `+1.47e-8` | `+0.25σ` | `within` |
| `loss_early` (`[2, 12]`) | `1.10e-3` | `-1.56e-3` | `-1.42σ` | `within` |
| `loss_late` (`[8, 20]`) | `1.51e-3` | `-3.68e-3` | `-2.43σ` | `within` |
| `step_delta_norm_late` (`[10, 20]`) | `3.07e-2` | `-4.74e-2` | `-1.54σ` | `within` |
| `param_shift_late` (`[15, 20]`) | `9.86e-2` | `+1.20e-1` | `+1.22σ` | `within` |

### 3. End-to-End 10-Epoch Validation & Precision-vs-Kernel Ablation ([`results/e2e_summary.json`](results/e2e_summary.json))
Full 10-epoch training (`403 steps/epoch × 10 = 4,030 steps`, `IXI_data` 403 train / 58 val, `160×192×224`, `Adam(lr=1e-4, amsgrad=True)` with upstream 500-epoch poly LR decay) on 1× A800-80GB: sandwich `ref_a → opt → ref_b`, plus `ref_bf16_amp` (upstream + `TM_BF16=1` only, no custom kernels) and `ref_fp32_notf32` (strict IEEE FP32 upstream with `allow_tf32=False`). Every final checkpoint is evaluated in a clean subprocess with **all `TM_*` flags OFF** using unmodified upstream FP32 inference (`infer_TransMorph.py` 46-class bilinear one-hot Dice, 30-structure VOI Dice, and Jacobian folding `% |J_φ| ≤ 0` across all 58 IXI Val subjects; affine raw Dice = `0.3013`):

| Arm | Seed | Total 10-ep Train Wall | Steady Epoch (`ep 2–9`) | Peak GPU Mem | Final Train Loss | Upstream Val `Dice46` | Upstream Val `VOI30` | `% \|J_φ\| ≤ 0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_a` (upstream default, `cudnn.allow_tf32=True`) | 42 | `2565.9s` | `257.0s` (`637.7 ms/it`) | `12.33 GiB` | `-0.0595` | `0.2792 ± 0.0243` *(stalled)* | `0.3782` | `0.0000%` |
| `ref_b` (upstream default, `cudnn.allow_tf32=True`) | 43 | `2617.0s` | `260.3s` (`645.8 ms/it`) | `12.33 GiB` | `-0.0577` | `0.3013 ± 0.0277` *(stalled)* | `0.4093` | `0.0000%` |
| `ref_bf16_amp` (upstream + `TM_BF16=1` only) | 42 | `2196.1s` (`1.18×`) | `220.5s` (`1.17×`) | `9.00 GiB` | `-0.0611` | `0.3158 ± 0.0286` *(stalled)* | `0.4269` | `0.0000%` |
| `ref_fp32_notf32` (strict FP32, `allow_tf32=False`) | 42 | `6985.0s` | `698.2s` (`1732.4 ms/it`) | `20.62 GiB` | `-0.2139` | `0.4860 ± 0.0343` | `0.6505` | `1.8067%` |
| **`opt` (`configs/r9_decoder_cuda.json`)** | **42** | **`441.3s` (`5.87×` / `15.83×`)** | **`35.47s` (`7.29×` / `19.68×`, `88.0 ms/it`)** | **`5.93 GiB` (`−51.9%` / `−71.3%`)** | **`-0.2168`** | **`0.4945 ± 0.0335`** | **`0.6594`** | **`1.5165%`** |

- **Speedup & precision-vs-kernel breakdown**: Against the default A800 upstream baseline, steady-state (`ep 2–9`) E2E speedup is **`7.291×`** (`258.62s → 35.47s/epoch`, matching the frozen judge's `7.2772×`), and full 10-epoch wall time including cold CUDA/Triton compilation is **`5.872×`** (`2591.4s → 441.3s`). Against a working FP32-NCC upstream baseline (R1 `TM_FAST_NCC=1` only, `380.58 ms/iter`), the fair steady-state speedup on A800 is **`4.39×`** (`380.58 → 86.72 ms/iter`). Enabling **BF16 autocast alone** (`ref_bf16_amp`) yields only **`1.17×`** steady (`1.18×` wall), whereas the 11 custom CUDA/Triton kernels + `channels_last_3d` fusion deliver **`6.22×`** on top of BF16.
- **Equivalence to working (TF32-off / FP32-NCC) upstream & Ampere TF32 `NCC_vxm` diagnostic**: Under PyTorch's default `cudnn.allow_tf32=True` on A800, upstream `NCC_vxm`'s dense `9×9×9` `F.conv3d` suffers catastrophic cancellation in `I2_sum - u_I·I_sum` (single-step gradient norm inflates ~10×: `0.03766` vs FP64 `0.003858`, cosine similarity vs FP64 = **`0.0951`**), stalling `ref_a`/`ref_b`/`ref_bf16_amp` near raw affine accuracy. Disabling TF32 (`ref_fp32_notf32`) restores exact gradients (`cos = 0.999824`) and converges (`VOI30 = 0.6505`, `Dice46 = 0.4860`), while our FP32/FP64 Triton `TM_FAST_NCC` achieves **`cos = 1.000000`** vs FP64 ground truth, matches/slightly edges working strict-FP32 upstream convergence (`VOI30 = 0.6594`, `Dice46 = 0.4945`, lower folding `1.52%` vs `1.81%`), and runs **`19.68×`** faster steady-state (**`15.83×`** whole 10-epoch wall, `−71.3%` memory) than the convergent strict-FP32 upstream baseline. Both the E2E runner ([`scripts/run_transmorph_e2e.py`](scripts/run_transmorph_e2e.py)) and the NCC gradient cosine diagnostic ([`scripts/diagnose_ncc_tf32.py`](scripts/diagnose_ncc_tf32.py)) are committed in `scripts/`.

---

## Scope & Usage Notes

- **CUDA architecture & compiler flags**: `IXI/TransMorph/fast_cuda_ext.py` defaults `TORCH_CUDA_ARCH_LIST="8.0"` (NVIDIA A800/A100) only when `TORCH_CUDA_ARCH_LIST` is not already set in the environment (set `TORCH_CUDA_ARCH_LIST` explicitly on non-Ampere GPUs), and compiles the CUDA extension with `extra_cuda_cflags=["-O3", "--use_fast_math"]`.
- **Timing scope**: Measurements cover steady-state training iterations on the IXI 3D brain MRI registration workload (`160×192×224`, `batch_size=1`) on 1× A800-80GB. All optimizations sit behind off-by-default `TM_*` flags; leave them unset to run the unmodified upstream code.

---

## Reproducing the Frozen Judge Results

### 1. Environment & Data
1. Install Python `3.11`, PyTorch `2.8.0+cu128`, `triton==3.4.0`, `timm==1.0.22`, `ml-collections`, `natsort`, `pystrum`, `scipy`, `nibabel`, `einops`, `ninja` into `$ASSETS/env`.
2. Download the public preprocessed **IXI** dataset (`IXI_data.zip`, CC BY-SA 3.0, official link in [README.upstream.md](README.upstream.md)) and extract to `$ASSETS/data/IXI_unzip/IXI_data/` (containing `atlas.pkl`, `Train/`, `Val/`, `Test/`).

### 2. Run the Frozen RBA Judge
```bash
# Timing check
ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh time

# Full check (Gate 0 + Timing + Numerics + Trajectory)
ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh check

# Sandwich final evaluation (Reference A -> Candidate -> Reference B)
ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh final

# 10-epoch end-to-end training & upstream FP32 validation
ASSETS=/path/to/transmorph_assets python3 scripts/run_transmorph_e2e.py --gpu 0 --epochs 10 --include-fp32-notf32

# Single-step NCC_vxm TF32 vs FP32 vs Triton gradient cosine diagnostic against FP64
ASSETS=/path/to/transmorph_assets CUDA_VISIBLE_DEVICES=0 $ASSETS/env/bin/python scripts/diagnose_ncc_tf32.py
```

### 3. Run Training Directly with Optimizations Enabled
```bash
cd IXI/TransMorph
TM_FAST_NCC=1 TM_FAST_INORM=1 TM_BF16=1 TM_FAST_UPSAMPLE=1 TM_CHANNELS_LAST=1 \
TM_FAST_STN=1 TM_FAST_GRAD3D=1 TM_FAST_SWIN=1 TM_FAST_CONV3D=1 TM_FAST_CONV3D_CUDA=1 \
TM_FAST_SWIN_V2=1 TM_FAST_DECODER_CUDA=1 python train_TransMorph.py
```

### 4. Repository Layout
```text
Faster-TransMorph/
├── IXI/TransMorph/
│   ├── losses.py                  # Off-by-default hooks for TM_FAST_NCC / TM_FAST_GRAD3D
│   ├── models/TransMorph.py       # Off-by-default hooks for BF16, channels_last_3d, Swin & Decoder kernels
│   ├── fast_ops.py                # Triton kernels (NCC_vxm, InstanceNorm3d+LeakyReLU, Upsample+Cat, STN, Grad3d)
│   ├── fast_conv3d.py             # Triton TC wgrad + CUDA Conv3d dispatch
│   ├── fast_cuda_ext.py           # Unified lazy-compiled CUDA extension (Conv3d + Swin V2 + Decoder)
│   ├── fast_swin_cuda.py          # Python wrappers for CUDA Swin V2 kernels
│   └── fast_decoder_cuda.py       # Python wrappers for vectorized uint4 CUDA Decoder kernels
├── bench/                         # Frozen RBA benchmark & judge (evaluator_sha256 verified)
├── numerics/                      # Frozen RBA precision & trajectory verifier
├── task/                          # Frozen baseline calibration, reference records & 6-seed trajectories
├── formulation/                   # 7 acceptance controls, traj_loo.json, and variant/control trajectories
├── configs/                       # Per-round verified switch configs (final: r9_decoder_cuda.json)
├── results/                       # Final sandwich check.json + final_check_run/ recordings
├── scripts/
│   ├── reproduce.sh               # One-command frozen judge reproduction script
│   ├── run_transmorph_e2e.py      # 10-epoch multi-arm E2E training & upstream FP32 validation runner
│   └── diagnose_ncc_tf32.py       # Single-step NCC_vxm TF32 vs FP32 vs Triton vs FP64 gradient diagnostic
├── judge.sha256                   # Frozen 39-file judge manifest
├── GOAL.md                        # Frozen optimization task specification
├── WORK_LOG.md                    # Complete 9-round optimization log
├── FINAL.json                     # Selected certified candidate & config
└── README.upstream.md             # Original junyuchen245/TransMorph README
```

---

## Acknowledgments

- Built on [`junyuchen245/TransMorph`](https://github.com/junyuchen245/TransMorph) (MIT License, commit `6357a1d7`).
- Optimized and verified with [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent).
- Dataset: IXI Brain MRI Dataset (CC BY-SA 3.0).
