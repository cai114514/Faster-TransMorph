# Baseline — TransMorph 3D Brain MRI Registration (IXI)

- **Upstream**: `junyuchen245/TransMorph_Transformer_for_Medical_Image_Registration` @ `6357a1d7fc44c36db9b1d1ccaa372409253142cf` (`IXI/TransMorph`)
- **Hardware**: 1 × NVIDIA A800-SXM4-80GB (CUDA 12.8, PyTorch 2.8.0+cu128, cuDNN 91002)
- **Workload**: `TransMorph` (`CONFIGS['TransMorph']`, 46.77M params), input `(1, 2, 160, 192, 224)`, IXI brain T1 MRI (`Train/`: 403 volumes + `atlas.pkl`), `NCC_vxm()` + `Grad3d(penalty='l2')`, `Adam(lr=1e-4, weight_decay=0, amsgrad=True)` + `adjust_learning_rate(power=0.9)`.
- **Frozen Timing** (`task/timing_ref.json`):
  - 3 cold-start runs (10 warmup + 2 × 20 timed steps = 40 timed steps/run): `25.2337 s`, `25.2387 s`, `25.2460 s`
  - Mean: **`630.99 ms/iter`** (`25.2394 s` / 40 iters), spread **`0.05%`**, `window_ratio = 0.9998`
  - Peak GPU memory allocated: **`12.092 GiB`**, startup to first iteration: `4.96 s`
- **Reference Profile Summary** (5 steady-state iterations, GPU busy `96.5%`):
  - 8,815 kernels across 107 kernel classes (`3,057.8 ms` GPU kernel union / `3,168.0 ms` window).
  - See `bench.py profile --tree targets/reference --out <dir>` for the full `kernel_util.md` table.
- **Frozen Numerics & Trajectory**:
  - `task/records/ref/`: 2-step deterministic record (`1884` tensor checks). Note: 3D `grid_sample` backward uses CUDA `atomicAdd`, so double-recording of the unmodified reference yields `N1` (`0` exact failures, `0` violations).
  - `task/traj/frozen.json`: 6 independent reference seeds (`101, 102, 103, 105, 106, 107`, 20 steps each, `epoch_every=5`), 5 endpoints bounded at `4.0σ` (calibrated for 3D `grid_sample` atomicAdd noise + N2 friendliness: 0/42 `tf32_on` rejections, 0/42 `lr×1.02` control passes).
