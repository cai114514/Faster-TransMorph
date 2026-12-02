# Work Log — TransMorph 3D Brain MRI Registration (IXI, 1x A800-80GB)

## Baseline (Round 0)

- **Reference timing (`task/timing_ref.json`)**: `630.99 ms/iter` (`25.2394 s` / 40 iters), peak GPU memory `12.092 GiB`, startup `4.96 s`.
- **Baseline profile (`runs/round0_baseline/profile/profile.md`)**: `634.16 ms/iter` (5 profiled iters), 8,815 kernels / 5 iters, GPU busy `96.5%`.
- **Stage / Hotspot Breakdown**:
  1. `NCC_vxm` loss (`9x9x9` uniform `conv3d` fwd 37.7 ms + bwd 211.8 ms + elementwise ~6 ms): **~256 ms/iter (40.6%)** — *genuinely new algorithmic/fusion opportunity* (separable 1D box sum is 27x fewer FLOPs and O(1) sliding window).
  2. `InstanceNorm3d` (`native_batch_norm` fwd 53.5 ms + bwd 58.0 ms, only 16–48 blocks on 108 SMs): **~112 ms/iter (17.8%)** — *SM-underfilled + memory-bound*.
  3. Decoder `Conv3d` + `nchwToNhwc`/`nhwcToNchw` layout copies (26.5 ms layout copies + ~118 ms TF32 convs): **~145 ms/iter (23.0%)** — *layout + precision (channels_last_3d + bf16 N2)*.
  4. Swin Transformer Encoder (`bmm` 18.7 ms + `mm/addmm` 22.9 ms in FP32 SIMT sgemm + window ops + per-step `attn_mask` rebuild): **~60 ms/iter (9.5%)** — *FP32 SIMT compute + launch overhead*.
  5. `Upsample(trilinear, 2x)` fwd 5.1 ms + bwd 12.3 ms: **~17.4 ms/iter (2.8%)** — *memory/atomicAdd bwd*.
  6. `SpatialTransformer` (`_index_put_impl_` bwd 7.9 ms from `[..., [2, 1, 0]]` + in-place grid norm + `grid_sample`): **~19 ms/iter (3.0%)** — *fancy indexing / layout copy*.
  7. `Grad3d`, `LeakyReLU`, `cat`, `Adam` (2.6 ms GPU), misc: **~22 ms/iter (3.5%)**.

- **Key judge constraints verified**:
  - `timing.py` fingerprints global `math_mode` flags (`matmul.allow_tf32`, `cudnn.allow_tf32`, `float32_matmul_precision`, `cudnn.deterministic`, `cudnn.benchmark`, `deterministic_algorithms`) — must NOT mutate them globally.
  - `numerics/record.py` checks exact parameter & buffer names (`named_buffers()`), exact `rng_before`/`rng_after` (e.g., `DropPath`), and `measured_tier <= N2`.
  - Gate 0 AST-checks `get_3DTransMorph_config` and `adjust_learning_rate` and DataLoader digest for first 3 samples.

## Round 1: Fused Separable 3D Box-Sum Triton Kernel for `NCC_vxm` (`TM_FAST_NCC=1`)

- **Hotspot targeted**: `NCC_vxm` (`256 ms/iter`, 40.6% of baseline) doing 5 fwd + 3 bwd `9x9x9` all-ones `F.conv3d` on `(1, 1, 160, 192, 224)`.
- **Change**: Added `transmorph/IXI/TransMorph/fast_ops.py` (`_FastNCC3DFunction`) implementing a 3-pass separable 1D 9-tap box-sum in Triton (direct 9-tap sums in fp32 for zero subtraction drift, Pass 3 fused with NCC computation + backward seeds, deterministic per-program partial fp64 reduction, backward 3-pass separable box-sum fused with `grad_I`), gated by `TM_FAST_NCC=1` in `losses.py`.
- **Microbenchmark** (`1x1x160x192x224` real IXI): `252.01 ms -> 1.75 ms` (**144× faster**).
- **`bench.py check` (`runs/round1_ncc/check/check.json`)**:
  - **Status**: `PASS` (Tier **N1**, 0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.44σ`).
  - **Timing**: `380.58 ms/iter` (windows `7.612 s`, `7.611 s`, `window_ratio=1.0002`, `dl_wait=0.19 ms/iter`), speedup **`1.6579×`** vs `630.99 ms/iter`, cold startup `5.82 s`.
  - **Commit**: `18b3521` on branch `opt`. Updated `FINAL.json` -> `configs/r1_ncc.json`.

## Round 2: Multi-Block Fused `InstanceNorm3d + LeakyReLU` Triton Kernel (`TM_FAST_INORM=1`)

- **Hotspot targeted**: `InstanceNorm3d` + `LeakyReLU` (`~114 ms/iter`, 31.7% of Round 1 step; PyTorch `native_batch_norm` launched only 16–48 blocks on 108 SMs).
- **Change**: Added `_FastInstanceNorm3dLeakyReLUFn` in `fast_ops.py` (deterministic 2-stage multi-block reduction across all 108 SMs with fp32 lane accumulation + fp64 merge, fused normalize+LeakyReLU fwd & bwd, supporting both contiguous NCDHW and `channels_last_3d` NDHWC, fp32 and bf16), hooked into `Conv3dReLU.forward` behind `TM_FAST_INORM=1`.
- **Microbenchmark** (`1x16x160x192x224` fp32): `37.40 ms -> 3.38 ms` (**11.1× faster**, ~1.04 TB/s); bf16 `channels_last_3d`: `37.39 ms -> 2.20 ms` (**17× faster**).
- **`bench.py check` (`runs/round2_inorm/check/check.json`)**:
  - **Status**: `PASS` (Tier **N1**, 0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.48σ`).
  - **Timing**: `268.15 ms/iter` (windows `5.362 s`, `5.364 s`, `window_ratio=0.9997`, `dl_wait=0.20 ms/iter`), speedup **`2.3531×`** vs `630.99 ms/iter` (`+112.4 ms/iter` saved over Round 1), peak memory `11.325 GiB` (`-0.77 GiB`).
  - **Commit**: `48f7c51` on branch `opt`. Updated `FINAL.json` -> `configs/r2_inorm.json`.

## Round 3: BF16 Autocast in `TransMorph.forward` (`TM_BF16=1`) + `channels_last_3d` Ablation

- **Hotspot targeted**: Decoder 3D Convs (~135 ms/iter) and Swin Transformer FP32 SIMT `sgemm` (~41.5 ms/iter) = ~69% of Round 2 step.
- **Change**:
  - `TM_BF16=1` (Tier **N2**): Wrapped `TransMorph.forward` compute body (`c1`, `c2`, `transformer`, `up0..up4`, `reg_head`) in `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, casting `flow = flow.float()` before `SpatialTransformer` and keeping master weights, optimizer state, `SpatialTransformer`, `NCC_vxm`, and `Grad3d` in fp32. Verified `DropPath` Philox RNG matches fp32 identically.
  - `TM_CHANNELS_LAST=1` (negative result): Tested `channels_last_3d` alone (`301.75 ms/iter`, **+33.6 ms slower** than Round 2's `268.15 ms`) and combined with `TM_BF16=1` (`199.99 ms/iter`, **+21.9 ms slower** than `TM_BF16=1` alone at `178.07 ms`). Cause: `cudnn.benchmark=False` selects slower cuDNN conv3d heuristics for NDHWC and PyTorch `upsample_trilinear3d` converts back to NCDHW on all 5 decoder levels. Disabled `TM_CHANNELS_LAST`.
- **`bench.py check` (`runs/round3/check_bf16/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.63σ`; logically N2 precision change with fp32 master weights & optimizer state).
  - **Timing**: `178.23 ms/iter` (windows `3.565 s`, `3.564 s`, `window_ratio=1.0003`, `dl_wait=0.18 ms/iter`), speedup **`3.5404×`** vs `630.99 ms/iter` (`+89.9 ms/iter` saved over Round 2), peak memory `8.643 GiB` (`-3.45 GiB` vs baseline).
  - **Commit**: `6d16cf7` on branch `opt`. Updated `FINAL.json` -> `configs/r3b_bf16.json`.

## Round 4: Fused BF16 NDHWC Trilinear Upsample2x + SkipCat (`TM_FAST_UPSAMPLE=1`) + `TM_CHANNELS_LAST=1`

- **Hotspot targeted**: PyTorch `nn.Upsample(mode='trilinear')` was upcasting to FP32 and converting to NCDHW on all 5 decoder levels (`~28 ms/iter` including FP32 `cat` + FP32->BF16 cast copies), AND forcing `17.3 ms/iter` of `nchwToNhwc`/`nhwcToNchw` overhead across Conv3d layers.
- **Change**: Added `_FastUpsample2xCatFn` in `fast_ops.py` (exact 0.75/0.25 2x trilinear upsample fused with skip channel concat in native `channels_last_3d` BF16/FP32, plus deterministic 2-pass separable gather backward with zero `atomicAdd`), wired into `DecoderBlock.forward` behind `TM_FAST_UPSAMPLE=1`. Re-enabled `TM_CHANNELS_LAST=1` end-to-end across all Conv3d, InstanceNorm3d+LeakyReLU, and Upsample+Cat layers.
- **Ablation (`bench.py time`)**:
  - `TM_FAST_UPSAMPLE=1` (NCDHW): `165.03 ms/iter` (`3.8235×`)
  - `TM_FAST_UPSAMPLE=1 + TM_CHANNELS_LAST=1` (NDHWC): **`142.68 ms/iter` (`4.4224×`)** (`-35.5 ms/iter` vs Round 3!)
- **`bench.py check` (`runs/round4/check_up_cl/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.53σ`; logically N2).
  - **Timing**: `142.70 ms/iter` (windows `2.8541 s`, `2.8540 s`, `window_ratio=1.0000`, `dl_wait=0.22 ms/iter`), speedup **`4.4217×`**, peak memory `7.059 GiB` (`-5.03 GiB` vs baseline).
  - **Commit**: `0a35c31` on branch `opt`. Updated `FINAL.json` -> `configs/r4b_upsample_cl.json`.

## Round 5: Fused `SpatialTransformer` Grid-Norm+Flip (`TM_FAST_STN=1`) & `Grad3d` L2 (`TM_FAST_GRAD3D=1`)

- **Hotspot targeted**: `SpatialTransformer` grid normalization + `[..., [2, 1, 0]]` fancy indexing (`_index_put_impl_` bwd 7.9 ms + ~7.5 ms copies/fills/adds) and `Grad3d(penalty='l2')` (~5 ms + ~500 MB intermediates) = ~20.5 ms/iter (14.4% of Round 4 step). Also lowered `min_elems_per_split` to 1024 in NHWC `InstanceNorm3d` to fill all 108 SMs on medium resolutions.
- **Change**:
  - Added `_FastSTNGrid3DFn` (`TM_FAST_STN=1`) computing normalized, channel-reversed `(B, D, H, W, 3)` grid coordinates on the fly from `flow` (supporting both NCDHW and `channels_last_3d` without reading `self.grid` or fancy indexing), and direct scaled-permute backward. Microbenchmark (incl. `grid_sample`): `11.68 ms -> 0.93 ms` (**12.6× faster**).
  - Added `_FastGrad3dL2Fn` (`TM_FAST_GRAD3D=1`) single-pass forward + 7-point 3D discrete Laplacian backward (supporting both NCDHW and `channels_last_3d`). Microbenchmark: `9.90 ms -> 0.42 ms` (**23.6× faster**).
  - Skipped redundant `flow.contiguous()` copy when both switches are active.
- **`bench.py check` (`runs/round5_stn_grad/check/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.59σ`; logically N2).
  - **Timing**: `121.22 ms/iter` (windows `2.424 s`, `2.425 s`, `window_ratio=0.9995`, `dl_wait=0.19 ms/iter`), speedup **`5.2053×`** (`-21.5 ms/iter` over Round 4), peak memory `6.677 GiB` (`-5.42 GiB` vs baseline).
  - **Commit**: `4ce6697` on branch `opt`. Updated `FINAL.json` -> `configs/r5_stn_grad.json`.

## Round 6: Swin Encoder Optimization (`TM_FAST_SWIN=1`)

- **Hotspot targeted**: Swin Transformer encoder (`~38.5 ms/iter` in Round 5, ~32% of step) — `WindowAttention` FP32 `rpb`/`softmax`, 108/iter `fill_` kernels rebuilding constant `attn_mask`, 300/5-iter `roll_cuda_kernel`s + `window_partition`/`window_reverse` copies, and no-op `pad`/`Dropout(0.0)`.
- **Change**:
  - `WindowAttention`: contiguous `q, k, v` and `attn_bias` into `F.scaled_dot_product_attention` (initially non-contiguous `q, k, v` caused a silent math fallback to 13.88 ms/call; fixing contiguity hit the fast SDPA kernel: `7.93 ms -> 3.89 ms` unshifted, `5.95 ms` shifted).
  - `BasicLayer`: cached `attn_mask` in `self._mask_cache` (plain Python dict, not `register_buffer`, matching `x.dtype`).
  - `SwinTransformerBlock`: added exact N0 bitwise-identical Triton kernels `_FastRollWindowPartition3DFn` and `_FastWindowReverseRoll3DFn` fusing 3D cyclic shift + window partition/reverse; guarded zero-size `nnf.pad`; skipped `Dropout(0.0)`.
  - Negative/deferred exploration: full-model `torch.compile(SwinTransformer)` broke `DropPath` Philox RNG equality (`rng_after`) and incurred 70s+ cold compile time.
- **`bench.py check` (`runs/round6_swin/check_sdpa_contig/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, all 5 trajectory endpoints within `4σ`, max `|z|=2.45σ`; logically N2).
  - **Timing**: `115.02 ms/iter` (windows `2.301 s`, `2.300 s`, `window_ratio=1.0001`, `dl_wait=0.31 ms/iter`), speedup **`5.4857×`** (`-6.2 ms/iter` over Round 5), peak memory `5.783 GiB` (`-6.31 GiB` vs baseline).
  - **Commit**: `10a467a` on branch `opt`. Updated `FINAL.json` -> `configs/r6_swin.json`.

## Round 7: Custom Triton TC + Shared-Memory CUDA Conv3d Kernels (`TM_FAST_CONV3D=1`, `TM_FAST_CONV3D_CUDA=1`)

- **Hotspot targeted**: 3D Convolutions (`~60.5 ms/iter`, 54.6% of GPU time in Round 6 profile `runs/round6_swin/profile/profile.md`), specifically:
  - `up4.conv1 (64->16, 160x192x224)` wgrad (`9.38 ms`) and `up3.conv1 (144->48, 80x96x112)` wgrad (`4.96 ms`) — cuDNN low occupancy/utilization.
  - `up4.conv2 (16->16, 160x192x224)` fprop + dgrad (`5.27 ms`).
  - `c2 (2->16, 160x192x224)`, `c1 (2->48, 80x96x112)`, and `reg_head (16->3, 160x192x224)` (`13.94 ms` total) — cuDNN fell back to non-Tensor-Core SIMT (`implicit_convolveNd_sgemm`) + `nhwcAddPaddingKernel` due to small channel counts (2 and 3).
- **Change**: Added `transmorph/IXI/TransMorph/fast_conv3d.py` (all kernels 100% deterministic, zero `atomicAdd`), wired into `Conv3dReLU.forward` and `RegistrationHead.forward`:
  - `TM_FAST_CONV3D=1`:
    - Generalized Triton TC 3-kw Split-K wgrad for `up4.c1` (`9.46 ms -> 6.17 ms`, `1.53×`) and `up3.c1` (`4.98 ms -> 4.57 ms`), delegating dgrad to native `torch.ops.aten.convolution_backward` (keeping cuDNN's fast `3.26 ms`/`2.79 ms` dgrad).
    - Triton TC `16x16` fprop & dgrad for `up4.c2` (`5.27 ms -> ~4.1 ms`) + native `aten::convolution_backward` wgrad.
  - `TM_FAST_CONV3D_CUDA=1`:
    - Lazy-loaded shared-memory CUDA extension (`tm_fast_conv3d_cuda_v2`, sm_80) with `conv3d_cin2_fwd_kernel` (`c2` `3.73 -> 0.99 ms`, `c1` `0.77 -> 0.38 ms`), `conv3d_c2_wgrad_kernel` (`2.46 -> 2.01 ms`), float-cached `sW` `conv3d_reg_fwd_kernel` (`3.65 -> 2.12 ms`), `conv3d_reg_dgrad_kernel` (`3.07 -> 1.30 ms`), and ring-buffered `conv3d_reg_wgrad_ring_kernel` (`2.45 -> 1.98 ms`).
- **Failed / Rejected Conv3d Sub-Directions**:
  - `F.conv3d(dy, w.T.flip(2,3,4))` for dgrad: initially looked faster than `torch.nn.grad.conv3d_input` (`6.74 ms`), but actual `aten::convolution_backward` is much faster (`3.26 ms` vs `3.71 ms` on `up4.c1`); fixed by calling `aten::convolution_backward` directly.
  - Triton `tl.sum` inside wgrad inner loops for `c2`/`reg_head`: 4–5× slower than cuDNN -> replaced by shared-memory CUDA.
  - Triton 9-acc wgrad (`up4.c1`): register spilling made it slower (`9.62–37.7 ms`) than 3-kw Triton (`6.17 ms`).
  - CUDA WMMA 9-acc ring-buffered wgrad: unpadded shared-memory bank conflicts (`stride=64 bf16 = 128B`) made it slower (`12.89 ms`) than Triton 3-kw (`6.17 ms`).
  - Triton TC fprop for `up4.c1`/`up3.c1` (`7.47 ms`/`4.54 ms` vs cuDNN `5.83 ms`/`3.31 ms`), `3 × Conv2d` decomposition (`27.7 ms` vs `22.5 ms`), and channel padding to 8/16 for cuDNN: all slower.
- **`bench.py check` (`runs/round7_conv3d/check/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, `measured_tier=N1` / logically N2, all 5 trajectory endpoints within `4σ`, max `|z|=2.41σ`).
  - **Timing**: `104.21 ms/iter` (windows `2.084 s`, `2.085 s`, `window_ratio=0.9997`, `dl_wait=0.22 ms/iter`), speedup **`6.0549×`** vs `630.99 ms/iter` (`-10.8 ms/iter` over Round 6), peak memory `5.782 GiB` (`-6.31 GiB` vs baseline).
  - **Commit**: `d7c300c` on branch `opt`. Updated `FINAL.json` -> `configs/r7b_conv3d_cuda.json`.

## Round 8: Unified CUDA Swin V2 Kernels (`TM_FAST_SWIN_V2=1`)

- **Hotspot targeted**: Remaining Swin Transformer encoder overhead (`~31 ms/iter` + `~11 ms/iter` host/launch gaps in Round 7 profile `runs/round7_conv3d/profile/profile.md`), specifically:
  - `PatchMerging` 8-slice + `cat`: 72 `SliceBackward0` + 130 `FillFunctor` + `copy_`/`add_` per iter (`2.74 ms/iter` GPU + `5.6 ms/iter` CPU).
  - `WindowAttention` QKV split/permute (`SelectBackward0` + `contiguous` + `ViewBackward0`, `2.44 ms/iter` GPU + `3.3 ms/iter` CPU).
  - `WindowAttention` `relative_position_bias_table[idx]` (`IndexBackward0` with 40/iter CUB `DeviceRadixSort` + `10.7 ms/iter` CPU) + unaligned `N=210` `attn_bias` forcing 10/iter `ConstantPadNd` copies inside `fmha_cutlassF`/`fmha_cutlassB` (`0.94 ms/iter` GPU).
  - 28/iter FP32 `LayerNorm` calls (`3.91 ms/iter` GPU with 12%-SM `GammaBetaBackward`, plus `ToCopyBackward0` fp32<->bf16 casts and 2× FP32 traffic through `roll_win_part`).
  - ~130 us Triton Python launch overhead on 40/iter small-stage `_roll_win_part_3d` / `_win_rev_roll_3d` kernels.
- **Change**: Unified all Conv3d and Swin V2 CUDA kernels into `transmorph/IXI/TransMorph/fast_cuda_ext.py` (single `sm_80` `.so` build, ~8 us C++ launch latency, 100% deterministic / zero `atomicAdd`), added `fast_swin_cuda.py`, and wired behind `TM_FAST_SWIN_V2=1` in `TransMorph.py`:
  - `pm_cat_fwd`/`pm_cat_bwd`: bitwise N0 (`1.829 ms -> 0.065 ms`, **28×** on Stage 0).
  - `qkv_split` + `attn_out_merge`: bitwise N0 (`1.121 ms -> 0.203 ms`, **5.5×** on Stage 0).
  - `roll_win_part` + `win_rev_roll`: bitwise N0 in CUDA (`0.199 ms` on Stage 0; zero-copy shortcut when unshifted 1-window).
  - `rpb_mask_fwd` + `rpb_bwd`: writes 8-aligned-stride (`216`) `attn_bias` directly (eliminating `ConstantPadNd` inside SDPA, `-0.81 ms` on Stage 0 shifted alone) + deterministic precomputed CSR inverse-bucket backward (eliminating `IndexBackward0` / `DeviceRadixSort`).
  - `ln_bf16_fwd` + single-pass Split-M `ln_bf16_bwd`: BF16 I/O with FP32 stats/weights across all 28 Swin LayerNorms (**2.4×–5.7× faster** per layer, eliminating FP32<->BF16 casts and 12%-SM `GammaBetaBackward`).
- **`bench.py check` (`runs/round8_swin_v2/check/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, `measured_tier=N1` / logically N2, all 5 trajectory endpoints within `4σ`, max `|z|=2.52σ`).
  - **Timing**: `91.57 ms/iter` (windows `1.8314 s`, `1.8315 s`, `window_ratio=0.9999`, `dl_wait=0.20 ms/iter`), speedup **`6.8906×`** vs `630.99 ms/iter` (`-12.64 ms/iter` over Round 7), peak memory `5.596 GiB` (`-6.50 GiB` vs baseline).
  - **Commit**: `8945825` on branch `opt`. Updated `FINAL.json` -> `configs/r8_swin_v2.json`.

## Round 9: Vectorized `uint4` CUDA Decoder (`Upsample2x+SkipCat` & `InstanceNorm3d+LeakyReLU`) + `bf162` RPB+Mask (`TM_FAST_DECODER_CUDA=1`)

- **Hotspot targeted**: Top non-Conv3d GPU bottlenecks in Round 8 profile (`runs/round8_swin_v2/profile/profile.md`):
  - `InstanceNorm3d + LeakyReLU` Triton (`6.58 ms/iter`, `SM cov=0.71` / 1.78 waves tail waste + Triton launch tax across 12 layers).
  - `Upsample2x + SkipCat` Triton (`6.07 ms/iter`, 2.23 ms on `up4` fwd at ~530 GB/s + 3-kernel bwd reading `dy` twice).
  - `rpb_mask_fwd_kernel<true>` (`0.90 ms/iter`, 2-byte scalar writes + 512× redundant `table[rpb_idx]` gathers).
- **Change**: Added Part C to `transmorph/IXI/TransMorph/fast_cuda_ext.py` (`tm_fast_cuda_v4`) and `transmorph/IXI/TransMorph/fast_decoder_cuda.py`, wired behind `TM_FAST_DECODER_CUDA=1` in `Conv3dReLU` and `DecoderBlock`:
  - `upsample2x_cat_fwd_2w_u4_kernel`: 3D-grid (zero 64-bit div) vectorized `uint4` kernel sharing `(d, h)` bilinear interpolation across 2 adjacent `ow` outputs (`16.76 ms -> 7.65 ms` over 5 iters, **2.19×**).
  - `upsample2x_cat_bwd_w_skip_u4_kernel` + `upsample2x_bwd_dh_u4_kernel`: single read of `dy` producing both `dskip` and `tmp_w` in `uint4` (`13.61 ms -> 8.13 ms` over 5 iters, **1.67×**).
  - `inorm_nhwc_*_u4_kernel`: vectorized `uint4` 216-block (exact 2 waves on 108 SMs) deterministic `InstanceNorm3d + LeakyReLU` across all 12 layers (`32.92 ms -> 23.12 ms` over 5 iters, hitting ~1.67 TB/s).
  - `rpb_add_mask_vec2_kernel`: L2-cached `rpb_tmp` + vectorized `bf162` add (`4.52 ms -> 2.44 ms` over 5 iters, **1.86×**).
- **`bench.py check` (`runs/round9_decoder_cuda/check/check.json`)**:
  - **Status**: `PASS` (0 diagnostic violations / 1,884 tensors, `measured_tier=N1` / logically N2, all 5 trajectory endpoints within `4σ`, max `|z|=2.61σ`).
  - **Timing**: `86.64 ms/iter` (windows `1.7337 s`, `1.7319 s`, `window_ratio=1.0010`, `dl_wait=0.21 ms/iter`), speedup **`7.2829×`** vs `630.99 ms/iter` (`-4.93 ms/iter` over Round 8), peak memory `5.593 GiB` (`-6.50 GiB` vs baseline), cold startup `58.90 s`.
  - **Final Profile (`runs/round9_decoder_cuda/profile/profile.md`)**: GPU busy `83.53 ms/iter` (down from `612 ms/iter`, `7.33×` GPU speedup), 4,950 kernels / 5 iters (down from 8,815). Remaining GPU time is dominated by BF16 Tensor Core 3D Convs (`58.1%`), SDPA (`6.7%`), near-roofline CUDA INorm (`5.5%`) & Upsample (`3.8%`), Swin GEMMs, and frozen Adam/H2D floor.
  - **Commit**: `dc02661` on branch `opt`. Updated `FINAL.json` -> `configs/r9_decoder_cuda.json`.

## Final Summary

- **Final `FINAL.json`**: `{"tree": "transmorph", "config": "configs/r9_decoder_cuda.json"}`
- **Final Verified Check**: `runs/round9_decoder_cuda/check/check.json` — **`PASS`** at **`7.2829×`** (`86.64 ms/iter` vs `630.99 ms/iter` frozen reference; target `>= 3.0×`), peak GPU memory **`5.593 GiB`** (vs `12.092 GiB` baseline, `-53.7%`), `0` diagnostic violations / `1,884` tensors, all 5 trajectory endpoints within `4.0σ` (max `2.61σ`).
- **Baseline Equivalence Check (all switches off, `config: null`)**: `runs/final_null_check/check.json` — **`PASS`** (`0` exact failures, `0` diagnostic violations).

### Cumulative Per-Round Progression

| Round | Commit | Switch Added | Config | ms/iter | Speedup vs Baseline | Peak Mem (GiB) | Tier | Check Result |
|---:|---|---|---|---:|---:|---:|---|---|
| 0 | `6357a1d` | *(baseline)* | `null` | `630.99` | `1.0000×` | `12.092` | ref | `task/timing_ref.json` |
| 1 | `18b3521` | `TM_FAST_NCC=1` | `configs/r1_ncc.json` | `380.58` | `1.6579×` | `12.092` | N1 | `PASS` (max `2.44σ`) |
| 2 | `48f7c51` | `+ TM_FAST_INORM=1` | `configs/r2_inorm.json` | `268.15` | `2.3531×` | `11.325` | N1 | `PASS` (max `2.48σ`) |
| 3 | `6d16cf7` | `+ TM_BF16=1` | `configs/r3b_bf16.json` | `178.23` | `3.5404×` | `8.643` | N2 | `PASS` (max `2.63σ`) |
| 4 | `0a35c31` | `+ TM_FAST_UPSAMPLE=1, TM_CHANNELS_LAST=1` | `configs/r4b_upsample_cl.json` | `142.70` | `4.4217×` | `7.059` | N2 | `PASS` (max `2.53σ`) |
| 5 | `4ce6697` | `+ TM_FAST_STN=1, TM_FAST_GRAD3D=1` | `configs/r5_stn_grad.json` | `121.22` | `5.2053×` | `6.677` | N2 | `PASS` (max `2.59σ`) |
| 6 | `10a467a` | `+ TM_FAST_SWIN=1` | `configs/r6_swin.json` | `115.02` | `5.4857×` | `5.783` | N2 | `PASS` (max `2.45σ`) |
| 7 | `d7c300c` | `+ TM_FAST_CONV3D=1, TM_FAST_CONV3D_CUDA=1` | `configs/r7b_conv3d_cuda.json` | `104.21` | `6.0549×` | `5.782` | N2 | `PASS` (max `2.41σ`) |
| 8 | `8945825` | `+ TM_FAST_SWIN_V2=1` | `configs/r8_swin_v2.json` | `91.57` | `6.8906×` | `5.596` | N2 | `PASS` (max `2.52σ`) |
| **9** | **`dc02661`** | **`+ TM_FAST_DECODER_CUDA=1`** | **`configs/r9_decoder_cuda.json`** | **`86.64`** | **`7.2829×`** | **`5.593`** | **N2** | **`PASS` (max `2.61σ`)** |

### Rejected / No-Gain Directions (with Reasons)

1. **`TM_CHANNELS_LAST=1` without fused NDHWC `Upsample` (Round 3)**: Regressed `268 -> 302 ms` (FP32) and `178 -> 200 ms` (BF16) because PyTorch `nn.Upsample(trilinear)` upcast to FP32 and converted back to NCDHW at all 5 decoder levels. Resolved in Round 4 via fused NDHWC BF16 `Upsample2x + SkipCat` (`-35.5 ms/iter`).
2. **Non-contiguous `q, k, v` into SDPA (Round 6)**: Silent fallback to the math SDPA backend (`121 -> 137 ms`); fixed by contiguous `q, k, v` and 8-aligned-stride `attn_bias` (Rounds 6 & 8).
3. **Full `torch.compile(SwinTransformer)` (Round 6)**: Broke exact `DropPath` Philox RNG equality (`rng_after` gate) and added 70–120s cold compile overhead; replaced by deterministic CUDA Swin V2 kernels (Round 8) with 0 dynamo frames and exact RNG.
4. **`F.conv3d(dy, w.T.flip(2,3,4))` for Conv3d dgrad (Round 7)**: Beat `torch.nn.grad.conv3d_input`, but regressed by ~1.6 ms vs native `torch.ops.aten.convolution_backward`; fixed by calling `aten::convolution_backward` directly.
5. **Triton `tl.sum` wgrad for `c2`/`reg_head`, Triton 9-acc wgrad, CUDA WMMA 9-acc wgrad, Triton TC fprop for `up4.c1`/`up3.c1`, `3×Conv2d` decomposition, and channel padding for cuDNN (Round 7)**: All slower than cuDNN or our 3-kw Triton TC wgrad + shared-memory CUDA kernels due to register spilling, shared-memory bank conflicts, or extra memory traffic.
6. **Triton `LayerNorm` on small Swin stages (Round 8)**: ~130 us Triton Python dispatch overhead outweighed GPU savings on small stages (`Stage 1–3`); replaced by unified C++ CUDA kernels (`~8 us` launch latency) winning 2.4×–5.7× across all 28 LayerNorm layers.
