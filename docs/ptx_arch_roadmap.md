# PTX Architecture Roadmap (`sm_75` / `sm_89` / `sm_120`)

Reference notes for architecture-specific inline PTX optimizations in `qwen4-cuda`, keeping each generation cleanly guarded by `#if __CUDA_ARCH__` so every target compiles from a single codebase with zero regression on older cards.

---

## 1. Turing (`sm_75` — RTX 2070 8 GB)

### Completed (`v13`)
* `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` with coalesced SMEM staging for `Q4_K`, `Q5_K`, `Q6_K` (all `M >= 1`) and `Q8_0` (`M > 8`).
* `prmt.b32` register-level 16-entry nonlinear LUT decode for `IQ4_XS` (`decode_iq4nl_4x`).
* `lop3.b32(..., 0xD8)` single-instruction branchless sign/mask select in `apply_iq_signs_4x` and `decode_iq4nl_4x`.
* Zero-spill (`STACK: 0`) `__shared__ ExpertGroupTask` + SMEM-staged IQ codebooks (`LDS.64`/`LDS.32`) + 64-rows/CTA typed `MoE Down` (`3.3–4.4x` speedup).
* Measured bare-metal Linux result: **117.81 tok/s** warm (`189.6 tok/s` prefill, 96/96 bit-exact), **59.14 tok/s** unseen 4-domain aggregate (`384/384` exact), `MoE-Hit` down to **9.86 ms/step**.

### Deferred Turing Ideas (Revisit Later)
* **Cache-streaming loads (`ld.global.cs`)** on one-shot routed experts so cold misses do not thrash Turing's 64 KB L1 cache.
* **Manual software prefetch** hoisting block `b + 1` loads ahead of `b` `dp4a`/`mma` instructions in `IQ2`/`IQ3`/`Q8_0` inner loops.
* **`Attn+HC` (`11.41 ms/step` — now #1 bucket on RTX 2070):**
  * Profile breakdown between Gated DeltaNet (`gdn_recurrent_step`, 30 layers), `qkvz` (`Q8_0`), `ssm_out` (`Q6_K`), and Hyper-Connection `hc_lo`/`hc_up`.
  * Register-interleaved `gdn_recurrent_step` with vectorized `float4` state loads/stores and fused `gdn_prep_qk_bg` + `gdn_conv1d_silu`.
  * Evaluate `Q8_0` 2-pass vs `IMMA` tuning at `M = 4..6` with uniform accumulation order.

---

## 2. Ampere / Ada Lovelace (`sm_80` / `sm_86` / `sm_89` — RTX 4070 12 GB)

Baseline (`v13` Turing PTX compiled with `-arch=sm_89`, RTX 4070 12 GB, PCIe 4.0 x16):
* `UD-IQ2_XS`: **251.99 tok/s** warm (`497.3 tok/s` prefill, 100% hit), **168.12 tok/s** unseen 4-domain (`384/384` exact).
* `UD-IQ4_XS` (4-bit): **160.17 tok/s** warm hybrid / **151.43 tok/s** warm streaming, **92.80 tok/s** unseen (`384/384` exact).

### Completed `sm_80+` PTX Upgrades (`v14`, Verified on RTX 4070 `sm_89`)
1. **Wider INT8 Tensor Cores (`mma.sync.aligned.m16n8k32` / `m16n8k16`):**
   * Split-half `m16n8k32` (`Q4_K`, `Q5_K`), split-half `m16n8k16` (`Q6_K`), and 1-warp-per-16-row `LDG.64` `m16n8k32` (`Q8_0` prefill) verified in SASS (`12x IMMA.16832`, `8x IMMA.16816`).
   * Measured RTX 4070 kernel speedups vs `v13`: `Q4_K` `6144x2048` `18.23 -> 13.98 us` (**1.30x**, 506 GB/s = 100% GDDR6X peak), `Q5_K` `4096x2048` `13.79 -> 11.40 us` (**1.21x**, 506 GB/s), `Q6_K` `2048x4096` `24.73 -> 22.89 us` (**1.08x**), `Q6_K` `LMHead` `921.05 -> 900.86 us` (91% GDDR6X peak), `Q8_0` `12288x2048` M=16 `91.86 -> 66.32 us` (**1.38x**, 806 GB/s L2).
2. **Async 2-Stage Shared-Memory Pipelining (`cp.async.cg.shared.global`):**
   * Verified `24x LDGSTS.E.BYPASS.128` in `Q4_K` and `Q5_K`.
3. **L2 Cache Streaming Hints (`ld.global.nc.L1::evict_first.L2::256B`):**
   * Verified `2,768x LDG.E.EF.LTC256B` across routed MoE kernels and `Q6_K`.
4. **Hardware Warp Reductions (`redux.sync.add.s32` / `max.u32` / `max.s32`):**
   * Single-instruction integer warp sum (`REDUX.SUM.S32`) and IEEE-754 order-preserving FP32 max (`REDUX.MAX` / `REDUX.MAX.S32`) replacing 5-step shuffle trees across all Q8 quantizers, INT8 GQA, and routers.
5. **End-to-End RTX 4070 Result (`v14` vs `v13` on identical hardware):**
   * `M=1` warm decode: `95.28 -> 98.81 tok/s` (+3.7%); prefill: `471.6 -> 497.5 tok/s` (+5.5%); pure-GPU speculative step latency: `16.81 -> 16.09 ms/step` (+4.5%).

---

## 3. Blackwell (`sm_100` / `sm_120` — RTX 5070 12 GB / RTX 5090 32 GB)

Consumer Blackwell (`sm_120`, RTX 50-series) adds GDDR7 (`672–1,792 GB/s`), PCIe 5.0 x16 (`~50–60 GB/s`), and PTX 8.8 (`CUDA 12.9+`) 256-bit global loads/stores on top of `sm_80+`:

### Completed `sm_120` PTX Upgrades (`v15`, Verified on RTX 5070 12 GB + PCIe 5.0 x16)
1. **Direct-Register 256-Bit Global Loads & Stores (`ld.global.nc.v8.f32` / `st.global.v8.f32` — `LDG.E.256` / `STG.E.256`, PTX 8.8):**
   * Deployed directly in register-resident 8-float/thread kernels (`attn_gqa_gated_i8_kernel` and `moe_reduce_shexp_kernel`), verified in SASS (`12x LDG.E.ENL2.256.CONSTANT`, `2x STG.E.ENL2.256`).
   * *Empirical finding:* Staging `LDG.256` through extra SMEM (`LDG.256 -> STS.128 -> __syncwarp -> LDS`) in `Q8_0` (`21.95 vs 18.28 us`) and `MoE Q4_K Down` (`30.63 vs 22.14 us`) was slower than direct L2/GDDR7 streaming because SMEM bounce overhead outweighed load-instruction savings; kept `LDG.256`/`STG.256` strictly on zero-SMEM direct-register paths.
2. **Hardware FP32 Warp Max on Consumer `sm_120` (`REDUX.MAX`):**
   * Verified via `ptxas 12.9` that `redux.sync.max.f32` is datacenter-only (`sm_100a`) and rejected on consumer `sm_120`/`sm_120a`. Replaced with IEEE-754 bit-exact `redux.sync.max.u32` (sign-bit cleared for `fabsf`) and signed-int bijection `redux.sync.max.s32`, emitting `86x REDUX.MAX` + `4x REDUX.MAX.S32` + `89x REDUX.SUM.S32` natively on both `sm_89` and `sm_120`.
3. **Spill-Free `Q5_K` Tuning on `sm_120`:**
   * Adjusted `__launch_bounds__(256, 2)` on `sm_100+` for `matmul_q5_K_imma_kernel`, improving `4096x2048` `M=8` from `9.98 -> 9.44 us` (+5.7%).
4. **Measured RTX 5070 12 GB Results (`sm_120`, GDDR7 672 GB/s, PCIe 5.0 x16 @ 50.1 GB/s, 108/108 PASS):**
   * Pure GPU kernels: `Q8_0` `12288x2048` M=1 `18.35 us` (1,455 GB/s L2), `Q4_K` `6144x2048` M=8 `9.66 us` (733 GB/s), `Q5_K` `4096x2048` M=8 `9.44 us`, `Q6_K` `LMHead` `676.02 us` (617 GB/s = 92% GDDR7 peak).
   * Per-step profile: `Attn+HC 6.06 ms`, `Route 1.67 ms`, `MoE-Hit 3.58 ms`, `LMHead 0.80 ms`, `DFlash2 2.25 ms` (`T0 = 12.1 ms` unprofiled).
   * `UD-IQ2_XS` (2-bit): **213.90–215.63 tok/s** warm (`96/96` exact), **98.11 tok/s** completely cold (5.93 GiB disk+PCIe), **184.27 tok/s** unseen 4-domain aggregate (`CASD` winner, peaking at **235.20 tok/s** GWAS, `384/384` exact).
   * `UD-IQ4_XS` (4-bit, 50.8% VRAM): **183.21–187.15 tok/s** warm `CASD` (`96/96` exact), **67.31 tok/s** cold, **121.93 tok/s** unseen 4-domain aggregate (streaming 49 GiB over PCIe 5.0 x16, peaking at **143.60 tok/s** OCP, `384/384` exact).

### Completed `v16` Zero-Sync, Occupancy & Vectorization Upgrades (Verified on RTX 5070 12 GB & RTX 5090 32 GB)
1. **Full-Trunk 1-Graph Zero-Sync Fast Path + GPU-First Overlapping MoE Hits:**
   * Live 40 KB GPU mirror of `gpu_slot_of_` updated stream-ordered via `apply_slot_table_updates_gpu`, paired with a zero-stack (`0 B` stack, `512 B` SMEM, 32 regs) warp `moe_build_vram_groups_gpu_kernel`.
   * When warm (`0` misses on prior step), executes all 40 layers + LM head in 1 `cudaGraphLaunch` with 0 per-layer CPU-GPU syncs; aborts cleanly and restores recurrent snapshots on any miss (100% lossless).
   * In streaming mode, launches `shexp + VRAM-hit MoE` inside a per-layer CUDA Graph before CPU syncs on router output, overlapping `plan_batch` and PCIe DMA behind GPU compute (lifting even WSL2 RTX 2070 `UD-IQ2_XS` warm decode from `73.51 -> 81.83 tok/s`).
2. **Eliminated 4 Hidden Pure-GPU Bottlenecks Exposed on 672–1,792 GB/s GDDR7:**
   * **Vectorized Split-K FP matmul (`float4`/`uint4`):** `shexp_sc` (`F32 1x2048` x40) dropped from `1.30 ms` to `<0.10 ms`, `router` (`F32 256x2048` x40) from `1.19 ms` to `~0.16 ms`, `qsa_idx_k` (`BF16 128x2048` x10) from `0.28 ms` to `~0.03 ms`.
   * **32-lane warp-parallel `moe_router_topk_kernel`:** Replaced serial lane-0 `8x256` scan with register-resident warp butterfly top-K (`0.56 -> ~0.10 ms`, exact lowest-ID tie-breaking).
   * **2-stage 64-CTA `float4` `argmax_f32`:** `133 -> ~7 us` over `V = 248,320`.
   * **`Q6_K`/`Q4_K`/`Q5_K` SM occupancy tuning:** Switched `Q6_K` `N < 16384` across all `M = 1..8` from 32-row IMMA to 8-row `coop4` (`qsa_kv`: `3.43–3.62x`, `gdn_out`/`qsa_o`: `1.84–1.88x`, `qsa_q`: `1.34x`) while keeping bit-exact parity (`96/96` & `384/384`), and gated `Q4_K`/`Q5_K` IMMA at `N >= 1024` for DFlash2 small-`N` layers.
3. **Measured `v16` Results (120/120 unit tests PASS, `96/96` warm & `384/384` unseen exact):**
   * **RTX 5070 12 GB (same host as `v15`):** `UD-IQ2_XS` warm `M=1` `98.30 -> 137.05 tok/s` (+39%), warm speculative `213.90 -> 323.92 tok/s` (+51%, prefill `665.7 tok/s`), unseen 4-domain `184.27 -> 225.34 tok/s` (`292.48` GWAS); `UD-IQ4_XS` warm `M=1` `115.20 tok/s`, warm speculative `183.21 -> 226.12 tok/s`, unseen 4-domain `121.93 -> 141.56 tok/s` (`195.76` OCP).
   * **RTX 5090 32 GB (100% VRAM residency, 10,240/10,240 experts, GDDR7 1,792 GB/s):** `UD-IQ2_XS` warm `M=1` **210.72 tok/s**, warm speculative **528.89 tok/s** (`1,122.0 tok/s` prefill), unseen 4-domain **342.41 tok/s** (`459.58` GWAS); `UD-IQ4_XS` warm `M=1` **197.07 tok/s**, warm speculative **419.92 tok/s** (`1,032.8 tok/s` prefill), unseen 4-domain **293.84 tok/s** (`355.59` OCP).

### Future Blackwell Ideas
* **170-SM Split-K for RTX 5090 `M=1` MoE & medium-`N` dense layers:** On 170 SMs, `M=1` `MoE GateUp` launches 128 CTAs (`< 170` SMs); Split-K or finer output tiling would push `M=1` beyond 250 tok/s on RTX 5090.
* **Kernel fusion across serial graph nodes:** Fusing tiny elementwise/norm kernels (`hc_split_scale_silu_q8`, `hc_pre_gated_q8`, `silu_mul_q8`) would reduce ~1,000 serial graph nodes per step on high-bandwidth GPUs.
* **TMA Bulk Async Copy (`cp.async.bulk.shared::cluster.global` + `mbarrier`)** and **Native `NVFP4`/`MXFP4` Tensor Cores** (`mma.sync...kind::mxf4nvf4.block_scale`, requiring FP4-quantized weights).
