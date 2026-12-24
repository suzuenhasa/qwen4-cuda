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

### Target `sm_80+` PTX Upgrades (`v14`)
1. **Wider INT8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`):**
   * 4x the MACs per instruction vs Turing's `m8n8k16`: computes **16 output rows x 8 tokens x 32 weights** (an entire `Q8_1` activation subblock) in a single MMA instruction.
   * Halves activation SMEM reads (16 rows share each 8-token activation fragment) and cuts MMA instruction count in half for `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`.
   * Because `m16n8k32` accumulates identically across `M = 1..8`, it preserves **96/96** and **384/384** bit-exact greedy parity with `M = 1`.
2. **Async 2-Stage Shared-Memory Pipelining (`cp.async.cg.shared.global` + `cp.async.commit_group` / `wait_group`):**
   * Streams weight tiles directly from DRAM/L2 into SMEM without touching the register file, overlapping block `b + 1` global fetches with Tensor Core math on block `b`.
   * Cuts register pressure on `Q6_K` and `Q5_K` and hides DRAM/L2 latency during both decode (`M = 1..8`) and prefill.
3. **L2 Cache Persistence & Streaming Hints (`L1::no_allocate`, `L2::evict_first`, `L2::256B`):**
   * Uses `ld.global.nc.L1::no_allocate.L2::evict_first` / `L2::256B` prefetch for routed MoE experts so streamed experts never evict hot dense attention/GDN/shared-expert weights from Ada's 36–72 MB L2 cache.
4. **Hardware Warp Integer Reduction (`redux.sync.add.s32` / `max.s32`):**
   * Single-instruction warp reduction on `sm_80+` where integer reductions apply.

---

## 3. Blackwell (`sm_100` / `sm_120` — RTX 5070 12 GB / RTX 5090 32 GB)

Consumer Blackwell (`sm_120`, RTX 50-series) adds GDDR7 (`672–1,792 GB/s`), PCIe 5.0 x16 (`~50–60 GB/s`), and new PTX 8.6+ instructions on top of everything in `sm_80+`:

### Target `sm_120` PTX Upgrades (`v15`)
1. **256-Bit Vectorized Global Loads (`ld.global.nc.v8.u32` — `LDG.256`):**
   * Doubles peak single-instruction global load width from 16 B (`LDG.128`) to **32 B (`LDG.256`)**, cutting load issue count in half across weight-streaming kernels (`Q8_0`, `Q4_K`, `Q5_K`, `IQ4_XS`, `MoE GateUp/Down`).
2. **Single-Instruction FP32 Warp Max/Min (`redux.sync.max.f32` / `min.f32`, PTX 8.6+):**
   * Replaces the 5-step `__shfl_xor_sync` butterfly tree inside `warp_reduce_max` (used by `quantize_f32_to_q8_1`, `rmsnorm_*_q8`, `silu_mul_q8`, `hc_pre_gated_q8`, `gdn_norm_gated_q8`, and `moe_gate_up_iq_typed_kernel`) with a single hardware instruction.
3. **TMA Bulk Async Copy (`cp.async.bulk.shared::cluster.global` + `mbarrier.arrive.expect_tx`):**
   * Single-thread hardware tile copy engine for large dense projections (`LMHead`, `qkvz`, `DFlash2`) and MoE activation/codebook staging.
4. **Native Block-Scaled 4-Bit Tensor Cores (`NVFP4` / `MXFP4`, future quant path):**
   * `mma.sync...kind::mxf4nvf4.block_scale` executes 4-bit weights with hardware block-32 scales natively without software nibble unpacking (requires `NVFP4`/`MXFP4`-quantized weights rather than GGUF `IQ` codebooks).
