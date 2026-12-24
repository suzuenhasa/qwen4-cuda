> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is an experimental, zero-Python CUDA C++17 inference engine built for hardware benchmarking and educational exploration of **Qwen 4 (`Qwen/Qwen4-35B-A3B`)** on consumer 8 GB GPUs. Always validate mission-critical outputs against official reference implementations ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) / `llama.cpp`).

# qwen4-cuda

**Zero-Python CUDA C++17 Inference Engine for Qwen 4 (`Qwen4-35B-A3B`, 57B Total Parameters) on a 2018 8 GB RTX 2070 (`sm_75`)**

`qwen4-cuda` runs the full **57B-parameter** `Qwen4-35B-A3B` flagship (35B MoE with 256 routed experts + 20.5B Engram n-gram table + built-in Layer-40 MTP speculative drafter + Hyper-Connections + 30 Gated DeltaNet layers + 10 Qwen Sparse Attention layers) in pure C++17/CUDA with **zero Python, zero PyTorch, and zero `llama.cpp` runtime dependencies** — and ships with **three selectable MoE execution engines** (`--streaming`, `--hybrid`, and `--vram-only`).

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Verified Solo RTX 2070 (8 GB, `sm_75`, PCIe 3.0 ×16) Benchmarks

Models tested from `unsloth/Qwen4-35B-A3B-GGUF` (+ shared `11.52 GB` Engram table shard + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` `161.9 MiB` VRAM, 8K context `--max-ctx 8192`):
* **`UD-IQ2_XS`** (`12.95 GB` trunk + `11.52 GB` Engram = `24.47 GB`): High-precision `Q8_0/Q6_K/Q5_K/Q4_K/F16/BF16` backbone/Attn/Router/LMHead + mixed `IQ2_XS`/`IQ2_S`/`IQ3_XXS` routed experts (**`1.02 MiB` expert slot**, `-37%` vs 4-bit — fits **`43.9%`** of all 10,240 experts in 8 GB GDDR6 on Linux!).
* **`UD-IQ4_XS`** (`20.52 GB` trunk + `11.52 GB` Engram = `32.04 GB`): Full 4-bit `IQ4_XS`/`Q4_K` routed experts (**`1.62 MiB` expert slot**).

### Native Bare-Metal Linux (`RTX 2070` 8 GB + Xeon E5-1680 v3 8C, `100%` Pinned Tier-1.5)

Zero WSL2/WDDM overhead frees `~1.0 GiB` extra GDDR6 (**`4,498 / 10,240` = `43.9%`** of `UD-IQ2_XS` or **`2,775 / 10,240`** of `UD-IQ4_XS` in Tier-1 VRAM) and unlocks **`10,240 / 10,240` (`100%`) zero-copy `12 GB/s` pinned DMA**:

| Version & Quant | Mode (96 tok, warm, un-profiled) | Quality | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe / 96 tok | Speculative Accept |
|---|---|---|---:|---:|---:|---:|---:|
| **`v11` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, 100% GPU)** | **Lossless 256-exp (`96/96` bit-exact!)** | **`136.1`** | **`89.37`** | **`95.2%`** | **2.15 GiB** | **4.13 tok/step (84.7%)** |
| **`v11` `UD-IQ2_XS`** | `--streaming --dflash` (`C=0.35`, 100% GPU) | Lossless 256-exp (`96/96` bit-exact!) | 126.7 | **82.08** | 93.8% | 2.90 GiB | 4.13 tok/step (73.5%) |
| **`v11` `UD-IQ2_XS`** | `--streaming --dflash --coexec 3` (`C=0.35`) | Lossless 256-exp | 126.2 | **71.57** | 95.3% | 1.05 GiB | 3.96 tok/step (67.6%) |
| **`v11` `UD-IQ2_XS`** | `--hybrid --dflash` (`C=0.50`, `K=5`) | Lossless 256-exp | 114.4 | **67.07** | 95.6% | **`0.20 GiB`** | 3.23 tok/step (76.1%) |
| **`v11` `UD-IQ2_XS`** | `--streaming` (**no drafter**, 100% GPU) | Lossless 256-exp | 118.9 | **51.15** | 92.1% | 3.14 GiB | — |
| **`v11` `UD-IQ2_XS`** | `--streaming --dflash` (**Cold #1**, `6,141` disk!) | Lossless 256-exp (`96/96` bit-exact!) | 23.1 | **42.51** | 78.8% | 7.61 GiB | 4.13 tok/step (73.5%) |
| `v10` `UD-IQ4_XS` | `--streaming --dflash --coexec auto` (`K=5`) | Lossless 256-exp (4-bit) | 97.1 | **50.31** | 81.7% | 6.16 GiB | 3.33 tok/step (68.6%) |
| `v10` `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | Lossless 256-exp (4-bit) | 73.6 | **47.16** | 83.7% | `0.00 GiB` | 2.64 tok/step (70.2%) |
| `v10` `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, 100% GPU) | Lossless 4-bit (`96/96` bit-exact!) | 72.9 | **41.64** | 83.1% | 12.00 GiB | 2.80 tok/step (70.8%) |
| `v10` `UD-IQ4_XS` | `--streaming` (no drafter, 100% GPU) | Lossless 256-exp (4-bit) | 67.4 | **31.75** | 79.3% | 13.30 GiB | — |

### WSL2 Linux Desktop (`RTX 2070` 8 GB + Ryzen 7 2700X, `832 MiB` WSL2 Pinned Cap)

| Version & Quant | Mode (96 tok, warm, un-profiled) | Quality | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe / 96 tok | Speculative Accept |
|---|---|---|---:|---:|---:|---:|---:|
| Dense 27B/31B Q4 | PCIe streaming ceiling | Full | ~4–6 | ~1.0–2.0 | N/A | ~1,500 GiB | — |
| `v1` `UD-IQ4_XS` | Cold (`/mnt/c` 9P) | Lossless 256-exp | 0.5 | 0.52 | 62.9% | 17.08 GiB | — |
| `v6` `UD-IQ4_XS` | `--streaming --dflash` (`C=0.35`) | Lossless 256-exp | 21.6 | 15.69 | 74.5% | 16.97 GiB | 2.91 tok/step (61.8%) |
| `v10` `UD-IQ4_XS` | `--streaming` (no drafter, 100% GPU) | Lossless 256-exp (4-bit) | 31.3 | 15.86–16.27 | 74.3% | 16.61 GiB | — |
| `v10` `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, 100% GPU) | Lossless 4-bit (`96/96` bit-exact!) | 36.5 | 21.65 | 77.8% | 15.48 GiB | 2.80 tok/step (70.8%) |
| `v10` `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=5/7`) | Lossless 256-exp (4-bit) | 67.1–68.5 | 32.98–41.67 | 77.7–80.5% | 0.05–0.08 GiB | 3.50–3.80 tok/step (74–78%) |
| **`v11` `UD-IQ4_XS`** | `--streaming` (**no drafter**, 100% GPU) | Lossless 256-exp (4-bit) | 28.3 | **19.23** (`+21.2%` vs v10) | 75.8% | 15.17 GiB | — |
| **`v11` `UD-IQ4_XS`** | **`--streaming --dflash` (`C=0.50`, 100% GPU)** | **Lossless 4-bit (`96/96` bit-exact!)** | **33.5** | **28.99** (`+33.9%` vs v10) | **79.1%** | **14.09 GiB** | **3.80 tok/step (72.9%)** |
| **`v11` `UD-IQ4_XS`** | `--hybrid --dflash` (`C=0.50`, `K=7`) | Lossless 256-exp (4-bit) | 64.8–66.8 | **34.51** | 77.5% | **`0.18 GiB`** | 2.65 tok/step (67.0%) |
| **`v11` `UD-IQ2_XS`** | `--streaming` (**no drafter**, 100% GPU) | Lossless 256-exp | 48.4 | **30.08** | 85.9% | 5.64 GiB | — |
| **`v11` `UD-IQ2_XS`** | `--hybrid --dflash` (`C=0.50`, `K=7`) | Lossless 256-exp | **`74.0`** | **50.19** | 88.9% | **`0.12 GiB`** | 4.17 tok/step (85.9%) |
| **`v11` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, 100% GPU)** | **Lossless 256-exp (`96/96` bit-exact!)** | **66.0** | **`52.14`** | **89.0%** | **4.54 GiB** | **4.13 tok/step (84.7%)** |
| `--vram-only --mtp` *(57/256 pruned)* | Legacy pruned baseline | Degraded* | 84.0 | 36.13 | 100% | 0.00 GiB | 3.00 tok/step |

> *\*Key finding:* **100% lossless all-256-expert GPU streaming (`89.37 tok/s` native Linux / `52.14 tok/s` WSL2 on `UD-IQ2_XS`, and `28.99–41.67 tok/s` on 4-bit `UD-IQ4_XS`) completely demolishes our legacy pruned `--vram-only` mode (`36.13 tok/s`)** while preserving **`96/96 (100% bit-exact)`** greedy parity against non-speculative standard decode and keeping all attention, GDN, router, Engram, and LM-head layers at high precision!

### Kernel Verification (`make test` — 82 / 82 PASSED)
* **All 10 Turing `__dp4a` Cooperative Superblock + 4-Superblock Bank-Conflict-Free `SmemBCF` / `SmemBCF_Q8` GPU Kernels** (`Q8_0`, `IQ4_XS` inline PTX `prmt.b32`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q6_K`) at `K=512` & `K=2048` (`M=1, 3, 4`): `0.21%–0.48%` relative L2 vs exact FP32 reference (`0 / 800,000` bit-exact `IQ4_NL` PTX decode; **`rel_L2 = 0.000000`** GPU MoE BCF-SMEM vs CPU AVX2 on `IQ2_XS` & `IQ3_XXS`!).
* **All 5 Inline `Q8_1` Epilogue Fused Kernels** (`hc_post_combine_rmsnorm_q8`, `hc_split_scale_silu_q8`, `hc_pre_gated_q8`, `gdn_norm_gated_q8`, `silu_mul_q8`): `max_q = 0` bit-exact vs unfused + `quantize_f32_to_q8_1`.
* **Atomic-Free Deterministic SMEM-Staged MoE `down_proj` + `moe_reduce_shexp`:** `max_abs_diff = 3.05e-05` vs atomic reference, locking in **`96/96 (100% bit-exact)`** greedy parity across `M=1` vs `M=8` speculative verification.
* **All 9 `AVX2+FMA+F16C` Single-Row & Unpack-Once Multi-Token CPU Kernels** (`IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q8_0`): **`0.00e+00`** max abs diff (`IQ4_XS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`) / `7.63e-06` (`Q4_K`) vs single-row reference.
* **FP32 / F16 / BF16 MatMul:** `0.000000` relative L2.
* **Register-Tiled Gated DeltaNet & PLE Dilated Causal Conv (`M=4` vs `4×(M=1)`):** `0.00e+00` max abs diff.
* **8-Warp Shared-KV INT8 + `__dp4a` GQA (8:1) FlashDecoding:** `0.00451` relative L2 (**`46.9 dB` SNR** vs exact FP32).

---

## Architecture & RTX 2070 (`sm_75`) Engineering Highlights

1. **v11 L1/Tex `__ldg` + Hardware `__popc` 2-bit/3-bit IQ Kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`):**
   * Stores all 5 GGML importance-quant grid tables in read-only global memory accessed via **`__ldg()` (L1/Texture cache)** instead of `__constant__` memory — eliminating 32-way constant-cache serialization on divergent warp lookups (`MoE-Hit` plunged **`39.72 → 13.87 ms`**, jumping bare-metal `UD-IQ2_XS` **`48.35 → 89.37 tok/s`**!).
   * Replaces `ksigns_iq2xs` LUT reads with a single-instruction hardware parity bit (**`idx | ((__popc(idx) & 1u) << 7)`**) and applies packed 4-byte signs with a 5-instruction carry-free branchless sequence (`(0x80808080u - g4) ^ 0x80808080u`).
   * Pairs with vectorized 3-instruction AVX2 `expand_32_signs_avx2` + unpack-once multi-token CPU kernels for `--hybrid` and `--coexec`.
2. **v11 Dense Turing `sm_75` Kernel Rewrites + Per-Layer Static `cudaGraphExec_t`:**
   * **`Q8_0` 2-lanes/block `coop16_q8_0_smem`** (`16 B/lane`, 4 `__dp4a`s accumulated in `int` per FP32 FMA via aligned `__funnelshift_r`) + **4-way Split-K `matmul_q8_0_splitk_kernel`** (`hc_down_inject` `260×8192`: `2.48 → 1.54 ms`, `117.4 GB/s`) + **32-rows/CTA SMEM `matmul_q6_K_smallk_kernel`** (`hc_up` `8192×256`: `2.37 → 1.25 ms`, `110.2 GB/s`).
   * **Per-Layer Static CUDA Graphs:** Parameterizes all 4 QSA kernels with device-side `d_pos_dev_` and captures pure-GPU `attn_router_graphs_[il]`, `shexp_graphs_[il]`, and `lm_head_graphs_`, collapsing **`~1,040` kernel launches/step into `~81` graph launches** (`Attn+HC` dropped to **`9.7–10.0 ms`** on bare-metal RTX 2070, boosting pure-GPU `UD-IQ4_XS` `+33.9%` on WSL2 with zero quality loss!).
3. **Three Selectable MoE Execution Engines (plus Adaptive Dual-Pipe `--coexec auto`):**
   * **`--streaming` (`89.37 tok/s` native Linux / `52.14 tok/s` WSL2 on `UD-IQ2_XS`; `28.99–41.64 tok/s` on `UD-IQ4_XS`, `96/96` bit-exact):** 4-Tier GPU GDDR6 Aging-LFU Hot Cache + 48 non-polluting Cold Scratch bypass slots → Tier-1.5 Pinned RAM (`100%` of all 10,240 experts on bare-metal Linux, `832 MiB` on WSL2) → Tier-2 Host RAM → NVMe `pread`.
   * **`--hybrid` (Up to `67.07 tok/s` Linux / `50.19 tok/s` WSL2 on `UD-IQ2_XS`; `47.16 tok/s` Linux / `41.67 tok/s` WSL2 on `UD-IQ4_XS`, `0.00–0.20 GiB` PCIe):** Computes cold GPU cache misses in-place across 8 physical CPU cores using **2-wave batched multi-expert, unpack-once multi-token AVX2+FMA** while the RTX 2070 executes Shared + Hit experts, with a race-free 2-pass batch planner (`plan_batch_hybrid`) and **4-way Sampled Aging-LFU** promotion.
   * **`--vram-only` (Zero-Sync All-in-VRAM Experimental Mode):** Permanently pins top calibrated experts in GDDR6 (`84.0 tok/s` prefill, `36.13 tok/s` decode).
4. **Inline PTX `prmt.b32` `IQ4_XS` + 4-Superblock Bank-Conflict-Free `SmemBCF` & `SmemBCF_Q8`:**
   * Replaces quarter-rate divergent `__constant__` `c_kvalues_iq4nl[]` LUT fetches with Turing full-rate INT32 inline PTX `prmt.b32(0x80808080)` + `IMAD(0xFF)` + `LOP3` decoding (`30 → 206–300+ GB/s`).
5. **Atomic-Free Deterministic MoE Reduction + Inline `Q8_1` Epilogue Fusions + CUDA-Graphed DFlash2:**
   * Writes each routed expert's weighted `down_proj` directly into a `512 KB` slot-indexed scratch buffer (`d_moe_part_[M][8][2048]`) and reduces deterministically in router-rank order `k = 0..7` (`96/96` bit-exact parity).
   * Captures the entire 5-layer `DFlash2DraftModel` + shared LM head + GPU Top-16 into a static **`cudaGraphExec_t`** (`161.9 MiB` VRAM) with adaptive cumulative confidence truncation (`--dflash-conf 0.50`).
   * Queries `nvidia-smi` at startup to size Tier-1 VRAM against true physical free GDDR6 (preventing silent WDDM VRAM→RAM paging on WSL2) and drops OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)`.

---

## Build & Usage

```bash
make -j8 all
make test

# Peak speed 100% GPU-only bit-exact chat (UD-IQ2_XS: 89.4 tok/s Linux / 52.1 tok/s WSL2, 96/96 parity!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --streaming --dflash-conf 0.50 --max-ctx 8192

# 4-bit UD-IQ4_XS lossless Hybrid chat (47.2 tok/s Linux / 34.5-41.7 tok/s WSL2, ~0.1 GiB PCIe!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --hybrid --dflash-conf 0.50 --max-ctx 8192

# Built-in MTP lossless chat (no extra drafter file needed)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --chat --hybrid --mtp --draft-k 3 --max-ctx 8192

# Full RTX 2070 benchmark suite (Standard vs Streaming vs CoExec vs Hybrid + Bit-Exact Parity)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --max-ctx 8192 --max-tokens 96 --bench

# OpenAI-compatible HTTP server (/v1/chat/completions)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --streaming --dflash-conf 0.50 --serve 8080
```

---

## License & Attribution

* Licensed under the **Apache License 2.0** (see [LICENSE](file:///home/suzunik/qwen4-cuda/LICENSE)), aligned with upstream **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Apache-2.0).
* DFlash2 drafter architecture & GGUF format aligned with **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (Apache-2.0) and **[gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF)** (Apache-2.0).
* GGUF quantization block specifications & `qwen4exp` graph architecture reference verified against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
