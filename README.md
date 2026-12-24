> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is an experimental, zero-Python CUDA C++17 inference engine built for hardware benchmarking and educational exploration of **Qwen 4 (`Qwen/Qwen4-35B-A3B`)** on consumer 8 GB GPUs. Always validate mission-critical outputs against official reference implementations ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) / `llama.cpp`).

# qwen4-cuda

**Zero-Python CUDA C++17 Inference Engine for Qwen 4 (`Qwen4-35B-A3B`, 57B Total Parameters) on a 2018 8 GB RTX 2070 (`sm_75`)**

`qwen4-cuda` runs the full **57B-parameter** `Qwen4-35B-A3B` flagship (35B MoE with 256 routed experts + 20.5B Engram n-gram table + built-in Layer-40 MTP speculative drafter + Hyper-Connections + 30 Gated DeltaNet layers + 10 Qwen Sparse Attention layers) in pure C++17/CUDA with **zero Python, zero PyTorch, and zero `llama.cpp` runtime dependencies** — and ships with **three selectable MoE execution engines** (`--streaming`, `--hybrid`, and `--vram-only`).

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Verified Solo RTX 2070 (8 GB, `sm_75`, PCIe 3.0 ×16) Benchmarks

Model: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`: `20.52 GB` trunk+MTP + `11.52 GB` Engram table = `32.04 GB`) + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` (`161.9 MiB` VRAM), 8K context `--max-ctx 8192`.

### Native Bare-Metal Linux (`RTX 2070` 8 GB + Xeon E5-1680 v3 8C, `100%` Pinned Tier-1.5, Cold Load `6.56 s`)

Zero WSL2/WDDM overhead frees `~1.0 GiB` extra GDDR6 (**`2,775 / 10,240` = `4.40 GiB` Tier-1 VRAM**) and unlocks **`10,240 / 10,240` (`16.25 GiB`) 100% zero-copy `12 GB/s` pinned DMA**:

| Mode (96 tok, warm, un-profiled) | Quality | Prefill (tok/s) | Decode (tok/s) | GPU Cache Hit | PCIe / 96 tok | Speculative Accept |
|---|---|---:|---:|---:|---:|---:|
| **v10 `--streaming --dflash` (Cold #1, `6,185` disk!)** | **Lossless 256-exp** | **40.8** | **32.24** | **67.4%** | **21.02 GiB** | **3.06 tok/step (57.9%)** |
| **v10 `--streaming` (no drafter, 100% GPU)** | **Lossless 256-exp** | **67.4** | **31.75** | **79.3%** | **13.30 GiB** | — |
| **v10 `--streaming --dflash` (`C=0.35`, 100% GPU)** | **Lossless (`96/96` bit-exact!)** | **71.8** | **38.51** | **82.4%** | **13.65 GiB** | **3.06 tok/step (57.9%)** |
| **v10 `--streaming --dflash` (`C=0.50`, 100% GPU)** | **Lossless (`96/96` bit-exact!)** | **72.9** | **41.64** | **83.1%** | **12.00 GiB** | **2.80 tok/step (70.8%)** |
| **v10 `--hybrid --dflash` (`C=0.50`, `K=5`)** | **Lossless 256-exp** | **73.6** | **47.16** | **83.7%** | **`0.00 GiB`!** | **2.64 tok/step (70.2%)** |
| **v10 `--streaming --dflash --coexec auto` (`K=5`)** | **Lossless 256-exp** | **`97.1`** | **`50.31`** | **81.7%** | **6.16 GiB** | **3.33 tok/step (68.6%)** |

### WSL2 Linux Desktop (`RTX 2070` 8 GB + Ryzen 7 2700X, `832 MiB` WSL2 Pinned Cap, Cold Load `~7.7 s`)

| Mode (96 tok, warm, un-profiled) | Quality | Prefill (tok/s) | Decode (tok/s) | GPU Expert Cache Hit | PCIe / 96 tok | Speculative Accept |
|---|---|---:|---:|---:|---:|---:|
| Dense 27B/31B Q4 (PCIe ceiling) | Full | ~4–6 | ~1.0–2.0 | N/A | ~1,500 GiB | — |
| `qwen4-cuda` v1 Cold (`/mnt/c` 9P) | Lossless 256-exp | 0.5 | 0.52 | 62.9% | 17.08 GiB | — |
| `qwen4-cuda` v6 `--streaming --dflash` (C=0.35) | Lossless 256-exp | 21.6 | 15.69 | 74.5% | 16.97 GiB | 2.91 tok/step (61.8%) |
| `qwen4-cuda` v6 `--hybrid --dflash` (C=0.35) | Lossless 256-exp | 10.2 | 9.41 | 67.3% | 2.09 GiB | 3.78 tok/step (72.1%) |
| **v10 `--streaming` (no drafter, 100% GPU)** | **Lossless 256-exp** | **31.3** | **15.86–16.27** | **74.3%** | **16.61 GiB** | — |
| **v10 `--streaming --dflash` (`C=0.50`, 100% GPU)** | **Lossless (`96/96` bit-exact!)** | **36.5** | **21.65** | **77.8%** | **15.48 GiB** | **2.80 tok/step (70.8%)** |
| **v10 `--streaming --dflash --coexec auto` (`K=5`)** | **Lossless 256-exp** | **42.1** | **25.80** | **78.1%** | **7.20 GiB** | **2.97 tok/step (73.3%)** |
| **v10 `--hybrid --dflash` (`C=0.35` steady)** | **Lossless 256-exp** | **61.9** | **27.49–29.25** | **78.8–80.4%** | **0.20 GiB (-99%!)** | **2.69–2.80 tok/step** |
| **v10 `--hybrid --dflash` (`C=0.50`, `K=5/7`)** | **Lossless 256-exp** | **67.1–68.5** | **32.98–41.67** | **77.7–80.5%** | **0.05–0.08 GiB (-99.5%!)** | **3.50–3.80 tok/step (74–78%)** |
| `--vram-only --mtp --draft-k 3` *(57/256 pruned)* | Degraded* | 84.0 | 36.13 | 100% (GPU-only) | 0.00 GiB | 3.00 tok/step |

> *\*Honest experimental finding:* In v10, **100% lossless all-256-expert execution (`41.67 tok/s` WSL2 Hybrid / `50.31 tok/s` bare-metal Linux Dual-Pipe CoExec, `47.16 tok/s` bare-metal Hybrid with `0.00 GiB` PCIe!) decisively beats our older lossy pruned `--vram-only` mode (`36.13 tok/s`)** while preserving full Qwen 4 quality! For **100% bit-exact (`96/96`) GPU-only greedy parity** against non-speculative standard decode, use `--streaming --dflash --dflash-conf 0.50` (`41.64 tok/s` native Linux / `21.65 tok/s` WSL2).

### Kernel Verification (`make test` — 45 / 45 PASSED)
* **All 5 Turing `__dp4a` 32-Lane Cooperative Superblock + 4-Superblock Bank-Conflict-Free `SmemBCF` / `SmemBCF_Q8` GPU Kernels** (`Q8_0`, `IQ4_XS` inline PTX `prmt.b32`, `Q4_K`, `Q5_K`, `Q6_K`) at `K=512` & `K=2048` (`M=1, 3, 4`): `0.21%–0.48%` relative L2 vs exact FP32 reference (`0 / 800,000` bit-exact `IQ4_NL` PTX decode, `6.86×` faster than divergent constant-cache LUT!).
* **All 5 Inline `Q8_1` Epilogue Fused Kernels** (`hc_post_combine_rmsnorm_q8`, `hc_split_scale_silu_q8`, `hc_pre_gated_q8`, `gdn_norm_gated_q8`, `silu_mul_q8`): `max_q = 0` bit-exact vs unfused + `quantize_f32_to_q8_1`.
* **Atomic-Free Deterministic SMEM-Staged MoE `down_proj` + `moe_reduce_shexp`:** `max_abs_diff = 3.05e-05` vs atomic reference, locking in **`96/96 (100% bit-exact)`** greedy parity across `M=1` vs `M=8` speculative verification.
* **All 4 Ryzen `AVX2+FMA+F16C` (`VPSHUFB` + `vpmaddubsw`) Single-Row, 2-Row Shared-X & Unpack-Once Multi-Token CPU Kernels** (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`): `0.00e+00` (`IQ4_XS`) / `7.63e-06` (`Q4_K`) vs single-row reference, with zero per-subblock horizontal reduction stalls (`_mm256_fmadd_ps(_mm256_cvtepi32_ps)`).
* **FP32 / F16 / BF16 MatMul:** `0.000000` relative L2.
* **Register-Tiled Gated DeltaNet & PLE Dilated Causal Conv (`M=4` vs `4×(M=1)`):** `0.00e+00` max abs diff.
* **8-Warp Shared-KV INT8 + `__dp4a` GQA (8:1) FlashDecoding:** `0.00451` relative L2 (**`46.9 dB` SNR** vs exact FP32).

---

## Architecture & RTX 2070 (`sm_75`) Engineering Highlights

1. **Three Selectable MoE Execution Engines (plus Adaptive Dual-Pipe `--coexec auto`):**
   * **`--hybrid` (Fastest 100% Lossless — up to `41.67 tok/s` decode / `68.5 tok/s` prefill, `0.05–0.08 GiB` PCIe):** Computes cold GPU cache misses in-place across 8 physical CPU cores using **2-wave batched multi-expert, unpack-once multi-token AVX2+FMA** with zero per-subblock horizontal stalls and lock-free Tier-1.5/Tier-2 RAM resolution while the RTX 2070 executes Shared + Hit experts, returning only `8 KB/tok` over PCIe and promoting genuinely hot experts via **4-way Sampled Aging-LFU**.
   * **`--streaming` (`21.65 tok/s` 100% GPU-only `96/96` bit-exact, or `25.80 tok/s` with `--coexec auto`):** 4-Tier GPU GDDR6 Aging-LFU Hot Cache + 48 non-polluting Cold Scratch bypass slots → Tier-1.5 Pinned RAM (up to **100% of all 10,240 experts** on bare-metal Linux, or `832 MiB` under WSL2's 1 GiB cap) → Tier-2 Host RAM (`posix_fadvise` zero-page-cache-duplication) → NVMe `pread`. Per-expert pipelined DMA + zero-bubble split `--coexec` overlaps GPU `hit_groups` + PCIe DMA + GPU `miss_groups` with CPU AVX2.
   * **`--vram-only` (Zero-Sync All-in-VRAM Experimental Mode):** Permanently pins top calibrated experts in GDDR6 and builds grouped MoE tasks on-GPU with zero per-layer CPU sync (`84.0 tok/s` prefill, `36.13 tok/s` decode).
2. **Inline PTX `prmt.b32` `IQ4_XS` + 4-Superblock Bank-Conflict-Free `SmemBCF` & `SmemBCF_Q8`:**
   * Replaces quarter-rate divergent `__constant__` `c_kvalues_iq4nl[]` LUT fetches with Turing full-rate INT32 inline PTX `prmt.b32(0x80808080)` + `IMAD(0xFF)` + `LOP3` decoding (`30 → 206–300+ GB/s`), paired with Bank-Conflict-Free SoA shared memory across `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, and all `302` `Q8_0` tensors.
3. **Atomic-Free Deterministic MoE Reduction + Inline `Q8_1` Epilogue Fusions:**
   * Writes each routed expert's weighted `down_proj` directly into a `512 KB` slot-indexed scratch buffer (`d_moe_part_[M][8][2048]`) with SMEM-staged `inter_q8` and sums in deterministic router-rank order `k = 0..7` inside `moe_reduce_shexp` — eliminating L2 `atomicAdd` serialization AND guaranteeing `96/96` bit-exact greedy parity.
   * Fuses `Q8_1` quantization inline into `hc_post_combine_rmsnorm_q8`, `rmsnorm_grouped_q8`, `hc_split_scale_silu_q8`, `hc_pre_gated_q8`, `gdn_norm_gated_q8`, and `silu_mul_q8`, cutting ~390 kernel launches and global FP32 round-trips per step.
4. **CUDA-Graphed DFlash2 Parallel Block-Diffusion Speculative Decoding (`--dflash`, 100% Lossless):**
   * Captures the entire 5-layer `DFlash2DraftModel` + inline `Q8_1` dynamic convs + shared target `output.weight` LM head + GPU Top-16 + D2H copy into a static **`cudaGraphExec_t`** (1 launch instead of ~120 per step!) in `161.9 MiB` VRAM, paired with adaptive cumulative confidence truncation (`--dflash-conf 0.50`).
5. **WSL2 / Bare-Metal Memory Safety Guards:**
   * Queries `nvidia-smi` at startup to size Tier-1 VRAM against true physical free GDDR6 (preventing silent WDDM VRAM→RAM paging on WSL2), drops OS page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` after expert `pread`s, and keeps host RAM swap-free.

---

## Build & Usage

```bash
make -j8 all
make test

# Fastest 100% lossless interactive chat (Hybrid 2-wave AVX2 + DFlash2, 33-41.7 tok/s, 0.08 GiB PCIe!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --hybrid --dflash-conf 0.50 --max-ctx 8192

# 100% GPU-only bit-exact streaming chat (96/96 parity, 21.65 tok/s; add --coexec auto for 25.8 tok/s!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --streaming --dflash-conf 0.50 --max-ctx 8192

# Built-in MTP lossless chat (no extra drafter file needed)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --chat --hybrid --mtp --draft-k 3 --max-ctx 8192

# Full RTX 2070 benchmark suite (Standard vs Streaming vs CoExec vs Hybrid + Bit-Exact Parity)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --max-ctx 8192 --max-tokens 96 --bench

# OpenAI-compatible HTTP server (/v1/chat/completions)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --hybrid --dflash-conf 0.50 --serve 8080
```

---

## License & Attribution

* Licensed under the **Apache License 2.0** (see [LICENSE](file:///home/suzunik/qwen4-cuda/LICENSE)), aligned with upstream **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Apache-2.0).
* DFlash2 drafter architecture & GGUF format aligned with **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)** (Apache-2.0) and **[gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF)** (Apache-2.0).
* GGUF quantization block specifications & `qwen4exp` graph architecture reference verified against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
