# qwen4-cuda

A standalone C++17 and CUDA inference engine for running **Qwen 4 (`Qwen4-35B-A3B`)** on an 8 GB NVIDIA RTX 2070 (`sm_75`), with no Python, PyTorch, or `llama.cpp` runtime dependencies.

`Qwen4-35B-A3B` consists of a 35.9B-parameter Mixture-of-Experts transformer (40 layers, 256 routed experts per layer with top-8 active, 30 Gated DeltaNet layers, 10 Sparse Attention layers, Hyper-Connections, and an optional Layer-40 MTP head) paired with a separate 20.5B-parameter Engram n-gram lookup table, for 56.4B parameters total. Because the full model is 24–32 GB quantized, `qwen4-cuda` keeps the dense backbone and hot experts in 8 GB of GDDR6, reads the 20.5B Engram table directly via `mmap` using 0 MB of VRAM, and streams or CPU-offloads cold experts on demand.

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Benchmarks (RTX 2070 8 GB, PCIe 3.0 x16)

All runs use 8K context (`--max-ctx 8192`), 96 output tokens, all 256 experts active (no expert pruning), and the `unsloth/Qwen4-35B-A3B-GGUF` weights with the shared 11.52 GB Engram shard and optional `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` speculative drafter (161.9 MiB VRAM):

* **`UD-IQ2_XS`** (12.95 GB trunk + 11.52 GB Engram): Keeps attention, Gated DeltaNet, routers, embeddings, and the LM head at higher precision (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`F16`/`BF16`), while quantizing routed experts to mixed `IQ2_XS`/`IQ2_S`/`IQ3_XXS` (1.02 MiB per expert slot). Fits 43.9% of all 10,240 experts in 8 GB VRAM on native Linux.
* **`UD-IQ4_XS`** (20.52 GB trunk + 11.52 GB Engram): Uses 4-bit `IQ4_XS`/`Q4_K` routed experts (1.62 MiB per expert slot).

### Native Linux (RTX 2070 8 GB + Xeon E5-1680 v3 8C)

Without Windows WDDM overhead, about 1.0 GiB of extra GDDR6 is available for the GPU expert cache (4,498 experts for `UD-IQ2_XS`, 2,775 for `UD-IQ4_XS`), and all 10,240 experts can be held in page-locked host RAM for direct PCIe DMA.

| Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 136.1 | **89.37** | 95.2% | 2.15 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, GPU-only) | 126.7 | 82.08 | 93.8% | 2.90 GiB | 4.13 tok/step (73.5%) | 96/96 exact |
| v11 `UD-IQ2_XS` | `--streaming --dflash --coexec 3` (`C=0.35`) | 126.2 | 71.57 | 95.3% | 1.05 GiB | 3.96 tok/step (67.6%) | 93/96 |
| v11 `UD-IQ2_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | 114.4 | 67.07 | 95.6% | 0.20 GiB | 3.23 tok/step (76.1%) | — |
| v11 `UD-IQ2_XS` | `--streaming` (no drafter, GPU-only) | 118.9 | 51.15 | 92.1% | 3.14 GiB | — | Reference |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (cold start, 6,141 disk reads) | 23.1 | 42.51 | 78.8% | 7.61 GiB | 4.13 tok/step (73.5%) | 96/96 exact |
| v10 `UD-IQ4_XS` | `--streaming --dflash --coexec auto` (`K=5`) | 97.1 | **50.31** | 81.7% | 6.16 GiB | 3.33 tok/step (68.6%) | — |
| v10 `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | 73.6 | 47.16 | 83.7% | 0.00 GiB | 2.64 tok/step (70.2%) | — |
| v10 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 72.9 | 41.64 | 83.1% | 12.00 GiB | 2.80 tok/step (70.8%) | 96/96 exact |
| v10 `UD-IQ4_XS` | `--streaming` (no drafter, GPU-only) | 67.4 | 31.75 | 79.3% | 13.30 GiB | — | Reference |

### WSL2 on Windows (RTX 2070 8 GB + Ryzen 7 2700X)

WSL2 reserves ~1.2 GiB of VRAM for WDDM and caps pinned host memory at ~832 MiB (`dxgkrnl`), reducing cache hit rate and PCIe transfer speed compared to native Linux.

| Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| v1 `UD-IQ4_XS` | Initial cold run (`/mnt/c` 9P) | 0.5 | 0.52 | 62.9% | 17.08 GiB | — | — |
| v6 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.35`) | 21.6 | 15.69 | 74.5% | 16.97 GiB | 2.91 tok/step (61.8%) | — |
| v10 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 36.5 | 21.65 | 77.8% | 15.48 GiB | 2.80 tok/step (70.8%) | 96/96 exact |
| v10 `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=5/7`) | 67.1–68.5 | 32.98–41.67 | 77.7–80.5% | 0.05–0.08 GiB | 3.50–3.80 tok/step (74–78%) | — |
| v11 `UD-IQ4_XS` | `--streaming` (no drafter, GPU-only) | 28.3 | 19.23 | 75.8% | 15.17 GiB | — | Reference |
| v11 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 33.5 | 28.99 | 79.1% | 14.09 GiB | 3.80 tok/step (72.9%) | 96/96 exact |
| v11 `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=7`) | 64.8–66.8 | 34.51 | 77.5% | 0.18 GiB | 2.65 tok/step (67.0%) | — |
| v11 `UD-IQ2_XS` | `--streaming` (no drafter, GPU-only) | 48.4 | 30.08 | 85.9% | 5.64 GiB | — | Reference |
| v11 `UD-IQ2_XS` | `--hybrid --dflash` (`C=0.50`, `K=7`) | 74.0 | 50.19 | 88.9% | 0.12 GiB | 4.17 tok/step (85.9%) | — |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 66.0 | **52.14** | 89.0% | 4.54 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| Legacy `--vram-only` | Pruned (57/256 experts only, degraded quality) | 84.0 | 36.13 | 100% | 0.00 GiB | 3.00 tok/step | Degraded |

*Note:* The unpruned `--streaming` and `--hybrid` modes now outperform the older pruned `--vram-only` experiment (36.13 tok/s) without dropping experts. In `--streaming --dflash`, greedy output matches standard non-speculative decoding token-for-token (96/96).

---

## How It Works

### MoE Execution Modes
* **`--streaming` (GPU-only, deterministic):** Keeps hot experts in a GDDR6 cache managed by aging-LFU, plus 48 scratch slots so cold one-off experts do not evict hot ones. Cache misses stream over PCIe from pinned host RAM (or regular RAM / NVMe on first access). Optional `--coexec` splits misses between GPU DMA and CPU threads.
* **`--hybrid` (GPU hits + CPU misses):** Runs GPU cache hits and shared experts on the RTX 2070 while evaluating cold misses in place on CPU threads using AVX2/FMA. Only the small 8 KB/token activation outputs cross PCIe, keeping PCIe traffic near zero (~0.1–0.2 GiB per 96 tokens) while promoting frequently hit experts into VRAM using a two-pass batch planner.
* **`--vram-only` (experimental):** Pins a fixed subset of experts in VRAM with no CPU sync. Kept for comparison; `--streaming` and `--hybrid` are faster and preserve all 256 experts.

### GPU and CPU Kernel Details (`sm_75` + AVX2)
* **2-bit and 3-bit IQ kernels (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`):** Placing GGML's codebook grid tables in `__constant__` memory caused 32-way serialization on divergent warp lookups on Turing. Storing those tables in read-only global memory accessed via `__ldg()` (L1/texture cache), computing `ksigns_iq2xs` parity directly with `__popc`, and applying packed signs branchlessly cut `MoE-Hit` time from 39.7 ms to 13.9 ms per step and raised bare-metal `UD-IQ2_XS` decode from 48.35 to 89.37 tok/s.
* **4-bit `IQ4_XS` and K-quants (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`):** Uses `__dp4a` integer dot products with bank-conflict-free shared memory layouts. `IQ4_XS` unpacks nibbles in registers with inline PTX `prmt.b32` instead of constant-memory lookups. `Q8_0` uses 2 lanes per block (with Split-K for short-N/long-K projections) and `Q6_K` uses a dedicated small-K shared-memory kernel.
* **Per-layer CUDA Graphs:** Captures attention, Hyper-Connections, router, shared expert, LM head, and the 5-layer DFlash2 drafter into static `cudaGraphExec_t` graphs (passing sequence positions via a device pointer), reducing roughly 1,040 kernel launches per step to about 81 graph launches.
* **Deterministic MoE reduction & fused `Q8_1` quantization:** Routed expert outputs write into a small slot-indexed scratch buffer and reduce in fixed router-rank order without `atomicAdd`, which keeps speculative multi-token verification bit-exact with single-token decode. Activation quantization to `Q8_1` is fused into the preceding RMSNorm, SiLU, and gating kernels.
* **Memory safety:** Queries `nvidia-smi` at startup so the VRAM cache fits inside true free physical GDDR6 (avoiding silent WDDM spillover on WSL2) and calls `posix_fadvise(POSIX_FADV_DONTNEED)` after expert reads to avoid duplicating weights in the OS page cache.

### Unit Tests (`make test` — 82 / 82 passing)
The test suite verifies all 10 quantized GPU matmul kernels (`Q8_0`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q6_K`) plus `FP32`/`F16`/`BF16` at `K=512` and `K=2048` (`M=1, 3, 4`), all 9 single- and multi-token CPU AVX2 kernels, GPU MoE vs. CPU AVX2 parity (`rel_L2 = 0.000000` on `IQ2_XS` and `IQ3_XXS`), all 5 fused `Q8_1` epilogue kernels (`max_q = 0`), atomic-free MoE reduction, DeltaNet and PLE conv multi-token parity, and INT8 GQA FlashDecoding (`46.9 dB` SNR).

---

## Build & Usage

```bash
make -j8 all
make test

# Interactive chat with UD-IQ2_XS (GPU-only streaming, exact greedy parity)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --streaming --dflash-conf 0.50 --max-ctx 8192

# Interactive chat with 4-bit UD-IQ4_XS (hybrid GPU + CPU, low PCIe traffic)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --hybrid --dflash-conf 0.50 --max-ctx 8192

# Chat using the built-in Layer-40 MTP drafter (no separate DFlash2 file required)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --chat --hybrid --mtp --draft-k 3 --max-ctx 8192

# Run the benchmark suite (Standard, Streaming, CoExec, Hybrid, and parity check)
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

* Licensed under the Apache License 2.0 (see [LICENSE](LICENSE)), matching upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
* DFlash2 drafter format and architecture follow [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) (Apache-2.0).
* GGUF quantization block layouts and `qwen4exp` architecture details were cross-checked against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
