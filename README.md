# qwen4-cuda

A standalone C++17 and CUDA inference engine for running **Qwen 4 (`Qwen4-35B-A3B`)** on an 8 GB NVIDIA RTX 2070 (`sm_75`), with no Python, PyTorch, or `llama.cpp` runtime dependencies.

`Qwen4-35B-A3B` consists of a 35.9B-parameter Mixture-of-Experts transformer (40 layers, 256 routed experts per layer with top-8 active, 30 Gated DeltaNet layers, 10 Sparse Attention layers, Hyper-Connections, and an optional Layer-40 MTP head) paired with a separate 20.5B-parameter Engram n-gram lookup table, for 56.4B parameters total. Because the full model is 24–32 GB quantized, `qwen4-cuda` keeps the dense backbone and hot experts in 8 GB of GDDR6, reads the 20.5B Engram table directly via `mmap` using 0 MB of VRAM, and streams or CPU-offloads cold experts on demand.

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Benchmarks (RTX 2070 8 GB, PCIe 3.0 x16)

All runs use 8K context (`--max-ctx 8192`), 96 output tokens, all 256 experts active (no expert pruning), and the `unsloth/Qwen4-35B-A3B-GGUF` weights with the shared 11.52 GB Engram shard and optional `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` speculative drafter (161.9 MiB VRAM):

* **`UD-IQ2_XS`** (12.95 GB trunk + 11.52 GB Engram): Keeps attention, Gated DeltaNet, routers, embeddings, and the LM head at higher precision (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`F16`/`BF16`), while quantizing routed experts to mixed `IQ2_XS`/`IQ2_S`/`IQ3_XXS` (1.02 MiB per expert slot). Fits 43.9% of all 10,240 experts in 8 GB VRAM on native Linux.
* **`UD-IQ4_XS`** (20.52 GB trunk + 11.52 GB Engram): Uses 4-bit `IQ4_XS`/`Q4_K` routed experts (1.62 MiB per expert slot).

### Native Linux (RTX 2070 8 GB)

Without Windows WDDM overhead, about 1.0 GiB of extra GDDR6 is available for the GPU expert cache (4,502 experts for `UD-IQ2_XS`, 2,775 for `UD-IQ4_XS`), and all 10,240 experts can be held in page-locked host RAM for direct PCIe DMA. (`v10`–`v11` measured on Xeon E5-1680 v3 8C; `v13` measured on Core i7-6850K 6C/12T with `CUDA_VISIBLE_DEVICES=0`, PCIe 3.0 x16.)

| Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| **v13 `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, GPU-only)** | **189.6** | **117.81** | **95.2%** | **2.12 GiB** | **4.13 tok/step (84.7%)** | **96/96 exact** |
| v13 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, GPU-only) | 171.1 | 108.40 | 93.7% | 2.90 GiB | 4.13 tok/step (74.2%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming --dflash --coexec 2` (`C=0.35`) | 86.8 | 74.50 | 95.2% | 1.30 GiB | 4.32 tok/step (76.8%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | 100.2 | 70.71 | 95.9% | 0.17 GiB | 3.23 tok/step (75.3%) | — |
| v13 `UD-IQ2_XS` | `--streaming` (no drafter, GPU-only) | 150.8 | 53.20 | 92.2% | 3.14 GiB | — | Reference |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 136.1 | 89.37 | 95.2% | 2.15 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, GPU-only) | 126.7 | 82.08 | 93.8% | 2.90 GiB | 4.13 tok/step (73.5%) | 96/96 exact |
| v11 `UD-IQ2_XS` | `--streaming --dflash --coexec 3` (`C=0.35`) | 126.2 | 71.57 | 95.3% | 1.05 GiB | 3.96 tok/step (67.6%) | 93/96 |
| v11 `UD-IQ2_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | 114.4 | 67.07 | 95.6% | 0.20 GiB | 3.23 tok/step (76.1%) | — |
| v11 `UD-IQ2_XS` | `--streaming` (no drafter, GPU-only) | 118.9 | 51.15 | 92.1% | 3.14 GiB | — | Reference |
| v11 `UD-IQ2_XS` | `--streaming --dflash` (cold start, 6,141 disk reads) | 23.1 | 42.51 | 78.8% | 7.61 GiB | 4.13 tok/step (73.5%) | 96/96 exact |
| v10 `UD-IQ4_XS` | `--streaming --dflash --coexec auto` (`K=5`) | 97.1 | **50.31** | 81.7% | 6.16 GiB | 3.33 tok/step (68.6%) | — |
| v10 `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.50`, `K=5`) | 73.6 | 47.16 | 83.7% | 0.00 GiB | 2.64 tok/step (70.2%) | — |
| v10 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 72.9 | 41.64 | 83.1% | 12.00 GiB | 2.80 tok/step (70.8%) | 96/96 exact |
| v10 `UD-IQ4_XS` | `--streaming` (no drafter, GPU-only) | 67.4 | 31.75 | 79.3% | 13.30 GiB | — | Reference |

On native Linux `v13` (`--profile`, `C=0.50`, 23 steps, 112.26 tok/s with per-layer sync), one speculative step averages `36.8 ms` total: `Embd/PLE 0.36 ms`, `Attn+HC 11.41 ms`, `Route 1.63 ms`, `MoE-Hit 9.86 ms` (down from `39.72 ms` in v10 and `13.87 ms` in v11), `MoE-Fetch+Wait 6.48 ms`, `LMHead 2.29 ms`, and `DFlash2 4.81 ms`.

### Scaling to 12 GB & 32 GB VRAM: Ada Lovelace (RTX 4070) & Blackwell (RTX 5070 / RTX 5090)

All architectures compile cleanly from the same source tree (`make ARCH=-arch=sm_89` or `ARCH=-arch=sm_120`, CUDA 12.9+ for `sm_120` PTX 8.8) and pass 120/120 unit tests:

* **12 GB VRAM (RTX 4070 `sm_89` / RTX 5070 `sm_120`):** Holds 82.2–82.4% of all `UD-IQ2_XS` experts (8,419–8,437 / 10,240) and 50.8–50.9% of all 4-bit `UD-IQ4_XS` experts (5,203–5,215 / 10,240) resident in VRAM, while pinning 100% of both quants in page-locked host RAM.
* **32 GB VRAM (RTX 5090 `sm_120`, 1,792 GB/s GDDR7, PCIe 5.0 x16):** Holds 100.0% of all 10,240 experts in VRAM for both `UD-IQ2_XS` (10.23 GiB experts + 3.15 GiB backbone/state) and 4-bit `UD-IQ4_XS` (16.25 GiB experts + 3.31 GiB backbone/state). Once resident, the Full-Trunk 1-Graph Zero-Sync fast path executes all 40 layers and the LM head in a single `cudaGraphLaunch` with zero per-layer CPU-GPU syncs and 0.00 GiB PCIe traffic.

#### Measured Kernel Microbenchmarks (`sm_89` vs `sm_120`, Pure GPU `cudaEvent`)

| Kernel & Shape | RTX 4070 `v13` (`m8n8k16`) | RTX 4070 `v14` (`sm_80+` PTX) | RTX 5070 `v15`/`v16` (`sm_120`) | Notes |
|---|---:|---:|---:|---|
| `Q4_K` `6144 x 2048` (`M=8`) | 18.23 us | **13.98 us** (1.30x) | **9.66 us** | 2-stage `cp.async.cg` + `m16n8k32` (506 / 733 GB/s) |
| `Q5_K` `4096 x 2048` (`M=8`) | 13.79 us | **11.40 us** (1.21x) | **9.44 us** | 2-stage `cp.async.cg` + `m16n8k32` (506 / 611 GB/s) |
| `Q6_K` `2048 x 4096` (`M=1` / `M=5`) | 24.73 us (`M=8`) | 22.89 us (`M=8`) | **13.18 / 16.03 us** | `v16` 8-row `coop4` replaces 32-row IMMA on `N < 16384` (1.84–1.88x) |
| `Q6_K` `512 x 2048` (`qsa_kv`, `M=1` / `M=5`) | — | — | **3.33 / 3.89 us** | `v16` 8-row `coop4` vs 11.43 / 14.08 us IMMA (3.43–3.62x) |
| `Q6_K` `LMHead` `248320 x 2048` (`M=4`) | 921.05 us | **900.86 us** | **676.02 us** | 417 MB read: 91–92% of GDDR6X / GDDR7 peak |
| `Q8_0` `12288 x 2048` (`M=1` / `M=16`) | 27.80 / 91.86 us | **26.61 / 66.32 us** | **18.35 / 53.11 us** | `SmemBCF` L2 decode (1,455 GB/s) + aligned `LDG.64` `m16n8k32` |

#### End-to-End 12 GB & 32 GB Benchmarks (`--bench`, 96 tokens, warm unless noted)

* **RTX 5090 32 GB (`sm_120`, `v16`, GDDR7 1,792 GB/s, PCIe 5.0 x16, Xeon Gold 6530):** 100.0% expert residency for both 2-bit and 4-bit; warm `UD-IQ2_XS` reaches **528.89 tok/s** (`1,122.0 tok/s` prefill) and warm 4-bit `UD-IQ4_XS` reaches **419.92 tok/s** (`1,032.8 tok/s` prefill), both 96/96 bit-exact.
* **RTX 5070 12 GB (`sm_120`, `v16` vs `v15` on the exact same host, GDDR7 672 GB/s + PCIe 5.0 x16 at 50.1 GB/s, EPYC 3.6 GHz):** Eliminating per-layer CPU-GPU round-trips (`Full-Trunk 1-Graph Zero-Sync` + GPU-first overlapping MoE hits) plus `v16` kernel fixes (vectorized Split-K FP matmul for `shexp_sc`/`router`/`idx_k`, 32-lane warp-parallel `moe_router_topk`, 2-stage `float4` `argmax_f32`, and `Q6_K`/`Q4_K` medium-`N` occupancy) lifted warm 2-bit `M=1` from 98.30 to **137.05 tok/s** (+39%), warm 2-bit speculative from 213.90 to **323.92 tok/s** (+51%, prefill 478 to **665.7 tok/s**), warm 4-bit `M=1` from 98.03 to **115.20 tok/s**, and warm 4-bit speculative from 183.21 to **226.12 tok/s**.
* **RTX 4070 12 GB (`sm_89`):** `v13` measured on Ryzen 9 5900X + PCIe 4.0 x16 (24.7 GB/s); `v14` measured head-to-head against `v13` on an 8-core 4.9 GHz host + 12.1 GB/s PCIe (`M=1` improved 95.28 to 98.81 tok/s, prefill 471.6 to 497.5 tok/s, and speculative step time 16.81 to 16.09 ms/step).

| GPU, Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| **RTX 5090 32 GB `v16` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.35`, 1-Graph)** | **1,122.0** | **528.89** | **100.0%** | **0.00 GiB** | **4.17 tok/step (71.6%)** | **96/96 exact** |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 1-Graph) | 1,118.2 | 523.63 | 100.0% | 0.00 GiB | 4.00 tok/step (77.4%) | 96/96 exact |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref, 1-Graph) | 904.9 | **210.72** | 100.0% | 0.00 GiB | — | Reference |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (cold start, 6,164 disk reads) | 66.0 | 105.93 | 83.0% | 6.16 GiB | 4.17 tok/step (71.6%) | 96/96 exact |
| **RTX 5090 32 GB `v16` `UD-IQ4_XS`** | **`--streaming --dflash` (`C=0.35`, 4-bit, 1-Graph)** | **1,032.8** | **419.92** | **100.0%** | **0.00 GiB** | **3.64 tok/step (65.5%)** | **96/96 exact** |
| RTX 5090 32 GB `v16` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit, 1-Graph) | 664.3 | **197.07** | 100.0% | 0.00 GiB | — | Reference |
| **RTX 5070 12 GB `v16` `UD-IQ2_XS`** | **`--streaming --dflash` (`K=5`/`C=0.35`, 1-Graph)** | **665.2** | **323.92** | **100.0%** | **0.00 GiB** | **4.00 tok/step (79.1%)** | **96/96 exact** |
| RTX 5070 12 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 1-Graph) | 662.9 | 322.44 | 100.0% | 0.00 GiB | 4.00 tok/step (77.4%) | 96/96 exact |
| RTX 5070 12 GB `v16` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref, 1-Graph) | 545.0 | **137.05** | 100.0% | 0.00 GiB | — | Reference |
| **RTX 5070 12 GB `v16` `UD-IQ4_XS`** | **`--streaming --dflash` (`C=0.35`, 4-bit, GPU-only)** | **480.4** | **226.12** | **95.6%** | **3.68 GiB** | **3.64 tok/step (65.5%)** | **96/96 exact** |
| RTX 5070 12 GB `v16` `UD-IQ4_XS` | `--streaming --dflash --casd` (4-bit, GPU-only) | 515.8 | 215.97 | 96.9% | 2.68 GiB | 3.40 tok/step (67.3%) | 96/96 exact |
| RTX 5070 12 GB `v16` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit) | 436.7 | **115.20** | 94.8% | 3.31 GiB | — | Reference |
| RTX 5070 12 GB `v15` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, pre-v16 baseline) | 478.0 | 213.90 | 100.0% | 0.00 GiB | 3.28 tok/step (70.2%) | 96/96 exact |
| RTX 5070 12 GB `v15` `UD-IQ4_XS` | `--streaming --dflash --casd` (4-bit, pre-v16) | 395.6 | 183.21 | 97.2% | 2.32 GiB | 3.13 tok/step (71.0%) | 96/96 exact |
| **RTX 4070 12 GB `v13` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, PCIe 4.0)** | **497.3** | **251.99** | **100.0%** | **0.00 GiB** | **4.13 tok/step (84.7%)** | **96/96 exact** |
| RTX 4070 12 GB `v14` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref) | 476.4 | 98.81 | 100.0% | 0.00 GiB | — | Reference |
| **RTX 4070 12 GB `v13` `UD-IQ4_XS`** | **`--hybrid --dflash` (`C=0.50`, 4-bit, PCIe 4.0)** | **430.4** | **160.17** | **97.1%** | **0.06 GiB** | **3.19 tok/step (70.0%)** | — |
| RTX 4070 12 GB `v13` `UD-IQ4_XS` | `--streaming --dflash` (`C=0.35`, 4-bit, PCIe 4.0) | 323.5 | 151.43 | 96.5% | 2.94 GiB | 2.88 tok/step (62.0%) | 96/96 exact |
| RTX 4070 12 GB `v13` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit) | 276.0 | 90.73 | 94.7% | 3.32 GiB | — | Reference |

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
| v11 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, GPU-only) | 66.0 | 52.14 | 89.0% | 4.54 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v12 `UD-IQ2_XS` | `--streaming --dflash --casd` (35.3% VRAM A/B baseline) | 73.1 | 58.32 | — | — | — | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming` (no drafter, 35.3% VRAM, GPU-only) | 63.4 | 33.03 | 87.6% | 4.90 GiB | — | Reference |
| v13 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, 35.3% VRAM, GPU-only) | 78.2 | 62.07 | 89.8% | 4.52 GiB | 4.13 tok/step (74.2%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 35.6% VRAM, GPU-only) | 84.0–88.3 | 70.06–71.94 | 91.0% | 3.80 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming --dflash --casd` (35.6% VRAM, GPU-only) | 88.4–89.6 | 73.32–73.51 | 91.4% | 3.62 GiB | 4.13 tok/step (85.7%) | 96/96 exact |
| **v16 `UD-IQ2_XS`** | **`--streaming --dflash --casd` (34.5% VRAM, GPU-only)** | **98.7** | **81.83** | **90.9%** | **3.77 GiB** | **4.13 tok/step (86.7%)** | **96/96 exact** |
| v16 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 34.5% VRAM, GPU-only) | 94.4 | 79.91 | 90.4% | 4.00 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v16 `UD-IQ2_XS` | `--streaming` (no drafter, 34.5% VRAM, GPU-only) | 59.4 | 35.93 | 87.2% | 5.09 GiB | — | Reference |
| Legacy `--vram-only` | Pruned (57/256 experts only, degraded quality) | 84.0 | 36.13 | 100% | 0.00 GiB | 3.00 tok/step | Degraded |

*Note:* The tables above reuse a warm expert cache on a single technical prompt (`--bench`), which reflects steady-state single-domain chat. See the controlled unseen-prompt benchmark below (`--bench-unseen`) for cold domain-shift measurements across four unrelated topics. In `--streaming --dflash`, greedy output matches standard non-speculative decoding token-for-token (96/96).

### Controlled Unseen-Prompt Multi-Domain Benchmark (`--bench-unseen`, RTX 2070 / 4070 / 5070 / 5090)

To measure performance without cache leakage across runs, `--bench-unseen` resets the Tier-1 VRAM cache and frequency counters before every policy, warms only on a C++ systems prompt, and then evaluates four unrelated unseen prompts (2D plasma physics, Python `asyncio`, GWAS/HLA genetics, and Late Bronze Age history; 96 tokens each = 384 unseen tokens per policy). Note that even on the 32 GB RTX 5090 (where 100% of experts fit in VRAM), resetting VRAM before each policy means unseen cold experts are still streamed once over PCIe 5.0 on first touch.

| Environment, Model & Mode | Policy | Unseen Decode (tok/s) | GPU Hit | Total PCIe / CPU Misses | Draft Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---|
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 182.14 | 97.9% | 3.05 GiB | — | Reference |
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 239.38 | 99.0% | 2.91 GiB | 28.0% | 384/384 exact |
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 340.78 | 98.3% | 2.90 GiB | 66.1% | 384/384 exact |
| **Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **342.41** | **98.3%** | **2.90 GiB** | **60.7%** | **384/384 exact** |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 167.82 | 97.9% | 4.87 GiB | — | Reference |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 198.76 | 99.2% | 4.26 GiB | 25.1% | 384/384 exact |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 292.80 | 98.5% | 4.61 GiB | 55.4% | 384/384 exact |
| **Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` `--casd` / `C=0.50`** | **293.84** | **98.4%** | **4.71 GiB** | **55.6%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 127.99 | 97.6% | 3.46 GiB | — | Reference |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 167.78 | 98.2% | 4.87 GiB | 28.0% | 384/384 exact |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 224.01 | 97.8% | 3.59 GiB | 66.1% | 384/384 exact |
| **Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **225.34** | **97.8%** | **3.74 GiB** | **61.6%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 97.64 | 79.2% | 49.79 GiB | — | Reference |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 103.78 | 81.7% | 67.54 GiB | 25.1% | 384/384 exact |
| **Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **141.56** | **80.1%** | **48.60 GiB** | **55.4%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 139.55 | 79.7% | 47.47 GiB | 62.3% | 384/384 exact |
| Linux 4070 12 GB `v13` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 95.63 | 97.7% | 3.39 GiB | — | Reference |
| Linux 4070 12 GB `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 116.75 | 98.4% | 4.50 GiB | 28.2% | 384/384 exact |
| **Linux 4070 12 GB `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **168.12** | **97.8%** | **3.47 GiB** | **69.1%** | **384/384 exact** |
| Linux 4070 12 GB `UD-IQ2_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 162.18 | 98.0% | 3.55 GiB | 56.7% | 384/384 exact |
| Linux 4070 12 GB `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 70.59 | 79.0% | 51.60 GiB | — | Reference |
| Linux 4070 12 GB `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 63.83 | 82.0% | 69.60 GiB | 25.2% | 384/384 exact |
| **Linux 4070 12 GB `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **92.80** | **79.0%** | **51.74 GiB** | **56.2%** | **384/384 exact** |
| Linux 4070 12 GB `UD-IQ4_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 92.10 | 78.3% | 52.07 GiB | 61.2% | 384/384 exact |
| Linux 2070 8 GB `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 41.96 | 75.5% | 36.92 GiB | — | Reference |
| Linux 2070 8 GB `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 34.30 | 76.8% | 50.99 GiB | 28.2% | 384/384 exact |
| **Linux 2070 8 GB `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **59.14** | **72.7%** | **36.47 GiB** | **69.1%** | **384/384 exact** |
| Linux 2070 8 GB `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 58.71 | 74.5% | 34.99 GiB | 73.9% | 384/384 exact |
| **Linux 2070 8 GB `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **58.81** | **73.0%** | **36.69 GiB** | **70.7%** | **384/384 exact** |
| WSL2 v12 `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 9.16 | 49.4% | 125.50 GiB | — | Reference |
| WSL2 v12 `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 6.75 | 47.2% | 193.41 GiB | 24.0% | 384/384 exact |
| WSL2 v12 `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 10.23 | 47.6% | 127.50 GiB | 55.1% | 384/384 exact |
| WSL2 v12 `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 10.16 | 47.4% | 122.18 GiB | 63.6% | 384/384 exact |
| **WSL2 v12 `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **10.82** | **47.5%** | **117.18 GiB** | **71.8%** | **384/384 exact** |
| WSL2 v12 `UD-IQ2_XS` (`--hybrid`) | No speculation (`M=1` ref) | 18.18 | 63.9% | 1.38 GiB / 55,578 CPU | — | Reference |
| WSL2 v12 `UD-IQ2_XS` (`--hybrid`) | `DFlash2` fixed `K=7` | 15.94 | 66.3% | 1.62 GiB / 71,706 CPU | 29.9% | — |
| WSL2 v12 `UD-IQ2_XS` (`--hybrid`) | `DFlash2` static `C=0.35` | 21.80 | 63.1% | 1.45 GiB / 54,074 CPU | 60.4% | — |
| WSL2 v12 `UD-IQ2_XS` (`--hybrid`) | `DFlash2` static `C=0.50` | 21.18 | 62.4% | 1.26 GiB / 51,163 CPU | 71.7% | — |
| **WSL2 v12 `UD-IQ2_XS` (`--hybrid`)** | **`DFlash2` `--casd` (cache-aware)** | **22.79** | **61.0%** | **1.36 GiB / 52,709 CPU** | **74.2%** | — |
| WSL2 v12 `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 17.45 | 63.9% | 55.53 GiB | — | Reference |
| WSL2 v12 `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 15.63 | 67.0% | 72.72 GiB | 27.4% | 384/384 exact |
| WSL2 v12 `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 22.30 | 62.3% | 53.70 GiB | 63.0% | 384/384 exact |
| WSL2 v12 `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 23.65 | 61.4% | 50.89 GiB | 76.1% | 384/384 exact |
| **WSL2 v12 `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **23.19** | **61.5%** | **50.32 GiB** | **79.4%** | **384/384 exact** |

On native Linux `v13` (`UD-IQ2_XS`, 44.5% VRAM residency), cold domain-shift unseen-prompt throughput reaches `58.81–59.14 tok/s` aggregate across all 4 domains (peaking at `76.69 tok/s` on unseen GWAS genetics and `67.61 tok/s` on unseen 2D plasma physics, `384/384` exact), with `--casd` winning the hardest low-hit domain (Bronze Age history at 54.6% hit rate: `49.66 tok/s` vs. `48.49` `C=0.35`, `47.70` `C=0.50`, `36.44` no-spec, and `29.05` `K=7`). On WSL2, unthrottled `DFlash2` (`K=7`) is slower than running without speculation (e.g., 6.75 vs. 9.16 tok/s on 4-bit `UD-IQ4_XS`) because rejected draft tokens drag gigabytes of unneeded experts across PCIe; `--casd` adapts automatically without manual threshold tuning, sweeping all 4 unseen domains on 4-bit `UD-IQ4_XS` (+6.5% over `C=0.50`, +60.3% over `K=7`, with 39.4% less PCIe traffic than `K=7` and 6.6% less PCIe traffic than no speculation at all) and winning `--hybrid` overall (+7.6% over `C=0.50`).

---

## How It Works

### Cache-Aware Speculative Decoding (`--casd`) & Recurrent State Replay
* **Cache-aware horizon selection (`include/casd.h`, `src/casd.cpp`):** Standard speculative decoding decides draft length using token probability alone. On an offloaded MoE, each extra draft token can trigger megabytes of expert misses. `CacheAwareSpecController` records observed 40x8 token-to-expert routing (`r = 0.74` raw-miss correlation across unseen domains), queries `ExpertCache` live to separate Tier-1 VRAM hits, Tier-1.5/2 RAM misses, and Tier-3 disk misses with batch deduplication, and picks the verification horizon `k* in {0..7}` maximizing expected committed tokens per millisecond. It self-calibrates hardware latencies `(T0, c_ram, c_disk)` online via exponentially-weighted 3x3 ridge normal equations, models the `TILE_M = 4` dense-kernel pass boundary at `M >= 5`, calibrates confidence via boundary-focused Brier SGD, and skips speculation (`k = 0`, `M = 1`) when draft 1's expected gain does not justify its miss cost. Because verification remains exact, greedy output stays bit-identical (384/384).
* **Recurrent state snapshot & accepted-token replay:** Rejected speculative tokens corrupt Gated DeltaNet and causal-conv recurrent states. Before parallel verification (`k >= 1`), `qwen4-cuda` snapshots recurrent states in GDDR6, saves the small per-token recurrent inputs during the forward pass, and on partial rejection restores the snapshot and replays only the accepted tokens' lightweight recurrent and convolution updates without redoing any matmul or MoE work.

### MoE Execution Modes
* **`--streaming` (GPU-only, deterministic):** Keeps hot experts in a GDDR6 cache managed by aging-LFU, plus 48 scratch slots so cold one-off experts do not evict hot ones. Cache misses stream over PCIe from pinned host RAM (or regular RAM / NVMe on first access). Optional `--coexec` splits misses between GPU DMA and CPU threads.
* **`--hybrid` (GPU hits + CPU misses):** Runs GPU cache hits and shared experts on the RTX 2070 while evaluating cold misses in place on CPU threads using AVX2/FMA. Only the small 8 KB/token activation outputs cross PCIe, keeping PCIe traffic near zero (~0.1–0.2 GiB per 96 tokens) while promoting frequently hit experts into VRAM using a two-pass batch planner.
* **`--vram-only` (experimental):** Pins a fixed subset of experts in VRAM with no CPU sync. Kept for comparison; `--streaming` and `--hybrid` are faster and preserve all 256 experts.

### GPU and CPU Kernel Details (`sm_75` / `sm_89` / `sm_120` Inline PTX + Tensor Cores + AVX2)
* **Architecture-tiered INT8 Tensor Cores & Async DMA (`sm_75` / `sm_80+` / `sm_120`):**
  * **Turing (`sm_75`):** Coalesced shared-memory staging paired with inline PTX `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` computes `Q4_K`, `Q5_K`, `Q6_K` (all `M >= 1`), and `Q8_0` (`M > 8` prefill) in a single weight-read pass for up to 8 tokens per tile. Using the same `IMMA` accumulation order across `M = 1..8` keeps speculative verification bit-identical (96/96) to single-token decode while speeding up `Q6_K` LM-head (`248,320 x 2,048`) by 3.1x at `M = 6` (9.27 to 2.96 ms), `Q4_K` DFlash2 layers by up to 2.2x, and `Q5_K` projections to 223 GB/s.
  * **Ampere / Ada (`sm_80+`, `v14`):** Automatically upgrades to 2-stage `cp.async.cg.shared.global` (`LDGSTS.E.BYPASS.128`) hardware DMA + wider `mma.sync.aligned.m16n8k32` (`Q4_K`, `Q5_K`, `Q8_0` with aligned `LDG.64` loads) and `m16n8k16` (`Q6_K`), L1-evict-first 256B L2-prefetched routed MoE loads (`ld.global.nc.L1::evict_first.L2::256B`), and single-instruction hardware warp reductions (`redux.sync.add.s32`, plus IEEE-754 order-preserving `redux.sync.max.u32` / `s32`), reaching 91–100% of RTX 4070 GDDR6X bandwidth across `Q4_K` (1.30x), `Q5_K` (1.21x), `Q6_K` (1.08x), and `Q8_0` prefill (1.38x).
  * **Blackwell (`sm_120`, `v15`, CUDA 12.9+ / PTX 8.8):** Adds direct-register 256-bit global vector loads and stores (`ld.global.nc.v8.f32` / `st.global.v8.f32` -> `LDG.E.ENL2.256` / `STG.E.ENL2.256`) in INT8 GQA FlashDecoding and deterministic MoE partial reduction, plus spill-free `Q5_K` launch bounds on `sm_120` (see [docs/ptx_arch_roadmap.md](docs/ptx_arch_roadmap.md)).
* **Zero-spill SMEM-grid typed MoE kernels (`IQ2_*`, `IQ3_*`, `IQ4_XS`, `Q4_K`):** Moving `ExpertGroupTask` descriptors out of per-thread registers into `__shared__` memory eliminated 120–192 B/thread local-memory stack spills (`STACK: 0` across all 13 typed MoE kernels and 4 `IMMA` kernels in `cuobjdump`). Staging GGML's 1–8 KB IQ codebook tables into shared memory (`LDS.64`/`LDS.32`), switching packed sign selection in `apply_iq_signs_4x` and `decode_iq4nl_4x` to single-instruction inline PTX `lop3.b32(..., 0xD8)`, and tiling `MoE Down` at 64 rows/CTA cut `MoE Down` latency by 3.3–4.4x (`IQ2_S`: 0.333 to 0.089 ms, `IQ3_XXS`: 0.33 to 0.075 ms, `Q4_K`: 0.26 to 0.078 ms), reduced pure-GPU step time from 73.8 to 48.1 ms/step (1.53x), and raised WSL2 `UD-IQ2_XS` decode from 58.32 (`v12`) to 73.51 tok/s (`+26.0%` at identical 35.3–35.6% VRAM).
* **4-bit `IQ4_XS` register unpacking & `Q8_0` / `Q6_K` paths:** `IQ4_XS` unpacks nonlinear codebook nibbles in registers with inline PTX `prmt.b32` + `lop3.b32` instead of constant-memory lookups. `Q8_0` uses bank-conflict-free 2-lane blocks (with Split-K for short-N/long-K projections and `IMMA` for prefill) and `Q6_K` uses a dedicated small-K shared-memory kernel for `K < 1024`.
* **Long-context sparse attention (`--max-ctx` up to 64K+):** The QSA block indexer uses a 256-thread parallel binary-search top-K kernel backed by a global scratch buffer instead of a 48 KB shared-memory cap. On an 8 GB RTX 2070, `UD-IQ2_XS` holds 32K–64K KV caches alongside 2,883–3,600 resident experts (verified 100% verbatim needle recall at 14,699 tokens with 74.6 tok/s prefill in `--max-ctx 32768`, and 48.53 tok/s warm decode in `--max-ctx 65536`).
* **Full-Trunk 1-Graph Zero-Sync & GPU-First Overlapping Hits (`v16`):** Maintains a live 40 KB GPU mirror of the VRAM expert slot table updated stream-ordered via sparse kernel patches (`apply_slot_table_updates_gpu`). When the cache is warm (zero misses on the prior step), all 40 layers plus the LM head launch in a single `cudaGraphLaunch` with zero per-layer CPU-GPU syncs; a 32-thread zero-stack SMEM group builder (`moe_build_vram_groups_gpu`) sets a device miss flag on any uncached expert, restoring the recurrent snapshot and falling back to exact streaming so output stays 100% lossless. During active streaming (cold or 4-bit), per-layer graphs launch the shared expert and all VRAM-hit routed experts before the CPU synchronizes on router output, overlapping host planning and PCIe DMA behind GPU compute.
* **Vectorized FP, warp-parallel routing, parallel argmax, and `Q6_K`/`Q4_K` occupancy (`v16`):** Replaces scalar FP32/FP16/BF16 matmuls with 128-bit `float4`/`uint4` Split-K and 256-thread small-`N` kernels (fixing shared-expert scalar gate, router, and QSA indexer bottlenecks), replaces the serial lane-0 top-8 router selection with a 32-lane register-resident warp butterfly reduction with exact lowest-ID tie-breaking, replaces single-CTA vocab argmax with a 2-stage 64-CTA `float4` reduction, and routes medium/small-`N` `Q6_K` (`N < 16384`) and `Q4_K`/`Q5_K` (`N < 1024`) shapes to 8-row `coop4` kernels for 1.3–3.6x higher SM occupancy across `M = 1..8`.
* **Deterministic MoE reduction & fused `Q8_1` quantization:** Routed expert outputs write into a small slot-indexed scratch buffer and reduce in fixed router-rank order without `atomicAdd`, which keeps speculative multi-token verification bit-exact with single-token decode. Activation quantization to `Q8_1` is fused into the preceding RMSNorm, SiLU, and gating kernels.
* **Memory safety:** Queries `nvidia-smi` at startup so the VRAM cache fits inside true free physical GDDR6 (avoiding silent WDDM spillover on WSL2) and calls `posix_fadvise(POSIX_FADV_DONTNEED)` after expert reads to avoid duplicating weights in the OS page cache.

### Unit Tests (`make test` — 120 / 120 passing)
The test suite verifies all 10 quantized GPU matmul kernels (`Q8_0`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q4_K`, `Q5_K`, `Q6_K`) plus vectorized and Split-K `FP32`/`F16`/`BF16` paths at `K=512`, `K=1024`, and `K=2048` (`M=1, 3, 4, 5, 6, 7, 8, 12`, including `N=1`, `N=128`, `N=256`, and non-aligned `N` tails), all 9 single- and multi-token CPU AVX2 kernels, all 7 zero-spill SMEM-grid typed GPU MoE kernels vs. CPU AVX2 across `n_toks = 1..6` (`rel_L2 = 0.000000`), all 5 fused `Q8_1` epilogue kernels (`max_q = 0`), atomic-free MoE reduction, GPU slot-table sparse updates and `moe_build_vram_groups_gpu` (all-hit, abort-on-miss, early-exit, and partial-hit skip-miss), warp-parallel `moe_router_topk` (exact ties and masking), 2-stage `float4` `argmax_f32` (`V = 248,320`), DeltaNet and PLE conv multi-token parity, INT8 GQA FlashDecoding (`46.9 dB` SNR), and the `CASD` controller (3x3 ridge-RLS latency recovery, hot-vs-cold cache-aware horizon discrimination, and Brier confidence calibration).

---

## Build & Usage

```bash
make -j8 all
make test

# Interactive chat with UD-IQ2_XS and Cache-Aware Speculative Decoding (exact greedy parity)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --streaming --casd --max-ctx 8192

# Interactive chat with 4-bit UD-IQ4_XS (hybrid GPU + CPU, low PCIe traffic)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --chat --hybrid --casd --max-ctx 8192

# Controlled 4-domain unseen-prompt benchmark (No-Spec vs K=7 vs C=0.35 vs C=0.50 vs CASD)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --streaming --bench-unseen --max-ctx 4096 --max-tokens 96

# Warm single-prompt benchmark suite (Standard, Streaming, CASD, CoExec, Hybrid)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf \
  --max-ctx 8192 --max-tokens 96 --bench

# OpenAI-compatible HTTP server (/v1/chat/completions)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf \
  --engram /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --dflash /path/to/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --streaming --casd --serve 8080
```

---

## License & Attribution

* Licensed under the Apache License 2.0 (see [LICENSE](LICENSE)), matching upstream [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).
* DFlash2 drafter format and architecture follow [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) and [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) (Apache-2.0).
* GGUF quantization block layouts and `qwen4exp` architecture details were cross-checked against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
