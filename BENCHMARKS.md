# qwen4-cuda Full Benchmarks

Complete version-by-version benchmark history (`v1`–`v16`), pure-GPU kernel microbenchmarks, and per-policy unseen-prompt sweeps for `Qwen4-35B-A3B`. For the concise summary and usage guide, see [README.md](README.md).

All runs use 8K context (`--max-ctx 8192`, or `4096` for `--bench-unseen`), 96 output tokens per prompt, all 256 routed experts active (no expert pruning except the legacy `--vram-only` row), and the `unsloth/Qwen4-35B-A3B-GGUF` weights with the shared 11.52 GB Engram shard and optional `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` drafter (161.9 MiB VRAM):

* **`UD-IQ2_XS`** (12.95 GB trunk + 11.52 GB Engram): Attention, Gated DeltaNet, routers, embeddings, and the LM head remain at higher precision (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`F16`/`BF16`), while routed experts use mixed `IQ2_XS`/`IQ2_S`/`IQ3_XXS` (1.02 MiB per expert slot).
* **`UD-IQ4_XS`** (20.52 GB trunk + 11.52 GB Engram): 4-bit `IQ4_XS`/`Q4_K` routed experts (1.62 MiB per expert slot).

---

## 1. Native Linux — RTX 2070 8 GB (`sm_75`, PCIe 3.0 x16)

Without Windows WDDM overhead, about 1.0 GiB of extra GDDR6 is available for the GPU expert cache (4,504 / 10,240 experts = 44.0% for `UD-IQ2_XS`; 2,738–2,770 / 10,240 = 26.7–27.1% for `UD-IQ4_XS`), and all 10,240 experts fit in page-locked host RAM for direct PCIe DMA. (`v10`–`v11` and `v16` measured on Xeon E5-1680 v3 8C/16T; `v13` measured on Core i7-6850K 6C/12T with `CUDA_VISIBLE_DEVICES=0`, PCIe 3.0 x16.)

| Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| **v16 `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, GPU-only)** | **237.5** | **115.49** | **95.4%** | **2.24 GiB** | **3.28 tok/step (68.8%)** | **96/96 exact** |
| v16 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, GPU-only) | 217.8 | 112.75 | 93.6% | 3.04 GiB | 3.54 tok/step (65.7%) | 96/96 exact |
| v16 `UD-IQ2_XS` | `--streaming --dflash --casd` (GPU-only) | **242.6** | 111.80 | 95.5% | 2.34 GiB | 3.67 tok/step (64.3%) | 96/96 exact |
| v16 `UD-IQ2_XS` | `--streaming --dflash --coexec 2` (`C=0.35`) | 160.3 | 98.59 | 95.3% | 1.35 GiB | 3.46 tok/step (67.0%) | 96/96 exact |
| v16 `UD-IQ2_XS` | `--hybrid --dflash` (`C=0.35`, steady) | 102.5 | 82.85 | 95.5% | 0.21 GiB | 3.52 tok/step (69.4%) | — |
| **v16 `UD-IQ2_XS`** | **`--streaming` (no drafter, `M=1` ref, GPU-only)** | **203.1** | **64.98** | **92.5%** | **3.00 GiB** | — | **Reference** |
| v16 `UD-IQ2_XS` | `--streaming --dflash` (cold start, 6,171 disk reads) | 36.2 | 49.53 | 80.3% | 7.57 GiB | 3.54 tok/step (65.7%) | 96/96 exact |
| **v16 `UD-IQ4_XS`** | **`--streaming --dflash --casd` (4-bit, GPU-only)** | **119.6** | **66.94** | **84.6%** | **11.26 GiB** | **2.69 tok/step (69.3%)** | **96/96 exact** |
| v16 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.35`, 4-bit, GPU-only) | 117.6 | 64.29 | 82.8% | 12.44 GiB | 2.85 tok/step (67.0%) | 96/96 exact |
| v16 `UD-IQ4_XS` | `--streaming --dflash` (`C=0.50`, 4-bit, GPU-only) | 119.5 | 63.05 | 84.2% | 11.79 GiB | 2.58 tok/step (67.4%) | 96/96 exact |
| v16 `UD-IQ4_XS` | `--streaming --dflash --coexec auto` (`K=5`, 4-bit) | 139.2 | 64.69 | 81.5% | 6.51 GiB | 3.33 tok/step (64.8%) | — |
| v16 `UD-IQ4_XS` | `--hybrid --dflash` (`C=0.35`, 4-bit) | 97.8 | 51.79 | 83.4% | 0.18 GiB | 2.91 tok/step (66.3%) | — |
| **v16 `UD-IQ4_XS`** | **`--streaming` (no drafter, `M=1` ref, 4-bit)** | **104.8** | **47.37** | **80.2%** | **12.78 GiB** | — | **Reference** |
| v16 `UD-IQ4_XS` | `--streaming --dflash` (cold start, 6,062 disk reads) | 34.7 | 38.59 | 68.7% | 19.16 GiB | 2.85 tok/step (67.0%) | 96/96 exact |
| **v13 `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, GPU-only)** | 189.6 | **117.81** | 95.2% | 2.12 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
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

---

## 2. Scaling to 12 GB & 32 GB VRAM — Ada Lovelace & Blackwell (`sm_89` / `sm_120`)

* **12 GB VRAM (RTX 4070 `sm_89` / RTX 5070 `sm_120`):** Holds 82.2–82.4% of `UD-IQ2_XS` experts (8,419–8,437 / 10,240) and 50.8–50.9% of 4-bit `UD-IQ4_XS` experts (5,203–5,215 / 10,240) in VRAM, with 100% of both quants pinned in host RAM.
* **32 GB VRAM (RTX 5090 `sm_120`, 1,792 GB/s GDDR7, PCIe 5.0 x16):** Holds 100.0% of all 10,240 experts in VRAM for both `UD-IQ2_XS` (10.23 GiB experts + 3.15 GiB backbone/state) and `UD-IQ4_XS` (16.25 GiB experts + 3.31 GiB backbone/state).

### Pure-GPU Kernel Microbenchmarks (`sm_89` vs `sm_120`, `cudaEvent`)

| Kernel & Shape | RTX 4070 `v13` (`m8n8k16`) | RTX 4070 `v14` (`sm_80+` PTX) | RTX 5070 `v15`/`v16` (`sm_120`) | Notes |
|---|---:|---:|---:|---|
| `Q4_K` `6144 x 2048` (`M=8`) | 18.23 us | **13.98 us** (1.30x) | **9.66 us** | 2-stage `cp.async.cg` + `m16n8k32` (506 / 733 GB/s) |
| `Q5_K` `4096 x 2048` (`M=8`) | 13.79 us | **11.40 us** (1.21x) | **9.44 us** | 2-stage `cp.async.cg` + `m16n8k32` (506 / 611 GB/s) |
| `Q6_K` `2048 x 4096` (`M=1` / `M=5`) | 24.73 us (`M=8`) | 22.89 us (`M=8`) | **13.18 / 16.03 us** | `v16` 8-row `coop4` vs 32-row IMMA on `N < 16384` (1.84–1.88x) |
| `Q6_K` `512 x 2048` (`qsa_kv`, `M=1` / `M=5`) | — | — | **3.33 / 3.89 us** | `v16` 8-row `coop4` vs 11.43 / 14.08 us IMMA (3.43–3.62x) |
| `Q6_K` `LMHead` `248320 x 2048` (`M=4`) | 921.05 us | **900.86 us** | **676.02 us** | 417 MB read: 91–92% of GDDR6X / GDDR7 peak |
| `Q8_0` `12288 x 2048` (`M=1` / `M=16`) | 27.80 / 91.86 us | **26.61 / 66.32 us** | **18.35 / 53.11 us** | `SmemBCF` L2 decode (1,455 GB/s) + aligned `LDG.64` `m16n8k32` |

### End-to-End 12 GB & 32 GB Results (`--bench`, 96 tokens, warm unless noted)

* **RTX 5090 32 GB (`sm_120`, `v16`):** GDDR7 1,792 GB/s, PCIe 5.0 x16, Xeon Gold 6530.
* **RTX 5070 12 GB (`sm_120`, `v15` and `v16` on identical host):** GDDR7 672 GB/s, PCIe 5.0 x16 (50.1 GB/s), EPYC 3.6 GHz.
* **RTX 4070 12 GB (`sm_89`):** `v13` on Ryzen 9 5900X + PCIe 4.0 x16 (24.7 GB/s); `v14` head-to-head vs `v13` on an 8-core 4.9 GHz host + 12.1 GB/s PCIe (`M=1` 95.28 to 98.81 tok/s, prefill 471.6 to 497.5 tok/s, speculative step latency 16.81 to 16.09 ms/step).

| GPU, Version & Quant | Mode (96 tok, warm unless noted) | Prefill (tok/s) | Decode (tok/s) | GPU Hit | PCIe Traffic | Speculative Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---:|---|
| **RTX 5090 32 GB `v16` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.35`, 1-Graph)** | **1,122.0** | **528.89** | **100.0%** | **0.00 GiB** | **4.17 tok/step (71.6%)** | **96/96 exact** |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 1-Graph) | 1,118.2 | 523.63 | 100.0% | 0.00 GiB | 4.00 tok/step (77.4%) | 96/96 exact |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref, 1-Graph) | 904.9 | **210.72** | 100.0% | 0.00 GiB | — | Reference |
| RTX 5090 32 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (cold start, 6,164 disk reads) | 66.0 | 105.93 | 83.0% | 6.16 GiB | 4.17 tok/step (71.6%) | 96/96 exact |
| **RTX 5090 32 GB `v16` `UD-IQ4_XS`** | **`--streaming --dflash` (`C=0.35`, 4-bit, 1-Graph)** | **1,032.8** | **419.92** | **100.0%** | **0.00 GiB** | **3.64 tok/step (65.5%)** | **96/96 exact** |
| RTX 5090 32 GB `v16` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit, 1-Graph) | 664.3 | **197.07** | 100.0% | 0.00 GiB | — | Reference |
| RTX 5090 32 GB `v16` `UD-IQ4_XS` | `--streaming --dflash` (cold start, 6,362 disk reads) | 48.3 | 67.75 | 84.2% | 10.10 GiB | 3.64 tok/step (65.5%) | 96/96 exact |
| **RTX 5070 12 GB `v16` `UD-IQ2_XS`** | **`--streaming --dflash` (`K=5`/`C=0.35`, 1-Graph)** | **665.2** | **323.92** | **100.0%** | **0.00 GiB** | **4.00 tok/step (79.1%)** | **96/96 exact** |
| RTX 5070 12 GB `v16` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 1-Graph) | 662.9 | 322.44 | 100.0% | 0.00 GiB | 4.00 tok/step (77.4%) | 96/96 exact |
| RTX 5070 12 GB `v16` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref, 1-Graph) | 545.0 | **137.05** | 100.0% | 0.00 GiB | — | Reference |
| **RTX 5070 12 GB `v16` `UD-IQ4_XS`** | **`--streaming --dflash` (`C=0.35`, 4-bit, GPU-only)** | **480.4** | **226.12** | **95.6%** | **3.68 GiB** | **3.64 tok/step (65.5%)** | **96/96 exact** |
| RTX 5070 12 GB `v16` `UD-IQ4_XS` | `--streaming --dflash --casd` (4-bit, GPU-only) | 515.8 | 215.97 | 96.9% | 2.68 GiB | 3.40 tok/step (67.3%) | 96/96 exact |
| RTX 5070 12 GB `v16` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit) | 436.7 | **115.20** | 94.8% | 3.31 GiB | — | Reference |
| RTX 5070 12 GB `v15` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, pre-v16 baseline) | 478.0 | 213.90 | 100.0% | 0.00 GiB | 3.28 tok/step (70.2%) | 96/96 exact |
| RTX 5070 12 GB `v14` `UD-IQ2_XS` | `--streaming --dflash --casd` (GPU-only) | 474.0 | 215.63 | 99.9% | 0.05 GiB | 3.73 tok/step (66.4%) | 96/96 exact |
| RTX 5070 12 GB `v15` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref, pre-v16) | 483.8 | 98.30 | 100.0% | 0.00 GiB | — | Reference |
| RTX 5070 12 GB `v14` `UD-IQ2_XS` | `--streaming --dflash` (cold start, 5,935 disk reads) | 62.4 | 98.11 | 83.4% | 5.93 GiB | 3.28 tok/step (70.2%) | 96/96 exact |
| RTX 5070 12 GB `v15` `UD-IQ4_XS` | `--streaming --dflash --casd` (4-bit, pre-v16) | 395.6 | 183.21 | 97.2% | 2.32 GiB | 3.13 tok/step (71.0%) | 96/96 exact |
| RTX 5070 12 GB `v15` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit, pre-v16) | 374.3 | 98.03 | 95.1% | 3.16 GiB | — | Reference |
| RTX 5070 12 GB `v14` `UD-IQ4_XS` | `--streaming --dflash` (cold start, 6,002 disk reads) | 41.3 | 67.31 | 82.7% | 10.21 GiB | 2.50 tok/step (65.5%) | 96/96 exact |
| **RTX 4070 12 GB `v13` `UD-IQ2_XS`** | **`--streaming --dflash` (`C=0.50`, PCIe 4.0)** | **497.3** | **251.99** | **100.0%** | **0.00 GiB** | **4.13 tok/step (84.7%)** | **96/96 exact** |
| RTX 4070 12 GB `v14` `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 16.09 ms/step) | 496.2 | 205.73 | 100.0% | 0.00 GiB | 3.28 tok/step (70.2%) | 96/96 exact |
| RTX 4070 12 GB `v14` `UD-IQ2_XS` | `--streaming` (no drafter, `M=1` ref) | 476.4 | 98.81 | 100.0% | 0.00 GiB | — | Reference |
| **RTX 4070 12 GB `v13` `UD-IQ4_XS`** | **`--hybrid --dflash` (`C=0.50`, 4-bit, PCIe 4.0)** | **430.4** | **160.17** | **97.1%** | **0.06 GiB** | **3.19 tok/step (70.0%)** | — |
| RTX 4070 12 GB `v13` `UD-IQ4_XS` | `--streaming --dflash` (`C=0.35`, 4-bit, PCIe 4.0) | 323.5 | 151.43 | 96.5% | 2.94 GiB | 2.88 tok/step (62.0%) | 96/96 exact |
| RTX 4070 12 GB `v13` `UD-IQ4_XS` | `--streaming` (no drafter, `M=1` ref, 4-bit) | 276.0 | 90.73 | 94.7% | 3.32 GiB | — | Reference |

---

## 3. WSL2 on Windows — RTX 2070 8 GB + Ryzen 7 2700X (`v1`–`v16`)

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
| v12 `UD-IQ2_XS` | `--streaming --dflash --casd` (35.3% VRAM) | 73.1 | 58.32 | — | — | — | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming` (no drafter, 35.3% VRAM, GPU-only) | 63.4 | 33.03 | 87.6% | 4.90 GiB | — | Reference |
| v13 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.35`, 35.3% VRAM) | 78.2 | 62.07 | 89.8% | 4.52 GiB | 4.13 tok/step (74.2%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 35.6% VRAM) | 84.0–88.3 | 70.06–71.94 | 91.0% | 3.80 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v13 `UD-IQ2_XS` | `--streaming --dflash --casd` (35.6% VRAM) | 88.4–89.6 | 73.32–73.51 | 91.4% | 3.62 GiB | 4.13 tok/step (85.7%) | 96/96 exact |
| **v16 `UD-IQ2_XS`** | **`--streaming --dflash --casd` (34.5% VRAM)** | **98.7** | **81.83** | **90.9%** | **3.77 GiB** | **4.13 tok/step (86.7%)** | **96/96 exact** |
| v16 `UD-IQ2_XS` | `--streaming --dflash` (`C=0.50`, 34.5% VRAM) | 94.4 | 79.91 | 90.4% | 4.00 GiB | 4.13 tok/step (84.7%) | 96/96 exact |
| v16 `UD-IQ2_XS` | `--streaming` (no drafter, 34.5% VRAM) | 59.4 | 35.93 | 87.2% | 5.09 GiB | — | Reference |
| Legacy `--vram-only` | Pruned (57/256 experts only, degraded quality) | 84.0 | 36.13 | 100% | 0.00 GiB | 3.00 tok/step | Degraded |

---

## 4. Controlled 4-Domain Unseen-Prompt Benchmark (`--bench-unseen`)

To measure performance without cache leakage across runs, `--bench-unseen` resets the Tier-1 VRAM cache and frequency counters before every policy, warms only on a C++ systems prompt, and then evaluates four unrelated unseen prompts (2D plasma physics, Python `asyncio`, GWAS/HLA genetics, and Late Bronze Age history; 96 tokens each = 384 unseen tokens per policy). Even on the 32 GB RTX 5090, resetting VRAM before each policy means unseen cold experts load once over PCIe 5.0 on first touch.

| Environment, Model & Mode | Policy | Unseen Decode (tok/s) | GPU Hit | Total PCIe / CPU Misses | Draft Accept | Greedy Match |
|---|---|---:|---:|---:|---:|---|
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 182.14 | 97.9% | 3.05 GiB | — | Reference |
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 239.38 | 99.0% | 2.91 GiB | 28.0% | 384/384 exact |
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 340.78 | 98.3% | 2.90 GiB | 66.1% | 384/384 exact |
| Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 331.82 | 98.1% | 2.91 GiB | 74.8% | 384/384 exact |
| **Linux 5090 32 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **342.41** | **98.3%** | **2.90 GiB** | **60.7%** | **384/384 exact** |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 167.82 | 97.9% | 4.87 GiB | — | Reference |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 198.76 | 99.2% | 4.26 GiB | 25.1% | 384/384 exact |
| Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 292.80 | 98.5% | 4.61 GiB | 55.4% | 384/384 exact |
| **Linux 5090 32 GB `v16` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` `--casd` / `C=0.50`** | **293.84** | **98.4%** | **4.71 GiB** | **55.6%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 127.99 | 97.6% | 3.46 GiB | — | Reference |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 167.78 | 98.2% | 4.87 GiB | 28.0% | 384/384 exact |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 224.01 | 97.8% | 3.59 GiB | 66.1% | 384/384 exact |
| Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 217.03 | 97.7% | 3.56 GiB | 74.8% | 384/384 exact |
| **Linux 5070 12 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **225.34** | **97.8%** | **3.74 GiB** | **61.6%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 97.64 | 79.2% | 49.79 GiB | — | Reference |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 103.78 | 81.7% | 67.54 GiB | 25.1% | 384/384 exact |
| **Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **141.56** | **80.1%** | **48.60 GiB** | **55.4%** | **384/384 exact** |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 139.90 | 79.2% | 47.91 GiB | 63.6% | 384/384 exact |
| Linux 5070 12 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 139.55 | 79.7% | 47.47 GiB | 62.3% | 384/384 exact |
| Linux 5070 12 GB `v15` `UD-IQ2_XS` (`--streaming`) | `DFlash2` `--casd` (pre-v16 baseline) | 184.27 | 97.9% | 3.63 GiB | 60.0% | 384/384 exact |
| Linux 5070 12 GB `v15` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` (pre-v16) | 121.93 | 79.9% | 48.97 GiB | 54.1% | 384/384 exact |
| Linux 4070 12 GB `v13` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 95.63 | 97.7% | 3.39 GiB | — | Reference |
| Linux 4070 12 GB `v13` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 116.75 | 98.4% | 4.50 GiB | 28.2% | 384/384 exact |
| **Linux 4070 12 GB `v13` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **168.12** | **97.8%** | **3.47 GiB** | **69.1%** | **384/384 exact** |
| Linux 4070 12 GB `v13` `UD-IQ2_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 162.18 | 98.0% | 3.55 GiB | 56.7% | 384/384 exact |
| Linux 4070 12 GB `v13` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 70.59 | 79.0% | 51.60 GiB | — | Reference |
| Linux 4070 12 GB `v13` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 63.83 | 82.0% | 69.60 GiB | 25.2% | 384/384 exact |
| **Linux 4070 12 GB `v13` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **92.80** | **79.0%** | **51.74 GiB** | **56.2%** | **384/384 exact** |
| Linux 4070 12 GB `v13` `UD-IQ4_XS` (`--streaming`) | `DFlash2` `--casd` (cache-aware) | 92.10 | 78.3% | 52.07 GiB | 61.2% | 384/384 exact |
| Linux 2070 8 GB `v16` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 50.76 | 73.8% | 39.20 GiB | — | Reference |
| Linux 2070 8 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 52.53 | 77.3% | 50.62 GiB | 27.9% | 384/384 exact |
| **Linux 2070 8 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **69.85** | **73.5%** | **37.08 GiB** | **67.2%** | **384/384 exact** |
| Linux 2070 8 GB `v16` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 68.92 | 73.3% | 36.57 GiB | 72.5% | 384/384 exact |
| **Linux 2070 8 GB `v16` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **69.36** | **73.1%** | **36.97 GiB** | **70.2%** | **384/384 exact** |
| Linux 2070 8 GB `v16` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 30.92 | 56.7% | 106.08 GiB | — | Reference |
| Linux 2070 8 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 25.37 | 57.0% | 149.57 GiB | 29.0% | 384/384 exact |
| Linux 2070 8 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 36.71 | 55.7% | 104.85 GiB | 59.9% | 384/384 exact |
| Linux 2070 8 GB `v16` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 36.71 | 55.3% | 103.06 GiB | 65.7% | 384/384 exact |
| **Linux 2070 8 GB `v16` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **38.20** | **56.0%** | **97.65 GiB** | **70.8%** | **384/384 exact** |
| Linux 2070 8 GB `v13` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 41.96 | 75.5% | 36.92 GiB | — | Reference |
| Linux 2070 8 GB `v13` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 34.30 | 76.8% | 50.99 GiB | 28.2% | 384/384 exact |
| **Linux 2070 8 GB `v13` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` static `C=0.35`** | **59.14** | **72.7%** | **36.47 GiB** | **69.1%** | **384/384 exact** |
| Linux 2070 8 GB `v13` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 58.71 | 74.5% | 34.99 GiB | 73.9% | 384/384 exact |
| **Linux 2070 8 GB `v13` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **58.81** | **73.0%** | **36.69 GiB** | **70.7%** | **384/384 exact** |
| WSL2 2070 8 GB `v12` `UD-IQ4_XS` (`--streaming`) | No speculation (`M=1` ref) | 9.16 | 49.4% | 125.50 GiB | — | Reference |
| WSL2 2070 8 GB `v12` `UD-IQ4_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 6.75 | 47.2% | 193.41 GiB | 24.0% | 384/384 exact |
| WSL2 2070 8 GB `v12` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 10.23 | 47.6% | 127.50 GiB | 55.1% | 384/384 exact |
| WSL2 2070 8 GB `v12` `UD-IQ4_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 10.16 | 47.4% | 122.18 GiB | 63.6% | 384/384 exact |
| **WSL2 2070 8 GB `v12` `UD-IQ4_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **10.82** | **47.5%** | **117.18 GiB** | **71.8%** | **384/384 exact** |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--hybrid`) | No speculation (`M=1` ref) | 18.18 | 63.9% | 1.38 GiB / 55,578 CPU | — | Reference |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--hybrid`) | `DFlash2` fixed `K=7` | 15.94 | 66.3% | 1.62 GiB / 71,706 CPU | 29.9% | — |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--hybrid`) | `DFlash2` static `C=0.35` | 21.80 | 63.1% | 1.45 GiB / 54,074 CPU | 60.4% | — |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--hybrid`) | `DFlash2` static `C=0.50` | 21.18 | 62.4% | 1.26 GiB / 51,163 CPU | 71.7% | — |
| **WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--hybrid`)** | **`DFlash2` `--casd` (cache-aware)** | **22.79** | **61.0%** | **1.36 GiB / 52,709 CPU** | **74.2%** | — |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--streaming`) | No speculation (`M=1` ref) | 17.45 | 63.9% | 55.53 GiB | — | Reference |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--streaming`) | `DFlash2` fixed `K=7` | 15.63 | 67.0% | 72.72 GiB | 27.4% | 384/384 exact |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.35` | 22.30 | 62.3% | 53.70 GiB | 63.0% | 384/384 exact |
| WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--streaming`) | `DFlash2` static `C=0.50` | 23.65 | 61.4% | 50.89 GiB | 76.1% | 384/384 exact |
| **WSL2 2070 8 GB `v12` `UD-IQ2_XS` (`--streaming`)** | **`DFlash2` `--casd` (cache-aware)** | **23.19** | **61.5%** | **50.32 GiB** | **79.4%** | **384/384 exact** |

On native Linux `v16` (`RTX 2070`, `UD-IQ2_XS`, 44.5% VRAM residency), cold domain-shift unseen-prompt throughput reaches `69.36–69.85 tok/s` aggregate across all 4 domains (peaking at `87.02 tok/s` on unseen 2D plasma physics and `86.91 tok/s` on unseen GWAS genetics, `384/384` exact), up from `58.81–59.14 tok/s` in `v13`. On 4-bit `UD-IQ4_XS` (27.1% VRAM residency), unthrottled `K=7` slows decode down from `30.92` to `25.37 tok/s` (+41% PCIe traffic), whereas `--casd` skips speculation on 24% of cold-cache steps, reduces PCIe traffic below `M=1` (`97.65` vs `106.08 GiB`), and beats every static policy at `38.20 tok/s` (`51.89 tok/s` peak OCP, `384/384` exact). On WSL2, unthrottled `DFlash2` (`K=7`) is slower than running without speculation (e.g., 6.75 vs. 9.16 tok/s on 4-bit `UD-IQ4_XS`) because rejected draft tokens drag gigabytes of unneeded experts across PCIe; `--casd` adapts automatically without manual threshold tuning, sweeping all 4 unseen domains on 4-bit `UD-IQ4_XS` (+6.5% over `C=0.50`, +60.3% over `K=7`, with 39.4% less PCIe traffic than `K=7` and 6.6% less PCIe traffic than no speculation at all) and winning `--hybrid` overall (+7.6% over `C=0.50`).
