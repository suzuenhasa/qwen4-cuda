> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is an experimental, zero-Python CUDA C++17 inference engine built for hardware benchmarking and educational exploration of **Qwen 4 (`Qwen/Qwen4-35B-A3B`)** on consumer 8 GB GPUs. Always validate mission-critical outputs against official reference implementations ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) / `llama.cpp`).

# qwen4-cuda

**Zero-Python CUDA C++17 Inference Engine for Qwen 4 (`Qwen4-35B-A3B`, 57B Total Parameters) on a 2018 8 GB RTX 2070 (`sm_75`)**

`qwen4-cuda` runs the full **57B-parameter** `Qwen4-35B-A3B` flagship (35B MoE with 256 routed experts + 20.5B Engram n-gram table + built-in Layer-40 MTP speculative drafter + Hyper-Connections + 30 Gated DeltaNet layers + 10 Qwen Sparse Attention layers) in pure C++17/CUDA with **zero Python, zero PyTorch, and zero `llama.cpp` runtime dependencies** — and ships with **three selectable MoE execution engines** (`--streaming`, `--hybrid`, and `--vram-only`).

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Verified Solo RTX 2070 (8 GB, `sm_75`, PCIe 3.0 ×16 + Ryzen 7 2700X) Benchmarks

Model: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`: `20.52 GB` trunk+MTP + `11.52 GB` Engram table = `32.04 GB`, 8K context `--max-ctx 8192`, cold load `11.4 s` on native ext4 vs `25.4 s` on WSL2 `/mnt/c` 9P).

| Mode | Quality | Prefill (tok/s) | Decode (tok/s) | GPU Expert Cache Hit | PCIe / 96 tok | MTP Accept |
|---|---|---:|---:|---:|---:|---:|
| Dense 27B/31B Q4 (PCIe ceiling) | Full | ~4–6 | ~1.0–2.0 | N/A | ~1,500 GiB | — |
| `qwen4-cuda` v1 Cold (`/mnt/c` 9P) | Lossless 256-exp | 0.5 | 0.52 | 62.9% | 17.08 GiB | — |
| **`--hybrid` (AVX2 CPU-Miss + LFU)** | **Lossless 256-exp** | **10.6** | **6.68** | **76.6%** | **0.87 GiB (-94%!)** | **2.57 tok/step** |
| **`--streaming` (4-Tier LRU + DMA, default)** | **Lossless 256-exp** | **17.3** | **8.64** | **75.2%** | **14.29 GiB** | — |
| **`--streaming --mtp --draft-k 3`** | **Lossless 256-exp** | **20.1** | **10.05** | **75.7% (77.7% peak)** | **16.50 GiB** | **2.88–3.20 tok/step** |
| `--vram-only` *(Zero-Sync 57/256 pruned)* | Degraded* | 70.6 | 27.62 | 100% (GPU-only) | **0.00 GiB** | — |
| `--vram-only --mtp --draft-k 3` *(Zero-Sync)* | Degraded* | **84.0** | **36.13** | 100% (GPU-only) | **0.00 GiB** | **3.00 tok/step** |

> *\*Honest experimental finding on `--vram-only`:* Hard-pruning 78% of experts (`256 → 57` experts/layer) to fit `IQ4_XS` 100% in 8 GB VRAM unlocks **`36.13 tok/s` decode / `84.0 tok/s` prefill** with zero PCIe traffic, but causes repetitive output looping without fine-tuning/REAP merging — demonstrating that Qwen 4 distributes core English/coding syntax across far more than 57 experts/layer. For **100% lossless full-quality Qwen 4**, use `--streaming --mtp` (fastest lossless) or `--hybrid` (`17×` lower PCIe traffic).

### Kernel Verification (`make test` — 23 / 23 PASSED)
* **All 5 Turing `__dp4a` 32-Lane Cooperative Superblock GPU Kernels** (`Q8_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) at `M=1` & `M=4`: `0.26%–0.40%` relative L2 vs exact FP32 reference.
* **All 4 Ryzen `AVX2+FMA+F16C` (`VPSHUFB` + `vpmaddubsw`) CPU Kernels** (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`): `0.35%–0.49%` relative L2 vs exact FP32 reference.
* **FP32 / F16 / BF16 MatMul:** `0.000000` relative L2.
* **Register-Tiled Gated DeltaNet & PLE Dilated Causal Conv (`M=4` vs `4×(M=1)`):** `0.00e+00` max abs diff.
* **8-Warp Shared-KV INT8 + `__dp4a` GQA (8:1) FlashDecoding:** `0.00451` relative L2 (**`46.9 dB` SNR** vs exact FP32).

---

## Architecture & RTX 2070 (`sm_75`) Engineering Highlights

1. **Three Selectable MoE Execution Engines:**
   * **`--streaming` (Default — Fastest 100% Lossless):** 4-Tier GPU GDDR6 LRU (`3.81 GiB` = `2,384` hot experts, `76–78%` hit rate) → Tier-1.5 Pinned RAM (`512 MiB` @ `12.05 GB/s`) → Tier-2 Host RAM (`14.3 GiB`, `100%` of remaining experts) → NVMe `pread`. Shared Expert + GPU Hit Experts overlap asynchronously with 8-thread staging & `copy_stream` DMA.
   * **`--hybrid` (Lossless Heterogeneous CPU+GPU — 17× Less PCIe Traffic):** Computes cold cache misses in-place on 8-thread **Ryzen AVX2+FMA+F16C** (`VPSHUFB` 32-way non-linear `IQ4_XS` lookup!) while the RTX 2070 computes Shared + Hit experts, returning only `8 KB/tok` over PCIe and LFU-promoting genuinely hot experts in the background.
   * **`--vram-only` (Zero-Sync All-in-VRAM Experimental Mode):** Calibrates top experts on English+Code (`--profile-file`), permanently pins `2,347` experts in GDDR6, masks non-resident experts inside `moe_router_topk`, and builds grouped MoE tasks on-GPU (`moe_build_vram_groups_gpu`) with **zero `cudaStreamSynchronize` across all 40 layers** (`84.0 tok/s` prefill, `36.13 tok/s` decode).
2. **Zero-VRAM `11.52 GB` Engram N-gram Table & `token_embd`:**
   * Auto-detects native Linux ext4 (`mmap` with `MADV_RANDOM`) vs WSL2 `/mnt/*` 9P (`pread`), paired with an 11 MB CPU hot-row hash cache — **0 MB GPU VRAM**!
3. **Zero-Spill 32-Lane Cooperative Turing `__dp4a` Kernels & 8-Warp INT8 GQA FlashDecoding:**
   * 100% lane occupancy at `K=512..8192` with 128-byte coalesced GDDR6 loads, compile-time unrolled multi-token weight reuse, and 8-warp Shared-KV INT8 GQA (`46.9 dB` SNR, 8K ctx in `3.70 GiB` backbone+state VRAM).
   * *(Caught & fixed a real `nvcc`/`ptxas` `#pragma pack(1)` 16-bit store codegen bug via `cuobjdump -sass`.)*
4. **Built-in Layer-40 MTP Speculative Decoding with `< 0.3 ms` Exact State Rollback:**
   * Primes MTP KV during prefill, drafts 2–3 tokens/step (`2.88–3.20` mean accepted tokens/step), and replays rejected DeltaNet + PLE conv states from a 6 MB GPU trace without recomputing MoE.

---

## Build & Usage

```bash
make -j8 all
make test

# Fastest 100% lossless interactive chat (default --streaming + built-in MTP)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --chat --streaming --mtp --draft-k 3 --max-ctx 8192

# Lossless Hybrid AVX2 + LFU mode (17x less PCIe traffic!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --prompt "Explain C++17 acquire-release memory ordering." --hybrid --mtp

# Experimental 100% All-in-VRAM pruned mode (84 tok/s prefill / 36 tok/s decode)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --vram-only --profile-file en_code.profile --mtp --draft-k 3

# OpenAI-compatible HTTP server (/v1/chat/completions)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --serve 8080 --mtp
```

---

## License & Attribution

* Licensed under the **Apache License 2.0** (see [LICENSE](file:///home/suzunik/qwen4-cuda/LICENSE)), aligned with upstream **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Apache-2.0).
* GGUF quantization block specifications & `qwen4exp` graph architecture reference verified against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
