> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is an experimental, zero-Python CUDA C++17 inference engine built for hardware benchmarking and educational exploration of **Qwen 4 (`Qwen/Qwen4-35B-A3B`)** on consumer 8 GB GPUs. Always validate mission-critical outputs against official reference implementations ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) / `llama.cpp`).

# qwen4-cuda

**Zero-Python CUDA C++17 Inference Engine for Qwen 4 (`Qwen4-35B-A3B`, 57B Total Parameters) on a 2018 8 GB RTX 2070 (`sm_75`)**

`qwen4-cuda` runs the full **57B-parameter** `Qwen4-35B-A3B` flagship (35B MoE with 256 routed experts + 20.5B Engram n-gram table + built-in Layer-40 MTP speculative drafter + Hyper-Connections + 30 Gated DeltaNet layers + 10 Qwen Sparse Attention layers) in pure C++17/CUDA with **zero Python, zero PyTorch, and zero `llama.cpp` runtime dependencies**.

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Verified Solo RTX 2070 (8 GB, `sm_75`, PCIe 3.0 ×16) Benchmarks

Model: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`: `20.52 GB` trunk+MTP + `11.52 GB` Engram table = `32.04 GB` on NVMe, 8K context `--max-ctx 8192`).

| Mode / Optimization Stage | Prefill (tok/s) | Decode (tok/s) | GPU Expert Cache Hit Rate | Built-in MTP Accept |
|---|---:|---:|---:|---:|
| Dense 27B/31B Q4 (PCIe 3.0 ×16 physics ceiling) | ~4–6 | ~1.0–2.0 | N/A | N/A |
| `qwen4-cuda` v1 (Cold 9P, 1-lane/superblock) | 0.5 | 0.52 | 62.9% | — |
| `qwen4-cuda` v1 (Warm RAM+VRAM, 1-lane/superblock) | 5.5 | 3.29 | 64.7% | — |
| `qwen4-cuda` v2 (32-Lane Coop `__dp4a` + Split Trunk/MTP) | 11.5 | 4.38 | 71.1% | — |
| `qwen4-cuda` v3 (Zero-Spill Grouped MoE + Tier-1.5 Pinned) | 17.3 | 8.64 | 75.2% | — |
| **`qwen4-cuda` v4 (8-Warp INT8 GQA + Built-in MTP-k3, 8K Ctx)** | **20.1** | **10.05** | **75.7% (up to 77.7%)** | **2.88–3.20 tok/step** |

### Kernel Verification (`make test` — 19 / 19 PASSED)
* **All 5 Turing `__dp4a` 32-Lane Cooperative Superblock Kernels** (`Q8_0`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`) at `M=1` & `M=4`: `0.26%–0.40%` relative L2 vs exact FP32 reference.
* **FP32 / F16 / BF16 MatMul:** `0.000000` relative L2.
* **Register-Tiled Gated DeltaNet (`M=4` vs `4×(M=1)`):** `0.00e+00` max abs diff.
* **PLE / Engram Dilated Causal Conv (`K=4, dil=3`, `M=4` vs `4×(M=1)`):** `0.00e+00` max abs diff.
* **8-Warp Shared-KV INT8 + `__dp4a` GQA (8:1) FlashDecoding:** `0.00451` relative L2 (**`46.9 dB` SNR** vs exact FP32, cutting KV VRAM & KV bandwidth in half!).

---

## Architecture & RTX 2070 (`sm_75`) Engineering Highlights

1. **4-Tier Adaptive MoE Memory Hierarchy (`7.51 / 8.00 GiB` VRAM, 8K Context):**
   * **Tier 1 (`3.81 GiB` GPU GDDR6 @ `448 GB/s`):** Dynamic O(1) LRU cache holding **`2,384` hot routed experts** (`2,317` compact `1.62 MiB` trunk experts + `67` dedicated `2.06 MiB` MTP experts), achieving **`75–78%` cache hit rate** on real text & C++ code.
   * **Tier 1.5 (`512 MiB` Pinned Host RAM @ `12.05 GB/s`):** Zero-copy PCIe 3.0 ×16 DMA pool for recently-evicted hot experts (zero CPU `memcpy`).
   * **Tier 2 (`12.91 GiB` Host RAM LRU):** Holds `99.5%` of the entire 35B MoE model in RAM+VRAM with an 8-thread parallel staging pool.
   * **Tier 3 (NVMe `pread` Cold Tail + `11.52 GB` Engram Table):** **0 MB VRAM** for the 20.5B Per-Layer N-gram Embedding table (16 × 72-byte `IQ4_NL` O(1) lookups per token + 11 MB hot-row CPU hash cache) and **0 MB VRAM** for `token_embd`.
2. **Triple-Overlapped Async Compute + PCIe 3.0 DMA Pipeline:**
   * After router top-8 selection, `compute_stream` immediately executes the **Shared Expert + all Tier-1 GPU-Resident Hit Experts** while an 8-thread host pool + dedicated `copy_stream` asynchronously stage & DMA only the deduplicated cache-miss experts.
3. **Zero-Spill 32-Lane Cooperative Turing `__dp4a` Kernels:**
   * All 32 warp lanes cooperate on each 256-element GGML superblock (`100%` lane occupancy even at `K=512`, `128-byte` coalesced GDDR6 transactions), unpacking weight blocks once across multi-token batches (`M=3..4` MTP / `M=8` prefill) with compile-time unrolling for zero local-memory spills.
   * *(Bonus bug caught via `cuobjdump -sass`: removed `#pragma pack(1)` from naturally zero-padded GGML structs after catching a `ptxas` codegen bug on packed `uint16_t` stores, upgrading internal `block_q8_1` scales to 4-byte aligned FP32!)*
4. **8-Warp Shared-KV INT8 + `__dp4a` GQA (8:1) FlashDecoding:**
   * Qwen 4's 10 full/QSA layers use 16 Q heads and 2 KV heads (`8:1` GQA). One 256-thread block (8 warps) loads each INT8 K/V vector once into shared memory for all 8 query heads (`16×` less KV traffic vs FP16 per-head reads), keeping 8K-context backbone+state at just **`3.70 GiB` VRAM**.
5. **Built-in Layer-40 MTP Speculative Decoding with 0.3 ms Exact State Rollback:**
   * Primes the native Layer-40 MTP KV cache during prefill, drafts 2–3 tokens per step (`2.88–3.20` mean accepted tokens/step), verifies all `K+1` tokens in one grouped-MoE parallel pass, and rolls back rejected Gated DeltaNet + PLE conv states in `< 0.3 ms` via trace replay (zero wasted MoE recomputation).

---

## Build & Usage

### Requirements
* CUDA Toolkit (`nvcc`, tested on CUDA 11.8+, `sm_75` Turing — edit `ARCH` in [Makefile](file:///home/suzunik/qwen4-cuda/Makefile) for Ampere/Ada/Blackwell)
* `g++` with C++17 support
* `Qwen4-35B-A3B` GGUF weights (e.g., `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` shards 1 & 2)

### Build & Verify Kernels
```bash
make -j8 all
make test
```

### Run CLI, Interactive Chat, OpenAI Server, or Benchmark
```bash
# Single prompt (auto-detects shard 2 Engram table in same folder)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --mtp --draft-k 3 --max-tokens 256 \
  --prompt "Write a lock-free C++17 SPSC ring buffer."

# Interactive multi-turn chat (warm GPU LRU cache across turns!)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --chat --mtp

# OpenAI-compatible HTTP server (/v1/chat/completions)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --serve 8080 --mtp

# Built-in Cold vs Warm-Std vs Warm-MTP benchmark suite (with optional --profile breakdown)
./qwen4-cuda --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --bench --max-tokens 96 --max-ctx 8192
```

---

## License & Attribution

* Licensed under the **Apache License 2.0** (see [LICENSE](file:///home/suzunik/qwen4-cuda/LICENSE)), aligned with upstream **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (Apache-2.0).
* GGUF quantization block specifications & `qwen4exp` graph architecture reference verified against [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT).
