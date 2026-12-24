# qwen4-cuda

A standalone C++17 and CUDA inference engine for running **Qwen 4 (`Qwen4-35B-A3B`)** on consumer NVIDIA GPUs (`sm_75` Turing, `sm_89` Ada Lovelace, and `sm_120` Blackwell) starting at 8 GB VRAM, with no Python, PyTorch, or `llama.cpp` runtime dependencies.

`Qwen4-35B-A3B` consists of a 35.9B-parameter Mixture-of-Experts transformer (40 layers, 256 routed experts per layer with top-8 active, 30 Gated DeltaNet layers, 10 Sparse Attention layers, Hyper-Connections, and an optional Layer-40 MTP head) paired with a separate 20.5B-parameter Engram n-gram lookup table, for 56.4B parameters total. Because the full model is 24–32 GB quantized, `qwen4-cuda` keeps the dense backbone and hot experts in VRAM, reads the 20.5B Engram table directly via `mmap` using 0 MB of VRAM, and streams or CPU-offloads cold experts on demand.

![qwen4-cuda RTX 2070 Benchmark](qwen4_cuda_rtx2070.png)

---

## Benchmarks

All runs use `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_XS` 12.95 GB trunk or 4-bit `UD-IQ4_XS` 20.52 GB trunk + shared 11.52 GB Engram shard) with all 256 routed experts active (no expert pruning) and optional `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` speculative decoding (161.9 MiB VRAM). Full version history (`v1`–`v16`), cold-start runs, per-policy sweeps, and kernel microbenchmarks are in [BENCHMARKS.md](BENCHMARKS.md).

### Warm Steady-State Decode (`--bench`, 96 tokens, 8K context)

| GPU & OS | Quant | Experts in VRAM | Prefill (tok/s) | `M=1` Decode (no spec) | Speculative Decode (`DFlash2`) | Greedy Match |
|---|---|---:|---:|---:|---:|---|
| **RTX 2070 8 GB** (Native Linux, `sm_75`) | `UD-IQ2_XS` | 43.9% | 189.6 | 53.20 tok/s | **117.81 tok/s** | 96/96 exact |
| **RTX 2070 8 GB** (Native Linux, `sm_75`) | `UD-IQ4_XS` (4-bit) | 27.1% | 97.1 | 31.75 tok/s | **50.31 tok/s** (41.64 GPU-only) | 96/96 exact (GPU) |
| **RTX 2070 8 GB** (WSL2 Windows, `sm_75`) | `UD-IQ2_XS` | 34.5% | 98.7 | 35.93 tok/s | **81.83 tok/s** (`--casd`) | 96/96 exact |
| **RTX 4070 12 GB** (Native Linux, `sm_89`) | `UD-IQ2_XS` | 82.4% | 497.3 | 98.81 tok/s | **251.99 tok/s** | 96/96 exact |
| **RTX 4070 12 GB** (Native Linux, `sm_89`) | `UD-IQ4_XS` (4-bit) | 50.9% | 430.4 | 90.73 tok/s | **160.17 tok/s** (151.43 GPU-only) | 96/96 exact (GPU) |
| **RTX 5070 12 GB** (Native Linux, `sm_120`) | `UD-IQ2_XS` | 82.2% | 665.2 | 137.05 tok/s | **323.92 tok/s** (1-Graph) | 96/96 exact |
| **RTX 5070 12 GB** (Native Linux, `sm_120`) | `UD-IQ4_XS` (4-bit) | 50.8% | 480.4 | 115.20 tok/s | **226.12 tok/s** | 96/96 exact |
| **RTX 5090 32 GB** (Native Linux, `sm_120`) | `UD-IQ2_XS` | 100.0% | 1,122.0 | 210.72 tok/s | **528.89 tok/s** (1-Graph) | 96/96 exact |
| **RTX 5090 32 GB** (Native Linux, `sm_120`) | `UD-IQ4_XS` (4-bit) | 100.0% | 1,032.8 | 197.07 tok/s | **419.92 tok/s** (1-Graph) | 96/96 exact |

### Controlled 4-Domain Unseen-Prompt Decode (`--bench-unseen`, 384 unseen tokens)

Resets the Tier-1 VRAM cache and frequency counters before every policy, warms on one C++ prompt, then evaluates four unrelated unseen domains (2D plasma physics, Python `asyncio`, GWAS genetics, Late Bronze Age history; 96 tokens each).

| GPU & OS | Quant | `M=1` Ref (tok/s) | Best Speculative (tok/s) | Best Policy | GPU Hit | Greedy Match |
|---|---|---:|---:|---|---:|---|
| **RTX 2070 8 GB** (WSL2, `sm_75`) | `UD-IQ4_XS` | 9.16 | **10.82** | `--casd` | 47.5% | 384/384 exact |
| **RTX 2070 8 GB** (WSL2, `sm_75`) | `UD-IQ2_XS` | 17.45 | **23.65** (`23.19` `--casd`) | `C=0.50` / `--casd` | 61.5% | 384/384 exact |
| **RTX 2070 8 GB** (Linux, `sm_75`) | `UD-IQ2_XS` | 41.96 | **59.14** (`58.81` `--casd`) | `C=0.35` / `--casd` | 72.7% | 384/384 exact |
| **RTX 4070 12 GB** (Linux, `sm_89`) | `UD-IQ4_XS` | 70.59 | **92.80** | `C=0.35` | 79.0% | 384/384 exact |
| **RTX 4070 12 GB** (Linux, `sm_89`) | `UD-IQ2_XS` | 95.63 | **168.12** | `C=0.35` | 97.8% | 384/384 exact |
| **RTX 5070 12 GB** (Linux, `sm_120`) | `UD-IQ4_XS` | 97.64 | **141.56** (195.8 peak OCP) | `C=0.35` | 80.1% | 384/384 exact |
| **RTX 5070 12 GB** (Linux, `sm_120`) | `UD-IQ2_XS` | 127.99 | **225.34** (292.5 peak GWAS) | `--casd` | 97.8% | 384/384 exact |
| **RTX 5090 32 GB** (Linux, `sm_120`) | `UD-IQ4_XS` | 167.82 | **293.84** (355.6 peak OCP) | `--casd` / `C=0.50` | 98.4% | 384/384 exact |
| **RTX 5090 32 GB** (Linux, `sm_120`) | `UD-IQ2_XS` | 182.14 | **342.41** (459.6 peak GWAS) | `--casd` | 98.3% | 384/384 exact |

See [BENCHMARKS.md](BENCHMARKS.md) for the complete version progression (`v1` 0.52 tok/s through `v16`), per-policy comparisons (`No-Spec` vs `K=7` vs `C=0.35` vs `C=0.50` vs `CASD`), hybrid CPU+GPU runs, and pure-GPU kernel timings.

---

## How It Works

### Cache-Aware Speculative Decoding (`--casd`) & Recurrent State Replay
* **Cache-aware horizon selection (`include/casd.h`, `src/casd.cpp`):** Records observed 40x8 token-to-expert routing, queries `ExpertCache` live to separate Tier-1 VRAM hits, Tier-1.5/2 RAM misses, and Tier-3 disk misses with batch deduplication, and picks the verification horizon `k* in {0..7}` maximizing expected committed tokens per millisecond. Self-calibrates hardware latencies `(T0, c_ram, c_disk)` online via 3x3 ridge normal equations and Brier confidence SGD, skipping speculation (`k = 0`) when draft 1's expected gain does not justify its miss cost.
* **Recurrent state snapshot & accepted-token replay:** Snapshots Gated DeltaNet and causal-conv states before parallel verification (`k >= 1`), records lightweight per-token recurrent inputs during the forward pass, and on partial rejection restores the snapshot and replays only accepted tokens without redoing any matmul or MoE work.

### MoE Execution Modes
* **`--streaming` (GPU-only, deterministic):** Keeps hot experts in VRAM under aging-LFU with 48 transient scratch slots to prevent one-off misses from polluting hot slots. Misses stream over PCIe from page-locked host RAM (or regular RAM / NVMe on first access). Optional `--coexec` splits misses between GPU DMA and CPU AVX2 threads.
* **`--hybrid` (GPU hits + CPU misses):** Runs GPU cache hits and shared experts on the GPU while evaluating cold misses in place on CPU AVX2/FMA threads, sending only 8 KB/token outputs across PCIe while asynchronously promoting hot experts to VRAM.

### GPU & CPU Kernel Design (`sm_75` / `sm_89` / `sm_120` Inline PTX + Tensor Cores + AVX2)
* **Architecture-tiered INT8 Tensor Cores & Async DMA:** Uses `mma.sync.aligned.m8n8k16` on Turing (`sm_75`), upgrades automatically to 2-stage `cp.async.cg.shared.global` + `mma.sync.aligned.m16n8k32`/`m16n8k16` + `L1::evict_first.L2::256B` + `redux.sync` warp reductions on Ampere/Ada (`sm_80+`), and adds direct-register 256-bit `ld.global.nc.v8.f32`/`st.global.v8.f32` (`LDG.256`/`STG.256`) on Blackwell (`sm_120`, CUDA 12.9+ / PTX 8.8; details in [docs/ptx_arch_roadmap.md](docs/ptx_arch_roadmap.md)).
* **Zero-spill SMEM-grid typed MoE kernels (`IQ2_*`, `IQ3_*`, `IQ4_XS`, `Q4_K`):** Stages `ExpertGroupTask` descriptors and GGML IQ codebook tables in shared memory (`STACK: 0` across all typed MoE and IMMA kernels), uses single-instruction `prmt.b32` and `lop3.b32(..., 0xD8)` register unpacking, and tiles `MoE Down` at 64 rows/CTA with deterministic, atomic-free partial reduction.
* **Full-Trunk 1-Graph Zero-Sync & GPU-First Overlapping Hits:** Maintains a live 40 KB GPU mirror of the VRAM expert slot table updated stream-ordered via sparse kernel patches. When warm (zero misses on the prior step), all 40 layers plus the LM head launch in a single `cudaGraphLaunch` with zero per-layer CPU-GPU syncs, aborting and restoring recurrent snapshots cleanly on any miss. During active streaming, per-layer graphs launch the shared expert and VRAM-hit routed experts before the CPU syncs on router output, overlapping host planning and PCIe DMA behind GPU compute.
* **Vectorized FP, warp-parallel routing, parallel argmax, and SM occupancy:** Uses 128-bit `float4`/`uint4` Split-K kernels for FP32/FP16/BF16 matrices (`shexp_sc`, router, QSA indexer), 32-lane register warp-butterfly top-8 routing, 2-stage 64-CTA `float4` vocab argmax, and 8-row `coop4` dispatch for medium/small-`N` `Q6_K` (`N < 16384`) and `Q4_K`/`Q5_K` (`N < 1024`) layers.
* **Long-context sparse attention (`--max-ctx` up to 64K+):** Uses a 256-thread parallel binary-search top-K QSA indexer backed by a global scratch buffer, holding 32K–64K INT8 KV caches on 8 GB GPUs (verified 100% verbatim needle recall at 14,699 tokens in `--max-ctx 32768`, and 48.53 tok/s warm decode in `--max-ctx 65536`).
* **Memory safety:** Queries `nvidia-smi` at startup to stay within true physical free VRAM (avoiding silent WDDM spillover on WSL2) and calls `posix_fadvise(POSIX_FADV_DONTNEED)` after expert reads to avoid duplicating weights in the OS page cache.

### Unit Tests (`make test` — 120 / 120 passing)
Verifies all 10 quantized GPU matmul kernels (`Q8_0`, `IQ4_XS`, `IQ3_*`, `IQ2_*`, `Q4_K`, `Q5_K`, `Q6_K`), vectorized/Split-K `FP32`/`F16`/`BF16`, all 9 CPU AVX2 kernels, all 7 zero-spill typed GPU MoE kernels vs. CPU AVX2 (`rel_L2 = 0.000000`), fused `Q8_1` epilogues, atomic-free MoE reduction, GPU slot-table updates and `moe_build_vram_groups_gpu` (all-hit, abort-on-miss, early-exit, partial-hit), warp-parallel `moe_router_topk`, 2-stage `float4` `argmax_f32`, DeltaNet/PLE multi-token parity, INT8 GQA FlashDecoding (`46.9 dB` SNR), and the `CASD` controller.

---

## Build & Usage

```bash
# Default builds for Turing (sm_75); pass ARCH=-arch=sm_89 (Ada) or ARCH=-arch=sm_120 (Blackwell)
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
