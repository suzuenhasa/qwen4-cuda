#pragma once
#include "ggml_quants.h"
#include <cstdint>
#include <functional>

namespace cpu_moe {

// Quantize x [M, K] FP32 -> Q8_1 [M, K/32] on CPU using AVX2+FMA
void quantize_f32_to_q8_1_cpu(const float* x, block_q8_1* y, int M, int K);

// Compute a single expert's full SwiGLU FFN on CPU (AVX2+FMA) for `n_toks` tokens sharing it:
//   For each t in [0..n_toks-1]:
//     out[tok_idx[t], 0..D-1] += weight[t] * down( SiLU(gate(x[tok_idx[t]])) * up(x[tok_idx[t]]) )
// Supports IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0!
// `parallel_for_fn` runs fn(chunk_idx) across worker threads (chunks = 0..n_chunks-1).
void run_expert_avx2(
    const uint8_t* gate_ptr, GGMLType gate_type,
    const uint8_t* up_ptr,   GGMLType up_type,
    const uint8_t* down_ptr, GGMLType down_type,
    const block_q8_1* x_q8,     // [M, K/32]
    const int32_t* tok_idx,     // [n_toks]
    const float*   weights,     // [n_toks]
    int n_toks,
    int K,                      // 2048
    int inter,                  // 512
    int D,                      // 2048
    float* out_accum,           // [M, D] (caller-owned, accumulated into safely per-row!)
    const std::function<void(int, const std::function<void(int)>&)>& parallel_for_fn);

// Single-row, 2-row shared-X, and Unpack-Once Multi-Token AVX2 dot helpers!
float dot_row_avx2(GGMLType type, const void* w_row, const block_q8_1* x_q8, int K);
void  dot2_iq4_xs_avx2(const void* w0, const void* w1, const block_q8_1* x_q8, int K, float& out0, float& out1);
void  dot2_q4_K_avx2(const void* w0, const void* w1, const block_q8_1* x_q8, int K, float& out0, float& out1);
void  dot2_iq4_xs_multi_avx2(const void* w0, const void* w1, const block_q8_1* x_base,
                             const int32_t* tok_idx, int n_toks, int nb_x, int K,
                             float* out0, float* out1);
void  dot_q4_K_multi_avx2(const void* w, const block_q8_1* x_contig, int n_toks, int nb_x, int K, float* out);
// Unpack-once multi-token AVX2 dot for ALL quant types (tok_idx==nullptr -> contiguous tokens 0..n_toks-1!)
void  dot_row_multi_avx2(GGMLType type, const void* w_row, const block_q8_1* x_base,
                         const int32_t* tok_idx, int n_toks, int nb_x, int K, float* out);

} // namespace cpu_moe
