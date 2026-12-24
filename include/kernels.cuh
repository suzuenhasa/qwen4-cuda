#pragma once
#include "ggml_quants.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

struct DeviceTensor {
    void*    ptr = nullptr;
    GGMLType type = GGML_TYPE_F32;
    int64_t  ne0 = 0; // inner / K dim
    int64_t  ne1 = 0; // outer / N dim (rows)
    int64_t  ne2 = 1;
    size_t   nbytes = 0;
};

// Grouped descriptor for batched MoE execution: reads each unique expert ONCE from GDDR6
// and reuses its weights across all tokens (1..8) in the batch that selected it!
struct ExpertGroupTask {
    const void* gate_ptr;
    const void* up_ptr;
    const void* down_ptr;
    GGMLType    gate_type;
    GGMLType    up_type;
    GGMLType    down_type;
    int32_t     n_toks;      // 1..8
    int32_t     tok_idx[8];
    float       weight[8];
    int32_t     inter_base;  // offset into inter_q8 [total_pairs, inter/32]
    uint8_t     slot_k[8];   // exact router rank [0..7] for deterministic atomic-free reduction!
};

// Small (key, slot) update record for stream-ordered GPU slot-table mirroring
struct SlotTableUpdate {
    int32_t key;  // layer * n_experts + exp
    int32_t slot; // >= 0 resident slot, or -1 evicted
};

namespace q4k {

// -------------------------------------------------------------------------
// 1. Activation Quantization (FP32 -> Q8_1 for Turing __dp4a GEMV/GEMM)
// -------------------------------------------------------------------------
void quantize_f32_to_q8_1(const float* x, block_q8_1* y, int M, int K, cudaStream_t stream);

// -------------------------------------------------------------------------
// 2. Unified Quantized & FP Linear Projection: Y[M, N] = X[M, K] @ W[N, K]^T
//    Supports Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS (via Turing __dp4a with x_q8),
//    and F32 / F16 / BF16 (direct from x_f32).
// -------------------------------------------------------------------------
void linear_forward(
    const DeviceTensor& W,
    const float*        x_f32,
    const block_q8_1*   x_q8,   // may be nullptr if W is F32/F16/BF16, else pre-quantized x
    float*              y,      // [M, N]
    int                 M,
    cudaStream_t        stream);

// Convenience wrapper that quantizes x_f32 -> scratch_q8 on the fly if needed
void linear_forward_auto(
    const DeviceTensor& W,
    const float*        x_f32,
    block_q8_1*         scratch_q8,
    float*              y,
    int                 M,
    cudaStream_t        stream);

// -------------------------------------------------------------------------
// 3. Normalization & Hyper-Connection Ops
// -------------------------------------------------------------------------
// Broadcast embd [M, D] -> res_hc [M, hc, D]
void hc_init_broadcast(const float* embd, float* res_hc, int M, int hc, int D, cudaStream_t stream);

// Grouped RMSNorm: x [M, hc, D] -> out [M, hc, D], gamma [hc, D] (each D-vector normed separately)
void rmsnorm_grouped(const float* x, const float* gamma, float* out,
                     int M, int hc, int D, float eps, cudaStream_t stream);

// Fused Grouped RMSNorm + inline Q8_1 quantization (eliminates global FP32 round-trip!)
void rmsnorm_grouped_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                        int M, int hc, int D, float eps, cudaStream_t stream);

// Fused HC Post-Combine + Next Grouped RMSNorm + inline Q8_1 quantization!
void hc_post_combine_rmsnorm_q8(float* res_hc, const float* block_out, const float* inject,
                                const float* gamma, float* out_f32, block_q8_1* out_q8,
                                int M, int hc, int D, float eps, cudaStream_t stream);

// Flat RMSNorm: x [M, N] -> out [M, N], gamma [N]
void rmsnorm_flat(const float* x, const float* gamma, float* out,
                  int M, int N, float eps, cudaStream_t stream);

// Fused Flat RMSNorm + inline Q8_1 quantization (out_f32 may be nullptr!)
void rmsnorm_flat_q8(const float* x, const float* gamma, float* out_f32, block_q8_1* out_q8,
                     int M, int N, float eps, cudaStream_t stream);

// Split [M, lr + hc] -> lo [M, lr] = silu(scale * in[0..lr-1]), inject [M, hc] = scale * in[lr..lr+hc-1]
void hc_split_scale_silu(const float* lo_inject, float* lo, float* inject,
                         int M, int lr, int hc, float scale, cudaStream_t stream);

// Fused Split + Scale + SiLU + inline Q8_1 quantization of lo! (lo_f32 may be nullptr)
void hc_split_scale_silu_q8(const float* lo_inject, float* lo_f32, block_q8_1* lo_q8, float* inject,
                            int M, int lr, int hc, float scale, cudaStream_t stream);

// Scale + SiLU in-place (for head HC which has no inject)
void scale_silu_inplace(float* x, int n, float scale, cudaStream_t stream);

// Fused HC pre-gated collapse: mixed[m, d] = (1/hc) * sum_c xn[m, c, d] * sigmoid(gate[m, c, d])
void hc_pre_gated(const float* xn, const float* gate, float* mixed,
                  int M, int hc, int D, cudaStream_t stream);

// Fused HC pre-gated collapse + inline Q8_1 quantization!
void hc_pre_gated_q8(const float* xn, const float* gate, float* mixed_f32, block_q8_1* mixed_q8,
                     int M, int hc, int D, cudaStream_t stream);

// Fused HC post-combine: res_hc[m, c, d] += block_out[m, d] * (2.0f * sigmoid(inject[m, c]))
void hc_post_combine(float* res_hc, const float* block_out, const float* inject,
                     int M, int hc, int D, cudaStream_t stream);

// MTP input builder: concat(repeat_hc(e_norm [M, D]), h_norm [M, hc, D]) -> [M*hc, 2*D]
void mtp_concat_eh(const float* e_norm, const float* h_norm, float* eh_out,
                   int M, int hc, int D, cudaStream_t stream);

// -------------------------------------------------------------------------
// 4. PLE / Engram Ops (Layer 1)
// -------------------------------------------------------------------------
// key [M, hc, D] (normed), query [M, hc, D] (normed), value [M, D] -> gated [M, hc, D]
void ple_gate_value(const float* key, const float* query, const float* value, float* gated,
                    int M, int hc, int D, cudaStream_t stream);

// Causal dilated depthwise conv (K=4, dilation=3, hist=9) + SiLU + residual add:
// hidden[m, c, d] += gated[m, c, d] + silu(conv(normed)[m, c, d])
// Updates conv_state [hist, hc*D] in-place.
void ple_dilated_conv_silu_add(
    const float* normed,      // [M, hc*D]
    const float* gated,       // [M, hc*D]
    const half*  conv_w_f16,  // [hc*D, K] (GGUF [K, hc*D] -> row c has K weights)
    float*       conv_state,  // [hist, hc*D] (oldest-first)
    float*       hidden,      // [M, hc*D] updated in-place
    int M, int C, int K, int dil, cudaStream_t stream);

// -------------------------------------------------------------------------
// 5. Gated DeltaNet Ops (30 recurrent layers)
// -------------------------------------------------------------------------
// Depthwise causal conv1d (K=4) + SiLU on qkv_mixed [M, 8192] (inside strided qkvz [M, 12288])
// Updates conv_state [3, 8192] in-place, writes conv_out [M, 8192].
void gdn_conv1d_silu(
    const float* qkvz,        // [M, stride_qkvz]
    int          stride_qkvz, // 12288
    const float* conv_w,      // [8192, 4] (row c has 4 weights)
    float*       conv_state,  // [3, 8192]
    float*       conv_out,    // [M, 8192]
    int M, int C, int K, cudaStream_t stream);

// Extract Q [M, 16, 128] & K [M, 16, 128] with exact L2 norm (rsqrt(sum(x^2)+eps)),
// and compute beta [M, 32] = sigmoid(ba[0..31]), gate [M, 32] = softplus(ba[32..63]+dt)*a.
void gdn_prep_qk_bg(
    const float* conv_out,    // [M, 8192]: [Q:2048 | K:2048 | V:4096]
    const float* ba,          // [M, 64]
    const float* ssm_dt,      // [32]
    const float* ssm_a,       // [32]
    float*       q_norm,      // [M, 16, 128]
    float*       k_norm,      // [M, 16, 128]
    float*       beta_out,    // [M, 32]
    float*       gate_out,    // [M, 32]
    int M, float eps, cudaStream_t stream);

// Register-tiled Gated DeltaNet state update & output (S_v = 128, H_v = 32, H_k = 16)
// state layout: [32, 128, 128] transposed M[h][col][i] = S[h][i][col]
// Reads V directly from conv_out + 4096 (stride 8192).
void gdn_recurrent_step(
    const float* q_norm,      // [M, 16, 128]
    const float* k_norm,      // [M, 16, 128]
    const float* conv_out,    // [M, 8192] (V starts at offset 4096)
    const float* gate_log,    // [M, 32]
    const float* beta,        // [M, 32]
    float*       state,       // [32, 128, 128] updated in-place
    float*       attn_out,    // [M, 32, 128]
    int M, cudaStream_t stream);

// Fused RMSNorm(attn_out, ssm_norm) * sigmoid(z) (z is inside qkvz at offset 8192)
void gdn_norm_gated(
    const float* attn_out,    // [M, 32, 128]
    const float* ssm_norm,    // [128]
    const float* qkvz,        // [M, 12288] (z at offset 8192)
    int          stride_qkvz, // 12288
    float*       out,         // [M, 4096]
    int M, float eps, cudaStream_t stream);

// Fused GDN RMSNorm * sigmoid(z) + inline Q8_1 quantization (out_f32 may be nullptr!)
void gdn_norm_gated_q8(
    const float* attn_out,
    const float* ssm_norm,
    const float* qkvz,
    int          stride_qkvz,
    float*       out_f32,
    block_q8_1*  out_q8,
    int M, float eps, cudaStream_t stream);

// -------------------------------------------------------------------------
// 6. Full / QSA Attention Ops (10 full layers + 1 MTP layer)
// -------------------------------------------------------------------------
// Split interleaved Qcur_full [M, 16, 512] -> Q [M, 16, 256] (RMSNorm + partial NeoX RoPE)
// and gate [M, 16, 256].
void attn_q_split_norm_rope(
    const float* q_full,      // [M, 8192]
    const float* q_norm_w,    // [256]
    float*       q_out,       // [M, 16, 256]
    float*       gate_out,    // [M, 4096]
    int M, int pos_start, int n_heads, int head_dim, int rope_dims,
    float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr);

// RMSNorm + partial NeoX RoPE on K [M, 2, 256], and store K, V quantized as INT8 + per-head FP16 scale
// into KV cache at pos_start..pos_start+M-1 (cuts KV VRAM & bandwidth in half for 16K-32K+ context!)
void attn_kv_norm_rope_store_i8(
    const float* k_in,        // [M, 2, 256]
    const float* v_in,        // [M, 2, 256]
    const float* k_norm_w,    // [256]
    int8_t*      k_cache_i8,  // [max_ctx, 2, 256]
    half*        k_scale,     // [max_ctx, 2]
    int8_t*      v_cache_i8,  // [max_ctx, 2, 256]
    half*        v_scale,     // [max_ctx, 2]
    int M, int pos_start, int n_kv_heads, int head_dim, int rope_dims,
    float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr);

// 8-Warp Shared-KV INT8 + Turing __dp4a GQA (8:1) FlashDecoding + fused sigmoid output gate!
// All 8 Q heads sharing 1 KV head read each INT8 K/V vector ONCE into shared memory (8x KV reuse!).
void attn_gqa_gated_i8(
    const float*   q,          // [M, 16, 256]
    const int8_t*  k_cache_i8, // [max_ctx, 2, 256]
    const half*    k_scale,    // [max_ctx, 2]
    const int8_t*  v_cache_i8, // [max_ctx, 2, 256]
    const half*    v_scale,    // [max_ctx, 2]
    const float*   gate,       // [M, 4096]
    const int32_t* sel_blocks, // optional [M, n_top_blocks] (nullptr for dense causal)
    int            n_top_blocks,
    int            kpool,
    float*         out,        // [M, 4096]
    int M, int pos_start, int n_heads, int n_kv_heads, int head_dim,
    cudaStream_t stream,
    const int32_t* d_pos_start = nullptr);

// QSA Indexer: store raw k, pool newly completed blocks of kpool=4, score pooled blocks & select top-K
void qsa_indexer_update_and_select(
    const float* q_idx_raw,   // [M, 4, 128]
    const float* k_idx_raw,   // [M, 128]
    const float* q_norm_w,    // [128]
    const float* k_norm_w,    // [128]
    half*        k_raw_cache, // [max_ctx, 128]
    half*        k_pool_cache,// [max_ctx/4, 128]
    int32_t*     sel_blocks,  // [M, n_top_blocks]
    int M, int pos_start, int n_idx_heads, int idx_dim, int kpool, int top_k_blocks,
    int rope_dims, float freq_base, float eps, cudaStream_t stream,
    const int32_t* d_pos_start = nullptr,
    float*       d_scores_tmp = nullptr,
    int          scores_stride = 0);

// -------------------------------------------------------------------------
// 7. MoE & Shared Expert Ops
// -------------------------------------------------------------------------
// Router softmax + top-K (K=8) + weight renormalization
// Optional `allowed_mask` [n_experts]: if non-null, masks out non-resident experts (0) for 100% VRAM-only mode!
void moe_router_topk(
    const float*   logits,      // [M, 256]
    int32_t*       topk_ids,    // [M, K]
    float*         topk_weights,// [M, K]
    const uint8_t* allowed_mask,// optional [256] (nullptr = all 256 allowed)
    int M, int n_experts, int K, cudaStream_t stream);

// Elementwise add: dst[i] += src[i] (used to fuse 8 KB Ryzen AVX2 cold-miss output into GPU d_out!)
void add_f32_inplace(float* dst, const float* src, int n, cudaStream_t stream);

// Fused SiLU(gate) * up -> act_mid [M, inter]
void silu_mul_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream);

// Fused SiLU(gate) * up -> Q8_1 directly (zero FP32 global write/read!)
void silu_mul_q8(const float* gate, const float* up, block_q8_1* out_q8, int n, cudaStream_t stream);

// Add sigmoid-gated shared expert: out[m, d] += shexp[m, d] * sigmoid(sh_gate[m])
void add_gated_shexp(float* out, const float* shexp, const float* sh_gate,
                     int M, int D, cudaStream_t stream);

// Zero-sync / GPU-first grouped task builder (zero-stack SMEM, 32-thread warp!)
// - abort_on_miss = true:  Full-trunk zero-sync mode; sets *d_any_miss_flag=1 & *d_n_groups=0 on any miss
//                          (and early-exits subsequent layers if *d_any_miss_flag != 0).
// - abort_on_miss = false: GPU-first overlapping hit mode; skips slot<0 misses and groups all VRAM hits!
void moe_build_vram_groups_gpu(
    const int32_t*   d_topk_ids,      // [M, K]
    const float*     d_topk_weights,  // [M, K]
    const int32_t*   d_slot_table,    // [256] -> gpu_slot or -1
    const uint8_t*   d_pool_base,
    size_t           slot_bytes,
    size_t           off_up,
    size_t           off_down,
    GGMLType         gate_type,
    GGMLType         up_type,
    GGMLType         down_type,
    ExpertGroupTask* d_groups_out,    // [M * K]
    int32_t*         d_n_groups_out,  // [1]
    int M, int K, cudaStream_t stream,
    int32_t*         d_any_miss_flag = nullptr,
    bool             abort_on_miss   = false,
    uint8_t*         d_exp_log       = nullptr, // optional [M, 320] for CASD zero-sync routing trace
    int              layer_idx       = 0);

// Graph-capturable 1-thread reset of a single int32 device flag to 0
void zero_i32_gpu(int32_t* d_val, cudaStream_t stream);

// Stream-ordered sparse update of GPU-resident d_vram_slot_table_
void apply_slot_table_updates_gpu(int32_t* d_slot_table_base,
                                  const SlotTableUpdate* d_updates,
                                  int n_updates, cudaStream_t stream);

// Batched MoE Phase 1 & 2 supporting optional GPU-side `d_n_groups` pointer (nullptr -> use host n_groups)
// Passing known_gate_type / known_up_type / known_down_type dispatches zero-spill SMEM-grid typed kernels!
void moe_batched_gate_up_silu_q8(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,   // optional GPU count (nullptr -> max_groups)
    const block_q8_1*      x_q8,         // [M, K/32]
    block_q8_1*            inter_q8,     // [total_pairs, inter/32]
    int                    K,            // 2048
    int                    inter,        // 512
    cudaStream_t           stream,
    GGMLType               known_gate_type = GGML_TYPE_F32,
    GGMLType               known_up_type   = GGML_TYPE_F32);

void moe_batched_down_accum(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,   // optional GPU count (nullptr -> max_groups)
    const block_q8_1*      inter_q8,     // [total_pairs, inter/32]
    float*                 out,          // [M, D]
    int                    inter,        // 512
    int                    D,            // 2048
    cudaStream_t           stream);

// Deterministic Atomic-Free MoE Phase 2: writes weighted expert outputs into dedicated
// part_out[(tok * K_experts + slot_k) * D + row] with SMEM-staged inter_q8 (ZERO atomicAdd!)
void moe_batched_down_part(
    const ExpertGroupTask* d_groups,
    int                    max_groups,
    const int32_t*         d_n_groups,   // optional GPU count (nullptr -> max_groups)
    const block_q8_1*      inter_q8,     // [total_pairs, inter/32]
    float*                 part_out,     // [M * K_experts * D]
    int                    inter,        // 512
    int                    D,            // 2048
    int                    K_experts,    // 8
    cudaStream_t           stream,
    GGMLType               known_down_type = GGML_TYPE_F32);

// Fused Deterministic Epilogue: out[m,d] = shexp[m,d]*sigmoid(sh_gate[m]) + sum_{k=0..7} part[m,k,d] (+ cpu_out[m,d])
// Bit (m*8 + k) of gpu_mask_packed selects whether GPU wrote part[m,k] (zero cudaMemset needed!)
void moe_reduce_shexp(
    const float* part_out,
    const float* sh_out,
    const float* sh_scalar,
    const float* cpu_out,          // optional (nullptr if no CPU experts)
    uint64_t     gpu_mask_packed,  // bit (m*K_experts + k) == 1 if GPU wrote slot (m,k)
    float*       out,
    int M, int D, int K_experts,
    cudaStream_t stream);

// Greedy argmax on GPU (returns token id per row in out_ids[M])
void argmax_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream);

} // namespace q4k
