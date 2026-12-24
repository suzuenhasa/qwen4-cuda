#pragma once
#include "gguf.h"
#include "kernels.cuh"
#include <vector>
#include <string>
#include <cstdint>
#include <cuda_fp16.h>

struct DFlash2Config {
    int   n_layers         = 5;
    int   hidden_size      = 2048;
    int   ff_size          = 6144;
    int   n_heads          = 16;
    int   n_kv_heads       = 2;
    int   head_dim         = 128;
    int   rope_dims        = 128;
    float rope_theta       = 10000000.0f;
    float rms_eps          = 1e-6f;
    int   block_size       = 8;     // 1 anchor + 7 draft proposals
    int   conv_kernel_size = 2;     // 2-tap grouped dynamic conv
    int   conv_group_size  = 16;    // 128 groups for hidden=2048
    int   selector_rank    = 256;
    int   selector_top_k   = 16;
    int   sliding_window   = 2048;
    bool  causal           = true;
    int   mask_token_id    = 248077;
    int   vocab_size       = 248320;
    float logit_softcap    = 0.0f;  // 0 = disabled (Qwen4 DFlash2)
    std::vector<int> target_layers; // 0-indexed trunk layers whose hc_mixed input is captured (e.g. {20,24,28,32,36})
};

struct DFlash2LayerWeights {
    DeviceTensor attn_norm;
    DeviceTensor ffn_norm;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wo;
    DeviceTensor w_gate;
    DeviceTensor w_up;
    DeviceTensor w_down;
    DeviceTensor attn_conv_base;
    DeviceTensor attn_conv_proj;
    DeviceTensor ffn_conv_base;
    DeviceTensor ffn_conv_proj;
};

class DFlash2Drafter {
public:
    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    bool load(const std::string& gguf_path,
              const std::vector<uint8_t>& target_tok_embd,
              const GGUFTensorInfo& target_tok_embd_ti,
              int target_vocab_size);

    void reset();

    // Returns tap index [0..n_taps-1] if layer `il` is captured by DFlash2, else -1
    int target_tap_index(int il) const;

    // Copy target layer's hc_mixed [M, D] into packed feature buffer [M, n_taps * D] at slot tap_idx
    void capture_feature(const float* d_cur, float* d_feats_out, int M, int tap_idx, cudaStream_t stream) const;

    // Project target hc_mixed features [n_tokens, n_taps * D] and write K/V into circular sliding-window KV cache
    // at positions [pos_start .. pos_start + n_tokens - 1].
    void inject(const float* d_target_feats, int pos_start, int n_tokens, cudaStream_t stream);

    // Run 1 parallel block pass (anchor + 7 MASK tokens) + target LM head + Top-16 + Candidate Selector walk!
    // Writes n_draft (1..block_size-1) greedy drafted token IDs into out_draft_tokens,
    // and optionally writes each drafted token's top-16 softmax confidence into out_confs.
    void propose(int32_t anchor_token,
                 int pos,
                 int n_draft,
                 float min_cum_conf, // adaptive MoE cutoff: stop drafting when prod(conf) < min_cum_conf (0 = always full n_draft)
                 const DeviceTensor& target_output_w,
                 const std::vector<uint8_t>& target_tok_embd,
                 const GGUFTensorInfo& target_tok_embd_ti,
                 float* d_shared_logits, // reuse target's [MAX_BATCH, vocab] buffer!
                 std::vector<int32_t>& out_draft_tokens,
                 cudaStream_t stream,
                 std::vector<float>* out_confs = nullptr);

    const DFlash2Config& config() const { return cfg_; }
    size_t vram_bytes() const { return vram_bytes_; }
    int n_taps() const { return (int)cfg_.target_layers.size(); }

private:
    GGUFFile gguf_;
    DFlash2Config cfg_;
    std::vector<DFlash2LayerWeights> layers_;
    DeviceTensor fc_w_;
    DeviceTensor enc_norm_;
    DeviceTensor out_norm_;
    DeviceTensor sel_hidden_w_;

    // Selector codebooks kept in Host RAM (~71.6 MiB saved from 8 GB VRAM!):
    // only 113 rows of dim 256 (16 KB) are touched per draft step (~0.015 ms on CPU!)
    GGMLType sel_pred_type_ = GGML_TYPE_Q4_K;
    GGMLType sel_succ_type_ = GGML_TYPE_Q4_K;
    size_t   sel_row_bytes_ = 0;
    std::vector<uint8_t> h_sel_pred_;
    std::vector<uint8_t> h_sel_succ_;

    // Precomputed mask token embedding [D] on host
    std::vector<float> h_mask_embd_;

    // Sliding-window FP16 KV cache on GPU: [n_layers, sliding_window, n_kv_heads * head_dim] (~10 MiB total!)
    half* d_k_cache_ = nullptr;
    half* d_v_cache_ = nullptr;
    int   valid_ctx_len_ = 0; // number of committed tokens currently stored (positions [0..valid_ctx_len_))

    // Scratch GPU buffers (MAX_INJECT = 8 rows)
    static constexpr int MAX_ROWS = 8;
    float*      d_x_         = nullptr; // [MAX_ROWS, D]
    float*      d_h_         = nullptr; // [MAX_ROWS, D]
    float*      d_hconv_     = nullptr; // [MAX_ROWS, D]
    float*      d_y_         = nullptr; // [MAX_ROWS, D]
    float*      d_coef_      = nullptr; // [MAX_ROWS, 2 * taps * num_groups]
    float*      d_q_         = nullptr; // [MAX_ROWS, n_heads * head_dim]
    float*      d_k_         = nullptr; // [MAX_ROWS, n_kv_heads * head_dim]
    float*      d_v_         = nullptr; // [MAX_ROWS, n_kv_heads * head_dim]
    float*      d_attn_out_  = nullptr; // [MAX_ROWS, n_heads * head_dim]
    float*      d_gate_      = nullptr; // [MAX_ROWS, ff_size]
    float*      d_up_        = nullptr; // [MAX_ROWS, ff_size]
    float*      d_act_       = nullptr; // [MAX_ROWS, ff_size]
    float*      d_sel_hid_   = nullptr; // [MAX_ROWS, selector_rank]
    block_q8_1* d_q8_        = nullptr; // [MAX_ROWS, max(n_taps*D, ff_size) / 32]

    // GPU Top-16 workspace for LM head candidate extraction
    static constexpr int TOPK_BLOCKS = 256;
    float*   d_tk_part_vals_ = nullptr; // [MAX_ROWS, TOPK_BLOCKS, 16]
    int32_t* d_tk_part_ids_  = nullptr; // [MAX_ROWS, TOPK_BLOCKS, 16]
    float*   d_tk_vals_      = nullptr; // [MAX_ROWS, 16]
    int32_t* d_tk_ids_       = nullptr; // [MAX_ROWS, 16]

    // Pinned host transfer buffers (tiny: < 100 KB total)
    float*   h_block_embd_pin_ = nullptr; // [MAX_ROWS, D]
    float*   h_tk_vals_pin_    = nullptr; // [MAX_ROWS, 16]
    int32_t* h_tk_ids_pin_     = nullptr; // [MAX_ROWS, 16]
    float*   h_sel_hid_pin_    = nullptr; // [MAX_ROWS, selector_rank]
    int32_t* h_df_params_pin_  = nullptr; // [2] = {pos, valid_ctx_len}

    // Device mask embedding + dynamic params for static CUDA Graph capture!
    float*          d_mask_embd_        = nullptr; // [D]
    int32_t*        d_df_params_        = nullptr; // [2] = {pos, valid_ctx_len}
    cudaGraphExec_t propose_graph_exec_ = nullptr;
    int             graph_n_draft_      = -1;
    float*          graph_logits_ptr_   = nullptr;
    const void*     graph_out_w_ptr_    = nullptr;

    std::vector<void*> gpu_allocs_;
    size_t vram_bytes_ = 0;

    DeviceTensor upload_tensor(const std::string& name);
};
