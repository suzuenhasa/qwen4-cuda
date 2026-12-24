#pragma once
#include "gguf.h"
#include "tokenizer.h"
#include "kernels.cuh"
#include "expert_cache.h"
#include "dflash2.h"
#include "casd.h"
#include <vector>
#include <string>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <array>

struct Qwen4Config {
    int n_layers_trunk = 40;
    int n_layers_all   = 41; // 40 trunk + 1 MTP
    int hidden_size    = 2048;
    int hc_count       = 4;
    int hc_dim         = 8192;
    int hc_low_rank    = 256;
    int vocab_size     = 248320;
    float rms_eps      = 1e-6f;

    // Attention (QSA / Full)
    int n_heads        = 16;
    int n_kv_heads     = 2;
    int head_dim       = 256;
    int rope_dims      = 64;
    float rope_theta   = 10000000.0f;
    int indexer_heads  = 4;
    int indexer_dim    = 128;
    int indexer_budget = 2048;
    int indexer_kpool  = 4;

    // DeltaNet (Linear Attention)
    int ssm_conv_k     = 4;
    int ssm_state_size = 128;
    int ssm_n_k_heads  = 16;
    int ssm_n_v_heads  = 32;
    int ssm_inner_size = 4096;

    // MoE
    int n_experts      = 256;
    int n_experts_used = 8;
    int moe_inter      = 512;
    int shexp_inter    = 512;

    // PLE / Engram
    int ple_layer      = 1; // from GGUF qwen4exp.ple.layers = [1]
    int ple_ngram_size = 3;
    int ple_heads_per_ngram = 8;
    int ple_n_heads    = 16;
    int ple_head_dim   = 128;
    int ple_conv_k     = 4;
    int ple_eos_id     = 248044;
    std::vector<uint64_t> ple_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    std::vector<bool> is_recurrent;
    bool has_engram = false;
    bool has_mtp    = false;
};

struct Qwen4LayerWeights {
    bool is_recurrent = true;
    bool is_ple = false;

    // Hyper-Connections
    DeviceTensor hc_attn_norm;
    DeviceTensor hc_attn_down_inject;
    DeviceTensor hc_attn_down;
    DeviceTensor hc_attn_inject;
    DeviceTensor hc_attn_up;

    DeviceTensor hc_ffn_norm;
    DeviceTensor hc_ffn_down_inject;
    DeviceTensor hc_ffn_down;
    DeviceTensor hc_ffn_inject;
    DeviceTensor hc_ffn_up;

    // Linear Attention (Gated DeltaNet)
    DeviceTensor wqkv_z;
    DeviceTensor wqkv;
    DeviceTensor wqkv_gate;
    DeviceTensor ssm_conv1d;
    DeviceTensor ssm_dt;
    DeviceTensor ssm_a;
    DeviceTensor ssm_beta_alpha;
    DeviceTensor ssm_beta;
    DeviceTensor ssm_alpha;
    DeviceTensor ssm_norm;
    DeviceTensor ssm_out;

    // Full / QSA Attention
    DeviceTensor wq;
    DeviceTensor wk;
    DeviceTensor wv;
    DeviceTensor wqkv_full; // in case merged
    DeviceTensor wo;
    DeviceTensor attn_q_norm;
    DeviceTensor attn_k_norm;
    DeviceTensor index_q_proj;
    DeviceTensor index_k_proj;
    DeviceTensor index_q_norm;
    DeviceTensor index_k_norm;

    // PLE / Engram (only layer 1)
    DeviceTensor ple_key;
    DeviceTensor ple_value;
    DeviceTensor ple_norm_key;
    DeviceTensor ple_norm_query;
    DeviceTensor ple_norm_conv;
    DeviceTensor ple_conv1d;

    // MoE Router & Shared Expert (always GPU-resident!)
    DeviceTensor ffn_gate_inp;
    DeviceTensor ffn_gate_inp_shexp;
    DeviceTensor ffn_gate_shexp;
    DeviceTensor ffn_up_shexp;
    DeviceTensor ffn_down_shexp;

    // MTP-only tensors (layer 40)
    DeviceTensor nextn_eh_proj;
    DeviceTensor nextn_enorm;
    DeviceTensor nextn_hnorm;
    DeviceTensor nextn_hc_head_norm;
    DeviceTensor nextn_hc_head_down;
    DeviceTensor nextn_hc_head_up;
};

enum class MoEMode {
    STREAMING_PCIE, // v4: 4-tier GPU/Pinned/RAM LRU + overlapped PCIe DMA
    HYBRID_AVX2,    // v5: Lossless Hybrid — Ryzen AVX2 CPU-miss compute (8 KB PCIe) + LFU GPU cache!
    VRAM_ONLY,      // v5: 100% All-in-VRAM pruned experts, ZERO PCIe, ZERO per-layer CPU sync!
};

struct GenerateOptions {
    int   max_tokens = 128;
    float temperature = 0.0f; // 0.0 = greedy
    float top_p = 0.95f;
    int   top_k = 20;
    bool  use_mtp = true;
    int   mtp_draft_k = 2;    // number of draft tokens per step (1..3 for MTP, 1..7 for DFlash2)
    bool  use_dflash = false; // use DFlash2 parallel block-diffusion drafter when loaded
    bool  use_casd   = false; // Cache-Aware Speculative Decoding (optimizes E[tok/ms] using live cache residency)
    float dflash_min_conf = 0.35f; // static cumulative confidence cutoff when use_casd=false (0 = always full K)
    bool  use_engram = true;
    bool  stream_stdout = true;
    bool  profile = false;
    MoEMode moe_mode = MoEMode::STREAMING_PCIE;
    uint32_t lfu_promote_thresh = 2;
    int      coexec_cpu_max     = 0; // Dual-Pipe Co-Execution: offload up to N cold 1-tok misses/layer to AVX2 while PCIe DMAs!
};

struct StageProfile {
    double embd_ple_ms   = 0.0;
    double attn_hc_ms    = 0.0;
    double moe_route_ms  = 0.0;
    double moe_hit_ms    = 0.0;
    double moe_fetch_ms  = 0.0; // CPU memcpy/pread + async H2D issue
    double moe_wait_ms   = 0.0; // GPU wait for DMA + miss compute
    double lm_head_ms    = 0.0;
    double dflash_ms     = 0.0; // DFlash2 propose + inject + rollback
    int    n_calls       = 0;
    void reset() { *this = StageProfile{}; }
};

struct GenerateStats {
    int    prompt_tokens = 0;
    int    gen_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int    mtp_steps = 0;
    int    mtp_drafted = 0;
    int    mtp_accepted = 0;
    int    casd_k0_steps = 0;
    float  casd_T0_ms = 0.0f;
    float  casd_c_ram_ms = 0.0f;
    float  casd_c_disk_ms = 0.0f;
    float  casd_gamma = 0.0f;
    ExpertCacheStats cache_stats;
    StageProfile profile;
};

class Qwen4Model {
public:
    Qwen4Model() = default;
    ~Qwen4Model();

    bool load(const std::string& model_shard1_path,
              const std::string& engram_shard2_path = "",
              int max_ctx = 4096,
              size_t vram_cache_mb = 0, // 0 = auto-size to fill RTX 2070 safely
              size_t ram_cache_mb  = 0, // 0 = auto-size to available RAM
              bool   load_mtp      = true,
              const std::string& dflash_gguf_path = "",
              int    n_workers     = 8);

    void reset_state();

    // Run trunk forward for M tokens at positions [pos_start .. pos_start + M - 1].
    // Writes logits for ALL M tokens (or last token if only_last_logits) into d_logits [M, vocab],
    // and optionally saves trunk hc-wide residual [M, 8192] into d_h_nextn_out.
    void forward_trunk(const std::vector<int32_t>& tokens,
                       int pos_start,
                       bool only_last_logits,
                       bool save_replay_trace,
                       float* d_logits_out,
                       float* d_h_nextn_out = nullptr,
                       bool already_snapshotted = false);

    // Run 1-layer built-in MTP head for M tokens + previous trunk/mtp h [M, 8192] at [pos_start..pos_start+M-1].
    // If return_last_token=true, returns greedy drafted token id and copies last MTP hidden state to d_h_nextn_io!
    int32_t forward_mtp_batch(const std::vector<int32_t>& tokens, int pos_start,
                              float* d_h_nextn_io, bool compute_next_tok);

    // High-level generation (supports both standard decode and MTP speculative decode!)
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_tokens,
                                  const GenerateOptions& opts,
                                  GenerateStats& stats);

    const Qwen4Config& config() const { return cfg_; }
    const Qwen4Tokenizer& tokenizer() const { return tok_; }
    ExpertCache& expert_cache() { return expert_cache_; }
    ExpertCache& mtp_expert_cache() { return mtp_expert_cache_; }
    bool has_dflash() const { return dflash_ != nullptr; }
    int max_ctx() const { return max_ctx_; }
    void reset_cache_for_bench();

    // Calibrate expert frequencies on built-in English+Code corpus (or load saved profile)
    // and pin top experts permanently into 448 GB/s GDDR6 for 100% All-in-VRAM mode!
    bool enable_vram_only_mode(const std::string& profile_path = "", bool force_recalibrate = false);

private:
    GGUFFile       gguf_;
    Qwen4Config    cfg_;
    Qwen4Tokenizer tok_;
    ExpertCache    expert_cache_;     // Compact 1.625 MiB slots for all 40 trunk layers!
    ExpertCache    mtp_expert_cache_; // Dedicated mini-cache for layer 40 MTP (2.06 MiB Q5_K experts)
    std::unique_ptr<DFlash2Drafter> dflash_;
    float*         d_dflash_feats_ = nullptr; // [MAX_BATCH, n_taps * hidden_size]

    int max_ctx_ = 4096;
    static constexpr int MAX_BATCH = 8; // max tokens per forward chunk (prefill / MTP verify)

    // Streams & events for Compute / PCIe DMA overlap
    cudaStream_t compute_stream_  = nullptr;
    cudaStream_t copy_stream_     = nullptr;
    cudaEvent_t  dma_done_event_  = nullptr;
    cudaEvent_t  router_ready_ev_ = nullptr;

    // CPU-resident large tables (0 MB VRAM!)
    const GGUFTensorInfo* ti_tok_embd_ = nullptr;
    const GGUFTensorInfo* ti_ple_embd_ = nullptr;
    std::vector<uint8_t>  h_tok_embd_; // kept in RAM for fast O(1) embedding lookup (~400 MB)

    // GPU-resident global weights
    DeviceTensor hc_head_norm_;
    DeviceTensor hc_head_down_;
    DeviceTensor hc_head_up_;
    DeviceTensor output_w_; // LM head [2048, 248320]
    std::vector<Qwen4LayerWeights> layers_;
    std::vector<void*> gpu_allocs_;

    // Recurrent & KV State on GPU
    int n_recr_layers_ = 0;
    int n_full_layers_ = 0; // includes MTP layer if loaded
    std::vector<int> layer_to_recr_idx_;
    std::vector<int> layer_to_full_idx_;

    float* d_gdn_state_      = nullptr; // [n_recr, 32, 128, 128] (~60 MiB)
    float* d_gdn_conv_state_ = nullptr; // [n_recr, 3, 8192] (~2.8 MiB)
    float* d_ple_conv_state_ = nullptr; // [9, 8192] (~0.3 MiB)

    // MTP rollback snapshot buffers (~63 MiB + ~6 MiB trace -> 0.3ms exact rollback!)
    float* d_gdn_state_snap_      = nullptr;
    float* d_gdn_conv_state_snap_ = nullptr;
    float* d_ple_conv_state_snap_ = nullptr;
    float* d_trace_q_             = nullptr; // [n_recr, MAX_BATCH, 2048]
    float* d_trace_k_             = nullptr; // [n_recr, MAX_BATCH, 2048]
    float* d_trace_v_             = nullptr; // [n_recr, MAX_BATCH, 8192] (conv_out)
    float* d_trace_qkv_pre_       = nullptr; // [n_recr, MAX_BATCH, 8192] (pre-conv for exact conv_state rollback!)
    float* d_trace_g_             = nullptr; // [n_recr, MAX_BATCH, 32]
    float* d_trace_b_             = nullptr; // [n_recr, MAX_BATCH, 32]
    float* d_trace_ple_normed_    = nullptr; // [MAX_BATCH, 8192]

    // INT8 Shared-KV Cache + QSA Indexer Cache for full/QSA layers (+ MTP layer!)
    // Cuts KV VRAM & bandwidth in half -> supports 16K-32K+ context on 8 GB RTX 2070!
    int8_t* d_k_cache_i8_   = nullptr; // [n_full, max_ctx, 2, 256]
    half*   d_k_scale_      = nullptr; // [n_full, max_ctx, 2]
    int8_t* d_v_cache_i8_   = nullptr; // [n_full, max_ctx, 2, 256]
    half*   d_v_scale_      = nullptr; // [n_full, max_ctx, 2]
    half*   d_idx_k_raw_    = nullptr; // [n_full, max_ctx, 128]
    half*   d_idx_k_pool_   = nullptr; // [n_full, max_ctx/4, 128]
    int32_t* d_sel_blocks_  = nullptr; // [MAX_BATCH, 512]
    float*   d_idx_scores_  = nullptr; // [MAX_BATCH, max_ctx/4 + 2] parallel QSA top-K workspace!

    // Token history + 16 MB hot Engram row cache (eliminates repeated /mnt/c 9P reads!)
    std::vector<int32_t> tok_history_;
    static constexpr size_t ENGRAM_CACHE_CAP = 131072; // ~11 MB RAM
    std::unordered_map<uint64_t, std::array<uint8_t, 72>> engram_row_cache_;

    // GPU Scratch buffers (sized for MAX_BATCH)
    float*      d_embd_        = nullptr; // [MAX_BATCH, 2048]
    float*      d_ple_embd_    = nullptr; // [MAX_BATCH, 2048]
    float*      d_res_hc_      = nullptr; // [MAX_BATCH, 8192]
    float*      d_xn_          = nullptr; // [MAX_BATCH, 8192]
    float*      d_lo_inj_      = nullptr; // [MAX_BATCH, 260]
    float*      d_lo_          = nullptr; // [MAX_BATCH, 256]
    float*      d_inject_      = nullptr; // [MAX_BATCH, 4]
    float*      d_gate_hc_     = nullptr; // [MAX_BATCH, 8192]
    float*      d_cur_         = nullptr; // [MAX_BATCH, 2048]
    float*      d_block_out_   = nullptr; // [MAX_BATCH, 2048]
    float*      d_qkvz_        = nullptr; // [MAX_BATCH, 12288]
    float*      d_conv_out_    = nullptr; // [MAX_BATCH, 8192]
    float*      d_ba_          = nullptr; // [MAX_BATCH, 64]
    float*      d_gdn_q_       = nullptr; // [MAX_BATCH, 2048]
    float*      d_gdn_k_       = nullptr; // [MAX_BATCH, 2048]
    float*      d_gdn_beta_    = nullptr; // [MAX_BATCH, 32]
    float*      d_gdn_gate_    = nullptr; // [MAX_BATCH, 32]
    float*      d_gdn_out_     = nullptr; // [MAX_BATCH, 4096]
    float*      d_gdn_normed_  = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_qfull_  = nullptr; // [MAX_BATCH, 8192]
    float*      d_attn_q_      = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_gate_   = nullptr; // [MAX_BATCH, 4096]
    float*      d_attn_k_      = nullptr; // [MAX_BATCH, 512]
    float*      d_attn_v_      = nullptr; // [MAX_BATCH, 512]
    float*      d_attn_out_    = nullptr; // [MAX_BATCH, 4096]
    float*      d_idx_q_       = nullptr; // [MAX_BATCH, 512]
    float*      d_idx_k_       = nullptr; // [MAX_BATCH, 128]
    float*      d_ple_key_     = nullptr; // [MAX_BATCH, 8192]
    float*      d_ple_val_     = nullptr; // [MAX_BATCH, 2048]
    float*      d_ple_q_       = nullptr; // [MAX_BATCH, 8192]
    float*      d_ple_gated_   = nullptr; // [MAX_BATCH, 8192]
    float*      d_router_log_  = nullptr; // [MAX_BATCH, 256]
    int32_t*    d_topk_ids_    = nullptr; // [MAX_BATCH, 8]
    float*      d_topk_w_      = nullptr; // [MAX_BATCH, 8]
    float*      d_sh_gate_     = nullptr; // [MAX_BATCH, 512]
    float*      d_sh_up_       = nullptr; // [MAX_BATCH, 512]
    float*      d_sh_act_      = nullptr; // [MAX_BATCH, 512]
    float*      d_sh_out_      = nullptr; // [MAX_BATCH, 2048]
    float*      d_sh_scalar_   = nullptr; // [MAX_BATCH]
    block_q8_1* d_x_q8_        = nullptr; // [MAX_BATCH, 8192/32]
    block_q8_1* d_moe_inter_q8_= nullptr; // [MAX_BATCH * 8, 512/32]
    float*      d_moe_part_    = nullptr; // [MAX_BATCH * 8, 2048] (512 KB deterministic atomic-free buffer!)
    ExpertGroupTask* d_hit_groups_  = nullptr; // [MAX_BATCH * 8]
    ExpertGroupTask* d_miss_groups_ = nullptr; // [MAX_BATCH * 8]
    int32_t*         d_n_groups_    = nullptr; // [1] for zero-sync / GPU-first dispatch!
    int32_t*         d_any_miss_flag_ = nullptr; // [1] set to 1 on any VRAM miss inside Full-Trunk 1-Graph
    uint8_t*         d_zero_sync_exps_= nullptr; // [MAX_BATCH * 320] CASD routing trace in Full-Trunk 1-Graph
    float*           d_cpu_out_     = nullptr; // [MAX_BATCH, 2048] 8 KB/tok H2D buffer for Hybrid AVX2!
    float*      d_logits_      = nullptr; // [MAX_BATCH, vocab_size]
    int32_t*    d_argmax_      = nullptr; // [MAX_BATCH]
    float*      d_h_nextn_     = nullptr; // [MAX_BATCH, 8192]
    float*      d_mtp_eh_      = nullptr; // [MAX_BATCH * 4, 4096]
    float*      d_mtp_res_hc_  = nullptr; // [MAX_BATCH, 8192]
    int32_t*    d_pos_dev_     = nullptr; // [1] device pos_start for static CUDA Graph capture!

    // Pinned host staging for tiny CPU<->GPU metadata (embeddings, PLE, router top-K)
    float*      h_embd_pin_    = nullptr;
    float*      h_ple_pin_     = nullptr;
    int32_t*    h_topk_ids_    = nullptr;
    float*      h_topk_w_      = nullptr;
    int32_t*    h_argmax_      = nullptr;
    ExpertGroupTask* h_hit_groups_  = nullptr;
    ExpertGroupTask* h_miss_groups_ = nullptr;
    float*           h_cur_pin_     = nullptr; // [MAX_BATCH, 2048] D2H activation for Hybrid AVX2!
    float*           h_cpu_out_pin_ = nullptr; // [MAX_BATCH, 2048] H2D result for Hybrid AVX2!
    block_q8_1*      h_x_q8_cpu_    = nullptr; // [MAX_BATCH, 2048/32] CPU Q8_1 scratch!
    int32_t*         h_pos_pin_     = nullptr; // [1] pinned host pos_start!
    int32_t*         h_any_miss_pin_ = nullptr; // [1] pinned D2H miss flag for Full-Trunk 1-Graph!
    uint8_t*         h_zero_sync_exps_pin_ = nullptr; // [MAX_BATCH * 320] pinned CASD routing trace!

    // v11/v16: Static CUDA Graph caches (per-layer + GPU-first hits + Full-Trunk 1-Graph Zero-Sync!)
    std::vector<std::unordered_map<uint32_t, cudaGraphExec_t>> attn_router_graphs_;
    std::vector<std::unordered_map<uint32_t, cudaGraphExec_t>> shexp_graphs_;
    std::vector<std::unordered_map<uint32_t, cudaGraphExec_t>> shexp_hits_graphs_;
    std::unordered_map<uint32_t, cudaGraphExec_t>              full_trunk_graphs_;
    std::unordered_map<uint32_t, cudaGraphExec_t>              lm_head_graphs_;
    bool                                                       zero_sync_armed_ = false;
    int                                                        cur_step_misses_ = 0;

    ExpertCache::ResolvedBatch resolved_batch_;
    MoEMode      cur_moe_mode_   = MoEMode::HYBRID_AVX2;
    uint32_t     cur_lfu_thresh_ = 2;
    int          cur_coexec_max_ = 0;
    bool         profile_active_ = false;
    StageProfile prof_;

    // v12: Cache-Aware Speculative Decoding (CASD) controller & per-step routing trace
    CacheAwareSpecController casd_;
    bool                     casd_track_routing_  = false;
    bool                     casd_recording_step_ = false;
    std::vector<int32_t>     casd_step_tokens_;
    int                      casd_raw_ram_[MAX_BATCH]  = {};
    int                      casd_marg_ram_[MAX_BATCH] = {};
    int                      casd_raw_disk_[MAX_BATCH] = {};
    int                      casd_marg_disk_[MAX_BATCH]= {};
    uint8_t                  casd_actual_exps_[MAX_BATCH][CacheAwareSpecController::EXP_PER_TOK] = {};

    DeviceTensor upload_tensor(const std::string& name, bool required = true);
    void lookup_token_embeddings(const std::vector<int32_t>& tokens, float* h_dst);
    void compute_ple_embeddings(const std::vector<int32_t>& tokens, int pos_start, float* h_dst);
    void run_hc_mix(float* d_res_hc, const DeviceTensor& w_norm,
                    const DeviceTensor& w_down_inject, const DeviceTensor& w_down,
                    const DeviceTensor& w_inject, const DeviceTensor& w_up,
                    float* d_cur_out, float* d_inject_out, int M,
                    const float* d_prev_block_out = nullptr,
                    const float* d_prev_inject    = nullptr);
    void run_layer_ffn_moe(int il, const float* d_cur, float* d_out, int M,
                           bool router_already_queued = false);
    void run_layer_full_attn(int il, const float* d_cur, float* d_out, int M, int pos_start,
                             const int32_t* d_pos_start = nullptr);
    void run_layer_delta_net(int il, const float* d_cur, float* d_out, int M, bool save_trace);
    void snapshot_recurrent_states();
    void restore_recurrent_states_only();
    void restore_and_replay_recurrent_states(int n_accept);
};
