#include "qwen4_model.h"
#include "cpu_moe_avx2.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <chrono>
#include <random>
#include <algorithm>
#include <fstream>

namespace {

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

static size_t get_available_ram_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string key;
    size_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") {
            return kb * 1024ULL;
        }
    }
    return 8ULL << 30;
}

// On WSL2 WDDM, cudaMemGetInfo() can ignore VRAM used by Windows Desktop/DWM (~300-1000 MiB),
// causing silent WDDM VRAM->RAM paging if we over-allocate! Query nvidia-smi once at startup
// to get TRUE physical free GDDR6 across both Windows + WSL2.
static size_t get_true_physical_free_vram_bytes(size_t cuda_free_bytes) {
    FILE* fp = popen("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!fp) return cuda_free_bytes;
    unsigned long long free_mib = 0;
    if (std::fscanf(fp, "%llu", &free_mib) == 1 && free_mib > 256) {
        pclose(fp);
        size_t smi_bytes = (size_t)free_mib << 20;
        return std::min(cuda_free_bytes, smi_bytes);
    }
    pclose(fp);
    return cuda_free_bytes;
}

static std::string blk_name(int il, const char* suffix) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "blk.%d.%s", il, suffix);
    return std::string(buf);
}

static int32_t sample_logits_host(const float* logits, int V, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 1e-5f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }

    int k = std::max(1, std::min(top_k, V));
    std::vector<std::pair<float, int>> top;
    top.reserve(k + 1);
    float min_in_top = -1e30f;

    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if ((int)top.size() < k) {
            top.push_back({v, i});
            if ((int)top.size() == k) {
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                min_in_top = top.back().first;
            }
        } else if (v > min_in_top) {
            top.back() = {v, i};
            for (int j = k - 1; j > 0 && top[j].first > top[j - 1].first; --j) {
                std::swap(top[j], top[j - 1]);
            }
            min_in_top = top.back().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    float max_l = top[0].first;
    float sum = 0.0f;
    std::vector<float> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp((top[i].first - max_l) / temp);
        sum += probs[i];
    }
    float cum = 0.0f;
    size_t cut = top.size();
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= top_p) { cut = i + 1; break; }
    }
    probs.resize(cut);
    float renorm = 0.0f;
    for (float p : probs) renorm += p;
    std::uniform_real_distribution<float> dist(0.0f, renorm);
    float r = dist(rng);
    float acc = 0.0f;
    for (size_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[cut - 1].second;
}

} // namespace

Qwen4Model::~Qwen4Model() {
    for (auto& m : attn_router_graphs_) {
        for (auto& kv : m) if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    for (auto& m : shexp_graphs_) {
        for (auto& kv : m) if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    for (auto& m : shexp_hits_graphs_) {
        for (auto& kv : m) if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    for (auto& kv : full_trunk_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    for (auto& kv : lm_head_graphs_) {
        if (kv.second) cudaGraphExecDestroy(kv.second);
    }
    if (compute_stream_)  cudaStreamDestroy(compute_stream_);
    if (copy_stream_)     cudaStreamDestroy(copy_stream_);
    if (dma_done_event_)  cudaEventDestroy(dma_done_event_);
    if (router_ready_ev_) cudaEventDestroy(router_ready_ev_);
    for (void* p : gpu_allocs_) cudaFree(p);
    if (h_embd_pin_)           cudaFreeHost(h_embd_pin_);
    if (h_ple_pin_)            cudaFreeHost(h_ple_pin_);
    if (h_topk_ids_)           cudaFreeHost(h_topk_ids_);
    if (h_topk_w_)             cudaFreeHost(h_topk_w_);
    if (h_argmax_)             cudaFreeHost(h_argmax_);
    if (h_hit_groups_)         cudaFreeHost(h_hit_groups_);
    if (h_miss_groups_)        cudaFreeHost(h_miss_groups_);
    if (h_cur_pin_)            cudaFreeHost(h_cur_pin_);
    if (h_cpu_out_pin_)        cudaFreeHost(h_cpu_out_pin_);
    if (h_pos_pin_)            cudaFreeHost(h_pos_pin_);
    if (h_any_miss_pin_)       cudaFreeHost(h_any_miss_pin_);
    if (h_zero_sync_exps_pin_) cudaFreeHost(h_zero_sync_exps_pin_);
    if (h_x_q8_cpu_)           std::free(h_x_q8_cpu_);
}

DeviceTensor Qwen4Model::upload_tensor(const std::string& name, bool required) {
    DeviceTensor dt;
    const GGUFTensorInfo* ti = gguf_.find_tensor(name);
    if (!ti) {
        if (required) {
            std::fprintf(stderr, "[qwen4] Missing required tensor: %s\n", name.c_str());
            std::abort();
        }
        return dt;
    }
    dt.type   = ti->type;
    dt.ne0    = ti->ne[0];
    dt.ne1    = ti->ne[1];
    dt.ne2    = ti->ne[2];
    dt.nbytes = ti->nbytes;

    CUDA_CHECK(cudaMalloc(&dt.ptr, dt.nbytes));
    gpu_allocs_.push_back(dt.ptr);

    const uint8_t* mptr = gguf_.tensor_ptr(*ti);
    if (mptr) {
        CUDA_CHECK(cudaMemcpy(dt.ptr, mptr, dt.nbytes, cudaMemcpyHostToDevice));
    } else {
        std::vector<uint8_t> tmp(dt.nbytes);
        if (!gguf_.read_tensor_slice(*ti, 0, tmp.data(), dt.nbytes)) {
            std::fprintf(stderr, "[qwen4] Failed reading tensor %s\n", name.c_str());
            std::abort();
        }
        CUDA_CHECK(cudaMemcpy(dt.ptr, tmp.data(), dt.nbytes, cudaMemcpyHostToDevice));
    }
    gguf_.drop_page_cache(*ti);
    return dt;
}

bool Qwen4Model::load(const std::string& model_shard1_path,
                      const std::string& engram_shard2_path,
                      int max_ctx,
                      size_t vram_cache_mb,
                      size_t ram_cache_mb,
                      bool load_mtp,
                      const std::string& dflash_gguf_path,
                      int n_workers) {
    double t0 = now_ms();
    max_ctx_ = max_ctx;
    if (!dflash_gguf_path.empty()) load_mtp = false; // DFlash2 replaces built-in MTP Layer 40 (saves 178 MiB VRAM!)

    // Auto-detect WSL2 9P (/mnt/*) vs native Linux ext4:
    // On native ext4, Shard 2 Engram uses ultra-fast mmap (MADV_RANDOM, < 0.05 ms lookups!);
    // on /mnt/* (WSL2 9P), direct pread() avoids 4 KB RPC storms.
    bool is_wsl_9p = (model_shard1_path.rfind("/mnt/", 0) == 0);
    if (!gguf_.open_shard(model_shard1_path, /*use_mmap=*/false, /*madvise_random=*/false)) {
        return false;
    }
    if (!engram_shard2_path.empty()) {
        bool mmap_engram = (engram_shard2_path.rfind("/mnt/", 0) != 0);
        if (gguf_.open_shard(engram_shard2_path, /*use_mmap=*/mmap_engram, /*madvise_random=*/mmap_engram)) {
            std::printf("[qwen4] Opened Engram table shard (0 MB VRAM, O(1) %s lookup)\n",
                        mmap_engram ? "native mmap" : "pread");
            std::fflush(stdout);
        }
    }
    (void)is_wsl_9p;

    // Parse architecture hparams from GGUF KV
    cfg_.n_layers_all   = (int)gguf_.get_u32("qwen4exp.block_count", 41);
    int nextn_layers    = (int)gguf_.get_u32("qwen4exp.nextn_predict_layers", 1);
    cfg_.n_layers_trunk = cfg_.n_layers_all - nextn_layers;
    cfg_.hidden_size    = (int)gguf_.get_u32("qwen4exp.embedding_length", 2048);
    cfg_.hc_count       = (int)gguf_.get_u32("qwen4exp.hyper_connection.count", 4);
    cfg_.hc_dim         = cfg_.hc_count * cfg_.hidden_size;
    cfg_.hc_low_rank    = (int)gguf_.get_u32("qwen4exp.hyper_connection.low_rank", 256);
    cfg_.rms_eps        = gguf_.get_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);

    cfg_.n_heads        = (int)gguf_.get_u32("qwen4exp.attention.head_count", 16);
    cfg_.n_kv_heads     = (int)gguf_.get_u32("qwen4exp.attention.head_count_kv", 2);
    cfg_.head_dim       = (int)gguf_.get_u32("qwen4exp.attention.key_length", 256);
    cfg_.rope_dims      = (int)gguf_.get_u32("qwen4exp.rope.dimension_count", 64);
    cfg_.rope_theta     = gguf_.get_f32("qwen4exp.rope.freq_base", 10000000.0f);
    cfg_.indexer_heads  = (int)gguf_.get_u32("qwen4exp.attention.indexer.head_count", 4);
    cfg_.indexer_dim    = (int)gguf_.get_u32("qwen4exp.attention.indexer.key_length", 128);
    cfg_.indexer_budget = (int)gguf_.get_u32("qwen4exp.attention.indexer.top_k", 2048);
    cfg_.indexer_kpool  = 4;
    if (auto it = gguf_.kv_arr_i32.find("qwen4exp.attention.compress_ratios"); it != gguf_.kv_arr_i32.end()) {
        for (int r : it->second) if (r > 0) { cfg_.indexer_kpool = r; break; }
    }

    cfg_.ssm_conv_k     = (int)gguf_.get_u32("qwen4exp.ssm.conv_kernel", 4);
    cfg_.ssm_state_size = (int)gguf_.get_u32("qwen4exp.ssm.state_size", 128);
    cfg_.ssm_n_k_heads  = (int)gguf_.get_u32("qwen4exp.ssm.group_count", 16);
    cfg_.ssm_n_v_heads  = (int)gguf_.get_u32("qwen4exp.ssm.time_step_rank", 32);
    cfg_.ssm_inner_size = (int)gguf_.get_u32("qwen4exp.ssm.inner_size", 4096);

    cfg_.n_experts      = (int)gguf_.get_u32("qwen4exp.expert_count", 256);
    cfg_.n_experts_used = (int)gguf_.get_u32("qwen4exp.expert_used_count", 8);
    cfg_.moe_inter      = (int)gguf_.get_u32("qwen4exp.expert_feed_forward_length", 512);
    cfg_.shexp_inter    = (int)gguf_.get_u32("qwen4exp.expert_shared_feed_forward_length", 512);

    // Recurrent layer mask
    cfg_.is_recurrent.assign(cfg_.n_layers_all, false);
    if (auto it = gguf_.kv_arr_bool.find("qwen4exp.attention.recurrent_layers");
        it != gguf_.kv_arr_bool.end() && (int)it->second.size() >= cfg_.n_layers_all) {
        for (int i = 0; i < cfg_.n_layers_all; ++i) cfg_.is_recurrent[i] = it->second[i];
    } else {
        int interval = (int)gguf_.get_u32("qwen4exp.full_attention_interval", 4);
        for (int i = 0; i < cfg_.n_layers_trunk; ++i) {
            cfg_.is_recurrent[i] = ((i + 1) % interval != 0);
        }
    }

    // PLE / Engram metadata
    if (auto it = gguf_.kv_arr_u32.find("qwen4exp.ple.layers"); it != gguf_.kv_arr_u32.end() && !it->second.empty()) {
        cfg_.ple_layer = (int)it->second[0];
    } else if (auto it2 = gguf_.kv_arr_i32.find("qwen4exp.ple.layers"); it2 != gguf_.kv_arr_i32.end() && !it2->second.empty()) {
        cfg_.ple_layer = it2->second[0];
    }
    cfg_.ple_ngram_size      = (int)gguf_.get_u32("qwen4exp.ple.ngram_size", 3);
    cfg_.ple_heads_per_ngram = (int)gguf_.get_u32("qwen4exp.ple.heads_per_ngram", 8);
    cfg_.ple_n_heads         = (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram;
    cfg_.ple_head_dim        = (int)gguf_.get_u32("qwen4exp.embedding_length_per_layer_input", 128);
    cfg_.ple_conv_k          = (int)gguf_.get_u32("qwen4exp.ple.conv_kernel", 4);
    cfg_.ple_eos_id          = (int)gguf_.get_u32("qwen4exp.ple.eos_token_id", 248044);
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.layer_multipliers"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_multipliers = it->second;
    }
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.head_offsets"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_head_offsets.resize(it->second.size());
        for (size_t i = 0; i < it->second.size(); ++i) cfg_.ple_head_offsets[i] = (uint32_t)it->second[i];
    }
    if (auto it = gguf_.kv_arr_u64.find("qwen4exp.ple.head_vocab_sizes"); it != gguf_.kv_arr_u64.end()) {
        cfg_.ple_head_vocab_sizes.resize(it->second.size());
        for (size_t i = 0; i < it->second.size(); ++i) cfg_.ple_head_vocab_sizes[i] = (uint32_t)it->second[i];
    }

    // Load tokenizer directly from GGUF
    if (!tok_.load(gguf_)) return false;
    cfg_.vocab_size = tok_.vocab_size();

    // Check Engram table & MTP presence
    ti_tok_embd_ = gguf_.find_tensor("token_embd.weight");
    if (!ti_tok_embd_) {
        std::fprintf(stderr, "[qwen4] Missing token_embd.weight\n");
        return false;
    }
    // Keep token_embd in host RAM (~400 MB) -> saves ~400 MB GPU VRAM!
    h_tok_embd_.resize(ti_tok_embd_->nbytes);
    if (!gguf_.read_tensor_slice(*ti_tok_embd_, 0, h_tok_embd_.data(), ti_tok_embd_->nbytes)) {
        return false;
    }
    gguf_.drop_page_cache(*ti_tok_embd_);

    ti_ple_embd_ = gguf_.find_tensor("per_layer_token_embd.weight");
    cfg_.has_engram = (ti_ple_embd_ != nullptr && !cfg_.ple_multipliers.empty());

    int n_load_layers = cfg_.n_layers_trunk;
    if (load_mtp && nextn_layers >= 1 && gguf_.find_tensor(blk_name(cfg_.n_layers_trunk, "nextn.eh_proj.weight"))) {
        cfg_.has_mtp = true;
        n_load_layers = cfg_.n_layers_trunk + 1;
    }

    std::printf("[qwen4] Arch: Qwen4-35B-A3B (%d trunk + %d MTP) | D=%d HC=%d | 256x%d MoE (top-%d) | Engram=%s | MTP=%s\n",
                cfg_.n_layers_trunk, cfg_.has_mtp ? 1 : 0,
                cfg_.hidden_size, cfg_.hc_count, cfg_.moe_inter, cfg_.n_experts_used,
                cfg_.has_engram ? "ON (0 MB VRAM)" : "OFF",
                cfg_.has_mtp ? "ON (built-in)" : "OFF");
    std::fflush(stdout);

    CUDA_CHECK(cudaStreamCreate(&compute_stream_));
    CUDA_CHECK(cudaStreamCreate(&copy_stream_));
    CUDA_CHECK(cudaEventCreateWithFlags(&dma_done_event_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&router_ready_ev_, cudaEventDisableTiming));

    // Upload always-active global weights (output HC + LM head)
    hc_head_norm_ = upload_tensor("output_hc_norm.weight");
    hc_head_down_ = upload_tensor("output_hc_down.weight");
    hc_head_up_   = upload_tensor("output_hc_up.weight");
    output_w_     = upload_tensor("output.weight");

    // Upload always-active layer weights (DeltaNet + QSA + HC + shared experts + routers + PLE)
    layers_.resize(n_load_layers);
    layer_to_recr_idx_.assign(n_load_layers, -1);
    layer_to_full_idx_.assign(n_load_layers, -1);
    std::vector<LayerExpertSource> exp_srcs(n_load_layers);

    for (int il = 0; il < n_load_layers; ++il) {
        auto& L = layers_[il];
        L.is_recurrent = cfg_.is_recurrent[il];
        L.is_ple       = (il == cfg_.ple_layer && cfg_.has_engram);

        if (L.is_recurrent) layer_to_recr_idx_[il] = n_recr_layers_++;
        else                layer_to_full_idx_[il] = n_full_layers_++;

        // Hyper-connections
        L.hc_attn_norm        = upload_tensor(blk_name(il, "hc_attn_norm.weight"));
        L.hc_attn_up          = upload_tensor(blk_name(il, "hc_attn_up.weight"));
        L.hc_attn_down_inject = upload_tensor(blk_name(il, "hc_attn_down_inject.weight"), false);
        if (!L.hc_attn_down_inject.ptr) {
            L.hc_attn_down   = upload_tensor(blk_name(il, "hc_attn_down.weight"));
            L.hc_attn_inject = upload_tensor(blk_name(il, "hc_attn_inject.weight"));
        }

        L.hc_ffn_norm        = upload_tensor(blk_name(il, "hc_ffn_norm.weight"));
        L.hc_ffn_up          = upload_tensor(blk_name(il, "hc_ffn_up.weight"));
        L.hc_ffn_down_inject = upload_tensor(blk_name(il, "hc_ffn_down_inject.weight"), false);
        if (!L.hc_ffn_down_inject.ptr) {
            L.hc_ffn_down   = upload_tensor(blk_name(il, "hc_ffn_down.weight"));
            L.hc_ffn_inject = upload_tensor(blk_name(il, "hc_ffn_inject.weight"));
        }

        if (L.is_recurrent) {
            L.wqkv_z = upload_tensor(blk_name(il, "attn_qkv_gate.weight"), false);
            if (!L.wqkv_z.ptr) {
                L.wqkv      = upload_tensor(blk_name(il, "attn_qkv.weight"));
                L.wqkv_gate = upload_tensor(blk_name(il, "attn_gate.weight"));
            }
            L.ssm_conv1d     = upload_tensor(blk_name(il, "ssm_conv1d.weight"));
            L.ssm_dt         = upload_tensor(blk_name(il, "ssm_dt.bias"));
            L.ssm_a          = upload_tensor(blk_name(il, "ssm_a"));
            L.ssm_beta_alpha = upload_tensor(blk_name(il, "ssm_beta_alpha.weight"), false);
            if (!L.ssm_beta_alpha.ptr) {
                L.ssm_beta  = upload_tensor(blk_name(il, "ssm_beta.weight"));
                L.ssm_alpha = upload_tensor(blk_name(il, "ssm_alpha.weight"));
            }
            L.ssm_norm = upload_tensor(blk_name(il, "ssm_norm.weight"));
            L.ssm_out  = upload_tensor(blk_name(il, "ssm_out.weight"));
        } else {
            L.wqkv_full = upload_tensor(blk_name(il, "attn_qkv.weight"), false);
            if (!L.wqkv_full.ptr) {
                L.wq = upload_tensor(blk_name(il, "attn_q.weight"));
                L.wk = upload_tensor(blk_name(il, "attn_k.weight"));
                L.wv = upload_tensor(blk_name(il, "attn_v.weight"));
            }
            L.wo           = upload_tensor(blk_name(il, "attn_output.weight"));
            L.attn_q_norm  = upload_tensor(blk_name(il, "attn_q_norm.weight"));
            L.attn_k_norm  = upload_tensor(blk_name(il, "attn_k_norm.weight"));
            L.index_q_proj = upload_tensor(blk_name(il, "indexer.q_proj.weight"), false);
            L.index_k_proj = upload_tensor(blk_name(il, "indexer.k_proj.weight"), false);
            L.index_q_norm = upload_tensor(blk_name(il, "indexer.q_norm.weight"), false);
            L.index_k_norm = upload_tensor(blk_name(il, "indexer.k_norm.weight"), false);
        }

        if (L.is_ple) {
            L.ple_key        = upload_tensor(blk_name(il, "ple_key.weight"));
            L.ple_value      = upload_tensor(blk_name(il, "ple_value.weight"));
            L.ple_norm_key   = upload_tensor(blk_name(il, "ple_norm_key.weight"));
            L.ple_norm_query = upload_tensor(blk_name(il, "ple_norm_query.weight"));
            L.ple_norm_conv  = upload_tensor(blk_name(il, "ple_norm_conv.weight"));
            L.ple_conv1d     = upload_tensor(blk_name(il, "ple_conv1d.weight"));
        }

        // MoE router & shared expert (always GPU-resident!)
        L.ffn_gate_inp       = upload_tensor(blk_name(il, "ffn_gate_inp.weight"));
        L.ffn_gate_inp_shexp = upload_tensor(blk_name(il, "ffn_gate_inp_shexp.weight"));
        L.ffn_gate_shexp     = upload_tensor(blk_name(il, "ffn_gate_shexp.weight"));
        L.ffn_up_shexp       = upload_tensor(blk_name(il, "ffn_up_shexp.weight"));
        L.ffn_down_shexp     = upload_tensor(blk_name(il, "ffn_down_shexp.weight"));

        // Register routed experts with ExpertCache (stay in Tier-2/3, cached dynamically into Tier-1 VRAM!)
        auto& es = exp_srcs[il];
        es.gate_ti = gguf_.find_tensor(blk_name(il, "ffn_gate_exps.weight"));
        es.up_ti   = gguf_.find_tensor(blk_name(il, "ffn_up_exps.weight"));
        es.down_ti = gguf_.find_tensor(blk_name(il, "ffn_down_exps.weight"));
        if (!es.gate_ti || !es.up_ti || !es.down_ti) {
            std::fprintf(stderr, "[qwen4] Missing routed expert tensors at layer %d\n", il);
            return false;
        }
        es.gate_type = es.gate_ti->type;
        es.up_type   = es.up_ti->type;
        es.down_type = es.down_ti->type;
        es.gate_exp_bytes  = es.gate_ti->nbytes / (size_t)cfg_.n_experts;
        es.up_exp_bytes    = es.up_ti->nbytes   / (size_t)cfg_.n_experts;
        es.down_exp_bytes  = es.down_ti->nbytes / (size_t)cfg_.n_experts;
        es.total_exp_bytes = es.gate_exp_bytes + es.up_exp_bytes + es.down_exp_bytes;

        if (il == cfg_.n_layers_trunk && cfg_.has_mtp) {
            L.nextn_eh_proj      = upload_tensor(blk_name(il, "nextn.eh_proj.weight"));
            L.nextn_enorm        = upload_tensor(blk_name(il, "nextn.enorm.weight"));
            L.nextn_hnorm        = upload_tensor(blk_name(il, "nextn.hnorm.weight"));
            L.nextn_hc_head_norm = upload_tensor(blk_name(il, "nextn.hc_head_norm.weight"));
            L.nextn_hc_head_down = upload_tensor(blk_name(il, "nextn.hc_head_down.weight"));
            L.nextn_hc_head_up   = upload_tensor(blk_name(il, "nextn.hc_head_up.weight"));
        }
    }

    // Allocate recurrent states, KV caches, and scratch buffers
    auto alloc_gpu = [&](auto*& ptr, size_t count) {
        size_t nb = count * sizeof(*ptr);
        CUDA_CHECK(cudaMalloc(&ptr, nb));
        CUDA_CHECK(cudaMemset(ptr, 0, nb));
        gpu_allocs_.push_back(ptr);
    };

    alloc_gpu(d_gdn_state_,      (size_t)n_recr_layers_ * 32 * 128 * 128);
    alloc_gpu(d_gdn_conv_state_, (size_t)n_recr_layers_ * 3 * 8192);
    alloc_gpu(d_ple_conv_state_, (size_t)9 * 8192);

    if (!dflash_gguf_path.empty()) {
        dflash_ = std::make_unique<DFlash2Drafter>();
        if (!dflash_->load(dflash_gguf_path, h_tok_embd_, *ti_tok_embd_, cfg_.vocab_size)) {
            dflash_.reset();
            return false;
        }
    }

    // Always allocate recurrent state snapshots (~63 MiB) so Full-Trunk 1-Graph Zero-Sync
    // works even in non-speculative M=1 mode (as well as DFlash2 & built-in MTP)!
    alloc_gpu(d_gdn_state_snap_,      (size_t)n_recr_layers_ * 32 * 128 * 128);
    alloc_gpu(d_gdn_conv_state_snap_, (size_t)n_recr_layers_ * 3 * 8192);
    alloc_gpu(d_ple_conv_state_snap_, (size_t)9 * 8192);

    if (cfg_.has_mtp || dflash_) {
        alloc_gpu(d_trace_q_,             (size_t)n_recr_layers_ * MAX_BATCH * 2048);
        alloc_gpu(d_trace_k_,             (size_t)n_recr_layers_ * MAX_BATCH * 2048);
        alloc_gpu(d_trace_v_,             (size_t)n_recr_layers_ * MAX_BATCH * 8192);
        alloc_gpu(d_trace_qkv_pre_,       (size_t)n_recr_layers_ * MAX_BATCH * 8192);
        alloc_gpu(d_trace_g_,             (size_t)n_recr_layers_ * MAX_BATCH * 32);
        alloc_gpu(d_trace_b_,             (size_t)n_recr_layers_ * MAX_BATCH * 32);
        alloc_gpu(d_trace_ple_normed_,    (size_t)MAX_BATCH * 8192);
    }
    if (dflash_) {
        alloc_gpu(d_dflash_feats_, (size_t)MAX_BATCH * dflash_->n_taps() * cfg_.hidden_size);
    }

    alloc_gpu(d_k_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_k_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_v_cache_i8_, (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim);
    alloc_gpu(d_v_scale_,    (size_t)n_full_layers_ * max_ctx_ * cfg_.n_kv_heads);
    alloc_gpu(d_idx_k_raw_,  (size_t)n_full_layers_ * max_ctx_ * cfg_.indexer_dim);
    alloc_gpu(d_idx_k_pool_, (size_t)n_full_layers_ * (max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim);
    alloc_gpu(d_sel_blocks_, (size_t)MAX_BATCH * (cfg_.indexer_budget / cfg_.indexer_kpool));
    alloc_gpu(d_idx_scores_, (size_t)MAX_BATCH * (max_ctx_ / cfg_.indexer_kpool + 2));

    alloc_gpu(d_embd_,         (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_ple_embd_,     (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_res_hc_,       (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_xn_,           (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_lo_inj_,       (size_t)MAX_BATCH * (cfg_.hc_low_rank + cfg_.hc_count));
    alloc_gpu(d_lo_,           (size_t)MAX_BATCH * cfg_.hc_low_rank);
    alloc_gpu(d_inject_,       (size_t)MAX_BATCH * cfg_.hc_count);
    alloc_gpu(d_gate_hc_,      (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_cur_,          (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_block_out_,    (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_qkvz_,         (size_t)MAX_BATCH * 12288);
    alloc_gpu(d_conv_out_,     (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_ba_,           (size_t)MAX_BATCH * 64);
    alloc_gpu(d_gdn_q_,        (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_gdn_k_,        (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_gdn_beta_,     (size_t)MAX_BATCH * 32);
    alloc_gpu(d_gdn_gate_,     (size_t)MAX_BATCH * 32);
    alloc_gpu(d_gdn_out_,      (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_gdn_normed_,   (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_qfull_,   (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_attn_q_,       (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_gate_,    (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_attn_k_,       (size_t)MAX_BATCH * 512);
    alloc_gpu(d_attn_v_,       (size_t)MAX_BATCH * 512);
    alloc_gpu(d_attn_out_,     (size_t)MAX_BATCH * 4096);
    alloc_gpu(d_idx_q_,        (size_t)MAX_BATCH * 512);
    alloc_gpu(d_idx_k_,        (size_t)MAX_BATCH * 128);
    alloc_gpu(d_ple_key_,      (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_ple_val_,      (size_t)MAX_BATCH * 2048);
    alloc_gpu(d_ple_q_,        (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_ple_gated_,    (size_t)MAX_BATCH * 8192);
    alloc_gpu(d_router_log_,   (size_t)MAX_BATCH * cfg_.n_experts);
    alloc_gpu(d_topk_ids_,     (size_t)MAX_BATCH * cfg_.n_experts_used);
    alloc_gpu(d_topk_w_,       (size_t)MAX_BATCH * cfg_.n_experts_used);
    alloc_gpu(d_sh_gate_,      (size_t)MAX_BATCH * cfg_.shexp_inter);
    alloc_gpu(d_sh_up_,        (size_t)MAX_BATCH * cfg_.shexp_inter);
    alloc_gpu(d_sh_act_,       (size_t)MAX_BATCH * cfg_.shexp_inter);
    alloc_gpu(d_sh_out_,       (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_sh_scalar_,    (size_t)MAX_BATCH);
    alloc_gpu(d_x_q8_,         (size_t)MAX_BATCH * (cfg_.hc_dim / 32));
    alloc_gpu(d_moe_inter_q8_, (size_t)MAX_BATCH * cfg_.n_experts_used * (cfg_.moe_inter / 32));
    alloc_gpu(d_moe_part_,     (size_t)MAX_BATCH * cfg_.n_experts_used * cfg_.hidden_size);
    alloc_gpu(d_hit_groups_,     (size_t)MAX_BATCH * cfg_.n_experts_used);
    alloc_gpu(d_miss_groups_,    (size_t)MAX_BATCH * cfg_.n_experts_used);
    alloc_gpu(d_n_groups_,       1);
    alloc_gpu(d_any_miss_flag_,  1);
    alloc_gpu(d_zero_sync_exps_, (size_t)MAX_BATCH * CacheAwareSpecController::EXP_PER_TOK);
    alloc_gpu(d_cpu_out_,        (size_t)MAX_BATCH * cfg_.hidden_size);
    alloc_gpu(d_logits_,       (size_t)MAX_BATCH * cfg_.vocab_size);
    alloc_gpu(d_argmax_,       (size_t)MAX_BATCH);
    alloc_gpu(d_h_nextn_,      (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_mtp_eh_,       (size_t)MAX_BATCH * cfg_.hc_count * (2 * cfg_.hidden_size));
    alloc_gpu(d_mtp_res_hc_,   (size_t)MAX_BATCH * cfg_.hc_dim);
    alloc_gpu(d_pos_dev_,      1);

    // Pinned host metadata buffers
    CUDA_CHECK(cudaHostAlloc(&h_embd_pin_,   (size_t)MAX_BATCH * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_pin_,    (size_t)MAX_BATCH * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_topk_ids_,   (size_t)MAX_BATCH * cfg_.n_experts_used * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_topk_w_,     (size_t)MAX_BATCH * cfg_.n_experts_used * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_,     (size_t)MAX_BATCH * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_hit_groups_,  (size_t)MAX_BATCH * cfg_.n_experts_used * sizeof(ExpertGroupTask), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_miss_groups_, (size_t)MAX_BATCH * cfg_.n_experts_used * sizeof(ExpertGroupTask), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_cur_pin_,     (size_t)MAX_BATCH * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_cpu_out_pin_, (size_t)MAX_BATCH * cfg_.hidden_size * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_pos_pin_,            sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_any_miss_pin_,       sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_zero_sync_exps_pin_, (size_t)MAX_BATCH * CacheAwareSpecController::EXP_PER_TOK, cudaHostAllocDefault));
    h_x_q8_cpu_ = (block_q8_1*)std::malloc((size_t)MAX_BATCH * (cfg_.hidden_size / 32) * sizeof(block_q8_1));

    attn_router_graphs_.resize(cfg_.n_layers_trunk);
    shexp_graphs_.resize(cfg_.n_layers_trunk);
    shexp_hits_graphs_.resize(cfg_.n_layers_trunk);

    // Query TRUE physical free VRAM (accounting for Windows WDDM desktop usage on WSL2!)
    size_t vram_free_cuda = 0, vram_total = 0;
    CUDA_CHECK(cudaMemGetInfo(&vram_free_cuda, &vram_total));
    size_t vram_free = get_true_physical_free_vram_bytes(vram_free_cuda);
    const size_t safety_vram = 360ULL << 20; // 360 MiB safety margin for per-layer CUDA Graphs + WDDM -> ZERO silent PCIe paging!
    size_t vram_budget = (vram_cache_mb > 0)
        ? (vram_cache_mb << 20)
        : (vram_free > safety_vram ? (vram_free - safety_vram) : (512ULL << 20));

    size_t avail_ram = get_available_ram_bytes();
    const size_t safety_ram = 6200ULL << 20; // ~6.0 GiB headroom -> keeps Tier-2 RAM + 0.91 GiB pinned + Engram 100% swap-free!
    size_t ram_budget = (ram_cache_mb > 0)
        ? (ram_cache_mb << 20)
        : (avail_ram > safety_ram ? (avail_ram - safety_ram) : 0);

    std::printf("[qwen4] Backbone+State VRAM used: %.2f GiB / %.2f GiB | Free before LRU: %.2f GiB (CUDA: %.2f GiB) | Avail RAM: %.2f GiB\n",
                (vram_total - vram_free_cuda) / (1024.0 * 1024.0 * 1024.0),
                vram_total / (1024.0 * 1024.0 * 1024.0),
                vram_free / (1024.0 * 1024.0 * 1024.0),
                vram_free_cuda / (1024.0 * 1024.0 * 1024.0),
                avail_ram / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    // Split Trunk (layers 0..39, exact 1.625 MiB!) from MTP (layer 40, 2.06 MiB Q5_K)
    // so MTP doesn't bloat all 10,240 trunk slots by +27%!
    std::vector<LayerExpertSource> trunk_srcs(exp_srcs.begin(), exp_srcs.begin() + cfg_.n_layers_trunk);
    size_t mtp_vram = 0, mtp_ram = 0;
    if (cfg_.has_mtp && (int)exp_srcs.size() > cfg_.n_layers_trunk) {
        std::vector<LayerExpertSource> mtp_srcs = { exp_srcs[cfg_.n_layers_trunk] };
        mtp_vram = 140ULL << 20; // ~64 MTP GPU slots (25% of layer 40 in GDDR6!)
        mtp_ram  = 540ULL << 20; // 256/256 (100%!) of MTP experts fit in RAM!
        if (vram_budget > mtp_vram + (256ULL << 20)) vram_budget -= mtp_vram;
        if (ram_budget  > mtp_ram)                   ram_budget  -= mtp_ram;
        if (!mtp_expert_cache_.init(gguf_, mtp_srcs, cfg_.n_experts, mtp_vram, mtp_ram)) {
            return false;
        }
    }

    if (!expert_cache_.init(gguf_, trunk_srcs, cfg_.n_experts, vram_budget, ram_budget, n_workers)) {
        return false;
    }

    std::printf("[qwen4] Model loaded in %.2f s\n", (now_ms() - t0) / 1000.0);
    std::fflush(stdout);
    return true;
}

void Qwen4Model::reset_state() {
    CUDA_CHECK(cudaMemset(d_gdn_state_, 0, (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_gdn_conv_state_, 0, (size_t)n_recr_layers_ * 3 * 8192 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ple_conv_state_, 0, (size_t)9 * 8192 * sizeof(float)));
    tok_history_.clear();
    if (dflash_) dflash_->reset();
}

void Qwen4Model::lookup_token_embeddings(const std::vector<int32_t>& tokens, float* h_dst) {
    size_t row_bytes = ggml_row_nbytes(ti_tok_embd_->type, cfg_.hidden_size);
    for (size_t i = 0; i < tokens.size(); ++i) {
        int32_t tid = std::max(0, std::min(tokens[i], cfg_.vocab_size - 1));
        dequant_row_host(ti_tok_embd_->type,
                         h_tok_embd_.data() + (size_t)tid * row_bytes,
                         h_dst + i * cfg_.hidden_size,
                         cfg_.hidden_size);
    }
}

void Qwen4Model::compute_ple_embeddings(const std::vector<int32_t>& tokens, int pos_start, float* h_dst) {
    int M = (int)tokens.size();
    int n_gram = cfg_.ple_ngram_size;       // 3
    int per_gram = cfg_.ple_heads_per_ngram; // 8
    int n_heads = cfg_.ple_n_heads;          // 16
    int hdim = cfg_.ple_head_dim;            // 128
    int eos = cfg_.ple_eos_id;               // 248044

    // Update token history up to pos_start + M
    if ((int)tok_history_.size() < pos_start + M) {
        tok_history_.resize(pos_start + M, eos);
    }
    for (int i = 0; i < M; ++i) tok_history_[pos_start + i] = tokens[i];

    size_t row_bytes = ggml_row_nbytes(ti_ple_embd_->type, hdim);
    uint8_t row_buf[256]; // IQ4_NL row of 128 = 72 bytes!

    for (int i = 0; i < M; ++i) {
        int pos = pos_start + i;
        // Build exact n-gram context window with EOS reset (qwen4exp.cpp lines 1638-1659)
        int64_t ctx[8];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < n_gram; ++s) {
            int p = pos - s;
            int32_t t = (cut || p < 0) ? -1 : tok_history_[p];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        float* tok_out = h_dst + (size_t)i * (n_heads * hdim);
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * cfg_.ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= (uint64_t)ctx[j] * cfg_.ple_multipliers[j];
            }
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                int h_i = base + g;
                uint64_t row_idx = (mixed % cfg_.ple_head_vocab_sizes[h_i]) + cfg_.ple_head_offsets[h_i];
                if (row_bytes == 72) {
                    auto it = engram_row_cache_.find(row_idx);
                    if (it != engram_row_cache_.end()) {
                        dequant_row_host(ti_ple_embd_->type, it->second.data(), tok_out + h_i * hdim, hdim);
                        continue;
                    }
                    gguf_.read_tensor_slice(*ti_ple_embd_, row_idx * row_bytes, row_buf, row_bytes);
                    if (engram_row_cache_.size() < ENGRAM_CACHE_CAP) {
                        std::array<uint8_t, 72> entry;
                        std::memcpy(entry.data(), row_buf, 72);
                        engram_row_cache_.emplace(row_idx, entry);
                    }
                    dequant_row_host(ti_ple_embd_->type, row_buf, tok_out + h_i * hdim, hdim);
                } else {
                    gguf_.read_tensor_slice(*ti_ple_embd_, row_idx * row_bytes, row_buf, row_bytes);
                    dequant_row_host(ti_ple_embd_->type, row_buf, tok_out + h_i * hdim, hdim);
                }
            }
        }
    }
}

void Qwen4Model::run_hc_mix(float* d_res_hc, const DeviceTensor& w_norm,
                            const DeviceTensor& w_down_inject, const DeviceTensor& w_down,
                            const DeviceTensor& w_inject, const DeviceTensor& w_up,
                            float* d_cur_out, float* d_inject_out, int M,
                            const float* d_prev_block_out,
                            const float* d_prev_inject) {
    float inv_hc = 1.0f / (float)cfg_.hc_count;
    // 1. Fused (optional HC post-combine) + Grouped RMSNorm + inline Q8_1 quantization!
    if (d_prev_block_out != nullptr && d_prev_inject != nullptr) {
        q4k::hc_post_combine_rmsnorm_q8(d_res_hc, d_prev_block_out, d_prev_inject,
                                        (const float*)w_norm.ptr, d_xn_, d_x_q8_,
                                        M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
    } else {
        q4k::rmsnorm_grouped_q8(d_res_hc, (const float*)w_norm.ptr, d_xn_, d_x_q8_,
                                M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
    }

    if (w_down_inject.ptr && d_inject_out != nullptr) {
        q4k::linear_forward(w_down_inject, d_xn_, d_x_q8_, d_lo_inj_, M, compute_stream_);
        // Fused split + scale + SiLU + inline Q8_1 quantization of d_lo_!
        q4k::hc_split_scale_silu_q8(d_lo_inj_, d_lo_, d_x_q8_, d_inject_out,
                                    M, cfg_.hc_low_rank, cfg_.hc_count, inv_hc, compute_stream_);
        q4k::linear_forward(w_up, d_lo_, d_x_q8_, d_gate_hc_, M, compute_stream_);
    } else {
        q4k::linear_forward(w_down, d_xn_, d_x_q8_, d_lo_, M, compute_stream_);
        q4k::scale_silu_inplace(d_lo_, M * cfg_.hc_low_rank, inv_hc, compute_stream_);
        if (w_inject.ptr && d_inject_out != nullptr) {
            q4k::linear_forward(w_inject, d_xn_, d_x_q8_, d_inject_out, M, compute_stream_);
        }
        q4k::linear_forward_auto(w_up, d_lo_, d_x_q8_, d_gate_hc_, M, compute_stream_);
    }
    // 3. Fused sigmoid-gated 4-stream mean collapse + inline Q8_1 -> BOTH d_cur_out AND d_x_q8_ ready!
    q4k::hc_pre_gated_q8(d_xn_, d_gate_hc_, d_cur_out, d_x_q8_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
}

void Qwen4Model::run_layer_delta_net(int il, const float* d_cur, float* d_out, int M, bool save_trace) {
    const auto& L = layers_[il];
    int ridx = layer_to_recr_idx_[il];
    float* ssm_state  = d_gdn_state_      + (size_t)ridx * 32 * 128 * 128;
    float* conv_state = d_gdn_conv_state_ + (size_t)ridx * 3 * 8192;

    // d_x_q8_ is ALREADY quantized inline by hc_pre_gated_q8!
    if (L.wqkv_z.ptr) {
        q4k::linear_forward(L.wqkv_z, d_cur, d_x_q8_, d_qkvz_, M, compute_stream_);
    } else {
        q4k::linear_forward(L.wqkv, d_cur, d_x_q8_, d_conv_out_, M, compute_stream_);
    }

    if (L.ssm_beta_alpha.ptr) {
        q4k::linear_forward(L.ssm_beta_alpha, d_cur, d_x_q8_, d_ba_, M, compute_stream_);
    }

    // Save pre-conv qkv_mixed (first 8192 of each 12288 row) for bit-exact conv_state rollback!
    if (save_trace && d_trace_qkv_pre_) {
        CUDA_CHECK(cudaMemcpy2DAsync(
            d_trace_qkv_pre_ + (size_t)ridx * MAX_BATCH * 8192, 8192 * sizeof(float),
            d_qkvz_, 12288 * sizeof(float),
            8192 * sizeof(float), (size_t)M,
            cudaMemcpyDeviceToDevice, compute_stream_));
    }

    // Conv1d (K=4) + SiLU -> d_conv_out [M, 8192]
    q4k::gdn_conv1d_silu(d_qkvz_, 12288, (const float*)L.ssm_conv1d.ptr,
                         conv_state, d_conv_out_, M, 8192, cfg_.ssm_conv_k, compute_stream_);

    // L2-norm Q & K + beta=sigmoid + gate=softplus(a+dt)*ssm_a
    q4k::gdn_prep_qk_bg(d_conv_out_, d_ba_, (const float*)L.ssm_dt.ptr, (const float*)L.ssm_a.ptr,
                        d_gdn_q_, d_gdn_k_, d_gdn_beta_, d_gdn_gate_, M, cfg_.rms_eps, compute_stream_);

    // Save tiny replay trace for 0.3 ms exact MTP rollback!
    if (save_trace && d_trace_q_) {
        CUDA_CHECK(cudaMemcpyAsync(d_trace_q_ + (size_t)ridx * MAX_BATCH * 2048, d_gdn_q_, (size_t)M * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_trace_k_ + (size_t)ridx * MAX_BATCH * 2048, d_gdn_k_, (size_t)M * 2048 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_trace_v_ + (size_t)ridx * MAX_BATCH * 8192, d_conv_out_, (size_t)M * 8192 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_trace_g_ + (size_t)ridx * MAX_BATCH * 32,   d_gdn_gate_, (size_t)M * 32 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_trace_b_ + (size_t)ridx * MAX_BATCH * 32,   d_gdn_beta_, (size_t)M * 32 * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
    }

    // Register-tiled Gated DeltaNet state update & output!
    q4k::gdn_recurrent_step(d_gdn_q_, d_gdn_k_, d_conv_out_, d_gdn_gate_, d_gdn_beta_,
                            ssm_state, d_gdn_out_, M, compute_stream_);

    // Fused RMSNorm(attn_out, ssm_norm) * sigmoid(z) + inline Q8_1 (zero d_gdn_normed_ round-trip!)
    bool ssm_out_fp = (L.ssm_out.type == GGML_TYPE_F32 || L.ssm_out.type == GGML_TYPE_F16 || L.ssm_out.type == GGML_TYPE_BF16);
    q4k::gdn_norm_gated_q8(d_gdn_out_, (const float*)L.ssm_norm.ptr, d_qkvz_, 12288,
                           ssm_out_fp ? d_gdn_normed_ : nullptr, d_x_q8_, M, cfg_.rms_eps, compute_stream_);

    // Output projection [4096 -> 2048]
    q4k::linear_forward(L.ssm_out, d_gdn_normed_, d_x_q8_, d_out, M, compute_stream_);
}

void Qwen4Model::run_layer_full_attn(int il, const float* d_cur, float* d_out, int M, int pos_start,
                                     const int32_t* d_pos_start) {
    const auto& L = layers_[il];
    int fidx = layer_to_full_idx_[il];
    size_t kv_layer_stride    = (size_t)max_ctx_ * cfg_.n_kv_heads * cfg_.head_dim;
    size_t scale_layer_stride = (size_t)max_ctx_ * cfg_.n_kv_heads;
    int8_t* k_cache = d_k_cache_i8_ + (size_t)fidx * kv_layer_stride;
    half*   k_scale = d_k_scale_    + (size_t)fidx * scale_layer_stride;
    int8_t* v_cache = d_v_cache_i8_ + (size_t)fidx * kv_layer_stride;
    half*   v_scale = d_v_scale_    + (size_t)fidx * scale_layer_stride;

    // d_x_q8_ is ALREADY quantized inline by hc_pre_gated_q8!

    // QSA Indexer update (always keep pooled indexer keys up to date; select blocks when seq_len > indexer_budget)
    int32_t* sel_ptr = nullptr;
    int top_k_blocks = cfg_.indexer_budget / cfg_.indexer_kpool;
    if (L.index_k_proj.ptr && L.index_q_proj.ptr) {
        size_t raw_stride  = (size_t)max_ctx_ * cfg_.indexer_dim;
        size_t pool_stride = (size_t)(max_ctx_ / cfg_.indexer_kpool + 1) * cfg_.indexer_dim;
        half* k_raw_c  = d_idx_k_raw_  + (size_t)fidx * raw_stride;
        half* k_pool_c = d_idx_k_pool_ + (size_t)fidx * pool_stride;

        q4k::linear_forward(L.index_k_proj, d_cur, d_x_q8_, d_idx_k_, M, compute_stream_);
        if (d_pos_start == nullptr && pos_start + M > cfg_.indexer_budget) {
            q4k::linear_forward(L.index_q_proj, d_cur, d_x_q8_, d_idx_q_, M, compute_stream_);
            sel_ptr = d_sel_blocks_;
        }
        int scores_stride = max_ctx_ / cfg_.indexer_kpool + 2;
        q4k::qsa_indexer_update_and_select(
            d_idx_q_, d_idx_k_,
            (const float*)L.index_q_norm.ptr, (const float*)L.index_k_norm.ptr,
            k_raw_c, k_pool_c, sel_ptr,
            M, pos_start, cfg_.indexer_heads, cfg_.indexer_dim,
            cfg_.indexer_kpool, top_k_blocks,
            cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps, compute_stream_, d_pos_start,
            d_idx_scores_, scores_stride);
    }

    // Q [M, 8192] (interleaved q|gate), K [M, 512], V [M, 512]
    q4k::linear_forward(L.wq, d_cur, d_x_q8_, d_attn_qfull_, M, compute_stream_);
    q4k::linear_forward(L.wk, d_cur, d_x_q8_, d_attn_k_, M, compute_stream_);
    q4k::linear_forward(L.wv, d_cur, d_x_q8_, d_attn_v_, M, compute_stream_);

    // Split Q|gate + Q-RMSNorm + Partial NeoX RoPE
    q4k::attn_q_split_norm_rope(
        d_attn_qfull_, (const float*)L.attn_q_norm.ptr,
        d_attn_q_, d_attn_gate_,
        M, pos_start, cfg_.n_heads, cfg_.head_dim,
        cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps, compute_stream_, d_pos_start);

    // K-RMSNorm + Partial NeoX RoPE + Store K, V quantized as INT8 + FP16 scales!
    q4k::attn_kv_norm_rope_store_i8(
        d_attn_k_, d_attn_v_, (const float*)L.attn_k_norm.ptr,
        k_cache, k_scale, v_cache, v_scale,
        M, pos_start, cfg_.n_kv_heads, cfg_.head_dim,
        cfg_.rope_dims, cfg_.rope_theta, cfg_.rms_eps, compute_stream_, d_pos_start);

    // 8-Warp Shared-KV INT8 + Turing __dp4a GQA (8:1) FlashDecoding + fused sigmoid(gate)
    q4k::attn_gqa_gated_i8(
        d_attn_q_, k_cache, k_scale, v_cache, v_scale, d_attn_gate_,
        sel_ptr, top_k_blocks, cfg_.indexer_kpool, d_attn_out_,
        M, pos_start, cfg_.n_heads, cfg_.n_kv_heads, cfg_.head_dim, compute_stream_, d_pos_start);

    // Output projection [4096 -> 2048]
    q4k::linear_forward_auto(L.wo, d_attn_out_, d_x_q8_, d_out, M, compute_stream_);
}

void Qwen4Model::run_layer_ffn_moe(int il, const float* d_cur, float* d_out, int M,
                                   bool router_already_queued) {
    const auto& L = layers_[il];
    bool is_mtp_layer = (il >= cfg_.n_layers_trunk);
    ExpertCache& ecache = is_mtp_layer ? mtp_expert_cache_ : expert_cache_;
    int cache_layer = is_mtp_layer ? (il - cfg_.n_layers_trunk) : il;

    double tp0 = profile_active_ ? now_ms() : 0.0;

    // -----------------------------------------------------------------
    // FAST PATH: 100% ALL-IN-VRAM ZERO-SYNC GPU DISPATCH (--vram-only)!
    // Zero CPU syncs, zero PCIe transfers, ZERO atomicAdd, pure 448 GB/s GDDR6!
    // -----------------------------------------------------------------
    if (cur_moe_mode_ == MoEMode::VRAM_ONLY && ecache.is_vram_only()) {
        q4k::linear_forward(L.ffn_gate_inp, d_cur, nullptr, d_router_log_, M, compute_stream_);
        q4k::moe_router_topk(d_router_log_, d_topk_ids_, d_topk_w_,
                             ecache.d_vram_mask(cache_layer),
                             M, cfg_.n_experts, cfg_.n_experts_used, compute_stream_);

        // Shared Expert (d_x_q8_ is ALREADY quantized inline by hc_pre_gated_q8!)
        q4k::linear_forward(L.ffn_gate_shexp, d_cur, d_x_q8_, d_sh_gate_, M, compute_stream_);
        q4k::linear_forward(L.ffn_up_shexp,   d_cur, d_x_q8_, d_sh_up_,   M, compute_stream_);
        q4k::silu_mul_q8(d_sh_gate_, d_sh_up_, d_moe_inter_q8_, M * cfg_.shexp_inter, compute_stream_);
        q4k::linear_forward(L.ffn_down_shexp, d_sh_act_, d_moe_inter_q8_, d_sh_out_, M, compute_stream_);
        DeviceTensor sh_g_w = L.ffn_gate_inp_shexp;
        sh_g_w.ne1 = 1;
        q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, compute_stream_);

        // Build unique expert groups ENTIRELY ON GPU (0 CPU sync!) and execute atomics-free!
        const auto& lsrc = ecache.layer_src(cache_layer);
        q4k::moe_build_vram_groups_gpu(
            d_topk_ids_, d_topk_w_,
            ecache.d_vram_slot_table(cache_layer),
            ecache.d_pool_base(), ecache.slot_bytes(), ecache.off_up(), ecache.off_down(),
            lsrc.gate_type, lsrc.up_type, lsrc.down_type,
            d_hit_groups_, d_n_groups_, M, cfg_.n_experts_used, compute_stream_);

        int max_g = M * cfg_.n_experts_used;
        q4k::moe_batched_gate_up_silu_q8(d_hit_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_q8_,
                                         cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                         lsrc.gate_type, lsrc.up_type);
        q4k::moe_batched_down_part(d_hit_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                   cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                   lsrc.down_type);
        q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, nullptr, ~0ULL,
                              d_out, M, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_);
        if (profile_active_) {
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            prof_.moe_hit_ms += (now_ms() - tp0);
        }
        return;
    }

    // -----------------------------------------------------------------
    // FULL 256-EXPERT LOSSLESS PATH (HYBRID_AVX2 or STREAMING_PCIE [+ Zero-Bubble Co-Exec!])
    // -----------------------------------------------------------------
    // 1. Router logits [M, 256] (F32) + top-8 softmax (when router_already_queued=true, Graph 1 already ran these!)
    if (!router_already_queued) {
        q4k::linear_forward(L.ffn_gate_inp, d_cur, nullptr, d_router_log_, M, compute_stream_);
        q4k::moe_router_topk(d_router_log_, d_topk_ids_, d_topk_w_, nullptr, M, cfg_.n_experts, cfg_.n_experts_used, compute_stream_);
    }
    int n_total = M * cfg_.n_experts_used;
    CUDA_CHECK(cudaMemcpyAsync(h_topk_ids_, d_topk_ids_, (size_t)n_total * sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_topk_w_,   d_topk_w_,   (size_t)n_total * sizeof(float),   cudaMemcpyDeviceToHost, compute_stream_));
    bool need_cpu_act = (cur_moe_mode_ == MoEMode::HYBRID_AVX2 || cur_coexec_max_ != 0);
    if (need_cpu_act) {
        CUDA_CHECK(cudaMemcpyAsync(h_cur_pin_, d_cur, (size_t)M * cfg_.hidden_size * sizeof(float),
                                   cudaMemcpyDeviceToHost, compute_stream_));
    }
    // Record event RIGHT AFTER router D2H (BEFORE Shared Expert!) so GPU crunches Shared Expert while CPU syncs & plans!
    CUDA_CHECK(cudaEventRecord(router_ready_ev_, compute_stream_));

    // 2. IMMEDIATELY launch Shared Expert (+ GPU-First VRAM Hit Experts in STREAMING_PCIE!)
    //    via per-layer static CUDA Graph BEFORE CPU syncs on router_ready_ev_!
    //    Gives GPU ~120-280 us of continuous compute, 100% hiding CPU sync + plan_batch + DMA launch!
    const auto& lsrc = ecache.layer_src(cache_layer);
    bool use_gpu_first_hits = !profile_active_ && !is_mtp_layer
                           && (cur_moe_mode_ == MoEMode::STREAMING_PCIE)
                           && (ecache.d_vram_slot_table(cache_layer) != nullptr);

    auto emit_shexp = [&]() {
        q4k::linear_forward(L.ffn_gate_shexp, d_cur, d_x_q8_, d_sh_gate_, M, compute_stream_);
        q4k::linear_forward(L.ffn_up_shexp,   d_cur, d_x_q8_, d_sh_up_,   M, compute_stream_);
        q4k::silu_mul_q8(d_sh_gate_, d_sh_up_, d_moe_inter_q8_, M * cfg_.shexp_inter, compute_stream_);
        q4k::linear_forward(L.ffn_down_shexp, d_sh_act_, d_moe_inter_q8_, d_sh_out_, M, compute_stream_);
        DeviceTensor sh_g_w = L.ffn_gate_inp_shexp;
        sh_g_w.ne1 = 1;
        q4k::linear_forward(sh_g_w, d_cur, nullptr, d_sh_scalar_, M, compute_stream_);
    };
    if (use_gpu_first_hits) {
        auto& hmap = shexp_hits_graphs_[il];
        auto it = hmap.find((uint32_t)M);
        if (it == hmap.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal));
            emit_shexp();
            q4k::moe_build_vram_groups_gpu(
                d_topk_ids_, d_topk_w_,
                ecache.d_vram_slot_table(cache_layer),
                ecache.d_pool_base(), ecache.slot_bytes(), ecache.off_up(), ecache.off_down(),
                lsrc.gate_type, lsrc.up_type, lsrc.down_type,
                d_hit_groups_, d_n_groups_, M, cfg_.n_experts_used, compute_stream_,
                nullptr, /*abort_on_miss=*/false);
            int max_g = M * cfg_.n_experts_used;
            q4k::moe_batched_gate_up_silu_q8(d_hit_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_q8_,
                                             cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                             lsrc.gate_type, lsrc.up_type);
            q4k::moe_batched_down_part(d_hit_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                       cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                       lsrc.down_type);
            CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = hmap.emplace((uint32_t)M, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, compute_stream_));
    } else if (!profile_active_ && !is_mtp_layer) {
        auto& smap = shexp_graphs_[il];
        auto it = smap.find((uint32_t)M);
        if (it == smap.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal));
            emit_shexp();
            CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = smap.emplace((uint32_t)M, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, compute_stream_));
    } else {
        emit_shexp();
    }

    // 3. Sync ONLY on router_ready_ev_ (returns while GPU is busy executing Shared + Hit Experts!)
    CUDA_CHECK(cudaEventSynchronize(router_ready_ev_));
    double tp1 = profile_active_ ? now_ms() : 0.0;
    if (profile_active_) prof_.moe_route_ms += (tp1 - tp0);

    // 4. Plan GPU hits vs misses (Aging-LFU + Cold Scratch Bypass + Adaptive Dual-Pipe AVX2 Co-Exec!)
    if (casd_track_routing_ && !is_mtp_layer && il < CacheAwareSpecController::N_LAYERS &&
        (int)casd_step_tokens_.size() == M) {
        uint64_t layer_ram_seen[4]  = {0, 0, 0, 0};
        uint64_t layer_disk_seen[4] = {0, 0, 0, 0};
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < cfg_.n_experts_used; ++k) {
                int e = h_topk_ids_[m * cfg_.n_experts_used + k];
                casd_actual_exps_[m][il * 8 + k] = (uint8_t)e;
                if (casd_recording_step_ && !ecache.is_in_vram(cache_layer, e)) {
                    uint64_t bit = 1ULL << (e & 63);
                    int wi = e >> 6;
                    if (ecache.is_in_ram_or_pin(cache_layer, e)) {
                        casd_raw_ram_[m]++;
                        if (!(layer_ram_seen[wi] & bit)) {
                            layer_ram_seen[wi] |= bit;
                            casd_marg_ram_[m]++;
                        }
                    } else {
                        casd_raw_disk_[m]++;
                        if (!(layer_disk_seen[wi] & bit)) {
                            layer_disk_seen[wi] |= bit;
                            casd_marg_disk_[m]++;
                        }
                    }
                }
            }
        }
        if (!casd_recording_step_ && il == CacheAwareSpecController::N_LAYERS - 1) {
            for (int m = 0; m < M; ++m) {
                casd_.record_token_experts(casd_step_tokens_[m], casd_actual_exps_[m]);
            }
        }
    }
    if (cur_moe_mode_ == MoEMode::HYBRID_AVX2) {
        ecache.plan_batch_hybrid(cache_layer, h_topk_ids_, h_topk_w_, M, cfg_.n_experts_used,
                                 cur_lfu_thresh_, resolved_batch_);
        if (!is_mtp_layer) cur_step_misses_ += (int)resolved_batch_.cpu_groups.size();
    } else {
        ecache.plan_batch(cache_layer, h_topk_ids_, h_topk_w_, M, cfg_.n_experts_used,
                          resolved_batch_, cur_coexec_max_, /*skip_hit_groups=*/use_gpu_first_hits);
        if (!is_mtp_layer) cur_step_misses_ += (int)(resolved_batch_.fetches.size() + resolved_batch_.cpu_groups.size());
    }

    // 5. Launch ALL GPU-resident HIT expert groups (skipped when GPU-First Graph already launched them!)
    if (!use_gpu_first_hits) {
        int n_hits = (int)resolved_batch_.hit_groups.size();
        if (n_hits > 0) {
            std::memcpy(h_hit_groups_, resolved_batch_.hit_groups.data(), (size_t)n_hits * sizeof(ExpertGroupTask));
            CUDA_CHECK(cudaMemcpyAsync(d_hit_groups_, h_hit_groups_, (size_t)n_hits * sizeof(ExpertGroupTask),
                                       cudaMemcpyHostToDevice, compute_stream_));
            q4k::moe_batched_gate_up_silu_q8(d_hit_groups_, n_hits, nullptr, d_x_q8_, d_moe_inter_q8_,
                                             cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                             lsrc.gate_type, lsrc.up_type);
            q4k::moe_batched_down_part(d_hit_groups_, n_hits, nullptr, d_moe_inter_q8_, d_moe_part_,
                                       cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                       lsrc.down_type);
        }
    }
    if (profile_active_) {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        double tp2 = now_ms();
        prof_.moe_hit_ms += (tp2 - tp1);
        tp1 = tp2;
    }

    // 6. SIMULTANEOUSLY ON CPU + copy_stream (100% overlapped with GPU Shared + Hit + Miss Experts!):
    if (cur_moe_mode_ == MoEMode::HYBRID_AVX2) {
        bool has_cpu = !resolved_batch_.cpu_groups.empty();
        if (has_cpu) {
            std::memset(h_cpu_out_pin_, 0, (size_t)M * cfg_.hidden_size * sizeof(float));
            cpu_moe::quantize_f32_to_q8_1_cpu(h_cur_pin_, h_x_q8_cpu_, M, cfg_.hidden_size);
            ecache.execute_cpu_misses_avx2(
                resolved_batch_, h_x_q8_cpu_,
                cfg_.hidden_size, cfg_.moe_inter, cfg_.hidden_size,
                h_cpu_out_pin_, copy_stream_);
            double tp3 = profile_active_ ? now_ms() : 0.0;
            if (profile_active_) prof_.moe_fetch_ms += (tp3 - tp1);

            CUDA_CHECK(cudaMemcpyAsync(d_cpu_out_, h_cpu_out_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                                       cudaMemcpyHostToDevice, compute_stream_));
            q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, d_cpu_out_,
                                  resolved_batch_.gpu_slot_mask, d_out, M, cfg_.hidden_size,
                                  cfg_.n_experts_used, compute_stream_);
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                prof_.moe_wait_ms += (now_ms() - tp3);
            }
        } else {
            q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, nullptr,
                                  resolved_batch_.gpu_slot_mask, d_out, M, cfg_.hidden_size,
                                  cfg_.n_experts_used, compute_stream_);
        }
    } else {
        // Streaming PCIe + ZERO-BUBBLE Simultaneous Dual-Pipe Ryzen AVX2 Co-Execution!
        bool has_fetches = !resolved_batch_.fetches.empty();
        bool has_cpu     = !resolved_batch_.cpu_groups.empty();

        if (has_cpu) {
            std::memset(h_cpu_out_pin_, 0, (size_t)M * cfg_.hidden_size * sizeof(float));
            // Quantize ONLY the unique tok_idx tokens actually referenced by cpu_groups!
            uint8_t qdone[8] = {};
            for (const auto& cg : resolved_batch_.cpu_groups) {
                int t = cg.tok_idx[0];
                if (!qdone[t]) {
                    qdone[t] = 1;
                    cpu_moe::quantize_f32_to_q8_1_cpu(
                        h_cur_pin_ + (size_t)t * cfg_.hidden_size,
                        h_x_q8_cpu_ + (size_t)t * (cfg_.hidden_size / 32),
                        1, cfg_.hidden_size);
                }
            }
            // Start DMA staging + CPU Phase-1; returns in ~0.08 ms right after dma_done_event is recorded!
            ecache.start_prefetch_and_coexec_p1(
                resolved_batch_, h_x_q8_cpu_, cfg_.hidden_size, cfg_.moe_inter,
                copy_stream_, dma_done_event_);

            // IMMEDIATELY enqueue GPU miss_groups on compute_stream BEFORE CPU P1/P2 finish -> ZERO GPU BUBBLE!
            if (has_fetches) {
                CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, dma_done_event_, 0));
                int n_misses = (int)resolved_batch_.miss_groups.size();
                std::memcpy(h_miss_groups_, resolved_batch_.miss_groups.data(), (size_t)n_misses * sizeof(ExpertGroupTask));
                CUDA_CHECK(cudaMemcpyAsync(d_miss_groups_, h_miss_groups_, (size_t)n_misses * sizeof(ExpertGroupTask),
                                           cudaMemcpyHostToDevice, compute_stream_));
                q4k::moe_batched_gate_up_silu_q8(d_miss_groups_, n_misses, nullptr, d_x_q8_, d_moe_inter_q8_,
                                                 cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                                 lsrc.gate_type, lsrc.up_type);
                q4k::moe_batched_down_part(d_miss_groups_, n_misses, nullptr, d_moe_inter_q8_, d_moe_part_,
                                           cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                           lsrc.down_type);
            }

            // Finish CPU Phase-1 + Phase-2 while GPU crunches hit_groups + PCIe DMA + miss_groups!
            ecache.finish_coexec_p2(resolved_batch_, cfg_.moe_inter, cfg_.hidden_size, h_cpu_out_pin_);
            double tp3 = profile_active_ ? now_ms() : 0.0;
            if (profile_active_) prof_.moe_fetch_ms += (tp3 - tp1);

            CUDA_CHECK(cudaMemcpyAsync(d_cpu_out_, h_cpu_out_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                                       cudaMemcpyHostToDevice, compute_stream_));
            q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, d_cpu_out_,
                                  resolved_batch_.gpu_slot_mask, d_out, M, cfg_.hidden_size,
                                  cfg_.n_experts_used, compute_stream_);
            ecache.flush_slot_updates(resolved_batch_.slot_updates, compute_stream_);
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                prof_.moe_wait_ms += (now_ms() - tp3);
            }
        } else {
            if (has_fetches) {
                ecache.execute_prefetch(resolved_batch_, copy_stream_, dma_done_event_);
            }
            double tp3 = profile_active_ ? now_ms() : 0.0;
            if (profile_active_) prof_.moe_fetch_ms += (tp3 - tp1);

            if (has_fetches) {
                CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, dma_done_event_, 0));
                int n_misses = (int)resolved_batch_.miss_groups.size();
                std::memcpy(h_miss_groups_, resolved_batch_.miss_groups.data(), (size_t)n_misses * sizeof(ExpertGroupTask));
                CUDA_CHECK(cudaMemcpyAsync(d_miss_groups_, h_miss_groups_, (size_t)n_misses * sizeof(ExpertGroupTask),
                                           cudaMemcpyHostToDevice, compute_stream_));
                q4k::moe_batched_gate_up_silu_q8(d_miss_groups_, n_misses, nullptr, d_x_q8_, d_moe_inter_q8_,
                                                 cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                                 lsrc.gate_type, lsrc.up_type);
                q4k::moe_batched_down_part(d_miss_groups_, n_misses, nullptr, d_moe_inter_q8_, d_moe_part_,
                                           cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                           lsrc.down_type);
            }
            q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, nullptr,
                                  resolved_batch_.gpu_slot_mask, d_out, M, cfg_.hidden_size,
                                  cfg_.n_experts_used, compute_stream_);
            ecache.flush_slot_updates(resolved_batch_.slot_updates, compute_stream_);
            if (profile_active_ && has_fetches) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                prof_.moe_wait_ms += (now_ms() - tp3);
            }
        }
    }
}

void Qwen4Model::reset_cache_for_bench() {
    if (compute_stream_) CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (copy_stream_)    CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    expert_cache_.reset_vram_cache();
    if (cfg_.has_mtp) mtp_expert_cache_.reset_vram_cache();
    casd_.reset_session();
    zero_sync_armed_ = false;
}

void Qwen4Model::forward_trunk(const std::vector<int32_t>& tokens,
                               int pos_start,
                               bool only_last_logits,
                               bool save_replay_trace,
                               float* d_logits_out,
                               float* d_h_nextn_out,
                               bool already_snapshotted) {
    int M = (int)tokens.size();
    if (M <= 0 || M > MAX_BATCH) {
        std::fprintf(stderr, "[qwen4] Invalid batch M=%d (max %d)\n", M, MAX_BATCH);
        std::abort();
    }
    if (casd_track_routing_) casd_step_tokens_ = tokens;

    // Ensure any background LFU GPU promotions from the previous step completed before reusing their slots!
    if (cur_moe_mode_ == MoEMode::HYBRID_AVX2 || expert_cache_.is_gpu_slot_table_dirty()) {
        CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
        expert_cache_.sync_gpu_slot_table_if_dirty(compute_stream_);
    }

    double te0 = profile_active_ ? now_ms() : 0.0;
    if (profile_active_) prof_.n_calls++;
    // 1. Token embeddings on CPU (0 MB VRAM!) -> H2D
    lookup_token_embeddings(tokens, h_embd_pin_);
    CUDA_CHECK(cudaMemcpyAsync(d_embd_, h_embd_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream_));

    // 2. Zero-VRAM Engram/PLE lookup on CPU -> H2D (overlapped!)
    if (cfg_.has_engram) {
        compute_ple_embeddings(tokens, pos_start, h_ple_pin_);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_embd_, h_ple_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                                   cudaMemcpyHostToDevice, compute_stream_));
    }

    // 3. Update device pos_start for static CUDA Graphs
    *h_pos_pin_ = pos_start;
    CUDA_CHECK(cudaMemcpyAsync(d_pos_dev_, h_pos_pin_, sizeof(int32_t),
                               cudaMemcpyHostToDevice, compute_stream_));

    // -----------------------------------------------------------------
    // v16 OPTIMIZATION 1: FULL-TRUNK 1-GRAPH ZERO-SYNC FAST PATH!
    // When cache is hot (last step had 0 misses), execute ALL 40 layers + LM Head in
    // ONE single cudaGraphLaunch with 0 per-layer CPU-GPU syncs (~3.5 ms/step saved!).
    // On ANY VRAM miss, restore exact recurrent states and fall back cleanly (100% lossless!).
    // -----------------------------------------------------------------
    bool can_zero_sync = !profile_active_
                      && zero_sync_armed_
                      && (cur_moe_mode_ != MoEMode::VRAM_ONLY)
                      && (pos_start + M <= cfg_.indexer_budget)
                      && (d_logits_out == nullptr || d_logits_out == d_logits_)
                      && (d_h_nextn_out == nullptr || d_h_nextn_out == d_h_nextn_)
                      && (expert_cache_.d_vram_slot_table(0) != nullptr)
                      && (d_gdn_state_snap_ != nullptr);

    if (can_zero_sync) {
        if (!already_snapshotted) {
            snapshot_recurrent_states();
        }
        uint32_t fk = (uint32_t)M
                    | ((only_last_logits                        ? 1u : 0u) << 4)
                    | ((save_replay_trace                       ? 1u : 0u) << 5)
                    | ((cfg_.has_engram                         ? 1u : 0u) << 6)
                    | (((dflash_ && d_dflash_feats_)            ? 1u : 0u) << 7)
                    | ((casd_track_routing_                     ? 1u : 0u) << 8)
                    | (((d_logits_out != nullptr)               ? 1u : 0u) << 9)
                    | (((d_h_nextn_out != nullptr)              ? 1u : 0u) << 10);
        auto it = full_trunk_graphs_.find(fk);
        if (it == full_trunk_graphs_.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal));
            q4k::zero_i32_gpu(d_any_miss_flag_, compute_stream_);
            q4k::hc_init_broadcast(d_embd_, d_res_hc_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);

            bool pending_pc = false;
            int max_g = M * cfg_.n_experts_used;
            for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
                const auto& L = layers_[il];
                if (L.is_ple) {
                    if (pending_pc) {
                        q4k::hc_post_combine(d_res_hc_, d_block_out_, d_inject_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
                        pending_pc = false;
                    }
                    q4k::linear_forward(L.ple_key,   d_ple_embd_, nullptr, d_ple_key_, M, compute_stream_);
                    q4k::linear_forward(L.ple_value, d_ple_embd_, nullptr, d_ple_val_, M, compute_stream_);
                    q4k::rmsnorm_grouped(d_ple_key_, (const float*)L.ple_norm_key.ptr, d_ple_key_,
                                         M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
                    q4k::rmsnorm_grouped(d_res_hc_,  (const float*)L.ple_norm_query.ptr, d_ple_q_,
                                         M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
                    q4k::ple_gate_value(d_ple_key_, d_ple_q_, d_ple_val_, d_ple_gated_,
                                        M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
                    q4k::rmsnorm_grouped(d_ple_gated_, (const float*)L.ple_norm_conv.ptr, d_xn_,
                                         M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
                    if (save_replay_trace && d_trace_ple_normed_) {
                        CUDA_CHECK(cudaMemcpyAsync(d_trace_ple_normed_, d_xn_, (size_t)M * cfg_.hc_dim * sizeof(float),
                                                   cudaMemcpyDeviceToDevice, compute_stream_));
                    }
                    q4k::ple_dilated_conv_silu_add(
                        d_xn_, d_ple_gated_, (const half*)L.ple_conv1d.ptr,
                        d_ple_conv_state_, d_res_hc_,
                        M, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, compute_stream_);
                }
                run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                           L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M,
                           pending_pc ? d_block_out_ : nullptr,
                           pending_pc ? d_inject_    : nullptr);
                pending_pc = false;

                if (dflash_ && d_dflash_feats_) {
                    int tap = dflash_->target_tap_index(il);
                    if (tap >= 0) dflash_->capture_feature(d_cur_, d_dflash_feats_, M, tap, compute_stream_);
                }
                if (L.is_recurrent) {
                    run_layer_delta_net(il, d_cur_, d_block_out_, M, save_replay_trace);
                } else {
                    run_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start, d_pos_dev_);
                }

                run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                           L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
                           d_block_out_, d_inject_);

                // Router + Top-K
                q4k::linear_forward(L.ffn_gate_inp, d_cur_, nullptr, d_router_log_, M, compute_stream_);
                q4k::moe_router_topk(d_router_log_, d_topk_ids_, d_topk_w_, nullptr,
                                     M, cfg_.n_experts, cfg_.n_experts_used, compute_stream_);

                // Shared Expert
                q4k::linear_forward(L.ffn_gate_shexp, d_cur_, d_x_q8_, d_sh_gate_, M, compute_stream_);
                q4k::linear_forward(L.ffn_up_shexp,   d_cur_, d_x_q8_, d_sh_up_,   M, compute_stream_);
                q4k::silu_mul_q8(d_sh_gate_, d_sh_up_, d_moe_inter_q8_, M * cfg_.shexp_inter, compute_stream_);
                q4k::linear_forward(L.ffn_down_shexp, d_sh_act_, d_moe_inter_q8_, d_sh_out_, M, compute_stream_);
                DeviceTensor sh_g_w = L.ffn_gate_inp_shexp;
                sh_g_w.ne1 = 1;
                q4k::linear_forward(sh_g_w, d_cur_, nullptr, d_sh_scalar_, M, compute_stream_);

                // Zero-Sync Routed MoE (abort_on_miss = true!)
                const auto& lsrc = expert_cache_.layer_src(il);
                q4k::moe_build_vram_groups_gpu(
                    d_topk_ids_, d_topk_w_,
                    expert_cache_.d_vram_slot_table(il),
                    expert_cache_.d_pool_base(), expert_cache_.slot_bytes(),
                    expert_cache_.off_up(), expert_cache_.off_down(),
                    lsrc.gate_type, lsrc.up_type, lsrc.down_type,
                    d_hit_groups_, d_n_groups_, M, cfg_.n_experts_used, compute_stream_,
                    d_any_miss_flag_, /*abort_on_miss=*/true,
                    casd_track_routing_ ? d_zero_sync_exps_ : nullptr, il);
                q4k::moe_batched_gate_up_silu_q8(d_hit_groups_, max_g, d_n_groups_, d_x_q8_, d_moe_inter_q8_,
                                                 cfg_.hidden_size, cfg_.moe_inter, compute_stream_,
                                                 lsrc.gate_type, lsrc.up_type);
                q4k::moe_batched_down_part(d_hit_groups_, max_g, d_n_groups_, d_moe_inter_q8_, d_moe_part_,
                                           cfg_.moe_inter, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_,
                                           lsrc.down_type);
                q4k::moe_reduce_shexp(d_moe_part_, d_sh_out_, d_sh_scalar_, nullptr, ~0ULL,
                                      d_block_out_, M, cfg_.hidden_size, cfg_.n_experts_used, compute_stream_);

                if (il + 1 < cfg_.n_layers_trunk && !layers_[il + 1].is_ple) {
                    pending_pc = true;
                } else {
                    q4k::hc_post_combine(d_res_hc_, d_block_out_, d_inject_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
                    pending_pc = false;
                }
            }
            if (d_h_nextn_out != nullptr) {
                CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_out, d_res_hc_, (size_t)M * cfg_.hc_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice, compute_stream_));
            }
            if (d_logits_out != nullptr) {
                float* hc_in = only_last_logits ? (d_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim) : d_res_hc_;
                int M_out = only_last_logits ? 1 : M;
                DeviceTensor empty_t;
                run_hc_mix(hc_in, hc_head_norm_, empty_t, hc_head_down_, empty_t, hc_head_up_,
                           d_cur_, nullptr, M_out);
                q4k::linear_forward(output_w_, d_cur_, d_x_q8_, d_logits_out, M_out, compute_stream_);
            }
            CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = full_trunk_graphs_.emplace(fk, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, compute_stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_any_miss_pin_, d_any_miss_flag_, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, compute_stream_));
        if (casd_track_routing_) {
            CUDA_CHECK(cudaMemcpyAsync(h_zero_sync_exps_pin_, d_zero_sync_exps_,
                                       (size_t)M * CacheAwareSpecController::EXP_PER_TOK,
                                       cudaMemcpyDeviceToHost, compute_stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        if (*h_any_miss_pin_ == 0) {
            expert_cache_.record_zero_sync_hits(
                (uint64_t)cfg_.n_layers_trunk * (uint64_t)M * (uint64_t)cfg_.n_experts_used);
            if (casd_track_routing_ && (int)casd_step_tokens_.size() == M) {
                for (int m = 0; m < M; ++m) {
                    std::memcpy(casd_actual_exps_[m],
                                h_zero_sync_exps_pin_ + (size_t)m * CacheAwareSpecController::EXP_PER_TOK,
                                CacheAwareSpecController::EXP_PER_TOK);
                    if (!casd_recording_step_) {
                        casd_.record_token_experts(casd_step_tokens_[m], casd_actual_exps_[m]);
                    }
                }
            }
            return;
        }
        // Any miss detected -> restore exact pre-step recurrent states and fall back cleanly to streaming!
        restore_recurrent_states_only();
        zero_sync_armed_ = false;
    }

    // Standard per-layer streaming path (with GPU-First Overlapping Hit-Launch!)
    q4k::hc_init_broadcast(d_embd_, d_res_hc_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
    if (profile_active_) {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        prof_.embd_ple_ms += (now_ms() - te0);
    }

    // 4. Trunk layers 0 .. 39
    cur_step_misses_ = 0;
    bool pending_post_combine = false;
    for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
        const auto& L = layers_[il];
        double ta0 = profile_active_ ? now_ms() : 0.0;

        // Optional PLE / Engram injection at layer 1 (before hc_attn_mix!)
        if (L.is_ple) {
            if (pending_post_combine) {
                q4k::hc_post_combine(d_res_hc_, d_block_out_, d_inject_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
                pending_post_combine = false;
            }
            q4k::linear_forward(L.ple_key,   d_ple_embd_, nullptr, d_ple_key_, M, compute_stream_);
            q4k::linear_forward(L.ple_value, d_ple_embd_, nullptr, d_ple_val_, M, compute_stream_);
            q4k::rmsnorm_grouped(d_ple_key_, (const float*)L.ple_norm_key.ptr, d_ple_key_,
                                 M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
            q4k::rmsnorm_grouped(d_res_hc_,  (const float*)L.ple_norm_query.ptr, d_ple_q_,
                                 M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
            q4k::ple_gate_value(d_ple_key_, d_ple_q_, d_ple_val_, d_ple_gated_,
                                M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
            q4k::rmsnorm_grouped(d_ple_gated_, (const float*)L.ple_norm_conv.ptr, d_xn_,
                                 M, cfg_.hc_count, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);
            if (save_replay_trace && d_trace_ple_normed_) {
                CUDA_CHECK(cudaMemcpyAsync(d_trace_ple_normed_, d_xn_, (size_t)M * cfg_.hc_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice, compute_stream_));
            }
            q4k::ple_dilated_conv_silu_add(
                d_xn_, d_ple_gated_, (const half*)L.ple_conv1d.ptr,
                d_ple_conv_state_, d_res_hc_,
                M, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, compute_stream_);
        }

        // v11: Static Per-Layer CUDA Graph for Attn + HC + Router (pure GPU compute, 100% shared across modes!)
        // Collapses ~23 kernel/D2D calls per layer into ONE single cudaGraphLaunch!
        bool can_graph_attn = !profile_active_
                           && (cur_moe_mode_ != MoEMode::VRAM_ONLY)
                           && (L.is_recurrent || (pos_start + M <= cfg_.indexer_budget));

        if (can_graph_attn) {
            uint32_t g1_key = (uint32_t)M
                            | ((pending_post_combine ? 1u : 0u) << 4)
                            | ((save_replay_trace    ? 1u : 0u) << 5);
            auto& gmap = attn_router_graphs_[il];
            auto it = gmap.find(g1_key);
            if (it == gmap.end()) {
                cudaGraph_t g = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal));
                run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                           L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M,
                           pending_post_combine ? d_block_out_ : nullptr,
                           pending_post_combine ? d_inject_    : nullptr);
                if (dflash_ && d_dflash_feats_) {
                    int tap = dflash_->target_tap_index(il);
                    if (tap >= 0) dflash_->capture_feature(d_cur_, d_dflash_feats_, M, tap, compute_stream_);
                }
                if (L.is_recurrent) {
                    run_layer_delta_net(il, d_cur_, d_block_out_, M, save_replay_trace);
                } else {
                    run_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start, d_pos_dev_);
                }
                run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                           L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
                           d_block_out_, d_inject_);
                q4k::linear_forward(L.ffn_gate_inp, d_cur_, nullptr, d_router_log_, M, compute_stream_);
                q4k::moe_router_topk(d_router_log_, d_topk_ids_, d_topk_w_, nullptr, M, cfg_.n_experts, cfg_.n_experts_used, compute_stream_);
                CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &g));
                CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
                CUDA_CHECK(cudaGraphDestroy(g));
                it = gmap.emplace(g1_key, exec).first;
            }
            CUDA_CHECK(cudaGraphLaunch(it->second, compute_stream_));
            pending_post_combine = false;
            run_layer_ffn_moe(il, d_cur_, d_block_out_, M, /*router_already_queued=*/true);
        } else {
            // Eager path (profiling, VRAM_ONLY, or QSA sparse context > indexer_budget)
            run_hc_mix(d_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
                       L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M,
                       pending_post_combine ? d_block_out_ : nullptr,
                       pending_post_combine ? d_inject_    : nullptr);
            pending_post_combine = false;

            if (dflash_ && d_dflash_feats_) {
                int tap = dflash_->target_tap_index(il);
                if (tap >= 0) dflash_->capture_feature(d_cur_, d_dflash_feats_, M, tap, compute_stream_);
            }

            if (L.is_recurrent) {
                run_layer_delta_net(il, d_cur_, d_block_out_, M, save_replay_trace);
            } else {
                run_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start, nullptr);
            }

            run_hc_mix(d_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
                       L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
                       d_block_out_, d_inject_);
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                prof_.attn_hc_ms += (now_ms() - ta0);
            }

            run_layer_ffn_moe(il, d_cur_, d_block_out_, M, /*router_already_queued=*/false);
        }

        // Defer MoE hc_post_combine into next layer's Attn rmsnorm_grouped_q8 (saves 38 launches + 38x 8192 FP32 passes!)
        if (il + 1 < cfg_.n_layers_trunk && !layers_[il + 1].is_ple) {
            pending_post_combine = true;
        } else {
            q4k::hc_post_combine(d_res_hc_, d_block_out_, d_inject_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
            pending_post_combine = false;
        }
    }

    // Arm Full-Trunk 1-Graph Zero-Sync whenever an entire 40-layer step hits 100% VRAM!
    zero_sync_armed_ = (cur_step_misses_ == 0 && cur_moe_mode_ != MoEMode::VRAM_ONLY);

    // Save hc-wide residual [M, 8192] for MTP draft head if requested!
    if (d_h_nextn_out != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_out, d_res_hc_, (size_t)M * cfg_.hc_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, compute_stream_));
    }

    if (d_logits_out == nullptr) {
        return; // prefill chunk that doesn't need logits!
    }

    double tl0 = profile_active_ ? now_ms() : 0.0;
    // Final output HC mixer (no separate output_norm!) + LM head (d_x_q8_ quantized inline by hc_pre_gated_q8!)
    float* hc_in = only_last_logits ? (d_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim) : d_res_hc_;
    int M_out = only_last_logits ? 1 : M;

    auto emit_lm_head = [&]() {
        DeviceTensor empty_t;
        run_hc_mix(hc_in, hc_head_norm_, empty_t, hc_head_down_, empty_t, hc_head_up_,
                   d_cur_, nullptr, M_out);
        q4k::linear_forward(output_w_, d_cur_, d_x_q8_, d_logits_out, M_out, compute_stream_);
    };
    if (!profile_active_ && d_logits_out == d_logits_) {
        uint32_t lm_key = (uint32_t)M_out | ((only_last_logits ? 1u : 0u) << 4) | ((uint32_t)M << 8);
        auto it = lm_head_graphs_.find(lm_key);
        if (it == lm_head_graphs_.end()) {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(compute_stream_, cudaStreamCaptureModeThreadLocal));
            emit_lm_head();
            CUDA_CHECK(cudaStreamEndCapture(compute_stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            it = lm_head_graphs_.emplace(lm_key, exec).first;
        }
        CUDA_CHECK(cudaGraphLaunch(it->second, compute_stream_));
    } else {
        emit_lm_head();
    }
    if (profile_active_) {
        CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        prof_.lm_head_ms += (now_ms() - tl0);
    }
}

int32_t Qwen4Model::forward_mtp_batch(const std::vector<int32_t>& tokens, int pos_start,
                                      float* d_h_nextn_io, bool compute_next_tok) {
    if (cur_moe_mode_ == MoEMode::HYBRID_AVX2) {
        CUDA_CHECK(cudaStreamSynchronize(copy_stream_));
    }
    int M = (int)tokens.size();
    int il = cfg_.n_layers_trunk; // layer 40
    const auto& L = layers_[il];

    // 1. Lookup embeddings of `tokens` [M, 2048]
    lookup_token_embeddings(tokens, h_embd_pin_);
    CUDA_CHECK(cudaMemcpyAsync(d_embd_, h_embd_pin_, (size_t)M * cfg_.hidden_size * sizeof(float),
                               cudaMemcpyHostToDevice, compute_stream_));

    // 2. h_norm = RMSNorm(h [M, 8192], nextn.hnorm [8192]) (one RMS over whole 8192!)
    //    e_norm = RMSNorm(e [M, 2048], nextn.enorm [2048])
    q4k::rmsnorm_flat(d_h_nextn_io, (const float*)L.nextn_hnorm.ptr, d_xn_, M, cfg_.hc_dim, cfg_.rms_eps, compute_stream_);
    q4k::rmsnorm_flat(d_embd_,      (const float*)L.nextn_enorm.ptr, d_cur_, M, cfg_.hidden_size, cfg_.rms_eps, compute_stream_);

    // 3. Concat [e_norm ; h_norm_s] per stream s=0..3 -> [M*4, 4096], project via eh_proj [4096 -> 2048] -> [M, 4, 2048]
    q4k::mtp_concat_eh(d_cur_, d_xn_, d_mtp_eh_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);
    q4k::linear_forward_auto(L.nextn_eh_proj, d_mtp_eh_, d_x_q8_, d_mtp_res_hc_, M * cfg_.hc_count, compute_stream_);

    // 4. Full-attention QSA block + MoE FFN block (layer 40)
    run_hc_mix(d_mtp_res_hc_, L.hc_attn_norm, L.hc_attn_down_inject, L.hc_attn_down,
               L.hc_attn_inject, L.hc_attn_up, d_cur_, d_inject_, M);
    run_layer_full_attn(il, d_cur_, d_block_out_, M, pos_start);

    run_hc_mix(d_mtp_res_hc_, L.hc_ffn_norm, L.hc_ffn_down_inject, L.hc_ffn_down,
               L.hc_ffn_inject, L.hc_ffn_up, d_cur_, d_inject_, M,
               d_block_out_, d_inject_);
    run_layer_ffn_moe(il, d_cur_, d_block_out_, M);
    q4k::hc_post_combine(d_mtp_res_hc_, d_block_out_, d_inject_, M, cfg_.hc_count, cfg_.hidden_size, compute_stream_);

    if (!compute_next_tok) return -1;

    // Update d_h_nextn_io slot 0 with last token's MTP residual for chained multi-step drafting!
    CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_io, d_mtp_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim,
                               (size_t)cfg_.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));

    // 5. MTP head HC mixer + shared output LM head + GPU argmax
    DeviceTensor empty_t;
    run_hc_mix(d_mtp_res_hc_ + (size_t)(M - 1) * cfg_.hc_dim,
               L.nextn_hc_head_norm, empty_t, L.nextn_hc_head_down, empty_t, L.nextn_hc_head_up,
               d_cur_, nullptr, 1);
    q4k::linear_forward(output_w_, d_cur_, d_x_q8_, d_logits_, 1, compute_stream_);
    q4k::argmax_f32(d_logits_, d_argmax_, 1, cfg_.vocab_size, compute_stream_);
    CUDA_CHECK(cudaMemcpyAsync(h_argmax_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    return h_argmax_[0];
}

void Qwen4Model::snapshot_recurrent_states() {
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_snap_, d_gdn_state_,
                               (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_snap_, d_gdn_conv_state_,
                               (size_t)n_recr_layers_ * 3 * 8192 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state_snap_, d_ple_conv_state_,
                               (size_t)9 * 8192 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
}

void Qwen4Model::restore_recurrent_states_only() {
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_state_, d_gdn_state_snap_,
                               (size_t)n_recr_layers_ * 32 * 128 * 128 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_state_, d_gdn_conv_state_snap_,
                               (size_t)n_recr_layers_ * 3 * 8192 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state_, d_ple_conv_state_snap_,
                               (size_t)9 * 8192 * sizeof(float),
                               cudaMemcpyDeviceToDevice, compute_stream_));
}

void Qwen4Model::restore_and_replay_recurrent_states(int n_accept) {
    // 1. Restore pre-verify snapshot (~0.25 ms GDDR6-to-GDDR6!)
    restore_recurrent_states_only();
    if (n_accept <= 0) return;

    // 2. Replay ONLY the tiny recurrent + conv1d state updates for the `n_accept` accepted tokens!
    //    (Zero matmuls, zero MoE, < 0.25 ms total across all 30 layers -> 100.000% bit-exact rollback!)
    if (cfg_.has_engram && cfg_.ple_layer >= 0 && layers_[cfg_.ple_layer].is_ple) {
        q4k::ple_dilated_conv_silu_add(
            d_trace_ple_normed_, d_ple_gated_,
            (const half*)layers_[cfg_.ple_layer].ple_conv1d.ptr,
            d_ple_conv_state_, d_xn_, // throwaway hidden output, only updating d_ple_conv_state_!
            n_accept, cfg_.hc_dim, cfg_.ple_conv_k, cfg_.ple_ngram_size, compute_stream_);
    }
    for (int il = 0; il < cfg_.n_layers_trunk; ++il) {
        if (!layers_[il].is_recurrent) continue;
        int ridx = layer_to_recr_idx_[il];
        float* ssm_state  = d_gdn_state_      + (size_t)ridx * 32 * 128 * 128;
        float* conv_state = d_gdn_conv_state_ + (size_t)ridx * 3 * 8192;
        q4k::gdn_conv1d_silu(
            d_trace_qkv_pre_ + (size_t)ridx * MAX_BATCH * 8192, 8192,
            (const float*)layers_[il].ssm_conv1d.ptr,
            conv_state, d_conv_out_, n_accept, 8192, cfg_.ssm_conv_k, compute_stream_);
        q4k::gdn_recurrent_step(
            d_trace_q_ + (size_t)ridx * MAX_BATCH * 2048,
            d_trace_k_ + (size_t)ridx * MAX_BATCH * 2048,
            d_trace_v_ + (size_t)ridx * MAX_BATCH * 8192,
            d_trace_g_ + (size_t)ridx * MAX_BATCH * 32,
            d_trace_b_ + (size_t)ridx * MAX_BATCH * 32,
            ssm_state, d_gdn_out_, n_accept, compute_stream_);
    }
}

std::vector<int32_t> Qwen4Model::generate(const std::vector<int32_t>& prompt_tokens,
                                          const GenerateOptions& opts,
                                          GenerateStats& stats) {
    stats = GenerateStats{};
    stats.prompt_tokens = (int)prompt_tokens.size();
    cur_moe_mode_   = opts.moe_mode;
    cur_lfu_thresh_ = opts.lfu_promote_thresh;
    cur_coexec_max_ = opts.coexec_cpu_max;
    reset_state();
    expert_cache_.reset_stats();
    if (cfg_.has_mtp) mtp_expert_cache_.reset_stats();

    bool saved_engram = cfg_.has_engram;
    if (!opts.use_engram) cfg_.has_engram = false;

    std::mt19937 rng(42);
    std::vector<float> h_logits;
    if (opts.temperature > 1e-5f) h_logits.resize(cfg_.vocab_size);

    auto sample_from_gpu = [&](int row_idx) -> int32_t {
        if (opts.temperature <= 1e-5f) {
            q4k::argmax_f32(d_logits_ + (size_t)row_idx * cfg_.vocab_size, d_argmax_, 1, cfg_.vocab_size, compute_stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_, d_argmax_, sizeof(int32_t), cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            return h_argmax_[0];
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_ + (size_t)row_idx * cfg_.vocab_size,
                                       (size_t)cfg_.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            return sample_logits_host(h_logits.data(), cfg_.vocab_size, opts.temperature, opts.top_k, opts.top_p, rng);
        }
    };

    // 1. PREFILL (chunked by MAX_BATCH = 8 for high weight reuse!)
    bool do_dflash = (opts.use_dflash && dflash_ != nullptr && opts.temperature <= 1e-5f);
    bool do_casd   = (do_dflash && opts.use_casd);
    bool do_mtp    = (!do_dflash && opts.use_mtp && cfg_.has_mtp && opts.temperature <= 1e-5f && opts.mtp_draft_k >= 1);
    casd_track_routing_  = do_casd;
    casd_recording_step_ = false;
    if (do_casd) {
        double slot_mb = (double)expert_cache_.slot_bytes() / (1024.0 * 1024.0);
        int tot_exp = std::max(1, expert_cache_.n_layers() * expert_cache_.n_experts());
        double pin_ratio = (double)expert_cache_.pin_slots() / (double)tot_exp;
        casd_.configure(opts.moe_mode == MoEMode::HYBRID_AVX2, slot_mb, pin_ratio);
        casd_.reset_counters();
    }
    double t_pf0 = now_ms();
    int pos = 0;
    int n_prompt = (int)prompt_tokens.size();
    while (pos < n_prompt) {
        int chunk = std::min(MAX_BATCH, n_prompt - pos);
        bool is_last = (pos + chunk == n_prompt);
        std::vector<int32_t> sub(prompt_tokens.begin() + pos, prompt_tokens.begin() + pos + chunk);
        forward_trunk(sub, pos, /*only_last_logits=*/true, /*save_replay_trace=*/false,
                      is_last ? d_logits_ : nullptr,
                      (do_mtp || is_last) ? d_h_nextn_ : nullptr);
        // Inject captured hc_mixed target features into DFlash2 sliding-window KV cache!
        if (do_dflash) {
            dflash_->inject(d_dflash_feats_, pos, chunk, compute_stream_);
        }
        // Prime MTP layer 40 KV cache on prompt pairs (tok[p+1], h_trunk[p]) at position p!
        if (do_mtp && pos + chunk > 1) {
            int p_end = std::min(pos + chunk, n_prompt - 1);
            int m_mtp = p_end - pos;
            if (m_mtp > 0) {
                std::vector<int32_t> mtp_toks(prompt_tokens.begin() + pos + 1,
                                              prompt_tokens.begin() + pos + 1 + m_mtp);
                forward_mtp_batch(mtp_toks, pos, d_h_nextn_, /*compute_next_tok=*/false);
            }
        }
        pos += chunk;
    }
    int32_t next_tok = sample_from_gpu(0);
    double t_pf1 = now_ms();
    stats.prefill_ms = t_pf1 - t_pf0;

    // Copy last token's trunk h_nextn to slot 0 if prompt chunk > 1
    int last_chunk = ((n_prompt - 1) % MAX_BATCH) + 1;
    if (do_mtp && last_chunk > 1) {
        CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_, d_h_nextn_ + (size_t)(last_chunk - 1) * cfg_.hc_dim,
                                   (size_t)cfg_.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
    }

    // 2. DECODE LOOP
    prof_.reset();
    profile_active_ = opts.profile;
    double t_dec0 = now_ms();
    std::vector<int32_t> generated;
    generated.reserve(opts.max_tokens);

    auto emit_tok = [&](int32_t t) -> bool {
        if (t == tok_.eos_id() || t == tok_.im_end_id()) return false;
        generated.push_back(t);
        if (opts.stream_stdout) {
            std::string s = tok_.decode_token(t);
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
        }
        return true;
    };

    if (!emit_tok(next_tok)) {
        stats.decode_ms = now_ms() - t_dec0;
        stats.gen_tokens = (int)generated.size();
        stats.cache_stats = expert_cache_.stats();
        cfg_.has_engram = saved_engram;
        return generated;
    }

    int draft_k = do_dflash
        ? std::min(dflash_->config().block_size - 1, std::max(1, opts.mtp_draft_k))
        : std::min(3, std::max(1, opts.mtp_draft_k));

    while ((int)generated.size() < opts.max_tokens && pos + draft_k + 2 < max_ctx_) {
        if (!do_mtp && !do_dflash) {
            std::vector<int32_t> one = {next_tok};
            forward_trunk(one, pos, /*only_last_logits=*/true, /*save_replay_trace=*/false,
                          d_logits_, nullptr);
            pos += 1;
            next_tok = sample_from_gpu(0);
            if (!emit_tok(next_tok)) break;
        } else if (do_dflash) {
            // --- DFLASH2 PARALLEL BLOCK-DIFFUSION SPECULATIVE DECODING (100% LOSSLESS) ---
            double t_step0 = do_casd ? now_ms() : 0.0;
            double td0 = profile_active_ ? now_ms() : 0.0;
            std::vector<int32_t> drafted;
            std::vector<float>   draft_confs;
            dflash_->propose(next_tok, pos, draft_k,
                             do_casd ? 0.0f : opts.dflash_min_conf,
                             output_w_, h_tok_embd_, *ti_tok_embd_,
                             d_logits_, drafted, compute_stream_,
                             do_casd ? &draft_confs : nullptr);
            if (profile_active_) prof_.dflash_ms += (now_ms() - td0);

            int cur_k = (int)drafted.size();
            if (do_casd) {
                cur_k = casd_.select_horizon(next_tok, drafted, draft_confs, expert_cache_);
                drafted.resize(cur_k);
                casd_recording_step_ = true;
                std::memset(casd_raw_ram_,   0, sizeof(casd_raw_ram_));
                std::memset(casd_marg_ram_,  0, sizeof(casd_marg_ram_));
                std::memset(casd_raw_disk_,  0, sizeof(casd_raw_disk_));
                std::memset(casd_marg_disk_, 0, sizeof(casd_marg_disk_));
            }

            std::vector<int32_t> verify_toks;
            verify_toks.reserve(cur_k + 1);
            verify_toks.push_back(next_tok);
            for (int32_t dt : drafted) verify_toks.push_back(dt);

            if (cur_k > 0) {
                snapshot_recurrent_states();
            }

            // Verify ALL (cur_k + 1) tokens in ONE parallel trunk pass!
            // When CASD selects cur_k == 0, skip snapshot/replay & multi-row LMHead!
            forward_trunk(verify_toks, pos,
                          /*only_last_logits=*/(cur_k == 0),
                          /*save_replay_trace=*/(cur_k > 0),
                          d_logits_, nullptr,
                          /*already_snapshotted=*/(cur_k > 0));
            casd_recording_step_ = false;

            int M_v = (int)verify_toks.size();
            q4k::argmax_f32(d_logits_, d_argmax_, M_v, cfg_.vocab_size, compute_stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_, d_argmax_, (size_t)M_v * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

            int n_accept = 0;
            for (int d = 0; d < cur_k; ++d) {
                if (h_argmax_[d] == verify_toks[d + 1]) n_accept++;
                else break;
            }
            stats.mtp_steps++;
            stats.mtp_drafted  += cur_k;
            stats.mtp_accepted += n_accept;

            int32_t bonus_tok = h_argmax_[n_accept];

            bool stopped = false;
            for (int d = 0; d < n_accept; ++d) {
                if ((int)generated.size() >= opts.max_tokens) { stopped = true; break; }
                if (!emit_tok(verify_toks[d + 1])) { stopped = true; break; }
            }
            if (!stopped && (int)generated.size() < opts.max_tokens) {
                if (!emit_tok(bonus_tok)) stopped = true;
            }

            double td1 = profile_active_ ? now_ms() : 0.0;
            int committed = n_accept + 1;
            if (!stopped) {
                if (committed < M_v) {
                    restore_and_replay_recurrent_states(committed);
                    tok_history_.resize(pos + committed);
                }
                // Commit ONLY the accepted tokens' target hc_mixed features into DFlash2's KV cache!
                dflash_->inject(d_dflash_feats_, pos, committed, compute_stream_);
            }
            if (profile_active_) {
                CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
                prof_.dflash_ms += (now_ms() - td1);
            }
            if (do_casd) {
                double step_ms = now_ms() - t_step0;
                int tot_u_ram = 0, tot_u_disk = 0;
                for (int m = 0; m < M_v; ++m) {
                    tot_u_ram  += casd_marg_ram_[m];
                    tot_u_disk += casd_marg_disk_[m];
                    casd_.record_token_experts(verify_toks[m], casd_actual_exps_[m]);
                }
                casd_.observe_step(cur_k, n_accept, draft_confs,
                                   casd_raw_ram_, casd_marg_ram_,
                                   casd_raw_disk_, casd_marg_disk_,
                                   step_ms, tot_u_ram, tot_u_disk);
            }
            if (stopped) break;

            pos += committed;
            next_tok = bonus_tok;
        } else {
            // --- BUILT-IN MTP SPECULATIVE DECODING ---
            // MTP takes (tok[p+1], h[p]) at RoPE position p = (pos - 1) + d to predict tok[p+2]!
            std::vector<int32_t> verify_toks;
            verify_toks.reserve(draft_k + 1);
            verify_toks.push_back(next_tok);

            int32_t cur_draft_in = next_tok;
            for (int d = 0; d < draft_k; ++d) {
                std::vector<int32_t> mtp_in = {cur_draft_in};
                int32_t d_tok = forward_mtp_batch(mtp_in, (pos - 1) + d, d_h_nextn_, /*compute_next_tok=*/true);
                verify_toks.push_back(d_tok);
                cur_draft_in = d_tok;
            }

            // Snapshot recurrent states before parallel (K+1)-token trunk verification!
            snapshot_recurrent_states();

            // Verify ALL (K+1) tokens in ONE parallel trunk pass (amortizes PCIe misses (K+1)x!)
            forward_trunk(verify_toks, pos, /*only_last_logits=*/false, /*save_replay_trace=*/true,
                          d_logits_, d_h_nextn_, /*already_snapshotted=*/true);

            // Greedy argmax for all (K+1) positions in ONE launch!
            int M_v = (int)verify_toks.size();
            q4k::argmax_f32(d_logits_, d_argmax_, M_v, cfg_.vocab_size, compute_stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_, d_argmax_, (size_t)M_v * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, compute_stream_));
            CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

            // Compare drafted tokens against exact trunk predictions!
            int n_accept = 0; // number of accepted DRAFT tokens [0..draft_k]
            for (int d = 0; d < draft_k; ++d) {
                if (h_argmax_[d] == verify_toks[d + 1]) {
                    n_accept++;
                } else {
                    break;
                }
            }
            stats.mtp_steps++;
            stats.mtp_drafted  += draft_k;
            stats.mtp_accepted += n_accept;

            // The exact trunk prediction after the last accepted token:
            int32_t bonus_tok = h_argmax_[n_accept];

            // Emit accepted draft tokens + bonus token
            bool stopped = false;
            for (int d = 0; d < n_accept; ++d) {
                if ((int)generated.size() >= opts.max_tokens) { stopped = true; break; }
                if (!emit_tok(verify_toks[d + 1])) { stopped = true; break; }
            }
            if (!stopped && (int)generated.size() < opts.max_tokens) {
                if (!emit_tok(bonus_tok)) stopped = true;
            }
            if (stopped) break;

            // Advance position by (n_accept + 1) tokens (the input next_tok + n_accept drafts)
            int committed = n_accept + 1;
            if (committed < M_v) {
                // Roll back recurrent states to exact `pos + committed` in < 0.3 ms!
                restore_and_replay_recurrent_states(committed);
                tok_history_.resize(pos + committed);
            }
            // Copy trunk h_nextn of the last committed token into slot 0 for next MTP draft!
            if (n_accept > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_h_nextn_, d_h_nextn_ + (size_t)n_accept * cfg_.hc_dim,
                                           (size_t)cfg_.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
            }
            pos += committed;
            next_tok = bonus_tok;
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    profile_active_      = false;
    casd_track_routing_  = false;
    casd_recording_step_ = false;
    if (do_casd) {
        auto ct = casd_.telemetry();
        stats.casd_k0_steps  = ct.n_k0_skips;
        stats.casd_T0_ms     = ct.T0_ms;
        stats.casd_c_ram_ms  = ct.c_ram_ms;
        stats.casd_c_disk_ms = ct.c_disk_ms;
        stats.casd_gamma     = ct.gamma;
    }
    stats.decode_ms = now_ms() - t_dec0;
    stats.gen_tokens = (int)generated.size();
    stats.cache_stats = expert_cache_.stats();
    stats.profile = prof_;
    cfg_.has_engram = saved_engram;
    return generated;
}

bool Qwen4Model::enable_vram_only_mode(const std::string& profile_path, bool force_recalibrate) {
    bool loaded_trunk = false;
    std::string mtp_path = profile_path.empty() ? "" : (profile_path + ".mtp");

    if (!force_recalibrate && !profile_path.empty()) {
        loaded_trunk = expert_cache_.load_freq_profile(profile_path);
        if (cfg_.has_mtp && loaded_trunk) (void)mtp_expert_cache_.load_freq_profile(mtp_path);
        if (loaded_trunk) {
            std::printf("[vram-only] Loaded expert frequency profile from %s\n", profile_path.c_str());
        }
    }

    if (!loaded_trunk) {
        // Check if we already have rich frequency stats from prior runs (>= 50k lookups)
        uint64_t total_f = 0;
        for (uint32_t v : expert_cache_.frequencies()) total_f += v;

        if (total_f < 50000 || force_recalibrate) {
            std::printf("[vram-only] Calibrating top English + Code experts (1-time pass, fast!)...\n");
            std::fflush(stdout);
            expert_cache_.reset_frequencies();
            if (cfg_.has_mtp) mtp_expert_cache_.reset_frequencies();

            // Diverse English + C++ + Python + Systems + Math calibration prompts
            const std::vector<std::string> calib_texts = {
                "The quick brown fox jumps over the lazy dog. In computer science, Mixture-of-Experts models route each token to a sparse subset of feed-forward networks, drastically reducing FLOPs per token while maintaining high parameter capacity. Modern architectures combine linear attention like Gated DeltaNet with periodic sparse full-attention layers.",
                "```cpp\n#include <atomic>\n#include <vector>\n#include <memory>\ntemplate <typename T, size_t N>\nclass RingBuffer {\n    alignas(64) std::atomic<size_t> head_{0};\n    alignas(64) std::atomic<size_t> tail_{0};\n    T buf_[N];\npublic:\n    bool push(const T& item) {\n        size_t h = head_.load(std::memory_order_relaxed);\n        size_t next = (h + 1) & (N - 1);\n        if (next == tail_.load(std::memory_order_acquire)) return false;\n        buf_[h] = item;\n        head_.store(next, std::memory_order_release);\n        return true;\n    }\n};\n```",
                "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)\n# Time complexity: O(n log n) average, O(n^2) worst case.",
                "To solve the differential equation dy/dx + 2y = e^(-x), we multiply by the integrating factor mu(x) = e^(2x), yielding d/dx(e^(2x) y) = e^x. Integrating both sides gives e^(2x) y = e^x + C, so y(x) = e^(-x) + C e^(-2x). Explain clearly step by step how this generalizes to linear ODEs."
            };

            MoEMode saved_mode = cur_moe_mode_;
            cur_moe_mode_ = MoEMode::HYBRID_AVX2;
            cur_lfu_thresh_ = 2;

            for (const auto& txt : calib_texts) {
                reset_state();
                auto ids = tok_.encode(txt, true);
                int pos = 0;
                while (pos < (int)ids.size()) {
                    int chunk = std::min(MAX_BATCH, (int)ids.size() - pos);
                    std::vector<int32_t> sub(ids.begin() + pos, ids.begin() + pos + chunk);
                    forward_trunk(sub, pos, true, false, nullptr, cfg_.has_mtp ? d_h_nextn_ : nullptr);
                    if (cfg_.has_mtp && pos + chunk > 1) {
                        int p_end = std::min(pos + chunk, (int)ids.size() - 1);
                        int m_mtp = p_end - pos;
                        if (m_mtp > 0) {
                            std::vector<int32_t> mt(ids.begin() + pos + 1, ids.begin() + pos + 1 + m_mtp);
                            forward_mtp_batch(mt, pos, d_h_nextn_, false);
                        }
                    }
                    pos += chunk;
                }
            }
            cur_moe_mode_ = saved_mode;
            if (!profile_path.empty()) {
                expert_cache_.save_freq_profile(profile_path);
                if (cfg_.has_mtp) mtp_expert_cache_.save_freq_profile(mtp_path);
                std::printf("[vram-only] Saved calibration profile to %s\n", profile_path.c_str());
            }
        }
    }

    if (!expert_cache_.pin_top_experts_to_vram()) return false;
    if (cfg_.has_mtp) {
        if (!mtp_expert_cache_.pin_top_experts_to_vram()) return false;
    }
    return true;
}
