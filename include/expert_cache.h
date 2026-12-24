#pragma once
#include "gguf.h"
#include "kernels.cuh"
#include <vector>
#include <cstdint>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <cuda_runtime.h>

struct LayerExpertSource {
    const GGUFTensorInfo* gate_ti = nullptr;
    const GGUFTensorInfo* up_ti   = nullptr;
    const GGUFTensorInfo* down_ti = nullptr;
    GGMLType gate_type = GGML_TYPE_IQ4_XS;
    GGMLType up_type   = GGML_TYPE_IQ4_XS;
    GGMLType down_type = GGML_TYPE_Q4_K;
    size_t   gate_exp_bytes = 0;
    size_t   up_exp_bytes   = 0;
    size_t   down_exp_bytes = 0;
    size_t   total_exp_bytes = 0;
};

struct ExpertCacheStats {
    uint64_t total_lookups = 0;
    uint64_t gpu_hits = 0;
    uint64_t gpu_misses = 0;          // task-level misses
    uint64_t cpu_avx2_evals = 0;      // unique experts computed in-place on CPU AVX2!
    uint64_t unique_pcie_fetches = 0; // deduplicated expert PCIe transfers
    uint64_t ram_hits = 0;
    uint64_t disk_reads = 0;
    uint64_t pcie_bytes = 0;

    void reset() { *this = ExpertCacheStats{}; }
    double hit_rate() const {
        return total_lookups ? (100.0 * (double)gpu_hits / (double)total_lookups) : 0.0;
    }
};

// 3-Tier Adaptive MoE Expert Cache:
//   Tier 1: GPU GDDR6 Dynamic LRU Cache (448 GB/s, auto-sized to fill free RTX 2070 VRAM)
//   Tier 2: Host RAM Contiguous LRU Pool (auto-sized to available RAM, prevents 9P disk stall)
//   Tier 3: GGUF mmap/pread Cold Tail (0 extra RAM)
// Plus Double-Buffered Pinned Staging + Dedicated Async H2D Copy Stream!
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    bool init(const GGUFFile& gguf,
              const std::vector<LayerExpertSource>& layer_srcs,
              int n_experts_per_layer,
              size_t vram_budget_bytes,
              size_t ram_budget_bytes,
              int n_workers = 8);

    void reset_stats() { stats_.reset(); }
    const ExpertCacheStats& stats() const { return stats_; }

    int gpu_slots() const { return n_gpu_slots_; }
    int pin_slots() const { return n_pin_slots_; }
    int ram_slots() const { return n_ram_slots_; }
    int n_layers()  const { return n_layers_; }
    int n_experts() const { return n_experts_; }
    size_t slot_bytes() const { return slot_bytes_; }

    // O(1) live tier residency queries (used by Cache-Aware Speculative Decoding)
    bool is_in_vram(int layer, int exp) const {
        int key = layer * n_experts_ + exp;
        return key >= 0 && key < (int)gpu_slot_of_.size() && gpu_slot_of_[key] >= 0;
    }
    bool is_in_ram_or_pin(int layer, int exp) const {
        int key = layer * n_experts_ + exp;
        if (key < 0) return false;
        if (n_pin_slots_ > 0 && key < (int)pin_slot_of_.size() && pin_slot_of_[key] >= 0) return true;
        if (n_ram_slots_ > 0 && key < (int)ram_slot_of_.size() && ram_slot_of_[key] >= 0) return true;
        return false;
    }

    // Clear Tier-1 GPU VRAM cache & LFU counters while preserving Tier-1.5/Tier-2 host RAM pools
    // (enables strictly controlled, identical-starting-state benchmark comparisons across policies).
    void reset_vram_cache();

    // Pre-warm Tier 1 GPU slots with an even round-robin across layers (or specific hot list)
    // Optional: call after init so first token doesn't start completely cold.
    void prewarm_gpu(int max_slots_to_warm = 0);

    // Split (M x K) routed experts for `layer` into GPU hits and deduplicated PCIe misses,
    // allocate/evict GPU LRU slots for misses, start async H2D transfers on `copy_stream`,
    // and return ready-to-launch ExpertTask arrays for BOTH hits (ready NOW on compute_stream)
    // and misses (ready after `dma_event` completes on copy_stream)!
    struct PendingFetch {
        int  exp;
        int  gpu_slot;
        bool is_hot; // true -> eligible for Tier-1.5 pinned cache; false -> cold scratch bypass!
    };

    struct CpuExpertGroup {
        int     exp;
        int32_t n_toks;
        int32_t tok_idx[8];
        float   weight[8];
        uint8_t slot_k[8];
        int     promote_gpu_slot; // >= 0 if LFU-promoted to GPU asynchronously!
    };

    struct ResolvedBatch {
        std::vector<ExpertGroupTask> hit_groups;
        std::vector<ExpertGroupTask> miss_groups;   // used in streaming PCIe mode
        std::vector<PendingFetch>    fetches;       // used in streaming PCIe mode
        std::vector<CpuExpertGroup>  cpu_groups;    // used in Hybrid AVX2 CPU-miss mode!
        std::vector<SlotTableUpdate> slot_updates;  // stream-ordered GPU slot table updates
        uint64_t gpu_slot_mask = ~0ULL;             // bit (m*8 + k) == 1 if GPU computes slot (m, k)
        int layer = 0;
    };

    // Streaming PCIe mode (Aging-LFU Hot Cache + Cold Scratch Bypass + Optional Dual-Pipe CPU Co-Exec!)
    // coexec_cpu_max: 0 = pure PCIe, >0 = up to N cold 1-tok misses on CPU, <0 = adaptive balanced offload!
    // skip_hit_groups: true when GPU-first overlapping hit launch already built/launched hit_groups on GPU!
    void plan_batch(
        int layer,
        const int32_t* h_topk_ids,
        const float*   h_topk_weights,
        int M, int K,
        ResolvedBatch& out,
        int coexec_cpu_max = 0,
        bool skip_hit_groups = false);

    // Re-add execute_prefetch declaration alongside split zero-bubble co-execution
    void execute_prefetch(
        const ResolvedBatch& batch,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event);

    // Zero-Bubble Split Co-Execution:
    //   1) start_prefetch_and_coexec_p1() fires Tier-1.5 DMAs, dispatches worker wave (DMA stage + CPU P1),
    //      and RETURNS THE INSTANT dma_done_event is recorded (~0.08 ms!) so GPU can launch miss_groups IMMEDIATELY!
    //   2) finish_coexec_p2() joins Wave 1, quantizes intermediates, and runs CPU P2 (down_proj) in parallel with GPU!
    void start_prefetch_and_coexec_p1(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,
        int K_dim, int inter_dim,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event);

    void finish_coexec_p2(
        const ResolvedBatch& batch,
        int inter_dim, int D_dim,
        float* h_cpu_out);

    void execute_prefetch_and_coexec(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,
        int K_dim, int inter_dim, int D_dim,
        float* h_cpu_out,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event);

    // Hybrid Lossless Mode: GPU computes Shared + Hit Experts while Ryzen 2700X AVX2
    // computes ALL missed experts directly in RAM (sending only 8 KB/tok over PCIe!)
    // and LFU-promotes truly hot experts asynchronously on copy_stream!
    void plan_batch_hybrid(
        int layer,
        const int32_t* h_topk_ids,
        const float*   h_topk_weights,
        int M, int K,
        uint32_t lfu_promote_thresh,
        ResolvedBatch& out);

    void execute_cpu_misses_avx2(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,   // [M, K/32]
        int K_dim, int inter_dim, int D_dim,
        float* h_cpu_out,           // [M, D_dim] zeroed & filled!
        cudaStream_t copy_stream);  // optional background LFU promotion

    // All-in-VRAM Pruned Mode: pin top-K experts/layer permanently in GDDR6
    // and upload GPU mask + slot table for ZERO-SYNC 100% GPU execution!
    bool pin_top_experts_to_vram(const std::vector<uint32_t>* custom_freq = nullptr);
    bool is_vram_only() const { return vram_only_mode_; }
    const uint8_t* d_vram_mask(int layer) const {
        return d_vram_mask_ ? (d_vram_mask_ + (size_t)layer * n_experts_) : nullptr;
    }
    const int32_t* d_vram_slot_table(int layer) const {
        return d_vram_slot_table_ ? (d_vram_slot_table_ + (size_t)layer * n_experts_) : nullptr;
    }
    // Stream-ordered sparse GPU slot-table mirror updates (0 overhead when empty!)
    void flush_slot_updates(const std::vector<SlotTableUpdate>& updates, cudaStream_t stream);
    // Sync entire gpu_slot_of_ -> d_vram_slot_table_ when dirty (e.g., after hybrid async promotions)
    bool is_gpu_slot_table_dirty() const { return gpu_slot_table_dirty_; }
    void sync_gpu_slot_table_if_dirty(cudaStream_t stream);
    void record_zero_sync_hits(uint64_t n_hits) {
        stats_.total_lookups += n_hits;
        stats_.gpu_hits      += n_hits;
    }
    const uint8_t* d_pool_base() const { return d_pool_; }
    size_t off_up() const { return off_up_; }
    size_t off_down() const { return off_down_; }
    const LayerExpertSource& layer_src(int layer) const { return srcs_[layer]; }

    // Frequency profile persistence (for English/Code calibration!)
    const std::vector<uint32_t>& frequencies() const { return freq_; }
    void reset_frequencies() { std::fill(freq_.begin(), freq_.end(), 0u); }
    bool save_freq_profile(const std::string& path) const;
    bool load_freq_profile(const std::string& path);

private:
    const GGUFFile* gguf_ = nullptr;
    std::vector<LayerExpertSource> srcs_;
    int n_layers_ = 0;
    int n_experts_ = 256;
    size_t slot_bytes_ = 0;
    size_t off_up_ = 0;
    size_t off_down_ = 0;

    // Tier 1: GPU GDDR6 Aging-LFU Hot Cache + Non-Polluting Cold Scratch Slots!
    uint8_t* d_pool_ = nullptr;
    int n_gpu_slots_ = 0;
    int n_hot_slots_ = 0;                // [0 .. n_hot_slots_-1] = LFU-protected hot cache
    int n_scratch_slots_ = 0;            // [n_hot_slots_ .. n_gpu_slots_-1] = cold bypass scratch
    uint64_t freq_age_counter_ = 0;      // triggers periodic >>1 frequency aging for topic shifts
    std::vector<int32_t> gpu_slot_of_;   // [n_layers * n_experts] -> slot or -1
    std::vector<int32_t> gpu_key_of_;    // [n_hot_slots_] -> (l * n_experts + e) or -1
    std::vector<int32_t> gpu_prev_;
    std::vector<int32_t> gpu_next_;
    std::vector<uint64_t> gpu_epoch_;    // prevents evicting active layer's experts!
    int32_t gpu_lru_head_ = -1;          // MRU
    int32_t gpu_lru_tail_ = -1;          // LRU
    uint64_t cur_epoch_ = 1;

    // Tier 1.5: Pinned Host RAM Zero-Copy DMA LRU pool (~512 MiB -> 12.05 GB/s PCIe 3.0, zero CPU memcpy!)
    uint8_t* h_pin_pool_ = nullptr;
    int n_pin_slots_ = 0;
    std::vector<int32_t> pin_slot_of_;
    std::vector<int32_t> pin_key_of_;
    std::vector<int32_t> pin_prev_;
    std::vector<int32_t> pin_next_;
    int32_t pin_lru_head_ = -1;
    int32_t pin_lru_tail_ = -1;

    // Tier 2: Host RAM LRU pool (pre-packed contiguous slabs!)
    uint8_t* h_ram_pool_ = nullptr;
    int n_ram_slots_ = 0;
    std::vector<int32_t> ram_slot_of_;
    std::vector<int32_t> ram_key_of_;
    std::vector<int32_t> ram_prev_;
    std::vector<int32_t> ram_next_;
    int32_t ram_lru_head_ = -1;
    int32_t ram_lru_tail_ = -1;

    // Pinned host DMA staging ring (up to MAX_STAGE_SLOTS per layer batch, double-buffered!)
    static constexpr int MAX_STAGE_SLOTS = 64;
    uint8_t* h_stage_ = nullptr;
    int stage_ring_cursor_ = 0;
    int stage_in_flight_ = 0; // tracks async copy_stream uses since last sync!

    // Persistent 8-thread pool for parallel RAM->pinned staging & parallel 9P preads
    std::vector<std::thread> workers_;
    std::mutex               pool_mtx_;
    std::condition_variable  pool_cv_;
    std::condition_variable  pool_done_cv_;
    std::function<void(int)> pool_fn_;
    int                      pool_n_tasks_ = 0;
    int                      pool_next_idx_ = 0;
    int                      pool_remaining_ = 0;
    uint64_t                 pool_gen_ = 0;
    bool                     pool_stop_ = false;
    std::mutex               ram_lru_mtx_;
    std::mutex               dma_submit_mtx_;

    // Persistent scratch for zero-bubble split co-execution & batched hybrid AVX2
    struct StageCopyJob { int fetch_idx; uint8_t* dst_pinned; };
    StageCopyJob             coexec_jobs_[64];
    int                      coexec_n_jobs_ = 0;
    const uint8_t*           coexec_cg_ptrs_[64];
    std::vector<float>       coexec_inter_f32_;
    std::vector<block_q8_1>  coexec_inter_q8_;
    bool                     coexec_wave1_active_ = false;
    std::mutex               dma_ready_mtx_;
    std::condition_variable  dma_ready_cv_;
    bool                     dma_ready_flag_ = false;

    // LFU frequency counters + Live GPU slot-table mirror (40 KB VRAM, always synced!)
    std::vector<uint32_t> freq_;            // [n_layers * n_experts]
    bool     vram_only_mode_    = false;
    uint8_t* d_vram_mask_       = nullptr;  // [n_layers * n_experts]
    int32_t* d_vram_slot_table_ = nullptr;  // [n_layers * n_experts]
    static constexpr int MAX_SLOT_UPDATES = 256;
    SlotTableUpdate* h_slot_upd_pin_ = nullptr;
    SlotTableUpdate* d_slot_upd_     = nullptr;
    bool     gpu_slot_table_dirty_   = false;

    ExpertCacheStats stats_;

    const uint8_t* get_or_load_ram_expert(int layer, int exp, uint8_t* fallback_buf);

    void start_workers(int n_threads);
    void stop_workers();
    void parallel_for_async(int n_tasks, const std::function<void(int)>& fn);
    void wait_workers();
    void parallel_for(int n_tasks, const std::function<void(int)>& fn);
    void lru_touch(std::vector<int32_t>& prev, std::vector<int32_t>& next,
                   int32_t& head, int32_t& tail, int32_t slot);
    int32_t pick_gpu_victim();
    int32_t pick_pin_victim();
    int32_t pick_ram_victim();
    void load_expert_to_buf(int layer, int exp, uint8_t* dst);
    ExpertGroupTask make_group_template(int layer, int gpu_slot) const;
};
