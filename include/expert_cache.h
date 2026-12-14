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
    uint64_t gpu_misses = 0;        // task-level misses
    uint64_t unique_pcie_fetches = 0; // deduplicated expert transfers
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
              size_t ram_budget_bytes);

    void reset_stats() { stats_.reset(); }
    const ExpertCacheStats& stats() const { return stats_; }

    int gpu_slots() const { return n_gpu_slots_; }
    int ram_slots() const { return n_ram_slots_; }
    size_t slot_bytes() const { return slot_bytes_; }

    // Pre-warm Tier 1 GPU slots with an even round-robin across layers (or specific hot list)
    // Optional: call after init so first token doesn't start completely cold.
    void prewarm_gpu(int max_slots_to_warm = 0);

    // Split (M x K) routed experts for `layer` into GPU hits and deduplicated PCIe misses,
    // allocate/evict GPU LRU slots for misses, start async H2D transfers on `copy_stream`,
    // and return ready-to-launch ExpertTask arrays for BOTH hits (ready NOW on compute_stream)
    // and misses (ready after `dma_event` completes on copy_stream)!
    struct PendingFetch {
        int exp;
        int gpu_slot;
    };

    struct ResolvedBatch {
        std::vector<ExpertGroupTask> hit_groups;
        std::vector<ExpertGroupTask> miss_groups;
        std::vector<PendingFetch>    fetches;
        int layer = 0;
    };

    // Phase 1 (< 2 us CPU): identify GPU hits and allocate LRU slots for unique misses,
    // grouping tokens that share the same expert so weights are read ONCE from GDDR6!
    void plan_batch(
        int layer,
        const int32_t* h_topk_ids,     // [M * K]
        const float*   h_topk_weights, // [M * K]
        int M, int K,
        ResolvedBatch& out);

    // Phase 2 (overlapped with GPU compute!): copy unique misses from Tier-2 RAM / mmap
    // into pinned staging buffer and fire async H2D PCIe 3.0 DMA on copy_stream!
    void execute_prefetch(
        const ResolvedBatch& batch,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event);

private:
    const GGUFFile* gguf_ = nullptr;
    std::vector<LayerExpertSource> srcs_;
    int n_layers_ = 0;
    int n_experts_ = 256;
    size_t slot_bytes_ = 0;
    size_t off_up_ = 0;
    size_t off_down_ = 0;

    // Tier 1: GPU GDDR6 LRU pool
    uint8_t* d_pool_ = nullptr;
    int n_gpu_slots_ = 0;
    std::vector<int32_t> gpu_slot_of_;   // [n_layers * n_experts] -> slot or -1
    std::vector<int32_t> gpu_key_of_;    // [n_gpu_slots] -> (l * n_experts + e) or -1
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

    ExpertCacheStats stats_;

    void start_workers(int n_threads);
    void stop_workers();
    void parallel_for(int n_tasks, const std::function<void(int)>& fn);
    void lru_touch(std::vector<int32_t>& prev, std::vector<int32_t>& next,
                   int32_t& head, int32_t& tail, int32_t slot);
    int32_t pick_gpu_victim();
    int32_t pick_pin_victim();
    int32_t pick_ram_victim();
    void load_expert_to_buf(int layer, int exp, uint8_t* dst);
    ExpertGroupTask make_group_template(int layer, int gpu_slot) const;
};
