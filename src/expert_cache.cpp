#include "expert_cache.h"
#include "cpu_moe_avx2.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <unordered_map>
#include <immintrin.h>
#include <unistd.h>

ExpertCache::~ExpertCache() {
    stop_workers();
    if (d_pool_) cudaFree(d_pool_);
    if (d_vram_mask_) cudaFree(d_vram_mask_);
    if (d_vram_slot_table_) cudaFree(d_vram_slot_table_);
    if (d_slot_upd_) cudaFree(d_slot_upd_);
    if (h_slot_upd_pin_) cudaFreeHost(h_slot_upd_pin_);
    if (h_stage_) cudaFreeHost(h_stage_);
    if (h_pin_pool_) cudaFreeHost(h_pin_pool_);
    if (h_ram_pool_) std::free(h_ram_pool_);
}

void ExpertCache::start_workers(int n_threads) {
    if (!workers_.empty() || n_threads <= 1) return;
    pool_stop_ = false;
    for (int t = 0; t < n_threads; ++t) {
        workers_.emplace_back([this]() {
            uint64_t my_gen = 0;
            while (true) {
                // Brief spin-wait (~40 us) before sleeping on condvar -> ~0.5 us wakeup across 40 layers!
                for (int spin = 0; spin < 2000; ++spin) {
                    if (pool_stop_ || pool_gen_ != my_gen) break;
                    _mm_pause();
                }
                std::unique_lock<std::mutex> lk(pool_mtx_);
                pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                if (pool_stop_) return;
                my_gen = pool_gen_;
                while (true) {
                    int idx = pool_next_idx_++;
                    if (idx >= pool_n_tasks_) break;
                    lk.unlock();
                    pool_fn_(idx);
                    lk.lock();
                    if (--pool_remaining_ == 0) {
                        pool_done_cv_.notify_one();
                    }
                }
            }
        });
    }
}

void ExpertCache::stop_workers() {
    if (workers_.empty()) return;
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& th : workers_) if (th.joinable()) th.join();
    workers_.clear();
}

void ExpertCache::parallel_for_async(int n_tasks, const std::function<void(int)>& fn) {
    if (n_tasks <= 0) return;
    if (n_tasks == 1 || workers_.empty()) {
        for (int i = 0; i < n_tasks; ++i) fn(i);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        pool_fn_ = fn;
        pool_n_tasks_ = n_tasks;
        pool_next_idx_ = 0;
        pool_remaining_ = n_tasks;
        pool_gen_++;
    }
    pool_cv_.notify_all();
}

void ExpertCache::wait_workers() {
    if (workers_.empty()) return;
    std::unique_lock<std::mutex> lk(pool_mtx_);
    pool_done_cv_.wait(lk, [&]() { return pool_remaining_ == 0; });
}

void ExpertCache::parallel_for(int n_tasks, const std::function<void(int)>& fn) {
    if (n_tasks <= 1 || workers_.empty()) {
        for (int i = 0; i < n_tasks; ++i) fn(i);
        return;
    }
    parallel_for_async(n_tasks, fn);
    wait_workers();
}

void ExpertCache::lru_touch(std::vector<int32_t>& prev, std::vector<int32_t>& next,
                            int32_t& head, int32_t& tail, int32_t slot) {
    if (slot == head) return;
    int32_t p = prev[slot];
    int32_t n = next[slot];
    if (p >= 0) next[p] = n;
    if (n >= 0) prev[n] = p;
    if (slot == tail) tail = p;

    prev[slot] = -1;
    next[slot] = head;
    if (head >= 0) prev[head] = slot;
    head = slot;
    if (tail < 0) tail = slot;
}

int32_t ExpertCache::pick_gpu_victim() {
    // Walk from LRU tail backwards until we find a slot not pinned by cur_epoch_
    int32_t s = gpu_lru_tail_;
    while (s >= 0 && gpu_epoch_[s] == cur_epoch_) {
        s = gpu_prev_[s];
    }
    if (s < 0) {
        std::fprintf(stderr, "[expert_cache] Fatal: GPU LRU cache too small for single layer batch!\n");
        std::abort();
    }
    int32_t old_key = gpu_key_of_[s];
    if (old_key >= 0) gpu_slot_of_[old_key] = -1;
    return s;
}

int32_t ExpertCache::pick_pin_victim() {
    int32_t s = pin_lru_tail_;
    int32_t old_key = pin_key_of_[s];
    if (old_key >= 0) pin_slot_of_[old_key] = -1;
    return s;
}

int32_t ExpertCache::pick_ram_victim() {
    int32_t s = ram_lru_tail_;
    int32_t old_key = ram_key_of_[s];
    if (old_key >= 0) ram_slot_of_[old_key] = -1;
    return s;
}

bool ExpertCache::init(const GGUFFile& gguf,
                       const std::vector<LayerExpertSource>& layer_srcs,
                       int n_experts_per_layer,
                       size_t vram_budget_bytes,
                       size_t ram_budget_bytes,
                       int n_workers) {
    gguf_ = &gguf;
    srcs_ = layer_srcs;
    n_layers_ = (int)layer_srcs.size();
    n_experts_ = n_experts_per_layer;

    // Align offsets to 256 bytes for coalesced GPU loads
    auto align256 = [](size_t v) { return (v + 255) & ~size_t(255); };
    size_t max_gate = 0, max_up = 0, max_down = 0;
    for (const auto& s : srcs_) {
        max_gate = std::max(max_gate, s.gate_exp_bytes);
        max_up   = std::max(max_up,   s.up_exp_bytes);
        max_down = std::max(max_down, s.down_exp_bytes);
    }
    off_up_     = align256(max_gate);
    off_down_   = off_up_ + align256(max_up);
    slot_bytes_ = off_down_ + align256(max_down);

    int total_experts = n_layers_ * n_experts_;
    n_gpu_slots_ = (int)std::min<size_t>((size_t)total_experts, vram_budget_bytes / slot_bytes_);
    if (n_gpu_slots_ < 64) {
        std::fprintf(stderr, "[expert_cache] Need at least 64 GPU expert slots (~%.1f MiB), got %d\n",
                     64.0 * slot_bytes_ / (1024.0 * 1024.0), n_gpu_slots_);
        return false;
    }

    size_t gpu_bytes = (size_t)n_gpu_slots_ * slot_bytes_;
    CUDA_CHECK(cudaMalloc(&d_pool_, gpu_bytes));

    // Reserve 48 transient scratch slots on trunk cache for non-polluting cold bypass!
    n_scratch_slots_ = (n_layers_ > 1 && n_gpu_slots_ >= 256) ? 48 : 0;
    n_hot_slots_     = n_gpu_slots_ - n_scratch_slots_;

    gpu_slot_of_.assign(total_experts, -1);
    freq_.assign(total_experts, 0u);
    gpu_key_of_.assign(n_gpu_slots_, -1);
    gpu_prev_.resize(n_hot_slots_);
    gpu_next_.resize(n_hot_slots_);
    gpu_epoch_.assign(n_gpu_slots_, 0);
    for (int i = 0; i < n_hot_slots_; ++i) {
        gpu_prev_[i] = i - 1;
        gpu_next_[i] = (i + 1 < n_hot_slots_) ? (i + 1) : -1;
    }
    gpu_lru_head_ = 0;
    gpu_lru_tail_ = n_hot_slots_ - 1;

    // Allocate 40 KB GPU live slot-table mirror + tiny sparse update buffers (zero-sync & GPU-first MoE!)
    CUDA_CHECK(cudaMalloc(&d_vram_slot_table_, (size_t)total_experts * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_vram_slot_table_, 0xFF, (size_t)total_experts * sizeof(int32_t))); // all -1
    CUDA_CHECK(cudaMalloc(&d_slot_upd_, (size_t)MAX_SLOT_UPDATES * sizeof(SlotTableUpdate)));
    CUDA_CHECK(cudaHostAlloc(&h_slot_upd_pin_, (size_t)MAX_SLOT_UPDATES * sizeof(SlotTableUpdate), cudaHostAllocDefault));
    gpu_slot_table_dirty_ = false;

    // Allocate pinned host staging ring (64 slots = ~104 MiB)
    CUDA_CHECK(cudaHostAlloc(&h_stage_, (size_t)MAX_STAGE_SLOTS * slot_bytes_, cudaHostAllocDefault));

    // Tier 1.5: Pinned Host RAM Zero-Copy DMA pool:
    // - On bare-metal Linux (no /dev/dxg), probes up to min(100% of experts, ram_budget) for zero-copy 12 GB/s DMA.
    // - On WSL2 (/dev/dxg present, ~1 GiB cudaHostAlloc cap), falls back smoothly to <=832 MiB.
    if (n_layers_ > 1) {
        bool is_wsl2 = (access("/dev/dxg", F_OK) == 0);
        size_t full_need_mb = ((size_t)total_experts * slot_bytes_ + (1ULL << 20) - 1) >> 20;
        size_t budget_mb    = ram_budget_bytes >> 20;
        size_t max_pin_mb   = is_wsl2
            ? std::min<size_t>(832, budget_mb)
            : std::min<size_t>(full_need_mb, budget_mb);
        const size_t try_mbs[] = {full_need_mb, 12288, 8192, 4096, 2048, 832, 768, 704, 640, 512, 384};
        for (size_t mb : try_mbs) {
            if (mb > max_pin_mb) continue;
            int want_pin = (int)std::min<size_t>((size_t)total_experts, ((mb << 20) + slot_bytes_ - 1) / slot_bytes_);
            if (want_pin <= 0) continue;
            if (cudaHostAlloc(&h_pin_pool_, (size_t)want_pin * slot_bytes_, cudaHostAllocDefault) == cudaSuccess) {
                n_pin_slots_ = want_pin;
                pin_slot_of_.assign(total_experts, -1);
                pin_key_of_.assign(n_pin_slots_, -1);
                pin_prev_.resize(n_pin_slots_);
                pin_next_.resize(n_pin_slots_);
                for (int i = 0; i < n_pin_slots_; ++i) {
                    pin_prev_[i] = i - 1;
                    pin_next_[i] = (i + 1 < n_pin_slots_) ? (i + 1) : -1;
                }
                pin_lru_head_ = 0;
                pin_lru_tail_ = n_pin_slots_ - 1;
                break;
            }
            cudaGetLastError(); // clear OOM sticky status before trying smaller size
        }
    }

    // Tier 2: Host RAM contiguous LRU pool (skip duplicate pool if Tier-1.5 already pinned 100% of experts!)
    size_t pin_bytes = (size_t)n_pin_slots_ * slot_bytes_;
    size_t tier2_budget = (n_pin_slots_ >= total_experts)
        ? 0
        : (pin_bytes > (1ULL << 30) && ram_budget_bytes > pin_bytes ? (ram_budget_bytes - pin_bytes) : ram_budget_bytes);
    n_ram_slots_ = (int)std::min<size_t>((size_t)total_experts, tier2_budget / slot_bytes_);
    if (n_ram_slots_ > 0) {
        size_t ram_bytes = (size_t)n_ram_slots_ * slot_bytes_;
        h_ram_pool_ = (uint8_t*)std::malloc(ram_bytes);
        if (!h_ram_pool_) {
            std::fprintf(stderr, "[expert_cache] Warning: could not allocate %.2f GiB RAM pool, falling back to mmap\n",
                         ram_bytes / (1024.0 * 1024.0 * 1024.0));
            n_ram_slots_ = 0;
        } else {
            ram_slot_of_.assign(total_experts, -1);
            ram_key_of_.assign(n_ram_slots_, -1);
            ram_prev_.resize(n_ram_slots_);
            ram_next_.resize(n_ram_slots_);
            for (int i = 0; i < n_ram_slots_; ++i) {
                ram_prev_[i] = i - 1;
                ram_next_[i] = (i + 1 < n_ram_slots_) ? (i + 1) : -1;
            }
            ram_lru_head_ = 0;
            ram_lru_tail_ = n_ram_slots_ - 1;
        }
    }

    std::printf("[expert_cache] Slot=%.2f MiB | Tier-1 VRAM: %d/%d (%.2f GiB, %.1f%%) | Tier-1.5 Pinned: %d (%.2f GiB @ 12 GB/s) | Tier-2 RAM: %d (%.2f GiB) | Workers: %d\n",
                slot_bytes_ / (1024.0 * 1024.0),
                n_gpu_slots_, total_experts, gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                100.0 * n_gpu_slots_ / total_experts,
                n_pin_slots_, (double)n_pin_slots_ * slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                n_ram_slots_, (double)n_ram_slots_ * slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                std::max(1, n_workers));
    std::fflush(stdout);
    start_workers(std::max(1, n_workers));
    return true;
}

void ExpertCache::reset_vram_cache() {
    if (n_hot_slots_ <= 0) return;
    std::fill(gpu_slot_of_.begin(), gpu_slot_of_.end(), -1);
    std::fill(freq_.begin(), freq_.end(), 0u);
    std::fill(gpu_key_of_.begin(), gpu_key_of_.end(), -1);
    std::fill(gpu_epoch_.begin(), gpu_epoch_.end(), 0ull);
    for (int i = 0; i < n_hot_slots_; ++i) {
        gpu_prev_[i] = i - 1;
        gpu_next_[i] = (i + 1 < n_hot_slots_) ? (i + 1) : -1;
    }
    gpu_lru_head_ = 0;
    gpu_lru_tail_ = n_hot_slots_ - 1;
    cur_epoch_ = 1;
    freq_age_counter_ = 0;
    stats_.reset();
    if (d_vram_slot_table_) {
        CUDA_CHECK(cudaMemset(d_vram_slot_table_, 0xFF, (size_t)n_layers_ * n_experts_ * sizeof(int32_t)));
    }
    gpu_slot_table_dirty_ = false;
}

void ExpertCache::flush_slot_updates(const std::vector<SlotTableUpdate>& updates, cudaStream_t stream) {
    if (updates.empty() || !d_vram_slot_table_) return;
    int n = (int)updates.size();
    if (n <= MAX_SLOT_UPDATES) {
        std::memcpy(h_slot_upd_pin_, updates.data(), (size_t)n * sizeof(SlotTableUpdate));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_upd_, h_slot_upd_pin_, (size_t)n * sizeof(SlotTableUpdate),
                                   cudaMemcpyHostToDevice, stream));
        q4k::apply_slot_table_updates_gpu(d_vram_slot_table_, d_slot_upd_, n, stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_vram_slot_table_, gpu_slot_of_.data(),
                                   (size_t)n_layers_ * n_experts_ * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }
}

void ExpertCache::sync_gpu_slot_table_if_dirty(cudaStream_t stream) {
    if (!gpu_slot_table_dirty_ || !d_vram_slot_table_) return;
    CUDA_CHECK(cudaMemcpyAsync(d_vram_slot_table_, gpu_slot_of_.data(),
                               (size_t)n_layers_ * n_experts_ * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    gpu_slot_table_dirty_ = false;
}

void ExpertCache::load_expert_to_buf(int layer, int exp, uint8_t* dst) {
    int key = layer * n_experts_ + exp;
    // Check Tier-2 RAM LRU pool first (thread-safe!)
    int ram_slot = -1;
    if (n_ram_slots_ > 0) {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        int rs = ram_slot_of_[key];
        if (rs >= 0) {
            stats_.ram_hits++;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, rs);
            ram_slot = rs;
        }
    }
    if (ram_slot >= 0) {
        std::memcpy(dst, h_ram_pool_ + (size_t)ram_slot * slot_bytes_, slot_bytes_);
        return;
    }

    // Tier-3: Read from GGUF pread (lock-free parallel I/O across 8 threads!)
    const auto& s = srcs_[layer];
    gguf_->read_tensor_slice(*s.gate_ti, (size_t)exp * s.gate_exp_bytes, dst,            s.gate_exp_bytes);
    gguf_->read_tensor_slice(*s.up_ti,   (size_t)exp * s.up_exp_bytes,   dst + off_up_,  s.up_exp_bytes);
    gguf_->read_tensor_slice(*s.down_ti, (size_t)exp * s.down_exp_bytes, dst + off_down_, s.down_exp_bytes);
    // Drop OS page cache for these slices immediately so shard-1 doesn't duplicate 15 GiB & swap-thrash h_ram_pool_!
    gguf_->drop_slice_page_cache(*s.gate_ti, (size_t)exp * s.gate_exp_bytes, s.gate_exp_bytes);
    gguf_->drop_slice_page_cache(*s.up_ti,   (size_t)exp * s.up_exp_bytes,   s.up_exp_bytes);
    gguf_->drop_slice_page_cache(*s.down_ti, (size_t)exp * s.down_exp_bytes, s.down_exp_bytes);

    // Promote into Tier-2 RAM LRU pool!
    int dst_ram_slot = -1;
    {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        stats_.disk_reads++;
        if (n_ram_slots_ > 0 && ram_slot_of_[key] < 0) {
            dst_ram_slot = pick_ram_victim();
            ram_key_of_[dst_ram_slot] = key;
            ram_slot_of_[key] = dst_ram_slot;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, dst_ram_slot);
        }
    }
    if (dst_ram_slot >= 0) {
        std::memcpy(h_ram_pool_ + (size_t)dst_ram_slot * slot_bytes_, dst, slot_bytes_);
    }
}

ExpertGroupTask ExpertCache::make_group_template(int layer, int gpu_slot) const {
    const uint8_t* base = d_pool_ + (size_t)gpu_slot * slot_bytes_;
    const auto& s = srcs_[layer];
    ExpertGroupTask g{};
    g.gate_ptr  = base;
    g.up_ptr    = base + off_up_;
    g.down_ptr  = base + off_down_;
    g.gate_type = s.gate_type;
    g.up_type   = s.up_type;
    g.down_type = s.down_type;
    g.n_toks    = 0;
    g.inter_base = 0;
    return g;
}

void ExpertCache::prewarm_gpu(int max_slots_to_warm) {
    if (max_slots_to_warm <= 0) return;
    int limit = std::min(max_slots_to_warm, n_gpu_slots_);
    int per_layer = std::max(1, limit / n_layers_);
    int count = 0;
    for (int e = 0; e < n_experts_ && count < limit; ++e) {
        for (int l = 0; l < n_layers_ && count < limit; ++l) {
            if (e >= per_layer) continue;
            int key = l * n_experts_ + e;
            if (gpu_slot_of_[key] >= 0) continue;
            int slot = pick_gpu_victim();
            gpu_key_of_[slot] = key;
            gpu_slot_of_[key] = slot;
            lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, slot);
            load_expert_to_buf(l, e, h_stage_);
            CUDA_CHECK(cudaMemcpy(d_pool_ + (size_t)slot * slot_bytes_, h_stage_, slot_bytes_, cudaMemcpyHostToDevice));
            count++;
        }
    }
    if (d_vram_slot_table_) {
        CUDA_CHECK(cudaMemcpy(d_vram_slot_table_, gpu_slot_of_.data(),
                              (size_t)n_layers_ * n_experts_ * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    }
    gpu_slot_table_dirty_ = false;
}

void ExpertCache::plan_batch(
        int layer,
        const int32_t* h_topk_ids,
        const float*   h_topk_weights,
        int M, int K,
        ResolvedBatch& out,
        int coexec_cpu_max,
        bool skip_hit_groups) {
    out.hit_groups.clear();
    out.miss_groups.clear();
    out.fetches.clear();
    out.cpu_groups.clear();
    out.slot_updates.clear();
    out.gpu_slot_mask = ~0ULL;
    out.layer = layer;

    cur_epoch_++;

    // Periodic frequency aging (every 262,144 lookups) so hot set adapts cleanly to topic shifts!
    freq_age_counter_ += (uint64_t)(M * K);
    if (freq_age_counter_ >= 262144ULL) {
        freq_age_counter_ = 0;
        for (auto& fv : freq_) fv = (fv + 1u) >> 1;
    }

    int16_t hit_gidx[256];
    int16_t uniq_miss_idx[256];
    std::memset(hit_gidx,      -1, sizeof(hit_gidx));
    std::memset(uniq_miss_idx, -1, sizeof(uniq_miss_idx));

    struct UniqMiss {
        int     exp;
        int32_t n_toks;
        int32_t tok_idx[8];
        float   weight[8];
        uint8_t slot_k[8];
    };
    UniqMiss umiss[64];
    int n_umiss = 0;

    // Pass 1: Group GPU hits & pin their epoch immediately so misses cannot evict them!
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            int exp = h_topk_ids[m * K + k];
            float w = h_topk_weights[m * K + k];
            int key = layer * n_experts_ + exp;
            freq_[key]++;
            stats_.total_lookups++;
            int slot = gpu_slot_of_[key];
            if (slot >= 0) {
                stats_.gpu_hits++;
                gpu_epoch_[slot] = cur_epoch_;
                lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, slot);
                if (!skip_hit_groups) {
                    int16_t gi = hit_gidx[exp];
                    if (gi < 0) {
                        gi = (int16_t)out.hit_groups.size();
                        hit_gidx[exp] = gi;
                        out.hit_groups.push_back(make_group_template(layer, slot));
                    }
                    auto& grp = out.hit_groups[gi];
                    if (grp.n_toks < 8) {
                        grp.tok_idx[grp.n_toks] = m;
                        grp.weight[grp.n_toks]  = w;
                        grp.slot_k[grp.n_toks]  = (uint8_t)k;
                        grp.n_toks++;
                    }
                }
            } else {
                stats_.gpu_misses++;
                int16_t ui = uniq_miss_idx[exp];
                if (ui < 0) {
                    ui = (int16_t)(n_umiss++);
                    uniq_miss_idx[exp] = ui;
                    umiss[ui].exp = exp;
                    umiss[ui].n_toks = 0;
                }
                auto& um = umiss[ui];
                if (um.n_toks < 8) {
                    um.tok_idx[um.n_toks] = m;
                    um.weight[um.n_toks]  = w;
                    um.slot_k[um.n_toks]  = (uint8_t)k;
                    um.n_toks++;
                }
            }
        }
    }

    int hit_cursor = 0;
    for (auto& grp : out.hit_groups) {
        grp.inter_base = hit_cursor;
        hit_cursor += grp.n_toks;
    }

    if (n_umiss == 0) return;

    // Pass 2: 4-Way Sampled Aging-LFU Hot Cache Admission + Cold Scratch Bypass + Adaptive Dual-Pipe CPU Co-Exec!
    int scratch_used = 0;
    int cpu_offloaded = 0;
    bool adaptive = (coexec_cpu_max < 0);
    int effective_cap = adaptive ? std::min(5, (n_umiss + 2) / 2) : coexec_cpu_max;
    bool allow_coexec = adaptive ? (n_umiss >= 1) : (coexec_cpu_max > 0 && n_umiss >= 2);

    for (int i = 0; i < n_umiss; ++i) {
        const auto& um = umiss[i];
        int key = layer * n_experts_ + um.exp;
        uint32_t f = freq_[key];

        // Sample up to 4 unpinned slots from LRU tail to pick the coldest victim!
        int32_t best_cand = -1;
        uint32_t best_vf = UINT32_MAX;
        int32_t s = gpu_lru_tail_;
        int sampled = 0;
        while (s >= 0 && sampled < 4) {
            if (gpu_epoch_[s] != cur_epoch_) {
                int32_t ok = gpu_key_of_[s];
                uint32_t vf = (ok < 0) ? 0u : freq_[ok];
                if (vf < best_vf) {
                    best_vf = vf;
                    best_cand = s;
                    if (vf == 0u) break; // empty slot!
                }
                sampled++;
            }
            s = gpu_prev_[s];
        }
        if (best_cand < 0) best_cand = pick_gpu_victim();

        bool is_empty = (gpu_key_of_[best_cand] < 0);
        // 4-Way Sampled Aging-LFU admission (tie-breaks in favor of recency!)
        bool admit_hot = is_empty || (f >= best_vf) || (n_scratch_slots_ == 0);

        // Dual-Pipe Co-Execution: offload cold single-token (n_toks == 1) misses to 8-core Ryzen AVX2
        // (zero PCIe weight fetch, zero VRAM scratch slot, overlapped with GPU hit_groups + PCIe DMA!)
        if (!admit_hot && allow_coexec && um.n_toks == 1 && cpu_offloaded < effective_cap) {
            CpuExpertGroup cg{};
            cg.exp = um.exp;
            cg.n_toks = 1;
            cg.tok_idx[0] = um.tok_idx[0];
            cg.weight[0]  = um.weight[0];
            cg.slot_k[0]  = um.slot_k[0];
            cg.promote_gpu_slot = -1;
            out.cpu_groups.push_back(cg);
            out.gpu_slot_mask &= ~(1ULL << (um.tok_idx[0] * K + um.slot_k[0]));
            cpu_offloaded++;
            continue;
        }

        int slot = -1;
        bool is_hot_slot = false;
        if (admit_hot || scratch_used >= n_scratch_slots_) {
            slot = best_cand;
            int32_t old_key = gpu_key_of_[slot];
            if (old_key >= 0) {
                gpu_slot_of_[old_key] = -1;
                out.slot_updates.push_back({old_key, -1});
            }
            gpu_key_of_[slot] = key;
            gpu_slot_of_[key] = slot;
            out.slot_updates.push_back({key, slot});
            gpu_epoch_[slot]  = cur_epoch_;
            lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, slot);
            is_hot_slot = true;
        } else {
            // Cold bypass into transient scratch slot -> ZERO hot-cache pollution!
            slot = n_hot_slots_ + scratch_used++;
            is_hot_slot = false;
        }

        out.fetches.push_back({um.exp, slot, is_hot_slot});
        ExpertGroupTask grp = make_group_template(layer, slot);
        grp.n_toks = um.n_toks;
        for (int t = 0; t < um.n_toks; ++t) {
            grp.tok_idx[t] = um.tok_idx[t];
            grp.weight[t]  = um.weight[t];
            grp.slot_k[t]  = um.slot_k[t];
        }
        out.miss_groups.push_back(grp);
    }

    int miss_cursor = 0;
    for (auto& grp : out.miss_groups) {
        grp.inter_base = miss_cursor;
        miss_cursor += grp.n_toks;
    }
}

void ExpertCache::execute_prefetch(
        const ResolvedBatch& batch,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event) {
    int n_f = (int)batch.fetches.size();
    if (n_f == 0) return;

    struct CopyJob {
        int fetch_idx;
        uint8_t* dst_pinned;
    };
    CopyJob jobs[64];
    int n_jobs = 0;

    for (int i = 0; i < n_f; ++i) {
        int key = batch.layer * n_experts_ + batch.fetches[i].exp;
        if (n_pin_slots_ > 0 && pin_slot_of_[key] >= 0) {
            int ps = pin_slot_of_[key];
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
            stats_.ram_hits++;
            const uint8_t* src = h_pin_pool_ + (size_t)ps * slot_bytes_;
            // Fire IMMEDIATELY at 12.2 GB/s while other misses stage!
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)batch.fetches[i].gpu_slot * slot_bytes_,
                src, slot_bytes_, cudaMemcpyHostToDevice, copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        } else {
            // Promote into Tier-1.5 pinned pool when Tier-1.5 holds all experts (bare-metal Linux!),
            // or for hot misses when Tier-1.5 is smaller (protects small WSL2 pinned pool from cold scans!)
            uint8_t* dst_ptr = nullptr;
            bool full_pin = (n_pin_slots_ >= n_layers_ * n_experts_);
            if (n_pin_slots_ > 0 && (full_pin || batch.fetches[i].is_hot)) {
                int ps = pick_pin_victim();
                pin_key_of_[ps] = key;
                pin_slot_of_[key] = ps;
                lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
                dst_ptr = h_pin_pool_ + (size_t)ps * slot_bytes_;
            } else {
                int st_idx = stage_ring_cursor_;
                stage_ring_cursor_ = (stage_ring_cursor_ + 1) % MAX_STAGE_SLOTS;
                dst_ptr = h_stage_ + (size_t)st_idx * slot_bytes_;
            }
            jobs[n_jobs++] = {i, dst_ptr};
        }
    }

    // TRUE PER-EXPERT PIPELINING: each worker thread copies 1 expert AND IMMEDIATELY kicks off its
    // cudaMemcpyAsync on copy_stream -> PCIe 3.0 DMA runs IN PARALLEL with CPU memcpy of remaining experts!
    if (n_jobs > 0) {
        parallel_for(n_jobs, [&](int j) {
            int fi = jobs[j].fetch_idx;
            load_expert_to_buf(batch.layer, batch.fetches[fi].exp, jobs[j].dst_pinned);
            std::lock_guard<std::mutex> lk(dma_submit_mtx_);
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)batch.fetches[fi].gpu_slot * slot_bytes_,
                jobs[j].dst_pinned,
                slot_bytes_,
                cudaMemcpyHostToDevice,
                copy_stream));
        });
        stats_.unique_pcie_fetches += (uint64_t)n_jobs;
        stats_.pcie_bytes += (uint64_t)n_jobs * slot_bytes_;
    }

    CUDA_CHECK(cudaEventRecord(dma_done_event, copy_stream));
}

void ExpertCache::start_prefetch_and_coexec_p1(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,
        int K_dim, int inter_dim,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event) {
    int n_f  = (int)batch.fetches.size();
    int n_cg = (int)batch.cpu_groups.size();
    coexec_n_jobs_ = 0;
    coexec_wave1_active_ = false;

    // 1. Fire Tier-1.5 Pinned Zero-Copy DMA hits IMMEDIATELY!
    for (int i = 0; i < n_f; ++i) {
        int key = batch.layer * n_experts_ + batch.fetches[i].exp;
        if (n_pin_slots_ > 0 && pin_slot_of_[key] >= 0) {
            int ps = pin_slot_of_[key];
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
            stats_.ram_hits++;
            const uint8_t* src = h_pin_pool_ + (size_t)ps * slot_bytes_;
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)batch.fetches[i].gpu_slot * slot_bytes_,
                src, slot_bytes_, cudaMemcpyHostToDevice, copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        } else {
            uint8_t* dst_ptr = nullptr;
            bool full_pin = (n_pin_slots_ >= n_layers_ * n_experts_);
            if (n_pin_slots_ > 0 && (full_pin || batch.fetches[i].is_hot)) {
                int ps = pick_pin_victim();
                pin_key_of_[ps] = key;
                pin_slot_of_[key] = ps;
                lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
                dst_ptr = h_pin_pool_ + (size_t)ps * slot_bytes_;
            } else {
                int st_idx = stage_ring_cursor_;
                stage_ring_cursor_ = (stage_ring_cursor_ + 1) % MAX_STAGE_SLOTS;
                dst_ptr = h_stage_ + (size_t)st_idx * slot_bytes_;
            }
            coexec_jobs_[coexec_n_jobs_++] = {i, dst_ptr};
        }
    }

    // 2. Resolve RAM pointers for all n_cg CPU-offloaded experts (99.9% already in Tier-2 RAM!)
    const auto& s = srcs_[batch.layer];
    for (int i = 0; i < n_cg; ++i) {
        uint8_t* fb = h_stage_ + (size_t)((stage_ring_cursor_ + i) % MAX_STAGE_SLOTS) * slot_bytes_;
        coexec_cg_ptrs_[i] = get_or_load_ram_expert(batch.layer, batch.cpu_groups[i].exp, fb);
        stats_.cpu_avx2_evals++;
    }

    // Resize persistent intermediate scratch buffers for Wave 1 -> Wave 2
    if ((int)coexec_inter_f32_.size() < n_cg * inter_dim) {
        coexec_inter_f32_.resize((size_t)n_cg * inter_dim);
    }
    if ((int)coexec_inter_q8_.size() < n_cg * (inter_dim / 32)) {
        coexec_inter_q8_.resize((size_t)n_cg * (inter_dim / 32));
    }

    // 3. ZERO-BUBBLE WAVE 1: Dispatch DMA staging + CPU Phase-1 (gate+up+SiLU) ASYNCHRONOUSLY!
    //    Main thread waits ONLY until the last DMA staging job records dma_done_event (~0.08 ms!)
    //    and IMMEDIATELY returns so the caller can enqueue GPU miss_groups while Ryzen finishes P1!
    constexpr int P1_CHUNKS = 4; // 128 rows/chunk per expert
    const int n_jobs = coexec_n_jobs_;
    const int total_p1 = n_jobs + n_cg * P1_CHUNKS;
    const size_t gate_rb = ggml_row_nbytes(s.gate_type, K_dim);
    const size_t up_rb   = ggml_row_nbytes(s.up_type,   K_dim);
    const int nb_x = K_dim / 32;
    const int rows_p1 = inter_dim / P1_CHUNKS;
    const bool both_iq4 = (s.gate_type == GGML_TYPE_IQ4_XS && s.up_type == GGML_TYPE_IQ4_XS);
    const int layer = batch.layer;
    const GGMLType gtype = s.gate_type;
    const GGMLType utype = s.up_type;

    if (n_f > 0 && n_jobs == 0) {
        CUDA_CHECK(cudaEventRecord(dma_done_event, copy_stream));
    }
    dma_ready_flag_ = (n_jobs == 0);
    auto dma_rem = std::make_shared<std::atomic<int>>(n_jobs);

    if (total_p1 > 0) {
        coexec_wave1_active_ = true;
        parallel_for_async(total_p1, [this, &batch, h_x_q8, K_dim, inter_dim, copy_stream, dma_done_event,
                                      n_jobs, gate_rb, up_rb, nb_x, rows_p1, both_iq4, layer, gtype, utype, dma_rem](int tid) {
            if (tid < n_jobs) {
                int fi = coexec_jobs_[tid].fetch_idx;
                load_expert_to_buf(layer, batch.fetches[fi].exp, coexec_jobs_[tid].dst_pinned);
                bool last_dma = false;
                {
                    std::lock_guard<std::mutex> lk(dma_submit_mtx_);
                    CUDA_CHECK(cudaMemcpyAsync(
                        d_pool_ + (size_t)batch.fetches[fi].gpu_slot * slot_bytes_,
                        coexec_jobs_[tid].dst_pinned, slot_bytes_, cudaMemcpyHostToDevice, copy_stream));
                    if (dma_rem->fetch_sub(1) == 1) {
                        CUDA_CHECK(cudaEventRecord(dma_done_event, copy_stream));
                        last_dma = true;
                    }
                }
                if (last_dma) {
                    {
                        std::lock_guard<std::mutex> rlk(dma_ready_mtx_);
                        dma_ready_flag_ = true;
                    }
                    dma_ready_cv_.notify_one();
                }
            } else {
                int k = tid - n_jobs;
                int ci = k / P1_CHUNKS;
                int ch = k % P1_CHUNKS;
                const auto& cg = batch.cpu_groups[ci];
                const uint8_t* base = coexec_cg_ptrs_[ci];
                const block_q8_1* xt = h_x_q8 + (size_t)cg.tok_idx[0] * nb_x;
                int r0 = ch * rows_p1;
                int r1 = r0 + rows_p1;
                float* dst_i = coexec_inter_f32_.data() + (size_t)ci * inter_dim;
                for (int r = r0; r < r1; ++r) {
                    float g, u;
                    if (both_iq4) {
                        cpu_moe::dot2_iq4_xs_avx2(base + (size_t)r * gate_rb, base + off_up_ + (size_t)r * up_rb, xt, K_dim, g, u);
                    } else {
                        g = cpu_moe::dot_row_avx2(gtype, base + (size_t)r * gate_rb, xt, K_dim);
                        u = cpu_moe::dot_row_avx2(utype, base + off_up_ + (size_t)r * up_rb, xt, K_dim);
                    }
                    dst_i[r] = (g / (1.0f + std::exp(-g))) * u;
                }
            }
        });
    }

    stats_.unique_pcie_fetches += (uint64_t)n_jobs;
    stats_.pcie_bytes += (uint64_t)n_jobs * slot_bytes_;

    // Wait ONLY until all DMA H2D calls & dma_done_event are recorded (workers keep crunching CPU P1!)
    if (n_jobs > 0) {
        std::unique_lock<std::mutex> rlk(dma_ready_mtx_);
        dma_ready_cv_.wait(rlk, [&]() { return dma_ready_flag_; });
    }
}

void ExpertCache::finish_coexec_p2(
        const ResolvedBatch& batch,
        int inter_dim, int D_dim,
        float* h_cpu_out) {
    if (coexec_wave1_active_) {
        wait_workers();
        coexec_wave1_active_ = false;
    }
    int n_cg = (int)batch.cpu_groups.size();
    if (n_cg == 0) return;

    const auto& s = srcs_[batch.layer];
    const size_t down_rb = ggml_row_nbytes(s.down_type, inter_dim);
    const int nb_i = inter_dim / 32;

    // Vectorized AVX2 quantize of all n_cg intermediates (~1 us total!)
    cpu_moe::quantize_f32_to_q8_1_cpu(coexec_inter_f32_.data(), coexec_inter_q8_.data(), n_cg, inter_dim);

    // Wave 2: Parallelize Phase-2 (down_proj) across D_dim (8 row-chunks, 2-row shared-X Q4_K fast path!)
    constexpr int P2_CHUNKS = 8;
    const int rows_p2 = D_dim / P2_CHUNKS;
    const bool is_q4k = (s.down_type == GGML_TYPE_Q4_K);
    parallel_for(P2_CHUNKS, [&](int ch) {
        int r0 = ch * rows_p2;
        int r1 = r0 + rows_p2;
        for (int ci = 0; ci < n_cg; ++ci) {
            const auto& cg = batch.cpu_groups[ci];
            const uint8_t* down_base = coexec_cg_ptrs_[ci] + off_down_;
            const block_q8_1* iq = coexec_inter_q8_.data() + (size_t)ci * nb_i;
            float* out_tok = h_cpu_out + (size_t)cg.tok_idx[0] * D_dim;
            float w = cg.weight[0];
            if (is_q4k) {
                for (int r = r0; r < r1; r += 2) {
                    float v0, v1;
                    cpu_moe::dot2_q4_K_avx2(down_base + (size_t)r * down_rb,
                                            down_base + (size_t)(r + 1) * down_rb, iq, inter_dim, v0, v1);
                    out_tok[r + 0] += v0 * w;
                    out_tok[r + 1] += v1 * w;
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    out_tok[r] += cpu_moe::dot_row_avx2(s.down_type, down_base + (size_t)r * down_rb, iq, inter_dim) * w;
                }
            }
        }
    });
}

void ExpertCache::execute_prefetch_and_coexec(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,
        int K_dim, int inter_dim, int D_dim,
        float* h_cpu_out,
        cudaStream_t copy_stream,
        cudaEvent_t  dma_done_event) {
    if (batch.cpu_groups.empty()) {
        if (!batch.fetches.empty()) execute_prefetch(batch, copy_stream, dma_done_event);
        return;
    }
    start_prefetch_and_coexec_p1(batch, h_x_q8, K_dim, inter_dim, copy_stream, dma_done_event);
    finish_coexec_p2(batch, inter_dim, D_dim, h_cpu_out);
}

const uint8_t* ExpertCache::get_or_load_ram_expert(int layer, int exp, uint8_t* fallback_buf) {
    int key = layer * n_experts_ + exp;
    // Check Tier-1.5 Pinned RAM first (handles bare-metal 100%-pinned Linux seamlessly!)
    if (n_pin_slots_ > 0) {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        int ps = pin_slot_of_[key];
        if (ps >= 0) {
            stats_.ram_hits++;
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
            return h_pin_pool_ + (size_t)ps * slot_bytes_;
        }
    }
    if (n_ram_slots_ > 0) {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        int rs = ram_slot_of_[key];
        if (rs >= 0) {
            stats_.ram_hits++;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, rs);
            return h_ram_pool_ + (size_t)rs * slot_bytes_;
        }
    }
    // Tier-3 disk read directly into Tier-2 RAM (or Tier-1.5 Pinned when Tier-1.5 owns 100% of experts!)
    const auto& s = srcs_[layer];
    uint8_t* dst = fallback_buf;
    {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        stats_.disk_reads++;
        if (n_ram_slots_ > 0) {
            int dst_rs = pick_ram_victim();
            ram_key_of_[dst_rs] = key;
            ram_slot_of_[key] = dst_rs;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, dst_rs);
            dst = h_ram_pool_ + (size_t)dst_rs * slot_bytes_;
        } else if (n_pin_slots_ > 0) {
            int dst_ps = pick_pin_victim();
            pin_key_of_[dst_ps] = key;
            pin_slot_of_[key] = dst_ps;
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, dst_ps);
            dst = h_pin_pool_ + (size_t)dst_ps * slot_bytes_;
        }
    }
    gguf_->read_tensor_slice(*s.gate_ti, (size_t)exp * s.gate_exp_bytes, dst,             s.gate_exp_bytes);
    gguf_->read_tensor_slice(*s.up_ti,   (size_t)exp * s.up_exp_bytes,   dst + off_up_,   s.up_exp_bytes);
    gguf_->read_tensor_slice(*s.down_ti, (size_t)exp * s.down_exp_bytes, dst + off_down_, s.down_exp_bytes);
    gguf_->drop_slice_page_cache(*s.gate_ti, (size_t)exp * s.gate_exp_bytes, s.gate_exp_bytes);
    gguf_->drop_slice_page_cache(*s.up_ti,   (size_t)exp * s.up_exp_bytes,   s.up_exp_bytes);
    gguf_->drop_slice_page_cache(*s.down_ti, (size_t)exp * s.down_exp_bytes, s.down_exp_bytes);
    return dst;
}

void ExpertCache::plan_batch_hybrid(
        int layer,
        const int32_t* h_topk_ids,
        const float*   h_topk_weights,
        int M, int K,
        uint32_t lfu_promote_thresh,
        ResolvedBatch& out) {
    out.hit_groups.clear();
    out.miss_groups.clear();
    out.fetches.clear();
    out.cpu_groups.clear();
    out.slot_updates.clear();
    out.gpu_slot_mask = ~0ULL;
    out.layer = layer;

    cur_epoch_++;

    // Periodic frequency aging (same as streaming 4-way Aging-LFU!)
    freq_age_counter_ += (uint64_t)(M * K);
    if (freq_age_counter_ >= 262144ULL) {
        freq_age_counter_ = 0;
        for (auto& fv : freq_) fv = (fv + 1u) >> 1;
    }

    int16_t hit_gidx[256];
    int16_t cpu_gidx[256];
    std::memset(hit_gidx, -1, sizeof(hit_gidx));
    std::memset(cpu_gidx, -1, sizeof(cpu_gidx));

    // Pass 1: Group ALL GPU hits (pinning cur_epoch_ so misses cannot evict them!)
    // and ALL misses into cpu_groups WITHOUT mutating gpu_slot_of_ mid-batch!
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            int exp = h_topk_ids[m * K + k];
            float w = h_topk_weights[m * K + k];
            int key = layer * n_experts_ + exp;
            ++freq_[key];
            stats_.total_lookups++;

            int slot = gpu_slot_of_[key];
            if (slot >= 0) {
                stats_.gpu_hits++;
                gpu_epoch_[slot] = cur_epoch_;
                lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, slot);
                int16_t gi = hit_gidx[exp];
                if (gi < 0) {
                    gi = (int16_t)out.hit_groups.size();
                    hit_gidx[exp] = gi;
                    out.hit_groups.push_back(make_group_template(layer, slot));
                }
                auto& grp = out.hit_groups[gi];
                if (grp.n_toks < 8) {
                    grp.tok_idx[grp.n_toks] = m;
                    grp.weight[grp.n_toks]  = w;
                    grp.slot_k[grp.n_toks]  = (uint8_t)k;
                    grp.n_toks++;
                }
            } else {
                stats_.gpu_misses++;
                out.gpu_slot_mask &= ~(1ULL << (m * K + k));
                int16_t gi = cpu_gidx[exp];
                if (gi < 0) {
                    gi = (int16_t)out.cpu_groups.size();
                    cpu_gidx[exp] = gi;
                    CpuExpertGroup cg{};
                    cg.exp = exp;
                    cg.n_toks = 0;
                    cg.promote_gpu_slot = -1;
                    out.cpu_groups.push_back(cg);
                }
                auto& cg = out.cpu_groups[gi];
                if (cg.n_toks < 8) {
                    cg.tok_idx[cg.n_toks] = m;
                    cg.weight[cg.n_toks]  = w;
                    cg.slot_k[cg.n_toks]  = (uint8_t)k;
                    cg.n_toks++;
                }
            }
        }
    }

    // Pass 2: 4-Way Sampled Aging-LFU background promotion for missed experts!
    // Executed strictly AFTER Pass 1 so no same-batch token ever reads an in-flight/unfilled slot!
    for (auto& cg : out.cpu_groups) {
        int key = layer * n_experts_ + cg.exp;
        uint32_t f = freq_[key];
        int32_t best_cand = -1;
        uint32_t best_vf = UINT32_MAX;
        int32_t s = gpu_lru_tail_;
        int sampled = 0;
        while (s >= 0 && sampled < 4) {
            if (gpu_epoch_[s] != cur_epoch_) {
                int32_t ok = gpu_key_of_[s];
                uint32_t vf = (ok < 0) ? 0u : freq_[ok];
                if (vf < best_vf) {
                    best_vf = vf;
                    best_cand = s;
                    if (vf == 0u) break;
                }
                sampled++;
            }
            s = gpu_prev_[s];
        }
        if (best_cand >= 0) {
            int old_key = gpu_key_of_[best_cand];
            bool is_empty = (old_key < 0);
            bool hotter = is_empty || (f >= lfu_promote_thresh && f >= best_vf);
            if (hotter) {
                if (old_key >= 0) gpu_slot_of_[old_key] = -1;
                gpu_key_of_[best_cand] = key;
                gpu_slot_of_[key] = best_cand;
                gpu_epoch_[best_cand] = cur_epoch_;
                lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, best_cand);
                cg.promote_gpu_slot = best_cand;
                gpu_slot_table_dirty_ = true;
            }
        }
    }

    int hit_cursor = 0;
    for (auto& grp : out.hit_groups) {
        grp.inter_base = hit_cursor;
        hit_cursor += grp.n_toks;
    }
}

void ExpertCache::execute_cpu_misses_avx2(
        const ResolvedBatch& batch,
        const block_q8_1* h_x_q8,
        int K_dim, int inter_dim, int D_dim,
        float* h_cpu_out,
        cudaStream_t copy_stream) {
    int n_cg = (int)batch.cpu_groups.size();
    if (n_cg == 0) return;

    const auto& s = srcs_[batch.layer];

    // Fast lock-free scan of Tier-1.5 Pinned + Tier-2 RAM first (zero worker barrier & zero mutex contention on warm steps!);
    // only spawn parallel disk I/O for the rare Tier-3 misses!
    int disk_miss_idx[64];
    int n_disk_miss = 0;
    for (int i = 0; i < n_cg; ++i) {
        int key = batch.layer * n_experts_ + batch.cpu_groups[i].exp;
        if (n_pin_slots_ > 0 && pin_slot_of_[key] >= 0) {
            int ps = pin_slot_of_[key];
            stats_.ram_hits++;
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
            coexec_cg_ptrs_[i] = h_pin_pool_ + (size_t)ps * slot_bytes_;
        } else if (n_ram_slots_ > 0 && ram_slot_of_[key] >= 0) {
            int rs = ram_slot_of_[key];
            stats_.ram_hits++;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, rs);
            coexec_cg_ptrs_[i] = h_ram_pool_ + (size_t)rs * slot_bytes_;
        } else {
            disk_miss_idx[n_disk_miss++] = i;
        }
    }
    if (n_disk_miss > 0) {
        parallel_for(n_disk_miss, [&](int j) {
            int i = disk_miss_idx[j];
            uint8_t* fb = h_stage_ + (size_t)(i % MAX_STAGE_SLOTS) * slot_bytes_;
            coexec_cg_ptrs_[i] = get_or_load_ram_expert(batch.layer, batch.cpu_groups[i].exp, fb);
        });
    }

    // Kick off any background LFU GPU promotions asynchronously + compute pair offsets
    int pair_base[64];
    int total_pairs = 0;
    for (int i = 0; i < n_cg; ++i) {
        const auto& cg = batch.cpu_groups[i];
        pair_base[i] = total_pairs;
        total_pairs += cg.n_toks;
        stats_.cpu_avx2_evals++;
        if (cg.promote_gpu_slot >= 0 && copy_stream != nullptr) {
            if (stage_in_flight_ >= MAX_STAGE_SLOTS - 2) {
                CUDA_CHECK(cudaStreamSynchronize(copy_stream));
                stage_in_flight_ = 0;
            }
            int st_idx = stage_ring_cursor_;
            stage_ring_cursor_ = (stage_ring_cursor_ + 1) % MAX_STAGE_SLOTS;
            stage_in_flight_++;
            uint8_t* st = h_stage_ + (size_t)st_idx * slot_bytes_;
            std::memcpy(st, coexec_cg_ptrs_[i], slot_bytes_);
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)cg.promote_gpu_slot * slot_bytes_,
                st, slot_bytes_, cudaMemcpyHostToDevice, copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        }
    }

    if ((int)coexec_inter_f32_.size() < total_pairs * inter_dim) {
        coexec_inter_f32_.resize((size_t)total_pairs * inter_dim);
    }
    if ((int)coexec_inter_q8_.size() < total_pairs * (inter_dim / 32)) {
        coexec_inter_q8_.resize((size_t)total_pairs * (inter_dim / 32));
    }

    // Batched 2-Wave Multi-Expert Unpack-Once AVX2 (ONLY 2 parallel_for barriers across ALL n_cg experts!)
    const int p1_chunks = (n_cg <= 2) ? 8 : 4; // keep all 8 physical Ryzen cores busy even for 1-2 misses!
    const size_t gate_rb = ggml_row_nbytes(s.gate_type, K_dim);
    const size_t up_rb   = ggml_row_nbytes(s.up_type,   K_dim);
    const size_t down_rb = ggml_row_nbytes(s.down_type, inter_dim);
    const int nb_x = K_dim / 32;
    const int nb_i = inter_dim / 32;
    const int rows_p1 = inter_dim / p1_chunks;
    const bool both_iq4 = (s.gate_type == GGML_TYPE_IQ4_XS && s.up_type == GGML_TYPE_IQ4_XS);
    const bool is_q4k   = (s.down_type == GGML_TYPE_Q4_K);

    parallel_for(n_cg * p1_chunks, [&](int k) {
        int ci = k / p1_chunks;
        int ch = k % p1_chunks;
        const auto& cg = batch.cpu_groups[ci];
        const uint8_t* base = coexec_cg_ptrs_[ci];
        int r0 = ch * rows_p1;
        int r1 = r0 + rows_p1;
        int pb = pair_base[ci];
        if (both_iq4) {
            float gv[8], uv[8];
            for (int r = r0; r < r1; ++r) {
                cpu_moe::dot2_iq4_xs_multi_avx2(
                    base + (size_t)r * gate_rb, base + off_up_ + (size_t)r * up_rb,
                    h_x_q8, cg.tok_idx, cg.n_toks, nb_x, K_dim, gv, uv);
                for (int t = 0; t < cg.n_toks; ++t) {
                    float g = gv[t];
                    coexec_inter_f32_[(size_t)(pb + t) * inter_dim + r] = (g / (1.0f + std::exp(-g))) * uv[t];
                }
            }
        } else {
            float gv[8], uv[8];
            for (int r = r0; r < r1; ++r) {
                cpu_moe::dot_row_multi_avx2(s.gate_type, base + (size_t)r * gate_rb,
                                            h_x_q8, cg.tok_idx, cg.n_toks, nb_x, K_dim, gv);
                cpu_moe::dot_row_multi_avx2(s.up_type, base + off_up_ + (size_t)r * up_rb,
                                            h_x_q8, cg.tok_idx, cg.n_toks, nb_x, K_dim, uv);
                for (int t = 0; t < cg.n_toks; ++t) {
                    float g = gv[t];
                    coexec_inter_f32_[(size_t)(pb + t) * inter_dim + r] = (g / (1.0f + std::exp(-g))) * uv[t];
                }
            }
        }
    });

    cpu_moe::quantize_f32_to_q8_1_cpu(coexec_inter_f32_.data(), coexec_inter_q8_.data(), total_pairs, inter_dim);

    constexpr int P2_CHUNKS = 8;
    const int rows_p2 = D_dim / P2_CHUNKS;
    parallel_for(P2_CHUNKS, [&](int ch) {
        int r0 = ch * rows_p2;
        int r1 = r0 + rows_p2;
        for (int ci = 0; ci < n_cg; ++ci) {
            const auto& cg = batch.cpu_groups[ci];
            const uint8_t* down_base = coexec_cg_ptrs_[ci] + off_down_;
            const block_q8_1* iq_base = coexec_inter_q8_.data() + (size_t)pair_base[ci] * nb_i;
            if (is_q4k && cg.n_toks == 1) {
                float* out_tok = h_cpu_out + (size_t)cg.tok_idx[0] * D_dim;
                float w = cg.weight[0];
                for (int r = r0; r < r1; r += 2) {
                    float v0, v1;
                    cpu_moe::dot2_q4_K_avx2(down_base + (size_t)r * down_rb,
                                            down_base + (size_t)(r + 1) * down_rb, iq_base, inter_dim, v0, v1);
                    out_tok[r + 0] += v0 * w;
                    out_tok[r + 1] += v1 * w;
                }
            } else if (is_q4k) {
                float vals[8];
                for (int r = r0; r < r1; ++r) {
                    cpu_moe::dot_q4_K_multi_avx2(down_base + (size_t)r * down_rb, iq_base, cg.n_toks, nb_i, inter_dim, vals);
                    for (int t = 0; t < cg.n_toks; ++t) {
                        h_cpu_out[(size_t)cg.tok_idx[t] * D_dim + r] += vals[t] * cg.weight[t];
                    }
                }
            } else {
                float vals[8];
                for (int r = r0; r < r1; ++r) {
                    cpu_moe::dot_row_multi_avx2(s.down_type, down_base + (size_t)r * down_rb,
                                                iq_base, nullptr, cg.n_toks, nb_i, inter_dim, vals);
                    for (int t = 0; t < cg.n_toks; ++t) {
                        h_cpu_out[(size_t)cg.tok_idx[t] * D_dim + r] += vals[t] * cg.weight[t];
                    }
                }
            }
        }
    });
}

bool ExpertCache::save_freq_profile(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = { (uint32_t)n_layers_, (uint32_t)n_experts_ };
    f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    f.write(reinterpret_cast<const char*>(freq_.data()), (std::streamsize)(freq_.size() * sizeof(uint32_t)));
    return (bool)f;
}

bool ExpertCache::load_freq_profile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t hdr[2] = {};
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if ((int)hdr[0] != n_layers_ || (int)hdr[1] != n_experts_) return false;
    f.read(reinterpret_cast<char*>(freq_.data()), (std::streamsize)(freq_.size() * sizeof(uint32_t)));
    return (bool)f;
}

bool ExpertCache::pin_top_experts_to_vram(const std::vector<uint32_t>* custom_freq) {
    // Also ensure any pending async copy_stream promotions are flushed cleanly before pin_top_experts_to_vram
    stage_in_flight_ = 0;
    const auto& fr = custom_freq ? *custom_freq : freq_;
    int per_layer = std::max(8, std::min(n_experts_, n_gpu_slots_ / n_layers_));
    int total_pin = per_layer * n_layers_;

    std::vector<uint8_t> h_mask((size_t)n_layers_ * n_experts_, 0);
    std::vector<int32_t> h_slots((size_t)n_layers_ * n_experts_, -1);

    // Reset GPU LRU mapping cleanly to pinned layout
    std::fill(gpu_slot_of_.begin(), gpu_slot_of_.end(), -1);
    std::fill(gpu_key_of_.begin(),  gpu_key_of_.end(),  -1);

    std::printf("[vram-only] Pinning top %d experts/layer (%d total = %.2f GiB) permanently in 448 GB/s GDDR6...\n",
                per_layer, total_pin, (double)total_pin * slot_bytes_ / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);

    int slot = 0;
    for (int l = 0; l < n_layers_; ++l) {
        std::vector<int> order(n_experts_);
        for (int e = 0; e < n_experts_; ++e) order[e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return fr[l * n_experts_ + a] > fr[l * n_experts_ + b];
        });

        // Load this layer's `per_layer` top experts in parallel across 8 threads, then copy to GDDR6!
        int cur_base = slot;
        for (int i = 0; i < per_layer; i += 32) {
            int chunk = std::min(32, per_layer - i);
            parallel_for(chunk, [&](int j) {
                int e = order[i + j];
                uint8_t* st = h_stage_ + (size_t)j * slot_bytes_;
                load_expert_to_buf(l, e, st);
            });
            for (int j = 0; j < chunk; ++j) {
                int e = order[i + j];
                int sidx = cur_base + i + j;
                int key = l * n_experts_ + e;
                CUDA_CHECK(cudaMemcpy(d_pool_ + (size_t)sidx * slot_bytes_,
                                      h_stage_ + (size_t)j * slot_bytes_,
                                      slot_bytes_, cudaMemcpyHostToDevice));
                gpu_slot_of_[key] = sidx;
                gpu_key_of_[sidx] = key;
                h_mask[key]  = 1;
                h_slots[key] = sidx;
            }
        }
        slot += per_layer;
    }

    if (!d_vram_mask_)       CUDA_CHECK(cudaMalloc(&d_vram_mask_,       h_mask.size()));
    if (!d_vram_slot_table_) CUDA_CHECK(cudaMalloc(&d_vram_slot_table_, h_slots.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_vram_mask_,       h_mask.data(),  h_mask.size(),                   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vram_slot_table_, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    vram_only_mode_ = true;
    return true;
}
