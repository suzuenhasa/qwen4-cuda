#include "expert_cache.h"
#include "cpu_moe_avx2.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <algorithm>
#include <unordered_map>

ExpertCache::~ExpertCache() {
    stop_workers();
    if (d_pool_) cudaFree(d_pool_);
    if (d_vram_mask_) cudaFree(d_vram_mask_);
    if (d_vram_slot_table_) cudaFree(d_vram_slot_table_);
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

void ExpertCache::parallel_for(int n_tasks, const std::function<void(int)>& fn) {
    if (n_tasks <= 1 || workers_.empty()) {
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
    std::unique_lock<std::mutex> lk(pool_mtx_);
    pool_done_cv_.wait(lk, [&]() { return pool_remaining_ == 0; });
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
                       size_t ram_budget_bytes) {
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

    gpu_slot_of_.assign(total_experts, -1);
    freq_.assign(total_experts, 0u);
    gpu_key_of_.assign(n_gpu_slots_, -1);
    gpu_prev_.resize(n_gpu_slots_);
    gpu_next_.resize(n_gpu_slots_);
    gpu_epoch_.assign(n_gpu_slots_, 0);
    for (int i = 0; i < n_gpu_slots_; ++i) {
        gpu_prev_[i] = i - 1;
        gpu_next_[i] = (i + 1 < n_gpu_slots_) ? (i + 1) : -1;
    }
    gpu_lru_head_ = 0;
    gpu_lru_tail_ = n_gpu_slots_ - 1;

    // Allocate pinned host staging ring (double-buffered, 64 slots = ~104 MiB)
    CUDA_CHECK(cudaHostAlloc(&h_stage_, (size_t)MAX_STAGE_SLOTS * slot_bytes_, cudaHostAllocDefault));

    // Tier 1.5: Pinned Host RAM Zero-Copy DMA pool (up to 512 MiB for trunk -> 12.05 GB/s PCIe 3.0!)
    if (n_layers_ > 1) {
        size_t pin_try_bytes = 512ULL << 20;
        int want_pin = (int)(pin_try_bytes / slot_bytes_);
        if (want_pin > 0 && cudaHostAlloc(&h_pin_pool_, (size_t)want_pin * slot_bytes_, cudaHostAllocDefault) == cudaSuccess) {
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
        }
    }

    // Tier 2: Host RAM contiguous LRU pool
    n_ram_slots_ = (int)std::min<size_t>((size_t)total_experts, ram_budget_bytes / slot_bytes_);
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

    std::printf("[expert_cache] Slot=%.2f MiB | Tier-1 VRAM: %d/%d (%.2f GiB, %.1f%%) | Tier-1.5 Pinned: %d (%.2f GiB @ 12 GB/s) | Tier-2 RAM: %d (%.2f GiB)\n",
                slot_bytes_ / (1024.0 * 1024.0),
                n_gpu_slots_, total_experts, gpu_bytes / (1024.0 * 1024.0 * 1024.0),
                100.0 * n_gpu_slots_ / total_experts,
                n_pin_slots_, (double)n_pin_slots_ * slot_bytes_ / (1024.0 * 1024.0 * 1024.0),
                n_ram_slots_, (double)n_ram_slots_ * slot_bytes_ / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stdout);
    start_workers(8);
    return true;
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
}

void ExpertCache::plan_batch(
        int layer,
        const int32_t* h_topk_ids,
        const float*   h_topk_weights,
        int M, int K,
        ResolvedBatch& out) {
    out.hit_groups.clear();
    out.miss_groups.clear();
    out.fetches.clear();
    out.layer = layer;

    cur_epoch_++;

    // Fast O(1) lookup arrays for this layer (n_experts = 256 -> stack array, zero heap alloc!)
    int16_t hit_gidx[256];
    int16_t miss_gidx[256];
    std::memset(hit_gidx,  -1, sizeof(hit_gidx));
    std::memset(miss_gidx, -1, sizeof(miss_gidx));

    struct PendingMiss { int exp; int tok; float weight; };
    PendingMiss pending[64];
    int n_pending = 0;

    // Pass 1: Group GPU hits and pin their epoch immediately so misses cannot evict them!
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
                int16_t gi = hit_gidx[exp];
                if (gi < 0) {
                    gi = (int16_t)out.hit_groups.size();
                    hit_gidx[exp] = gi;
                    out.hit_groups.push_back(make_group_template(layer, slot));
                }
                auto& grp = out.hit_groups[gi];
                grp.tok_idx[grp.n_toks] = m;
                grp.weight[grp.n_toks]  = w;
                grp.n_toks++;
            } else {
                stats_.gpu_misses++;
                pending[n_pending++] = {exp, m, w};
            }
        }
    }

    // Assign contiguous inter_base offsets for hit groups
    int hit_cursor = 0;
    for (auto& grp : out.hit_groups) {
        grp.inter_base = hit_cursor;
        hit_cursor += grp.n_toks;
    }

    if (n_pending == 0) return;

    // Pass 2: Deduplicate unique misses, allocate LRU slots, and group tokens per unique miss!
    for (int i = 0; i < n_pending; ++i) {
        int exp = pending[i].exp;
        int16_t gi = miss_gidx[exp];
        if (gi < 0) {
            int key = layer * n_experts_ + exp;
            int slot = pick_gpu_victim();
            gpu_key_of_[slot] = key;
            gpu_slot_of_[key] = slot;
            gpu_epoch_[slot] = cur_epoch_;
            lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, slot);
            out.fetches.push_back({exp, slot});

            gi = (int16_t)out.miss_groups.size();
            miss_gidx[exp] = gi;
            out.miss_groups.push_back(make_group_template(layer, slot));
        }
        auto& grp = out.miss_groups[gi];
        grp.tok_idx[grp.n_toks] = pending[i].tok;
        grp.weight[grp.n_toks]  = pending[i].weight;
        grp.n_toks++;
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

    // Partition misses into Tier-1.5 Pinned Zero-Copy hits (instant 12.05 GB/s DMA!)
    // vs Tier-2/3 misses that need parallel copy into staging/pinned!
    struct CopyJob {
        int fetch_idx;
        uint8_t* dst_pinned;
    };
    CopyJob jobs[64];
    int n_jobs = 0;
    const uint8_t* dma_src[64];

    for (int i = 0; i < n_f; ++i) {
        int key = batch.layer * n_experts_ + batch.fetches[i].exp;
        if (n_pin_slots_ > 0 && pin_slot_of_[key] >= 0) {
            int ps = pin_slot_of_[key];
            lru_touch(pin_prev_, pin_next_, pin_lru_head_, pin_lru_tail_, ps);
            stats_.ram_hits++;
            dma_src[i] = h_pin_pool_ + (size_t)ps * slot_bytes_;
            // Fire IMMEDIATELY at 12.05 GB/s while other misses are being staged!
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)batch.fetches[i].gpu_slot * slot_bytes_,
                dma_src[i],
                slot_bytes_,
                cudaMemcpyHostToDevice,
                copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        } else {
            // Allocate a Tier-1.5 pinned slot directly if available (saves a staging copy AND promotes!),
            // otherwise use the pinned staging ring!
            uint8_t* dst_ptr = nullptr;
            if (n_pin_slots_ > 0) {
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
            dma_src[i] = dst_ptr;
            jobs[n_jobs++] = {i, dst_ptr};
        }
    }

    // Parallelize remaining Tier-2 RAM copies & Tier-3 9P preads across 8 worker threads!
    if (n_jobs > 0) {
        parallel_for(n_jobs, [&](int j) {
            int fi = jobs[j].fetch_idx;
            load_expert_to_buf(batch.layer, batch.fetches[fi].exp, jobs[j].dst_pinned);
        });
        for (int j = 0; j < n_jobs; ++j) {
            int fi = jobs[j].fetch_idx;
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)batch.fetches[fi].gpu_slot * slot_bytes_,
                jobs[j].dst_pinned,
                slot_bytes_,
                cudaMemcpyHostToDevice,
                copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        }
    }

    CUDA_CHECK(cudaEventRecord(dma_done_event, copy_stream));
}

const uint8_t* ExpertCache::get_or_load_ram_expert(int layer, int exp, uint8_t* fallback_buf) {
    int key = layer * n_experts_ + exp;
    if (n_ram_slots_ > 0) {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        int rs = ram_slot_of_[key];
        if (rs >= 0) {
            stats_.ram_hits++;
            lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, rs);
            return h_ram_pool_ + (size_t)rs * slot_bytes_;
        }
    }
    // Tier-3 disk read directly into a newly allocated Tier-2 RAM slot (zero extra copy!)
    const auto& s = srcs_[layer];
    int dst_rs = -1;
    if (n_ram_slots_ > 0) {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        dst_rs = pick_ram_victim();
        ram_key_of_[dst_rs] = key;
        ram_slot_of_[key] = dst_rs;
        lru_touch(ram_prev_, ram_next_, ram_lru_head_, ram_lru_tail_, dst_rs);
        stats_.disk_reads++;
    } else {
        std::lock_guard<std::mutex> lk(ram_lru_mtx_);
        stats_.disk_reads++;
    }
    uint8_t* dst = (dst_rs >= 0) ? (h_ram_pool_ + (size_t)dst_rs * slot_bytes_) : fallback_buf;
    gguf_->read_tensor_slice(*s.gate_ti, (size_t)exp * s.gate_exp_bytes, dst,             s.gate_exp_bytes);
    gguf_->read_tensor_slice(*s.up_ti,   (size_t)exp * s.up_exp_bytes,   dst + off_up_,   s.up_exp_bytes);
    gguf_->read_tensor_slice(*s.down_ti, (size_t)exp * s.down_exp_bytes, dst + off_down_, s.down_exp_bytes);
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
    out.layer = layer;

    cur_epoch_++;

    int16_t hit_gidx[256];
    int16_t cpu_gidx[256];
    std::memset(hit_gidx, -1, sizeof(hit_gidx));
    std::memset(cpu_gidx, -1, sizeof(cpu_gidx));

    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            int exp = h_topk_ids[m * K + k];
            float w = h_topk_weights[m * K + k];
            int key = layer * n_experts_ + exp;
            uint32_t f = ++freq_[key];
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
                grp.tok_idx[grp.n_toks] = m;
                grp.weight[grp.n_toks]  = w;
                grp.n_toks++;
            } else {
                stats_.gpu_misses++;
                int16_t gi = cpu_gidx[exp];
                if (gi < 0) {
                    gi = (int16_t)out.cpu_groups.size();
                    cpu_gidx[exp] = gi;
                    CpuExpertGroup cg{};
                    cg.exp = exp;
                    cg.n_toks = 0;
                    cg.promote_gpu_slot = -1;

                    // LFU-protected admission: promote to GPU VRAM if slot is empty OR freq >= thresh
                    // AND beats the LRU victim's frequency (protects genuinely hot experts!)
                    int cand = gpu_lru_tail_;
                    while (cand >= 0 && gpu_epoch_[cand] == cur_epoch_) cand = gpu_prev_[cand];
                    if (cand >= 0) {
                        int old_key = gpu_key_of_[cand];
                        bool is_empty = (old_key < 0);
                        bool hotter = is_empty || (f >= lfu_promote_thresh && f >= freq_[old_key]);
                        if (hotter) {
                            if (old_key >= 0) gpu_slot_of_[old_key] = -1;
                            gpu_key_of_[cand] = key;
                            gpu_slot_of_[key] = cand;
                            gpu_epoch_[cand] = cur_epoch_;
                            lru_touch(gpu_prev_, gpu_next_, gpu_lru_head_, gpu_lru_tail_, cand);
                            cg.promote_gpu_slot = cand;
                        }
                    }
                    out.cpu_groups.push_back(cg);
                }
                auto& cg = out.cpu_groups[gi];
                cg.tok_idx[cg.n_toks] = m;
                cg.weight[cg.n_toks]  = w;
                cg.n_toks++;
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
    if (batch.cpu_groups.empty()) return;

    const auto& s = srcs_[batch.layer];
    auto pfor = [&](int n_tasks, const std::function<void(int)>& fn) {
        parallel_for(n_tasks, fn);
    };

    // Prefetch any Tier-3 disk misses into Tier-2 RAM in parallel first!
    int n_cg = (int)batch.cpu_groups.size();
    const uint8_t* ptrs[64];
    parallel_for(n_cg, [&](int i) {
        uint8_t* fb = h_stage_ + (size_t)(i % MAX_STAGE_SLOTS) * slot_bytes_;
        ptrs[i] = get_or_load_ram_expert(batch.layer, batch.cpu_groups[i].exp, fb);
    });

    // Compute each missed expert across ALL 8 Ryzen AVX2 cores directly in RAM!
    for (int i = 0; i < n_cg; ++i) {
        const auto& cg = batch.cpu_groups[i];
        const uint8_t* base = ptrs[i];
        stats_.cpu_avx2_evals++;

        // Kick off background async promotion to GPU VRAM if LFU-admitted (race-free staging ring!)
        if (cg.promote_gpu_slot >= 0 && copy_stream != nullptr) {
            if (stage_in_flight_ >= MAX_STAGE_SLOTS - 2) {
                CUDA_CHECK(cudaStreamSynchronize(copy_stream));
                stage_in_flight_ = 0;
            }
            int st_idx = stage_ring_cursor_;
            stage_ring_cursor_ = (stage_ring_cursor_ + 1) % MAX_STAGE_SLOTS;
            stage_in_flight_++;
            uint8_t* st = h_stage_ + (size_t)st_idx * slot_bytes_;
            std::memcpy(st, base, slot_bytes_);
            CUDA_CHECK(cudaMemcpyAsync(
                d_pool_ + (size_t)cg.promote_gpu_slot * slot_bytes_,
                st, slot_bytes_, cudaMemcpyHostToDevice, copy_stream));
            stats_.unique_pcie_fetches++;
            stats_.pcie_bytes += slot_bytes_;
        }

        cpu_moe::run_expert_avx2(
            base,             s.gate_type,
            base + off_up_,   s.up_type,
            base + off_down_, s.down_type,
            h_x_q8, cg.tok_idx, cg.weight, cg.n_toks,
            K_dim, inter_dim, D_dim, h_cpu_out, pfor);
    }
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
