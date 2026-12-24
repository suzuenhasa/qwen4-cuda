#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

class ExpertCache;

// Cache-Aware Speculative Decoding (CASD) Controller
//
// For a candidate DFlash2 proposal sequence [t_1, ..., t_K] after anchor t_0 with
// per-token confidences [p_1, ..., p_K], chooses the optimal verification horizon
// k* in {0, 1, ..., K} maximizing expected committed tokens per millisecond:
//
//   k* = argmax_{k in 0..K}  (1 + sum_{j=1..k} (prod_{i=1..j} p_i)^gamma)
//                            ------------------------------------------------
//                            T_base(k) + c_ram * U_ram(k) + c_disk * U_disk(k)
//
// where:
//   - U_ram(k), U_disk(k) are predicted deduplicated Tier-1.5/2 (RAM) and Tier-3 (disk)
//     expert misses across all 40 MoE layers from an Empirical-Bayes token-routing history
//     queried live against ExpertCache's 3-tier residency tables (~10-15 us on CPU).
//   - (T0, c_ram, c_disk) are self-calibrated online via exponentially-weighted 3x3
//     ridge-regularized normal equations (guaranteed SPD, zero manual hardware tuning).
//   - gamma is calibrated online via Brier-score SGD on verified draft outcomes.
//   - Selecting k* = 0 skips speculative verification (M=1, no state snapshot/replay)
//     when draft 1's expected gain does not justify its predicted miss cost.
//   - 100% lossless: never alters target greedy verification or output token distribution.
class CacheAwareSpecController {
public:
    static constexpr int N_LAYERS = 40;
    static constexpr int TOP_K    = 8;
    static constexpr int EXP_PER_TOK = N_LAYERS * TOP_K; // 320 bytes per cached token
    static constexpr size_t MAX_HIST_TOKENS = 16384;     // ~5.2 MB cap

    struct Telemetry {
        float T0_ms     = 30.0f;
        float c_ram_ms  = 0.35f;
        float c_disk_ms = 1.50f;
        float gamma     = 1.40f;
        int   n_decisions = 0;
        int   n_k0_skips  = 0;
        int   sum_k       = 0;
    };

    // Configure hardware-informed physical prior for (T0, c_ram, c_disk).
    // Safe to call whenever MoE execution mode changes; resets RLS normal equations to the new mode prior.
    void configure(bool hybrid_mode, double slot_mb, double pin_ratio);

    // Clear token-routing history and all online estimators (for clean benchmark isolation).
    void reset_session();

    // Reset only the per-generation decision counters (preserving learned hardware & token history).
    void reset_counters();

    // Record observed 40x8 expert routing for a token ID.
    void record_token_experts(int32_t tok_id, const uint8_t* exps_320);

    // Choose optimal horizon k* in [0 .. draft_toks.size()] given live ExpertCache residency.
    int select_horizon(int32_t anchor_tok,
                       const std::vector<int32_t>& draft_toks,
                       const std::vector<float>& draft_confs,
                       const ExpertCache& ecache);

    // Pure-math overload for deterministic unit testing without a live ExpertCache:
    // tier_of(layer, exp) returns 0 = VRAM hit, 1 = RAM/Pinned miss, 2 = Cold disk miss.
    template <typename TierFn>
    int select_horizon_with_tiers(int32_t anchor_tok,
                                  const std::vector<int32_t>& draft_toks,
                                  const std::vector<float>& draft_confs,
                                  TierFn&& tier_of);

    // Update miss EMAs, Brier confidence calibration gamma, and 3x3 ridge latency model after a step.
    void observe_step(int k_verified,
                      int n_accept,
                      const std::vector<float>& draft_confs,
                      const int* act_raw_ram,
                      const int* act_marg_ram,
                      const int* act_raw_disk,
                      const int* act_marg_disk,
                      double step_ms,
                      int total_u_ram,
                      int total_u_disk);

    Telemetry telemetry() const {
        Telemetry t;
        t.T0_ms       = (float)theta_[0];
        t.c_ram_ms    = (float)theta_[1];
        t.c_disk_ms   = (float)theta_[2];
        t.gamma       = gamma_;
        t.n_decisions = n_decisions_;
        t.n_k0_skips  = n_k0_skips_;
        t.sum_k       = sum_k_;
        return t;
    }

    size_t hist_size() const { return tok_hist_.size(); }

private:
    bool   configured_   = false;
    bool   hybrid_mode_  = false;
    double slot_mb_      = 1.02;
    double pin_ratio_    = 0.1;

    // Physical prior & learned latency parameters: theta = [T0, c_ram, c_disk]
    double c_tok_        = 1.0;  // marginal GPU compute per extra token within M=1..8 pass (ms)
    double k0_save_ms_   = 0.8;  // savings when k=0 skips snapshot/replay + multi-row LM head (ms)
    double tile2_ms_     = 1.5;  // small residual jump for M>=5 after Turing IMMA eliminates TILE_M=4 pass cliff
    double theta0_[3]    = {30.0, 0.35, 1.50};
    double theta_[3]     = {30.0, 0.35, 1.50};
    double lambda0_[3]   = {0.25, 2500.0, 400.0}; // prior precision weights on (T0, c_ram, c_disk)
    double A_[3][3]      = {};                    // exponentially-weighted Gram matrix
    double b_[3]         = {};                    // exponentially-weighted RHS

    // Empirical-Bayes miss statistics
    float ema_raw_ram_   = 90.0f;
    float ema_raw_disk_  = 5.0f;
    float ema_disc_[8]   = {1.0f, 0.65f, 0.55f, 0.50f, 0.46f, 0.43f, 0.40f, 0.38f};

    // Online Brier-score calibration exponent for cum_conf^gamma (boundary-calibrated on [0.15, 0.85])
    float gamma_         = 1.45f;

    // Session token -> 40x8 expert routing history
    std::unordered_map<int32_t, std::array<uint8_t, EXP_PER_TOK>> tok_hist_;

    // Decision counters
    int n_decisions_ = 0;
    int n_k0_skips_  = 0;
    int sum_k_       = 0;

    void init_rls_from_prior();
    void solve_3x3_clamped();
};

// Template implementation for both live ExpertCache and unit tests
template <typename TierFn>
int CacheAwareSpecController::select_horizon_with_tiers(int32_t anchor_tok,
                                                        const std::vector<int32_t>& draft_toks,
                                                        const std::vector<float>& draft_confs,
                                                        TierFn&& tier_of) {
    int K = (int)draft_toks.size();
    if (K <= 0) return 0;
    if (K > 7) K = 7;

    // Per-batch deduplication bitsets across 40 layers x 256 experts (1,280 B each, fits in L1!)
    uint64_t seen_ram[N_LAYERS * 4]  = {};
    uint64_t seen_disk[N_LAYERS * 4] = {};
    int n_unseen_prev = 0;

    auto predict_slot = [&](int m, int32_t tid, float& out_ram, float& out_disk) {
        auto it = tok_hist_.find(tid);
        if (it == tok_hist_.end()) {
            float d = ema_disc_[m];
            out_ram  = d * ema_raw_ram_;
            out_disk = d * ema_raw_disk_;
            n_unseen_prev++;
            return;
        }
        const auto& exps = it->second;
        int raw_ram = 0, marg_ram = 0;
        int raw_disk = 0, marg_disk = 0;
        for (int il = 0; il < N_LAYERS; ++il) {
            const uint8_t* row = exps.data() + il * TOP_K;
            uint64_t* ram_w  = seen_ram  + il * 4;
            uint64_t* disk_w = seen_disk + il * 4;
            for (int kk = 0; kk < TOP_K; ++kk) {
                int e = (int)row[kk];
                int tier = tier_of(il, e);
                if (tier == 0) continue; // Tier-1 VRAM hit!
                uint64_t bit = 1ULL << (e & 63);
                int wi = e >> 6;
                if (tier == 1) {
                    raw_ram++;
                    if (!(ram_w[wi] & bit)) {
                        ram_w[wi] |= bit;
                        marg_ram++;
                    }
                } else {
                    raw_disk++;
                    if (!(disk_w[wi] & bit)) {
                        disk_w[wi] |= bit;
                        marg_disk++;
                    }
                }
            }
        }
        if (m == 0) {
            out_ram  = 0.70f * (float)raw_ram  + 0.30f * ema_raw_ram_;
            out_disk = 0.70f * (float)raw_disk + 0.30f * ema_raw_disk_;
        } else {
            float d = ema_disc_[m];
            float r_hat = 0.70f * (float)raw_ram  + 0.30f * ema_raw_ram_;
            float d_hat = 0.70f * (float)raw_disk + 0.30f * ema_raw_disk_;
            // Account for overlap with any prior unseen tokens whose experts were not in seen_ram/seen_disk!
            float unseen_disc = ema_disc_[n_unseen_prev < 8 ? n_unseen_prev : 7];
            float adj_marg_ram  = (float)marg_ram  * unseen_disc;
            float adj_marg_disk = (float)marg_disk * unseen_disc;
            out_ram  = 0.45f * adj_marg_ram  + 0.55f * (d * r_hat);
            out_disk = 0.45f * adj_marg_disk + 0.55f * (d * d_hat);
        }
    };

    float u_ram = 0.0f, u_disk = 0.0f;
    predict_slot(0, anchor_tok, u_ram, u_disk);

    double T0     = theta_[0];
    double c_ram  = theta_[1];
    double c_disk = theta_[2];

    // Horizon k = 0: verify only anchor token (M=1, saves snapshot/replay + multi-row LM head)
    double t0 = (T0 - k0_save_ms_) + c_ram * (double)u_ram + c_disk * (double)u_disk;
    if (t0 < 1.0) t0 = 1.0;
    int    best_k = 0;
    double best_v = 1.0 / t0;

    double etok = 1.0;
    double cum_conf = 1.0;
    for (int m = 1; m <= K; ++m) {
        double p_tok = (double)draft_confs[m - 1];
        if (p_tok < 1e-6) p_tok = 1e-6;
        if (p_tok > 1.0)  p_tok = 1.0;
        cum_conf *= p_tok;
        etok += std::pow(cum_conf, (double)gamma_);

        float dm_ram = 0.0f, dm_disk = 0.0f;
        predict_slot(m, draft_toks[m - 1], dm_ram, dm_disk);
        u_ram  += dm_ram;
        u_disk += dm_disk;

        double tk = T0 + c_tok_ * (double)m + ((m >= 4) ? tile2_ms_ : 0.0)
                  + c_ram * (double)u_ram + c_disk * (double)u_disk;
        if (tk < 1.0) tk = 1.0;
        double v = etok / tk;
        if (v > best_v) {
            best_v = v;
            best_k = m;
        }
    }

    n_decisions_++;
    if (best_k == 0) n_k0_skips_++;
    sum_k_ += best_k;
    return best_k;
}
