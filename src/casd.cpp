#include "casd.h"
#include "expert_cache.h"
#include <algorithm>
#include <cmath>
#include <cstring>

void CacheAwareSpecController::configure(bool hybrid_mode, double slot_mb, double pin_ratio) {
    if (configured_ && hybrid_mode_ == hybrid_mode &&
        std::fabs(slot_mb_ - slot_mb) < 1e-3 && std::fabs(pin_ratio_ - pin_ratio) < 1e-3) {
        return;
    }
    configured_  = true;
    hybrid_mode_ = hybrid_mode;
    slot_mb_     = std::max(0.25, slot_mb);
    pin_ratio_   = std::clamp(pin_ratio, 0.0, 1.0);

    // Hardware-informed physical prior (matches measured RTX 2070 Linux & WSL2 regimes closely at step 0!)
    double T0 = (pin_ratio_ > 0.5) ? 24.0 : 32.0;
    double c_ram = hybrid_mode_
        ? (0.25 * slot_mb_)
        : ((0.13 * pin_ratio_ + 0.38 * (1.0 - pin_ratio_)) * slot_mb_);
    double c_disk = std::max(1.2, 4.0 * c_ram);

    theta0_[0] = T0;
    theta0_[1] = c_ram;
    theta0_[2] = c_disk;
    c_tok_     = (pin_ratio_ > 0.5) ? 0.8 : 1.0;
    tile2_ms_  = (pin_ratio_ > 0.5) ? 4.5 : 6.0;

    // Gentle ridge priors (~2% of steady-state Gram variance at lam=0.96):
    // guarantees strict SPD stability when u_disk==0 without biasing converged slopes!
    lambda0_[0] = 0.25;
    lambda0_[1] = 1500.0;
    lambda0_[2] = 150.0;

    init_rls_from_prior();
}

void CacheAwareSpecController::init_rls_from_prior() {
    std::memset(A_, 0, sizeof(A_));
    std::memset(b_, 0, sizeof(b_));
    for (int i = 0; i < 3; ++i) {
        theta_[i] = theta0_[i];
        A_[i][i]  = lambda0_[i];
        b_[i]     = lambda0_[i] * theta0_[i];
    }
}

void CacheAwareSpecController::reset_session() {
    tok_hist_.clear();
    ema_raw_ram_  = 90.0f;
    ema_raw_disk_ = 5.0f;
    const float init_d[8] = {1.0f, 0.65f, 0.55f, 0.50f, 0.46f, 0.43f, 0.40f, 0.38f};
    std::memcpy(ema_disc_, init_d, sizeof(ema_disc_));
    gamma_ = 1.45f;
    reset_counters();
    if (configured_) init_rls_from_prior();
}

void CacheAwareSpecController::reset_counters() {
    n_decisions_ = 0;
    n_k0_skips_  = 0;
    sum_k_       = 0;
}

void CacheAwareSpecController::record_token_experts(int32_t tok_id, const uint8_t* exps_320) {
    auto it = tok_hist_.find(tok_id);
    if (it != tok_hist_.end()) {
        std::memcpy(it->second.data(), exps_320, EXP_PER_TOK);
        return;
    }
    if (tok_hist_.size() >= MAX_HIST_TOKENS) {
        // Simple O(1) eviction of bucket front if cap reached (~5 MB ceiling)
        tok_hist_.erase(tok_hist_.begin());
    }
    auto& dst = tok_hist_[tok_id];
    std::memcpy(dst.data(), exps_320, EXP_PER_TOK);
}

int CacheAwareSpecController::select_horizon(int32_t anchor_tok,
                                             const std::vector<int32_t>& draft_toks,
                                             const std::vector<float>& draft_confs,
                                             const ExpertCache& ecache) {
    return select_horizon_with_tiers(
        anchor_tok, draft_toks, draft_confs,
        [&ecache](int layer, int exp) -> int {
            if (ecache.is_in_vram(layer, exp)) return 0;
            if (ecache.is_in_ram_or_pin(layer, exp)) return 1;
            return 2;
        });
}

void CacheAwareSpecController::solve_3x3_clamped() {
    // 3x3 Cholesky solve on SPD matrix A_ * theta = b_
    double L[3][3] = {};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A_[i][j];
            for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-12) return; // keep prior theta_ on degeneracy
                L[i][j] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[3] = {};
    for (int i = 0; i < 3; ++i) {
        double s = b_[i];
        for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    double x[3] = {};
    for (int i = 2; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < 3; ++k) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
    }
    // Enforce physically valid parameter bounds
    theta_[0] = std::clamp(x[0], 10.0, 120.0);
    theta_[1] = std::clamp(x[1], 0.04, 3.0);
    theta_[2] = std::clamp(x[2], std::max(0.30, theta_[1]), 15.0);
}

void CacheAwareSpecController::observe_step(int k_verified,
                                            int n_accept,
                                            const std::vector<float>& draft_confs,
                                            const int* act_raw_ram,
                                            const int* act_marg_ram,
                                            const int* act_raw_disk,
                                            const int* act_marg_disk,
                                            double step_ms,
                                            int total_u_ram,
                                            int total_u_disk) {
    // 1. Update Empirical-Bayes per-token raw miss EMAs and positional marginal discount d(m)
    int M = k_verified + 1;
    for (int m = 0; m < M && m < 8; ++m) {
        ema_raw_ram_  = 0.94f * ema_raw_ram_  + 0.06f * (float)act_raw_ram[m];
        ema_raw_disk_ = 0.94f * ema_raw_disk_ + 0.06f * (float)act_raw_disk[m];
        int raw_tot  = act_raw_ram[m]  + act_raw_disk[m];
        int marg_tot = act_marg_ram[m] + act_marg_disk[m];
        if (m >= 1 && raw_tot >= 8) {
            float ratio = std::clamp((float)marg_tot / (float)raw_tot, 0.15f, 1.0f);
            ema_disc_[m] = 0.95f * ema_disc_[m] + 0.05f * ratio;
        }
    }

    // 2. Boundary-focused online Brier-score SGD for cum_conf^gamma calibration
    //    Restricting updates to [0.15, 0.85] prevents selection bias from 0.95-0.99 easy prefixes!
    double cum_conf = 1.0;
    for (int m = 1; m <= k_verified && m <= (int)draft_confs.size(); ++m) {
        double p_tok = std::clamp((double)draft_confs[m - 1], 1e-4, 0.9999);
        cum_conf *= p_tok;
        if (cum_conf >= 0.15 && cum_conf <= 0.85) {
            double p  = std::pow(cum_conf, (double)gamma_);
            double y  = (m <= n_accept) ? 1.0 : 0.0;
            double grad = (p - y) * p * std::log(cum_conf);
            gamma_ = std::clamp(gamma_ - (float)(0.04 * grad), 1.15f, 2.20f);
        }
    }

    // 3. Exponentially-weighted 3x3 ridge normal equations for [T0, c_ram, c_disk]
    if (step_ms <= 0.5 || step_ms > 20000.0) return;
    double base_adj = (k_verified == 0)
        ? (-k0_save_ms_)
        : (c_tok_ * (double)k_verified + ((k_verified >= 4) ? tile2_ms_ : 0.0));
    double y_adj = step_ms - base_adj;
    double x[3] = {1.0, (double)std::max(0, total_u_ram), (double)std::max(0, total_u_disk)};
    double pred = x[0] * theta_[0] + x[1] * theta_[1] + x[2] * theta_[2];
    // Reject single-step OS scheduling spikes (> 4x predicted)
    if (y_adj > 4.0 * std::max(25.0, pred)) {
        y_adj = 4.0 * std::max(25.0, pred);
    }

    const double lam = 0.96;
    const double one_m_lam = 1.0 - lam;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            A_[i][j] = lam * A_[i][j] + x[i] * x[j];
        }
        A_[i][i] += one_m_lam * lambda0_[i];
        b_[i] = lam * b_[i] + x[i] * y_adj + one_m_lam * lambda0_[i] * theta0_[i];
    }
    solve_3x3_clamped();
}
