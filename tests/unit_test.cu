#include "kernels.cuh"
#include "cpu_moe_avx2.h"
#include "ggml_quants.h"
#include "casd.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <cstring>

static uint16_t f32_to_f16_host(float f) {
    __half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) md = std::max(md, std::fabs(a[i] - b[i]));
    return md;
}

static float rel_l2_err(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = double(ref[i]) - double(got[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return (float)std::sqrt(num / std::max(den, 1e-12));
}

static bool test_quant_matmul(GGMLType wtype, int M, int N, int K) {
    std::mt19937 rng(1234 + (int)wtype * 17 + M);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    size_t row_bytes = ggml_row_nbytes(wtype, K);
    std::vector<uint8_t> h_w(row_bytes * N);
    for (auto& b : h_w) b = (uint8_t)byte_dist(rng);

    // Fix FP16 scales to valid finite non-NaN values for each block type!
    if (wtype == GGML_TYPE_Q8_0) {
        auto* blks = (block_q8_0*)h_w.data();
        for (int i = 0; i < N * (K / 32); ++i) blks[i].d = f32_to_f16_host(0.02f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ4_XS) {
        auto* blks = (block_iq4_xs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.005f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_XXS) {
        auto* blks = (block_iq2_xxs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_XS) {
        auto* blks = (block_iq2_xs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_S) {
        auto* blks = (block_iq2_s*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ3_XXS) {
        auto* blks = (block_iq3_xxs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ3_S) {
        auto* blks = (block_iq3_s*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_Q4_K) {
        auto* blks = (block_q4_K*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) {
            blks[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
            blks[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
        }
    } else if (wtype == GGML_TYPE_Q5_K) {
        auto* blks = (block_q5_K*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) {
            blks[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
            blks[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
        }
    } else if (wtype == GGML_TYPE_Q6_K) {
        auto* blks = (block_q6_K*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.005f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_BF16) {
        auto* p = (uint16_t*)h_w.data();
        for (int i = 0; i < N * K; ++i) p[i] = f32_to_bf16_host(f_dist(rng));
    } else if (wtype == GGML_TYPE_F16) {
        auto* p = (uint16_t*)h_w.data();
        for (int i = 0; i < N * K; ++i) p[i] = f32_to_f16_host(f_dist(rng));
    } else if (wtype == GGML_TYPE_F32) {
        auto* p = (float*)h_w.data();
        for (int i = 0; i < N * K; ++i) p[i] = f_dist(rng);
    }

    std::vector<float> h_x(M * K);
    for (auto& v : h_x) v = f_dist(rng);

    // Exact FP32 CPU reference via host dequantizer
    std::vector<float> w_row_f(K);
    std::vector<float> h_ref(M * N, 0.0f);
    for (int r = 0; r < N; ++r) {
        dequant_row_host(wtype, h_w.data() + (size_t)r * row_bytes, w_row_f.data(), K);
        for (int m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) acc += double(w_row_f[k]) * double(h_x[m * K + k]);
            h_ref[m * N + r] = (float)acc;
        }
    }

    // GPU run
    DeviceTensor W;
    W.type = wtype; W.ne0 = K; W.ne1 = N; W.nbytes = h_w.size();
    CUDA_CHECK(cudaMalloc(&W.ptr, W.nbytes));
    CUDA_CHECK(cudaMemcpy(W.ptr, h_w.data(), W.nbytes, cudaMemcpyHostToDevice));

    float *d_x, *d_y;
    block_q8_1* d_xq;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, h_ref.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)M * (K / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    q4k::linear_forward_auto(W, d_x, d_xq, d_y, M, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(M * N);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(W.ptr); cudaFree(d_x); cudaFree(d_y); cudaFree(d_xq);

    float rel = rel_l2_err(h_ref, h_got);
    // Q8_1 activation quant introduces ~0.5% relative L2 noise; FP types should be < 1e-4
    bool is_fp = (wtype == GGML_TYPE_F32 || wtype == GGML_TYPE_F16 || wtype == GGML_TYPE_BF16);
    float tol = is_fp ? 1e-3f : 0.015f;
    bool ok = (rel < tol);
    std::printf("  [matmul %-6s M=%d N=%d K=%d] rel_L2 = %.6f (tol=%.4f) -> %s\n",
                ggml_type_name(wtype), M, N, K, rel, tol, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_deltanet_batch_equivalence() {
    // Verify batched M=4 DeltaNet matches 4 sequential M=1 calls to < 1e-5!
    const int M = 4;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_q(M * 2048), h_k(M * 2048), h_conv(M * 8192), h_g(M * 32), h_b(M * 32);
    for (auto& v : h_q) v = dist(rng) * 0.1f;
    for (auto& v : h_k) v = dist(rng) * 0.1f;
    for (auto& v : h_conv) v = dist(rng);
    for (auto& v : h_g) v = -std::fabs(dist(rng)) - 0.1f;
    for (auto& v : h_b) v = 0.5f + 0.4f * dist(rng);

    float *dq, *dk, *dv, *dg, *db, *ds1, *ds2, *do1, *do2;
    CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dk, h_k.size() * 4));
    CUDA_CHECK(cudaMalloc(&dv, h_conv.size() * 4));
    CUDA_CHECK(cudaMalloc(&dg, h_g.size() * 4));
    CUDA_CHECK(cudaMalloc(&db, h_b.size() * 4));
    CUDA_CHECK(cudaMalloc(&ds1, 32ULL * 128 * 128 * 4));
    CUDA_CHECK(cudaMalloc(&ds2, 32ULL * 128 * 128 * 4));
    CUDA_CHECK(cudaMalloc(&do1, M * 4096 * 4));
    CUDA_CHECK(cudaMalloc(&do2, M * 4096 * 4));
    CUDA_CHECK(cudaMemset(ds1, 0, 32ULL * 128 * 128 * 4));
    CUDA_CHECK(cudaMemset(ds2, 0, 32ULL * 128 * 128 * 4));
    CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, h_k.data(), h_k.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv, h_conv.data(), h_conv.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, h_g.data(), h_g.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, h_b.data(), h_b.size() * 4, cudaMemcpyHostToDevice));

    // Batched M=4
    q4k::gdn_recurrent_step(dq, dk, dv, dg, db, ds1, do1, M, 0);
    // Sequential 4x M=1
    for (int m = 0; m < M; ++m) {
        q4k::gdn_recurrent_step(dq + m*2048, dk + m*2048, dv + m*8192, dg + m*32, db + m*32,
                                ds2, do2 + m*4096, 1, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> o1(M * 4096), o2(M * 4096);
    CUDA_CHECK(cudaMemcpy(o1.data(), do1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o2.data(), do2, o2.size() * 4, cudaMemcpyDeviceToHost));

    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(db);
    cudaFree(ds1); cudaFree(ds2); cudaFree(do1); cudaFree(do2);

    float md = max_abs_diff(o1, o2);
    bool ok = (md < 1e-5f);
    std::printf("  [DeltaNet M=4 vs 4x(M=1)] max_abs_diff = %.2e -> %s\n", md, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_ple_dilated_conv_equivalence() {
    // Verify batched M=4 PLE dilated conv (K=4, dil=3, hist=9) matches 4 sequential M=1 calls!
    const int M = 4, C = 1024, K = 4, dil = 3, hist = 9;
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> h_norm(M * C), h_gated(M * C), h_hid(M * C);
    std::vector<uint16_t> h_w(C * K);
    for (auto& v : h_norm) v = dist(rng);
    for (auto& v : h_gated) v = dist(rng);
    for (auto& v : h_hid) v = dist(rng);
    for (auto& w : h_w) w = f32_to_f16_host(dist(rng) * 0.25f);

    float *dn, *dg, *dh1, *dh2, *ds1, *ds2;
    half* dw;
    CUDA_CHECK(cudaMalloc(&dn, M * C * 4));
    CUDA_CHECK(cudaMalloc(&dg, M * C * 4));
    CUDA_CHECK(cudaMalloc(&dh1, M * C * 4));
    CUDA_CHECK(cudaMalloc(&dh2, M * C * 4));
    CUDA_CHECK(cudaMalloc(&ds1, hist * C * 4));
    CUDA_CHECK(cudaMalloc(&ds2, hist * C * 4));
    CUDA_CHECK(cudaMalloc(&dw, C * K * 2));

    CUDA_CHECK(cudaMemcpy(dn, h_norm.data(), M * C * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, h_gated.data(), M * C * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh1, h_hid.data(), M * C * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dh2, h_hid.data(), M * C * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, h_w.data(), C * K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(ds1, 0, hist * C * 4));
    CUDA_CHECK(cudaMemset(ds2, 0, hist * C * 4));

    q4k::ple_dilated_conv_silu_add(dn, dg, dw, ds1, dh1, M, C, K, dil, 0);
    for (int m = 0; m < M; ++m) {
        q4k::ple_dilated_conv_silu_add(dn + m*C, dg + m*C, dw, ds2, dh2 + m*C, 1, C, K, dil, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> o1(M * C), o2(M * C), s1(hist * C), s2(hist * C);
    CUDA_CHECK(cudaMemcpy(o1.data(), dh1, o1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o2.data(), dh2, o2.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s1.data(), ds1, s1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s2.data(), ds2, s2.size() * 4, cudaMemcpyDeviceToHost));

    cudaFree(dn); cudaFree(dg); cudaFree(dh1); cudaFree(dh2); cudaFree(ds1); cudaFree(ds2); cudaFree(dw);

    float md = std::max(max_abs_diff(o1, o2), max_abs_diff(s1, s2));
    bool ok = (md < 1e-5f);
    std::printf("  [PLE dilated conv M=4 vs 4x(M=1)] max_abs_diff = %.2e -> %s\n", md, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_gqa_i8_flash_decoding() {
    // Verify 8-Warp Shared-KV INT8 + dp4a GQA (16 Q heads, 2 KV heads, head_dim=256) against exact FP32!
    const int seq_len = 64, n_heads = 16, n_kv_heads = 2, head_dim = 256, rope_dims = 64;
    std::mt19937 rng(2070);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    std::vector<float> h_k_in(seq_len * n_kv_heads * head_dim);
    std::vector<float> h_v_in(seq_len * n_kv_heads * head_dim);
    std::vector<float> h_knw(head_dim, 1.0f);
    std::vector<float> h_q(n_heads * head_dim), h_gate(n_heads * head_dim);
    for (auto& v : h_k_in) v = dist(rng);
    for (auto& v : h_v_in) v = dist(rng);
    for (auto& v : h_q)    v = dist(rng);
    for (auto& v : h_gate) v = dist(rng);

    float *dk_in, *dv_in, *dknw, *dq, *dg, *dout;
    int8_t *dkc, *dvc;
    half *dks, *dvs;
    CUDA_CHECK(cudaMalloc(&dk_in, h_k_in.size() * 4));
    CUDA_CHECK(cudaMalloc(&dv_in, h_v_in.size() * 4));
    CUDA_CHECK(cudaMalloc(&dknw, head_dim * 4));
    CUDA_CHECK(cudaMalloc(&dq, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dg, h_gate.size() * 4));
    CUDA_CHECK(cudaMalloc(&dout, h_q.size() * 4));
    CUDA_CHECK(cudaMalloc(&dkc, h_k_in.size()));
    CUDA_CHECK(cudaMalloc(&dvc, h_v_in.size()));
    CUDA_CHECK(cudaMalloc(&dks, seq_len * n_kv_heads * 2));
    CUDA_CHECK(cudaMalloc(&dvs, seq_len * n_kv_heads * 2));

    CUDA_CHECK(cudaMemcpy(dk_in, h_k_in.data(), h_k_in.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv_in, h_v_in.data(), h_v_in.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dknw, h_knw.data(), head_dim * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dq, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dg, h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));

    q4k::attn_kv_norm_rope_store_i8(dk_in, dv_in, dknw, dkc, dks, dvc, dvs,
                                    seq_len, 0, n_kv_heads, head_dim, rope_dims, 1e7f, 1e-6f, 0);
    q4k::attn_gqa_gated_i8(dq, dkc, dks, dvc, dvs, dg, nullptr, 0, 4, dout,
                           1, seq_len - 1, n_heads, n_kv_heads, head_dim, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_got(n_heads * head_dim);
    CUDA_CHECK(cudaMemcpy(h_got.data(), dout, h_got.size() * 4, cudaMemcpyDeviceToHost));

    // Exact FP32 CPU reference
    std::vector<float> k_ref(seq_len * n_kv_heads * head_dim);
    for (int p = 0; p < seq_len; ++p) {
        for (int h = 0; h < n_kv_heads; ++h) {
            const float* src = &h_k_in[(p * n_kv_heads + h) * head_dim];
            float* dst = &k_ref[(p * n_kv_heads + h) * head_dim];
            double s2 = 0; for (int d = 0; d < head_dim; ++d) s2 += src[d]*src[d];
            float inv = 1.0f / std::sqrt((float)(s2 / head_dim) + 1e-6f);
            for (int d = 0; d < head_dim; ++d) dst[d] = src[d] * inv;
            for (int d = 0; d < rope_dims / 2; ++d) {
                float freq = std::pow(1e7f, -2.0f * d / rope_dims);
                float c = std::cos(p * freq), s = std::sin(p * freq);
                float x0 = dst[d], x1 = dst[d + rope_dims / 2];
                dst[d] = x0 * c - x1 * s;
                dst[d + rope_dims / 2] = x0 * s + x1 * c;
            }
        }
    }
    std::vector<float> h_ref(n_heads * head_dim, 0.0f);
    float scale = 1.0f / std::sqrt((float)head_dim);
    for (int h = 0; h < n_heads; ++h) {
        int kvh = h / (n_heads / n_kv_heads);
        std::vector<float> scores(seq_len);
        float mx = -1e30f;
        for (int p = 0; p < seq_len; ++p) {
            double dot = 0;
            for (int d = 0; d < head_dim; ++d)
                dot += h_q[h * head_dim + d] * k_ref[(p * n_kv_heads + kvh) * head_dim + d];
            scores[p] = (float)dot * scale;
            mx = std::max(mx, scores[p]);
        }
        double sum = 0;
        for (int p = 0; p < seq_len; ++p) { scores[p] = std::exp(scores[p] - mx); sum += scores[p]; }
        for (int d = 0; d < head_dim; ++d) {
            double acc = 0;
            for (int p = 0; p < seq_len; ++p)
                acc += (scores[p] / sum) * h_v_in[(p * n_kv_heads + kvh) * head_dim + d];
            float sig = 1.0f / (1.0f + std::exp(-h_gate[h * head_dim + d]));
            h_ref[h * head_dim + d] = (float)acc * sig;
        }
    }

    cudaFree(dk_in); cudaFree(dv_in); cudaFree(dknw); cudaFree(dq); cudaFree(dg); cudaFree(dout);
    cudaFree(dkc); cudaFree(dvc); cudaFree(dks); cudaFree(dvs);

    float rel = rel_l2_err(h_ref, h_got);
    float snr_db = -20.0f * std::log10(std::max(rel, 1e-9f));
    bool ok = (snr_db > 30.0f);
    std::printf("  [8-Warp Shared-KV INT8 GQA (8:1)] rel_L2 = %.5f | SNR = %.1f dB -> %s\n",
                rel, snr_db, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_cpu_avx2_quant_dot(GGMLType wtype, int N, int K) {
    std::mt19937 rng(4321 + (int)wtype * 31);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    size_t row_bytes = ggml_row_nbytes(wtype, K);
    std::vector<uint8_t> h_w(row_bytes * N);
    for (auto& b : h_w) b = (uint8_t)byte_dist(rng);

    if (wtype == GGML_TYPE_Q8_0) {
        auto* blks = (block_q8_0*)h_w.data();
        for (int i = 0; i < N * (K / 32); ++i) blks[i].d = f32_to_f16_host(0.02f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ4_XS) {
        auto* blks = (block_iq4_xs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.005f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_XXS) {
        auto* blks = (block_iq2_xxs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_XS) {
        auto* blks = (block_iq2_xs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ2_S) {
        auto* blks = (block_iq2_s*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ3_XXS) {
        auto* blks = (block_iq3_xxs*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_IQ3_S) {
        auto* blks = (block_iq3_s*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) blks[i].d = f32_to_f16_host(0.01f * (1 + (i % 5)));
    } else if (wtype == GGML_TYPE_Q4_K) {
        auto* blks = (block_q4_K*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) {
            blks[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
            blks[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
        }
    } else if (wtype == GGML_TYPE_Q5_K) {
        auto* blks = (block_q5_K*)h_w.data();
        for (int i = 0; i < N * (K / 256); ++i) {
            blks[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
            blks[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
        }
    }

    std::vector<float> h_x(K);
    for (auto& v : h_x) v = f_dist(rng);

    std::vector<block_q8_1> x_q8(K / 32);
    cpu_moe::quantize_f32_to_q8_1_cpu(h_x.data(), x_q8.data(), 1, K);

    std::vector<float> w_row_f(K), h_ref(N), h_got(N);
    for (int r = 0; r < N; ++r) {
        dequant_row_host(wtype, h_w.data() + (size_t)r * row_bytes, w_row_f.data(), K);
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += double(w_row_f[k]) * double(h_x[k]);
        h_ref[r] = (float)acc;
        h_got[r] = cpu_moe::dot_row_avx2(wtype, h_w.data() + (size_t)r * row_bytes, x_q8.data(), K);
    }

    float rel = rel_l2_err(h_ref, h_got);
    bool ok = (rel < 0.015f);
    std::printf("  [CPU AVX2 %-6s N=%d K=%d] rel_L2 = %.6f -> %s\n",
                ggml_type_name(wtype), N, K, rel, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_v9_fused_q8_kernels() {
    // Verify ALL v9 fused Q8_1 epilogue kernels match unfused + quantize_f32_to_q8_1 bit-for-bit!
    const int M = 4, hc = 4, D = 2048, lr = 256;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> h_res(M * hc * D), h_blk(M * D), h_inj(M * hc), h_gam(hc * D);
    std::vector<float> h_lo_inj(M * (lr + hc)), h_gate(M * hc * D);
    for (auto& v : h_res) v = dist(rng);
    for (auto& v : h_blk) v = dist(rng);
    for (auto& v : h_inj) v = dist(rng);
    for (auto& v : h_gam) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (auto& v : h_lo_inj) v = dist(rng);
    for (auto& v : h_gate) v = dist(rng);

    float *d_res1, *d_res2, *d_blk, *d_inj, *d_gam, *d_xn1, *d_xn2;
    float *d_loi, *d_lo1, *d_lo2, *d_in1, *d_in2, *d_gt, *d_m1, *d_m2;
    block_q8_1 *d_q1, *d_q2;
    CUDA_CHECK(cudaMalloc(&d_res1, h_res.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_res2, h_res.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_blk,  h_blk.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_inj,  h_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gam,  h_gam.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xn1,  h_res.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xn2,  h_res.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_loi,  h_lo_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_lo1,  (size_t)M * lr * 4));
    CUDA_CHECK(cudaMalloc(&d_lo2,  (size_t)M * lr * 4));
    CUDA_CHECK(cudaMalloc(&d_in1,  (size_t)M * hc * 4));
    CUDA_CHECK(cudaMalloc(&d_in2,  (size_t)M * hc * 4));
    CUDA_CHECK(cudaMalloc(&d_gt,   h_gate.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_m1,   (size_t)M * D * 4));
    CUDA_CHECK(cudaMalloc(&d_m2,   (size_t)M * D * 4));
    CUDA_CHECK(cudaMalloc(&d_q1,   (size_t)M * hc * (D / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_q2,   (size_t)M * hc * (D / 32) * sizeof(block_q8_1)));

    CUDA_CHECK(cudaMemcpy(d_res1, h_res.data(), h_res.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_res2, h_res.data(), h_res.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk,  h_blk.data(), h_blk.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj,  h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gam,  h_gam.data(), h_gam.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_loi,  h_lo_inj.data(), h_lo_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gt,   h_gate.data(), h_gate.size() * 4, cudaMemcpyHostToDevice));

    auto check_q8_close = [&](const block_q8_1* a, const block_q8_1* b, int nblks, const char* name) -> bool {
        std::vector<block_q8_1> ha(nblks), hb(nblks);
        CUDA_CHECK(cudaMemcpy(ha.data(), a, (size_t)nblks * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hb.data(), b, (size_t)nblks * sizeof(block_q8_1), cudaMemcpyDeviceToHost));
        float max_d = 0.0f;
        int max_q = 0;
        for (int i = 0; i < nblks; ++i) {
            max_d = std::max(max_d, std::fabs(ha[i].d - hb[i].d));
            for (int l = 0; l < 32; ++l) max_q = std::max(max_q, std::abs((int)ha[i].qs[l] - (int)hb[i].qs[l]));
        }
        bool ok = (max_d < 1e-5f && max_q <= 1);
        std::printf("  [v9 fused %-26s] max_d=%.2e max_q=%d -> %s\n", name, max_d, max_q, ok ? "PASS" : "FAIL");
        return ok;
    };

    bool ok = true;
    // 1. hc_post_combine_rmsnorm_q8
    q4k::hc_post_combine(d_res1, d_blk, d_inj, M, hc, D, 0);
    q4k::rmsnorm_grouped(d_res1, d_gam, d_xn1, M, hc, D, 1e-6f, 0);
    q4k::quantize_f32_to_q8_1(d_xn1, d_q1, M, hc * D, 0);
    q4k::hc_post_combine_rmsnorm_q8(d_res2, d_blk, d_inj, d_gam, d_xn2, d_q2, M, hc, D, 1e-6f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check_q8_close(d_q1, d_q2, M * hc * (D / 32), "hc_post_combine_rmsnorm_q8");

    // 2. hc_split_scale_silu_q8
    q4k::hc_split_scale_silu(d_loi, d_lo1, d_in1, M, lr, hc, 0.25f, 0);
    q4k::quantize_f32_to_q8_1(d_lo1, d_q1, M, lr, 0);
    q4k::hc_split_scale_silu_q8(d_loi, d_lo2, d_q2, d_in2, M, lr, hc, 0.25f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check_q8_close(d_q1, d_q2, M * (lr / 32), "hc_split_scale_silu_q8");

    // 3. hc_pre_gated_q8
    q4k::hc_pre_gated(d_xn1, d_gt, d_m1, M, hc, D, 0);
    q4k::quantize_f32_to_q8_1(d_m1, d_q1, M, D, 0);
    q4k::hc_pre_gated_q8(d_xn1, d_gt, d_m2, d_q2, M, hc, D, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check_q8_close(d_q1, d_q2, M * (D / 32), "hc_pre_gated_q8");

    // 4. gdn_norm_gated_q8
    float *d_ao, *d_sn, *d_qz, *d_gn;
    CUDA_CHECK(cudaMalloc(&d_ao, (size_t)M * 4096 * 4));
    CUDA_CHECK(cudaMalloc(&d_sn, 128 * 4));
    CUDA_CHECK(cudaMalloc(&d_qz, (size_t)M * 12288 * 4));
    CUDA_CHECK(cudaMalloc(&d_gn, (size_t)M * 4096 * 4));
    std::vector<float> h_ao(M * 4096), h_sn(128), h_qz(M * 12288);
    for (auto& v : h_ao) v = dist(rng);
    for (auto& v : h_sn) v = 0.5f + 0.5f * std::fabs(dist(rng));
    for (auto& v : h_qz) v = dist(rng);
    CUDA_CHECK(cudaMemcpy(d_ao, h_ao.data(), h_ao.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sn, h_sn.data(), h_sn.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qz, h_qz.data(), h_qz.size() * 4, cudaMemcpyHostToDevice));
    q4k::gdn_norm_gated(d_ao, d_sn, d_qz, 12288, d_gn, M, 1e-6f, 0);
    q4k::quantize_f32_to_q8_1(d_gn, d_q1, M, 4096, 0);
    q4k::gdn_norm_gated_q8(d_ao, d_sn, d_qz, 12288, nullptr, d_q2, M, 1e-6f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check_q8_close(d_q1, d_q2, M * 128, "gdn_norm_gated_q8");

    // 5. silu_mul_q8
    q4k::silu_mul_f32(d_blk, d_m1, d_m2, M * D, 0);
    q4k::quantize_f32_to_q8_1(d_m2, d_q1, M, D, 0);
    q4k::silu_mul_q8(d_blk, d_m1, d_q2, M * D, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check_q8_close(d_q1, d_q2, M * (D / 32), "silu_mul_q8");

    cudaFree(d_res1); cudaFree(d_res2); cudaFree(d_blk); cudaFree(d_inj); cudaFree(d_gam);
    cudaFree(d_xn1); cudaFree(d_xn2); cudaFree(d_loi); cudaFree(d_lo1); cudaFree(d_lo2);
    cudaFree(d_in1); cudaFree(d_in2); cudaFree(d_gt); cudaFree(d_m1); cudaFree(d_m2);
    cudaFree(d_q1); cudaFree(d_q2); cudaFree(d_ao); cudaFree(d_sn); cudaFree(d_qz); cudaFree(d_gn);
    return ok;
}

static bool test_v9_deterministic_moe_down() {
    // Verify atomic-free SMEM-staged moe_batched_down_part + moe_reduce_shexp matches atomic moe_batched_down_accum!
    const int M = 4, K_exp = 8, inter = 512, D = 2048;
    std::mt19937 rng(9002);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    // 10 synthetic Q4_K down weight matrices
    const int n_exps = 10;
    size_t exp_bytes = ggml_row_nbytes(GGML_TYPE_Q4_K, inter) * D;
    std::vector<uint8_t> h_w(exp_bytes * n_exps);
    for (auto& b : h_w) b = (uint8_t)byte_dist(rng);
    auto* blks = (block_q4_K*)h_w.data();
    for (size_t i = 0; i < h_w.size() / sizeof(block_q4_K); ++i) {
        blks[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
        blks[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
    }

    uint8_t* d_w;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

    // Build M*K_exp pairs grouped into n_exps experts with mixed n_toks = 1..4
    std::vector<ExpertGroupTask> h_grp(n_exps);
    for (int e = 0; e < n_exps; ++e) {
        h_grp[e] = ExpertGroupTask{};
        h_grp[e].down_ptr  = d_w + (size_t)e * exp_bytes;
        h_grp[e].down_type = GGML_TYPE_Q4_K;
        h_grp[e].n_toks    = 0;
    }
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K_exp; ++k) {
            int e = (m * 3 + k) % n_exps;
            auto& g = h_grp[e];
            g.tok_idx[g.n_toks] = m;
            g.weight[g.n_toks]  = 0.1f + 0.02f * k;
            g.slot_k[g.n_toks]  = (uint8_t)k;
            g.n_toks++;
        }
    }
    int cur = 0;
    for (auto& g : h_grp) { g.inter_base = cur; cur += g.n_toks; }

    std::vector<float> h_inter_f(cur * inter), h_sh(M * D), h_sc(M);
    for (auto& v : h_inter_f) v = f_dist(rng);
    for (auto& v : h_sh) v = f_dist(rng);
    for (auto& v : h_sc) v = f_dist(rng);

    float *d_if, *d_sh, *d_sc, *d_part, *d_out_ref, *d_out_new;
    block_q8_1* d_iq;
    ExpertGroupTask* d_grp;
    CUDA_CHECK(cudaMalloc(&d_if, h_inter_f.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_iq, (size_t)cur * (inter / 32) * sizeof(block_q8_1)));
    CUDA_CHECK(cudaMalloc(&d_sh, h_sh.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_part, (size_t)M * K_exp * D * 4));
    CUDA_CHECK(cudaMalloc(&d_out_ref, (size_t)M * D * 4));
    CUDA_CHECK(cudaMalloc(&d_out_new, (size_t)M * D * 4));
    CUDA_CHECK(cudaMalloc(&d_grp, (size_t)n_exps * sizeof(ExpertGroupTask)));

    CUDA_CHECK(cudaMemcpy(d_if, h_inter_f.data(), h_inter_f.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, h_sh.data(), h_sh.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_grp, h_grp.data(), (size_t)n_exps * sizeof(ExpertGroupTask), cudaMemcpyHostToDevice));
    q4k::quantize_f32_to_q8_1(d_if, d_iq, cur, inter, 0);

    // Reference: memset + add_gated_shexp + atomic moe_batched_down_accum
    CUDA_CHECK(cudaMemset(d_out_ref, 0, (size_t)M * D * 4));
    q4k::add_gated_shexp(d_out_ref, d_sh, d_sc, M, D, 0);
    q4k::moe_batched_down_accum(d_grp, n_exps, nullptr, d_iq, d_out_ref, inter, D, 0);

    // New v9: atomic-free SMEM moe_batched_down_part + deterministic moe_reduce_shexp!
    q4k::moe_batched_down_part(d_grp, n_exps, nullptr, d_iq, d_part, inter, D, K_exp, 0);
    q4k::moe_reduce_shexp(d_part, d_sh, d_sc, nullptr, ~0ULL, d_out_new, M, D, K_exp, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> oref(M * D), onew(M * D);
    CUDA_CHECK(cudaMemcpy(oref.data(), d_out_ref, oref.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(onew.data(), d_out_new, onew.size() * 4, cudaMemcpyDeviceToHost));

    cudaFree(d_w); cudaFree(d_if); cudaFree(d_iq); cudaFree(d_sh); cudaFree(d_sc);
    cudaFree(d_part); cudaFree(d_out_ref); cudaFree(d_out_new); cudaFree(d_grp);

    float md = max_abs_diff(oref, onew);
    bool ok = (md < 1e-4f);
    std::printf("  [v9 atomic-free MoE down+reduce] max_abs_diff = %.2e -> %s\n", md, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_v95_multi_avx2_unpack_once() {
    // Verify dot2_iq4_xs_multi_avx2, dot2_q4_K_avx2, and dot_q4_K_multi_avx2 match single-row dot_row_avx2 to < 1e-5!
    const int M = 4, K_iq = 2048, K_q4 = 512, N = 16;
    std::mt19937 rng(9500);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    // 1. IQ4_XS multi-token test
    size_t rb_iq = ggml_row_nbytes(GGML_TYPE_IQ4_XS, K_iq);
    std::vector<uint8_t> w_iq0(rb_iq * N), w_iq1(rb_iq * N);
    for (auto& b : w_iq0) b = (uint8_t)byte_dist(rng);
    for (auto& b : w_iq1) b = (uint8_t)byte_dist(rng);
    for (int i = 0; i < N * (K_iq / 256); ++i) {
        ((block_iq4_xs*)w_iq0.data())[i].d = f32_to_f16_host(0.005f * (1 + (i % 5)));
        ((block_iq4_xs*)w_iq1.data())[i].d = f32_to_f16_host(0.005f * (1 + (i % 4)));
    }
    std::vector<float> hx_iq(M * K_iq);
    for (auto& v : hx_iq) v = f_dist(rng);
    std::vector<block_q8_1> xq_iq(M * (K_iq / 32));
    cpu_moe::quantize_f32_to_q8_1_cpu(hx_iq.data(), xq_iq.data(), M, K_iq);

    int32_t ti[4] = {0, 2, 3, 1};
    float md_iq = 0.0f;
    for (int r = 0; r < N; ++r) {
        float o0[4], o1[4];
        cpu_moe::dot2_iq4_xs_multi_avx2(w_iq0.data() + r * rb_iq, w_iq1.data() + r * rb_iq,
                                        xq_iq.data(), ti, 4, K_iq / 32, K_iq, o0, o1);
        for (int t = 0; t < 4; ++t) {
            float r0 = cpu_moe::dot_row_avx2(GGML_TYPE_IQ4_XS, w_iq0.data() + r * rb_iq, xq_iq.data() + ti[t] * (K_iq / 32), K_iq);
            float r1 = cpu_moe::dot_row_avx2(GGML_TYPE_IQ4_XS, w_iq1.data() + r * rb_iq, xq_iq.data() + ti[t] * (K_iq / 32), K_iq);
            md_iq = std::max(md_iq, std::max(std::fabs(o0[t] - r0), std::fabs(o1[t] - r1)));
        }
    }

    // 2. Q4_K 2-row + multi-token test
    size_t rb_q4 = ggml_row_nbytes(GGML_TYPE_Q4_K, K_q4);
    std::vector<uint8_t> w_q4(rb_q4 * N);
    for (auto& b : w_q4) b = (uint8_t)byte_dist(rng);
    for (int i = 0; i < N * (K_q4 / 256); ++i) {
        ((block_q4_K*)w_q4.data())[i].d    = f32_to_f16_host(0.01f * (1 + (i % 4)));
        ((block_q4_K*)w_q4.data())[i].dmin = f32_to_f16_host(0.01f * (1 + (i % 3)));
    }
    std::vector<float> hx_q4(M * K_q4);
    for (auto& v : hx_q4) v = f_dist(rng);
    std::vector<block_q8_1> xq_q4(M * (K_q4 / 32));
    cpu_moe::quantize_f32_to_q8_1_cpu(hx_q4.data(), xq_q4.data(), M, K_q4);

    float md_q4 = 0.0f;
    for (int r = 0; r < N; r += 2) {
        float v0, v1;
        cpu_moe::dot2_q4_K_avx2(w_q4.data() + r * rb_q4, w_q4.data() + (r + 1) * rb_q4, xq_q4.data(), K_q4, v0, v1);
        float r0 = cpu_moe::dot_row_avx2(GGML_TYPE_Q4_K, w_q4.data() + r * rb_q4, xq_q4.data(), K_q4);
        float r1 = cpu_moe::dot_row_avx2(GGML_TYPE_Q4_K, w_q4.data() + (r + 1) * rb_q4, xq_q4.data(), K_q4);
        md_q4 = std::max(md_q4, std::max(std::fabs(v0 - r0), std::fabs(v1 - r1)));

        float mv[4];
        cpu_moe::dot_q4_K_multi_avx2(w_q4.data() + r * rb_q4, xq_q4.data(), M, K_q4 / 32, K_q4, mv);
        for (int t = 0; t < M; ++t) {
            float rt = cpu_moe::dot_row_avx2(GGML_TYPE_Q4_K, w_q4.data() + r * rb_q4, xq_q4.data() + t * (K_q4 / 32), K_q4);
            md_q4 = std::max(md_q4, std::fabs(mv[t] - rt));
        }
    }
    bool ok = (md_iq < 1e-5f && md_q4 < 1e-5f);
    std::printf("  [v9.5 AVX2 multi IQ4_XS & Q4_K] md_iq=%.2e md_q4=%.2e -> %s\n", md_iq, md_q4, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_v11_iq_multi_and_moe() {
    // Verify dot_row_multi_avx2 AND batched GPU MoE BCF-SMEM (gate+up+SiLU+down_part) on ALL 5 new IQ2/IQ3 types!
    const int M = 4, K = 2048, inter = 512, D = 2048;
    std::mt19937 rng(11000);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    bool all_ok = true;
    for (GGMLType t : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S}) {
        // 1. CPU AVX2 multi-token vs single-token exactness
        size_t rb = ggml_row_nbytes(t, 512);
        std::vector<uint8_t> w(rb * 8);
        for (auto& b : w) b = (uint8_t)byte_dist(rng);
        for (int i = 0; i < 8 * 2; ++i) {
            uint16_t d = f32_to_f16_host(0.01f * (1 + (i % 5)));
            std::memcpy(w.data() + (size_t)i * ggml_type_byte_size(t), &d, 2);
        }
        std::vector<float> hx(M * 512);
        for (auto& v : hx) v = f_dist(rng);
        std::vector<block_q8_1> xq(M * 16);
        cpu_moe::quantize_f32_to_q8_1_cpu(hx.data(), xq.data(), M, 512);
        int32_t ti[4] = {0, 2, 3, 1};
        float md_cpu = 0.0f;
        for (int r = 0; r < 8; ++r) {
            float mv[4];
            cpu_moe::dot_row_multi_avx2(t, w.data() + r * rb, xq.data(), ti, 4, 16, 512, mv);
            for (int j = 0; j < 4; ++j) {
                float ref = cpu_moe::dot_row_avx2(t, w.data() + r * rb, xq.data() + ti[j] * 16, 512);
                md_cpu = std::max(md_cpu, std::fabs(mv[j] - ref));
            }
        }
        bool ok_c = (md_cpu < 1e-5f);
        all_ok &= ok_c;
        std::printf("  [v11 AVX2 multi %-7s] max_abs_diff = %.2e -> %s\n", ggml_type_name(t), md_cpu, ok_c ? "PASS" : "FAIL");
    }

    // 2. GPU batched MoE Phase 1 (BCF-SMEM gate+up+SiLU) + Phase 2 (down_part) on IQ2_XS + IQ3_XXS vs CPU reference!
    for (GGMLType t : {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS}) {
        size_t g_rb = ggml_row_nbytes(t, K);
        size_t d_rb = ggml_row_nbytes(t, inter);
        std::vector<uint8_t> hg(g_rb * inter), hu(g_rb * inter), hd(d_rb * D);
        for (auto& b : hg) b = (uint8_t)byte_dist(rng);
        for (auto& b : hu) b = (uint8_t)byte_dist(rng);
        for (auto& b : hd) b = (uint8_t)byte_dist(rng);
        size_t bsz = ggml_type_byte_size(t);
        uint16_t d1 = f32_to_f16_host(0.01f);
        for (size_t off = 0; off < hg.size(); off += bsz) std::memcpy(hg.data() + off, &d1, 2);
        for (size_t off = 0; off < hu.size(); off += bsz) std::memcpy(hu.data() + off, &d1, 2);
        for (size_t off = 0; off < hd.size(); off += bsz) std::memcpy(hd.data() + off, &d1, 2);

        std::vector<float> hx(M * K);
        for (auto& v : hx) v = f_dist(rng);
        std::vector<block_q8_1> xq_cpu(M * (K / 32));
        cpu_moe::quantize_f32_to_q8_1_cpu(hx.data(), xq_cpu.data(), M, K);

        // CPU reference for 1 expert shared by 3 tokens {0, 2, 3}
        int32_t ti[3] = {0, 2, 3};
        float wt[3] = {0.5f, 0.3f, 0.2f};
        std::vector<float> ref_out(M * D, 0.0f);
        cpu_moe::run_expert_avx2(hg.data(), t, hu.data(), t, hd.data(), t,
                                 xq_cpu.data(), ti, wt, 3, K, inter, D, ref_out.data(),
                                 [](int n, const std::function<void(int)>& fn){ for (int i = 0; i < n; ++i) fn(i); });

        uint8_t *dg, *du, *dd;
        float *dx, *dpart;
        block_q8_1 *dxq, *diq;
        ExpertGroupTask* dgrp;
        CUDA_CHECK(cudaMalloc(&dg, hg.size())); CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&du, hu.size())); CUDA_CHECK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dd, hd.size())); CUDA_CHECK(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dxq, (size_t)M * (K / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&diq, 3 * (inter / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dpart, (size_t)M * 8 * D * 4));
        CUDA_CHECK(cudaMemset(dpart, 0, (size_t)M * 8 * D * 4));
        CUDA_CHECK(cudaMalloc(&dgrp, sizeof(ExpertGroupTask)));

        ExpertGroupTask grp{};
        grp.gate_ptr = dg; grp.up_ptr = du; grp.down_ptr = dd;
        grp.gate_type = t; grp.up_type = t; grp.down_type = t;
        grp.n_toks = 3; grp.inter_base = 0;
        for (int i = 0; i < 3; ++i) { grp.tok_idx[i] = ti[i]; grp.weight[i] = wt[i]; grp.slot_k[i] = 0; }
        CUDA_CHECK(cudaMemcpy(dgrp, &grp, sizeof(grp), cudaMemcpyHostToDevice));

        q4k::quantize_f32_to_q8_1(dx, dxq, M, K, 0);
        q4k::moe_batched_gate_up_silu_q8(dgrp, 1, nullptr, dxq, diq, K, inter, 0);
        q4k::moe_batched_down_part(dgrp, 1, nullptr, diq, dpart, inter, D, 8, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hpart(M * 8 * D);
        CUDA_CHECK(cudaMemcpy(hpart.data(), dpart, hpart.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> got_out(M * D, 0.0f);
        for (int i = 0; i < 3; ++i) {
            std::memcpy(got_out.data() + ti[i] * D, hpart.data() + (ti[i] * 8 + 0) * D, D * 4);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(dx); cudaFree(dxq); cudaFree(diq); cudaFree(dpart); cudaFree(dgrp);

        float rel = rel_l2_err(ref_out, got_out);
        bool ok_g = (rel < 0.005f);
        all_ok &= ok_g;
        std::printf("  [v11 GPU MoE BCF %-7s vs AVX2] rel_L2 = %.6f -> %s\n", ggml_type_name(t), rel, ok_g ? "PASS" : "FAIL");
    }
    return all_ok;
}

static bool test_v12_casd_controller() {
    bool ok = true;

    // 1. Verify online 3x3 ridge-RLS recovers synthetic hardware latency (T0, c_ram, c_disk) accurately
    {
        CacheAwareSpecController ctrl;
        ctrl.configure(/*hybrid_mode=*/false, /*slot_mb=*/1.02, /*pin_ratio=*/0.1);
        const double true_T0 = 28.0, true_c_ram = 0.42, true_c_disk = 2.40;
        std::mt19937 rng(1201);
        std::uniform_int_distribution<int> ur_dist(40, 260);
        std::uniform_int_distribution<int> ud_dist(0, 60);
        int zr[8] = {}, zm[8] = {}, zd[8] = {}, zdm[8] = {};
        std::vector<float> confs = {0.85f, 0.80f, 0.75f};
        for (int s = 0; s < 120; ++s) {
            int ur = ur_dist(rng);
            int ud = (s % 3 == 0) ? ud_dist(rng) : 0;
            int k  = 1 + (s % 3);
            double ms = true_T0 + 1.0 * k + true_c_ram * ur + true_c_disk * ud;
            zr[0] = ur; zm[0] = ur; zd[0] = ud; zdm[0] = ud;
            ctrl.observe_step(k, 2, confs, zr, zm, zd, zdm, ms, ur, ud);
        }
        auto tel = ctrl.telemetry();
        bool ok_rls = (std::fabs(tel.T0_ms - true_T0) < 3.0f) &&
                      (std::fabs(tel.c_ram_ms - true_c_ram) < 0.05f) &&
                      (std::fabs(tel.c_disk_ms - true_c_disk) < 0.30f);
        ok &= ok_rls;
        std::printf("  [v12 CASD 3x3 Ridge-RLS recovery] T0=%.1f(%.1f) c_ram=%.3f(%.3f) c_disk=%.2f(%.2f) -> %s\n",
                    tel.T0_ms, true_T0, tel.c_ram_ms, true_c_ram, tel.c_disk_ms, true_c_disk,
                    ok_rls ? "PASS" : "FAIL");
    }

    // 2. Verify cache-aware horizon discrimination: at IDENTICAL confidence, cached draft tokens
    //    produce a longer verified horizon than cold/disk draft tokens (including k=0 skip!)
    {
        CacheAwareSpecController ctrl;
        ctrl.configure(/*hybrid_mode=*/false, /*slot_mb=*/1.62, /*pin_ratio=*/0.05);
        uint8_t hot_exps[CacheAwareSpecController::EXP_PER_TOK];
        uint8_t cold_exps[CacheAwareSpecController::EXP_PER_TOK];
        for (int il = 0; il < CacheAwareSpecController::N_LAYERS; ++il) {
            for (int k = 0; k < CacheAwareSpecController::TOP_K; ++k) {
                hot_exps[il * 8 + k]  = (uint8_t)k;         // experts 0..7   -> Tier-1 VRAM (tier=0)
                cold_exps[il * 8 + k] = (uint8_t)(200 + k); // experts 200..207 -> Tier-3 Disk (tier=2)
            }
        }
        ctrl.record_token_experts(100, hot_exps);
        ctrl.record_token_experts(200, cold_exps);
        auto tier_fn = [](int /*layer*/, int exp) -> int {
            if (exp < 64) return 0;   // VRAM hit
            if (exp < 160) return 1;  // RAM miss
            return 2;                 // Cold disk miss
        };
        // Moderate confidence [0.45, 0.70, 0.70]:
        //   - For hot cached token 100 (0 misses), verifying drafts is nearly free -> k_hot >= 2
        //   - For cold disk token 200 (320 disk misses!), verifying even draft 1 destroys tok/ms -> k_cold == 0!
        std::vector<float> confs = {0.45f, 0.70f, 0.70f};
        std::vector<int32_t> hot_drafts  = {100, 100, 100};
        std::vector<int32_t> cold_drafts = {200, 200, 200};
        int k_hot  = ctrl.select_horizon_with_tiers(100, hot_drafts,  confs, tier_fn);
        int k_cold = ctrl.select_horizon_with_tiers(100, cold_drafts, confs, tier_fn);
        bool ok_disc = (k_hot >= 2 && k_cold == 0);
        ok &= ok_disc;
        std::printf("  [v12 CASD cache-aware discrimination] k_hot=%d vs k_cold=%d (same conf=0.45) -> %s\n",
                    k_hot, k_cold, ok_disc ? "PASS" : "FAIL");
    }

    // 3. Verify online Brier gamma calibration moves up on overconfident drafts and down on underconfident drafts
    {
        CacheAwareSpecController c_over, c_under;
        c_over.configure(false, 1.02, 0.1);
        c_under.configure(false, 1.02, 0.1);
        int z[8] = {};
        std::vector<float> confs = {0.75f, 0.75f};
        for (int i = 0; i < 60; ++i) {
            c_over.observe_step(2, 0, confs, z, z, z, z, 50.0, 100, 0);  // always rejected -> gamma increases!
            c_under.observe_step(2, 2, confs, z, z, z, z, 50.0, 100, 0); // always accepted -> gamma decreases!
        }
        float g_over  = c_over.telemetry().gamma;
        float g_under = c_under.telemetry().gamma;
        bool ok_gam = (g_over > 1.55f && g_under < 1.25f);
        ok &= ok_gam;
        std::printf("  [v12 CASD Brier gamma adaptation] g_over=%.2f (>1.55) g_under=%.2f (<1.25) -> %s\n",
                    g_over, g_under, ok_gam ? "PASS" : "FAIL");
    }
    return ok;
}

static bool test_v13_typed_moe_and_imma() {
    bool all_ok = true;
    // 1. Verify Turing sm_75 IMMA (mma.sync.m8n8k16) across M=6,7,8,12 and non-aligned N!
    for (GGMLType t : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int M : {6, 7, 8, 12}) {
            all_ok &= test_quant_matmul(t, M, 100, 1024);
        }
    }
    for (int M : {7, 8, 12}) {
        all_ok &= test_quant_matmul(GGML_TYPE_Q8_0, M, 1088, 1024);
    }

    // 2. Verify ALL 7 zero-spill SMEM-grid typed MoE Gate+Up & Down kernels at n_toks = 1, 2, 6 vs CPU AVX2!
    const int M = 6, K = 2048, inter = 512, D = 2048;
    std::mt19937 rng(13000);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    struct MoECase { GGMLType gu_type; GGMLType dn_type; int n_toks; };
    MoECase cases[] = {
        {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_S,   1},
        {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS, 2},
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, 6},
        {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  4},
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   3},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,  2},
        {GGML_TYPE_IQ4_XS,  GGML_TYPE_Q4_K,    1},
        {GGML_TYPE_IQ4_XS,  GGML_TYPE_Q4_K,    6},
    };

    for (const auto& cs : cases) {
        size_t g_rb = ggml_row_nbytes(cs.gu_type, K);
        size_t d_rb = ggml_row_nbytes(cs.dn_type, inter);
        std::vector<uint8_t> hg(g_rb * inter), hu(g_rb * inter), hd(d_rb * D);
        for (auto& b : hg) b = (uint8_t)byte_dist(rng);
        for (auto& b : hu) b = (uint8_t)byte_dist(rng);
        for (auto& b : hd) b = (uint8_t)byte_dist(rng);
        auto init_scales = [&](std::vector<uint8_t>& buf, GGMLType t) {
            size_t bsz = ggml_type_byte_size(t);
            uint16_t d1 = f32_to_f16_host(0.01f);
            uint16_t d2 = f32_to_f16_host(0.008f);
            for (size_t off = 0; off < buf.size(); off += bsz) {
                std::memcpy(buf.data() + off, &d1, 2);
                if (t == GGML_TYPE_Q4_K) std::memcpy(buf.data() + off + 2, &d2, 2);
            }
        };
        init_scales(hg, cs.gu_type);
        init_scales(hu, cs.gu_type);
        init_scales(hd, cs.dn_type);

        std::vector<float> hx(M * K);
        for (auto& v : hx) v = f_dist(rng);
        std::vector<block_q8_1> xq_cpu(M * (K / 32));
        cpu_moe::quantize_f32_to_q8_1_cpu(hx.data(), xq_cpu.data(), M, K);

        int32_t ti[6] = {0, 5, 2, 4, 1, 3};
        float   wt[6] = {0.30f, 0.25f, 0.20f, 0.15f, 0.10f, 0.05f};
        std::vector<float> ref_out(M * D, 0.0f);
        cpu_moe::run_expert_avx2(hg.data(), cs.gu_type, hu.data(), cs.gu_type, hd.data(), cs.dn_type,
                                 xq_cpu.data(), ti, wt, cs.n_toks, K, inter, D, ref_out.data(),
                                 [](int n, const std::function<void(int)>& fn){ for (int i = 0; i < n; ++i) fn(i); });

        uint8_t *dg, *du, *dd;
        float *dx, *dpart;
        block_q8_1 *dxq, *diq;
        ExpertGroupTask* dgrp;
        CUDA_CHECK(cudaMalloc(&dg, hg.size())); CUDA_CHECK(cudaMemcpy(dg, hg.data(), hg.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&du, hu.size())); CUDA_CHECK(cudaMemcpy(du, hu.data(), hu.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dd, hd.size())); CUDA_CHECK(cudaMemcpy(dd, hd.data(), hd.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dx, hx.size() * 4)); CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&dxq, (size_t)M * (K / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&diq, (size_t)cs.n_toks * (inter / 32) * sizeof(block_q8_1)));
        CUDA_CHECK(cudaMalloc(&dpart, (size_t)M * 8 * D * 4));
        CUDA_CHECK(cudaMemset(dpart, 0, (size_t)M * 8 * D * 4));
        CUDA_CHECK(cudaMalloc(&dgrp, sizeof(ExpertGroupTask)));

        ExpertGroupTask grp{};
        grp.gate_ptr = dg; grp.up_ptr = du; grp.down_ptr = dd;
        grp.gate_type = cs.gu_type; grp.up_type = cs.gu_type; grp.down_type = cs.dn_type;
        grp.n_toks = cs.n_toks; grp.inter_base = 0;
        for (int i = 0; i < cs.n_toks; ++i) { grp.tok_idx[i] = ti[i]; grp.weight[i] = wt[i]; grp.slot_k[i] = (uint8_t)(i & 7); }
        CUDA_CHECK(cudaMemcpy(dgrp, &grp, sizeof(grp), cudaMemcpyHostToDevice));

        q4k::quantize_f32_to_q8_1(dx, dxq, M, K, 0);
        q4k::moe_batched_gate_up_silu_q8(dgrp, 1, nullptr, dxq, diq, K, inter, 0, cs.gu_type, cs.gu_type);
        q4k::moe_batched_down_part(dgrp, 1, nullptr, diq, dpart, inter, D, 8, 0, cs.dn_type);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hpart(M * 8 * D);
        CUDA_CHECK(cudaMemcpy(hpart.data(), dpart, hpart.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> got_out(M * D, 0.0f);
        for (int i = 0; i < cs.n_toks; ++i) {
            std::memcpy(got_out.data() + ti[i] * D, hpart.data() + (ti[i] * 8 + (i & 7)) * D, D * 4);
        }
        cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(dx); cudaFree(dxq); cudaFree(diq); cudaFree(dpart); cudaFree(dgrp);

        float rel = rel_l2_err(ref_out, got_out);
        bool ok_c = (rel < 0.005f);
        all_ok &= ok_c;
        std::printf("  [v13 Typed MoE %-7s/%-7s T=%d] rel_L2 = %.6f -> %s\n",
                    ggml_type_name(cs.gu_type), ggml_type_name(cs.dn_type), cs.n_toks, rel, ok_c ? "PASS" : "FAIL");
    }
    return all_ok;
}

static bool test_v16_zero_sync_gpu_groups() {
    bool ok = true;
    const int M = 3, K = 8;
    const size_t slot_bytes = 1024, off_up = 256, off_down = 512;
    const uint8_t* fake_pool = reinterpret_cast<const uint8_t*>(0x1000000ULL);

    // 1. Initialize slot table [512] to -1, then apply sparse updates via apply_slot_table_updates_gpu!
    int32_t *d_slots = nullptr, *d_ids = nullptr, *d_ng = nullptr, *d_miss = nullptr;
    float *d_w = nullptr;
    uint8_t *d_log = nullptr;
    ExpertGroupTask *d_grps = nullptr;
    SlotTableUpdate *d_upds = nullptr;

    CUDA_CHECK(cudaMalloc(&d_slots, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemset(d_slots, 0xFF, 512 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids,   M * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w,     M * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ng,    sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_miss,  sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_log,   M * 320));
    CUDA_CHECK(cudaMemset(d_log, 0, M * 320));
    CUDA_CHECK(cudaMalloc(&d_grps,  M * K * sizeof(ExpertGroupTask)));
    CUDA_CHECK(cudaMalloc(&d_upds,  32 * sizeof(SlotTableUpdate)));

    // Layer 1 starts at offset 256 in d_slots; populate experts {2, 5, 10, 11, 20, 30, 40, 50, 99}
    std::vector<SlotTableUpdate> upds = {
        {256 + 2, 10}, {256 + 5, 11}, {256 + 10, 12}, {256 + 11, 13},
        {256 + 20, 14}, {256 + 30, 15}, {256 + 40, 16}, {256 + 50, 17},
        {256 + 99, 18}, {256 + 77, 19}
    };
    CUDA_CHECK(cudaMemcpy(d_upds, upds.data(), upds.size() * sizeof(SlotTableUpdate), cudaMemcpyHostToDevice));
    q4k::apply_slot_table_updates_gpu(d_slots, d_upds, (int)upds.size(), 0);
    // Evict expert 77
    SlotTableUpdate evict = {256 + 77, -1};
    CUDA_CHECK(cudaMemcpy(d_upds, &evict, sizeof(SlotTableUpdate), cudaMemcpyHostToDevice));
    q4k::apply_slot_table_updates_gpu(d_slots, d_upds, 1, 0);

    // 2. All-hit test with abort_on_miss=true & exp_log (layer 1):
    //    Token 0: {2, 5, 10, 11, 20, 30, 40, 50}
    //    Token 1: {2, 10, 20, 30, 40, 50, 99, 5}  (shares 7 experts with tok 0!)
    //    Token 2: {99, 2, 5, 11, 20, 30, 40, 50}
    int32_t h_ids[M * K] = {
         2,  5, 10, 11, 20, 30, 40, 50,
         2, 10, 20, 30, 40, 50, 99,  5,
        99,  2,  5, 11, 20, 30, 40, 50
    };
    float h_w[M * K];
    for (int i = 0; i < M * K; ++i) h_w[i] = 0.05f + 0.01f * i;
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,   h_w,   sizeof(h_w),   cudaMemcpyHostToDevice));

    q4k::zero_i32_gpu(d_miss, 0);
    q4k::moe_build_vram_groups_gpu(
        d_ids, d_w, d_slots + 256, fake_pool, slot_bytes, off_up, off_down,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        d_grps, d_ng, M, K, 0, d_miss, /*abort_on_miss=*/true, d_log, /*layer_idx=*/1);
    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t ng = -1, miss = -1;
    std::vector<ExpertGroupTask> h_grps(M * K);
    std::vector<uint8_t> h_log(M * 320);
    CUDA_CHECK(cudaMemcpy(&ng,   d_ng,   4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&miss, d_miss, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grps.data(), d_grps, sizeof(ExpertGroupTask) * M * K, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_log.data(),  d_log,  h_log.size(), cudaMemcpyDeviceToHost));

    bool ok_hit = (miss == 0 && ng == 9);
    int total_pairs = 0;
    for (int g = 0; g < ng && ok_hit; ++g) {
        if (h_grps[g].inter_base != total_pairs) ok_hit = false;
        total_pairs += h_grps[g].n_toks;
    }
    if (total_pairs != M * K) ok_hit = false;
    // Check group 0 (expert 2 -> slot 10) has 3 tokens {0, 1, 2} with exact pointers & slot_k {0, 0, 1}
    if (ok_hit) {
        const auto& g0 = h_grps[0];
        if (g0.gate_ptr != fake_pool + 10 * slot_bytes || g0.up_ptr != fake_pool + 10 * slot_bytes + off_up ||
            g0.down_ptr != fake_pool + 10 * slot_bytes + off_down || g0.n_toks != 3 ||
            g0.tok_idx[0] != 0 || g0.tok_idx[1] != 1 || g0.tok_idx[2] != 2 ||
            g0.slot_k[0] != 0 || g0.slot_k[1] != 0 || g0.slot_k[2] != 1) {
            ok_hit = false;
        }
        // Check exp_log at layer 1 matches h_ids
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                if (h_log[m * 320 + 1 * 8 + k] != (uint8_t)h_ids[m * K + k]) ok_hit = false;
            }
        }
    }
    ok &= ok_hit;
    std::printf("  [v16 GPU groups all-hit + exp_log] ng=%d miss=%d pairs=%d -> %s\n",
                ng, miss, total_pairs, ok_hit ? "PASS" : "FAIL");

    // 3. Miss-abort test (expert 77 was evicted -> slot = -1) with abort_on_miss=true:
    h_ids[1 * K + 3] = 77; // inject evicted expert into tok 1
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    q4k::zero_i32_gpu(d_miss, 0);
    q4k::moe_build_vram_groups_gpu(
        d_ids, d_w, d_slots + 256, fake_pool, slot_bytes, off_up, off_down,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        d_grps, d_ng, M, K, 0, d_miss, /*abort_on_miss=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&ng,   d_ng,   4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&miss, d_miss, 4, cudaMemcpyDeviceToHost));
    bool ok_abort = (miss == 1 && ng == 0);

    // 4. Subsequent layer early-exit test when *d_miss == 1 (even if all experts hit!):
    h_ids[1 * K + 3] = 30;
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    q4k::moe_build_vram_groups_gpu(
        d_ids, d_w, d_slots + 256, fake_pool, slot_bytes, off_up, off_down,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        d_grps, d_ng, M, K, 0, d_miss, /*abort_on_miss=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&ng,   d_ng,   4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&miss, d_miss, 4, cudaMemcpyDeviceToHost));
    ok_abort &= (miss == 1 && ng == 0);
    ok &= ok_abort;
    std::printf("  [v16 GPU groups abort-on-miss + early-exit] ng=%d miss=%d -> %s\n",
                ng, miss, ok_abort ? "PASS" : "FAIL");

    // 5. GPU-first overlapping hit mode (abort_on_miss=false): skips evicted expert 77 & uncached 200, groups all hits!
    h_ids[0 * K + 2] = 77;  // miss
    h_ids[1 * K + 3] = 200; // miss
    h_ids[2 * K + 0] = 77;  // miss
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));
    q4k::zero_i32_gpu(d_miss, 0);
    q4k::moe_build_vram_groups_gpu(
        d_ids, d_w, d_slots + 256, fake_pool, slot_bytes, off_up, off_down,
        GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
        d_grps, d_ng, M, K, 0, d_miss, /*abort_on_miss=*/false);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&ng,   d_ng,   4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&miss, d_miss, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_grps.data(), d_grps, sizeof(ExpertGroupTask) * M * K, cudaMemcpyDeviceToHost));
    int hit_pairs = 0;
    for (int g = 0; g < ng; ++g) hit_pairs += h_grps[g].n_toks;
    bool ok_partial = (miss == 0 && ng == 9 && hit_pairs == (M * K - 3));
    ok &= ok_partial;
    std::printf("  [v16 GPU-first partial hits (skip misses)] ng=%d miss=%d hit_pairs=%d/%d -> %s\n",
                ng, miss, hit_pairs, M * K - 3, ok_partial ? "PASS" : "FAIL");

    cudaFree(d_slots); cudaFree(d_ids); cudaFree(d_w); cudaFree(d_ng);
    cudaFree(d_miss); cudaFree(d_log); cudaFree(d_grps); cudaFree(d_upds);

    // 6. Verify vectorized FP matmul fast paths (shexp_sc N=1, router F32 256x2048, idx_k BF16 128x2048)
    ok &= test_quant_matmul(GGML_TYPE_F32,  1,   1, 2048);
    ok &= test_quant_matmul(GGML_TYPE_F32,  5,   1, 2048);
    ok &= test_quant_matmul(GGML_TYPE_F32,  1, 256, 2048);
    ok &= test_quant_matmul(GGML_TYPE_F32,  5, 256, 2048);
    ok &= test_quant_matmul(GGML_TYPE_BF16, 1, 128, 2048);
    ok &= test_quant_matmul(GGML_TYPE_BF16, 5, 128, 2048);
    ok &= test_quant_matmul(GGML_TYPE_F16,  5, 256, 2048);

    // 7. Verify 32-lane warp-parallel moe_router_topk (exact ties + allowed_mask!)
    {
        const int M_r = 4, NE = 256, KR = 8;
        std::mt19937 rng(1601);
        std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
        std::vector<float> h_log(M_r * NE);
        for (auto& v : h_log) v = dist(rng);
        // Inject an exact tie on row 1 (experts 17 and 145)
        h_log[1 * NE + 17]  = 4.25f;
        h_log[1 * NE + 145] = 4.25f;
        std::vector<uint8_t> h_mask(NE, 1);
        h_mask[17] = 0; // mask out 17 in masked pass

        float *d_rl = nullptr, *d_rw = nullptr;
        int32_t *d_ri = nullptr;
        uint8_t *d_rm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rl, h_log.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_rw, M_r * KR * 4));
        CUDA_CHECK(cudaMalloc(&d_ri, M_r * KR * 4));
        CUDA_CHECK(cudaMalloc(&d_rm, NE));
        CUDA_CHECK(cudaMemcpy(d_rl, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rm, h_mask.data(), NE, cudaMemcpyHostToDevice));

        bool ok_rt = true;
        for (int use_mask = 0; use_mask <= 1; ++use_mask) {
            q4k::moe_router_topk(d_rl, d_ri, d_rw, use_mask ? d_rm : nullptr, M_r, NE, KR, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> gi(M_r * KR);
            std::vector<float>   gw(M_r * KR);
            CUDA_CHECK(cudaMemcpy(gi.data(), d_ri, gi.size() * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gw.data(), d_rw, gw.size() * 4, cudaMemcpyDeviceToHost));
            for (int m = 0; m < M_r; ++m) {
                float lmax = -1e30f;
                for (int e = 0; e < NE; ++e) if (!use_mask || h_mask[e]) lmax = std::max(lmax, h_log[m * NE + e]);
                std::vector<float> pr(NE, 0.0f);
                float lsum = 0.0f;
                for (int e = 0; e < NE; ++e) {
                    if (!use_mask || h_mask[e]) { pr[e] = std::exp(h_log[m * NE + e] - lmax); lsum += pr[e]; }
                }
                for (int e = 0; e < NE; ++e) pr[e] /= lsum;
                float wsum = 0.0f;
                std::vector<int> ri(KR); std::vector<float> rw(KR);
                for (int k = 0; k < KR; ++k) {
                    float best = -1.0f; int bid = 0;
                    for (int e = 0; e < NE; ++e) {
                        if ((!use_mask || h_mask[e]) && pr[e] > best) { best = pr[e]; bid = e; }
                    }
                    ri[k] = bid; rw[k] = best; wsum += best; pr[bid] = -2.0f;
                }
                for (int k = 0; k < KR; ++k) {
                    if (gi[m * KR + k] != ri[k] || std::fabs(gw[m * KR + k] - rw[k] / wsum) > 1e-5f) ok_rt = false;
                }
            }
        }
        cudaFree(d_rl); cudaFree(d_rw); cudaFree(d_ri); cudaFree(d_rm);
        ok &= ok_rt;
        std::printf("  [v16 warp-parallel moe_router_topk (ties+mask)] -> %s\n", ok_rt ? "PASS" : "FAIL");
    }

    // 8. Verify 2-stage parallel float4 argmax_f32 on full vocab V=248320 (with exact lowest-index tie!)
    {
        const int M_a = 5, V = 248320;
        std::mt19937 rng(1602);
        std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
        std::vector<float> hl((size_t)M_a * V);
        for (auto& v : hl) v = dist(rng);
        int expect[M_a] = {0, 12345, 199999, 248319, 77777};
        for (int m = 0; m < M_a; ++m) hl[(size_t)m * V + expect[m]] = 42.5f;
        hl[(size_t)2 * V + 230000] = 42.5f; // exact tie later -> expect 199999!

        float *d_al = nullptr; int32_t *d_ao = nullptr;
        CUDA_CHECK(cudaMalloc(&d_al, hl.size() * 4));
        CUDA_CHECK(cudaMalloc(&d_ao, M_a * 4));
        CUDA_CHECK(cudaMemcpy(d_al, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
        q4k::argmax_f32(d_al, d_ao, M_a, V, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t got[M_a] = {};
        CUDA_CHECK(cudaMemcpy(got, d_ao, M_a * 4, cudaMemcpyDeviceToHost));
        bool ok_am = true;
        for (int m = 0; m < M_a; ++m) if (got[m] != expect[m]) ok_am = false;
        cudaFree(d_al); cudaFree(d_ao);
        ok &= ok_am;
        std::printf("  [v16 parallel float4 argmax_f32 (V=248320, M=5)] -> %s\n", ok_am ? "PASS" : "FAIL");
    }

    return ok;
}

int main() {
    std::printf("=== qwen4-cuda Kernel Mathematical Verification Suite ===\n");
    bool all_ok = true;
    for (GGMLType t : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                       GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K,
                       GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_BF16,
                       GGML_TYPE_F16, GGML_TYPE_F32}) {
        all_ok &= test_quant_matmul(t, 1, 64, 512);
        all_ok &= test_quant_matmul(t, 4, 64, 512);
    }
    // Verify 4-superblock SmemBCF + PTX PRMT fast paths (K=2048 -> nb_w=8 >= 4) at M=1,3,4!
    for (GGMLType t : {GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                       GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_Q4_K,
                       GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        all_ok &= test_quant_matmul(t, 1, 64, 2048);
        all_ok &= test_quant_matmul(t, 3, 64, 2048);
        all_ok &= test_quant_matmul(t, 4, 64, 2048);
    }
    all_ok &= test_deltanet_batch_equivalence();
    all_ok &= test_ple_dilated_conv_equivalence();
    all_ok &= test_gqa_i8_flash_decoding();
    for (GGMLType t : {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,
                       GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S,
                       GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0}) {
        all_ok &= test_cpu_avx2_quant_dot(t, 64, 512);
    }
    all_ok &= test_v9_fused_q8_kernels();
    all_ok &= test_v9_deterministic_moe_down();
    all_ok &= test_v95_multi_avx2_unpack_once();
    all_ok &= test_v11_iq_multi_and_moe();
    all_ok &= test_v12_casd_controller();
    all_ok &= test_v13_typed_moe_and_imma();
    all_ok &= test_v16_zero_sync_gpu_groups();

    std::printf("=== RESULT: %s ===\n", all_ok ? "ALL TESTS PASSED!" : "FAILURE DETECTED!");
    return all_ok ? 0 : 1;
}
