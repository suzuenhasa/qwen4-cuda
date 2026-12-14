#include "cpu_moe_avx2.h"
#include <immintrin.h>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace cpu_moe {

namespace {

static inline float hsum256_ps(__m256 v) {
    __m128 vlow  = _mm256_castps256_ps128(v);
    __m128 vhigh = _mm256_extractf128_ps(v, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    __m128 shuf = _mm_movehdup_ps(vlow);
    __m128 sums = _mm_add_ps(vlow, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

// Signed int8 x Signed int8 -> int32 horizontal dot product of 32 bytes (AVX2!)
static inline int32_t dot32_i8_i8_avx2(__m256i a, __m256i b) {
    // abs(a) * sign(b, a) using _mm256_sign_epi8 -> feeds unsigned*signed maddubs!
    __m256i abs_a = _mm256_sign_epi8(a, a);
    __m256i sgn_b = _mm256_sign_epi8(b, a);
    __m256i p16   = _mm256_maddubs_epi16(abs_a, sgn_b);
    __m256i p32   = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32(p32);
}

// Unsigned uint8 (0..31) x Signed int8 -> int32 horizontal dot product of 32 bytes (AVX2!)
static inline int32_t dot32_u8_i8_avx2(__m256i u, __m256i s) {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    return hsum256_epi32(p32);
}

static inline float fp16_to_f32_fast(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_fp32_host(h);
#endif
}

static float dot_row_iq4_xs_avx2(const block_iq4_xs* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    float total = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const uint16_t sh = w[i].scales_h;
        const uint8_t* qs = w[i].qs;
        const block_q8_1* xb = x + i * 8;

        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((w[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);

            // Load 16 bytes -> low nibbles (elems 0..15) in low 128b, high nibbles (elems 16..31) in high 128b!
            __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            __m128i lo  = _mm_and_si128(q16, _mm_set1_epi8(0x0F));
            __m128i hi  = _mm_and_si128(_mm_srli_epi16(q16, 4), _mm_set1_epi8(0x0F));
            __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);

            // Single-cycle 32-way non-linear table lookup via VPSHUFB!
            __m256i w32 = _mm256_shuffle_epi8(lut256, idx);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));

            int32_t idot = dot32_i8_i8_avx2(w32, x32);
            total += dl * xb[ib].d * (float)idot;
        }
    }
    (void)mask0f;
    return total;
}

static float dot_row_q4_K_avx2(const block_q4_K* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    float total = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_f32_fast(w[i].d);
        const float dmin = fp16_to_f32_fast(w[i].dmin);
        const uint8_t* q = w[i].qs;
        const block_q8_1* xb = x + i * 8;

        for (int pair = 0; pair < 4; ++pair) {
            int is = pair * 2;
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_host(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_host(is + 1, w[i].scales, &sc2, &m2);

            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + pair * 32));
            __m256i w1  = _mm256_and_si256(q32, mask0f);
            __m256i w2  = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f);

            __m256i x1  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 0].qs));
            __m256i x2  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 1].qs));

            int32_t acc1 = dot32_u8_i8_avx2(w1, x1);
            int32_t acc2 = dot32_u8_i8_avx2(w2, x2);

            total += d * (float)sc1 * xb[is + 0].d * (float)acc1 - dmin * (float)m1 * xb[is + 0].s;
            total += d * (float)sc2 * xb[is + 1].d * (float)acc2 - dmin * (float)m2 * xb[is + 1].s;
        }
    }
    return total;
}

static float dot_row_q5_K_avx2(const block_q5_K* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);

    float total = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_f32_fast(w[i].d);
        const float dmin = fp16_to_f32_fast(w[i].dmin);
        const uint8_t* ql = w[i].qs;
        const __m256i qh32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qh));
        const block_q8_1* xb = x + i * 8;

        for (int pair = 0; pair < 4; ++pair) {
            int is = pair * 2;
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_host(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_host(is + 1, w[i].scales, &sc2, &m2);

            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ql + pair * 32));
            __m256i lo  = _mm256_and_si256(q32, mask0f);
            __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f);

            __m256i b1  = _mm256_and_si256(qh32, _mm256_set1_epi8((char)(1 << (pair * 2))));
            __m256i b2  = _mm256_and_si256(qh32, _mm256_set1_epi8((char)(1 << (pair * 2 + 1))));
            __m256i h1  = _mm256_andnot_si256(_mm256_cmpeq_epi8(b1, _mm256_setzero_si256()), _mm256_set1_epi8(16));
            __m256i h2  = _mm256_andnot_si256(_mm256_cmpeq_epi8(b2, _mm256_setzero_si256()), _mm256_set1_epi8(16));

            __m256i w1 = _mm256_or_si256(lo, h1);
            __m256i w2 = _mm256_or_si256(hi, h2);

            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 0].qs));
            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 1].qs));

            int32_t acc1 = dot32_u8_i8_avx2(w1, x1);
            int32_t acc2 = dot32_u8_i8_avx2(w2, x2);

            total += d * (float)sc1 * xb[is + 0].d * (float)acc1 - dmin * (float)m1 * xb[is + 0].s;
            total += d * (float)sc2 * xb[is + 1].d * (float)acc2 - dmin * (float)m2 * xb[is + 1].s;
        }
    }
    return total;
}

static float dot_row_q8_0_avx2(const block_q8_0* w, const block_q8_1* x, int K) {
    const int nb = K / 32;
    float total = 0.0f;
    for (int i = 0; i < nb; ++i) {
        __m256i w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[i].qs));
        __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].qs));
        total += fp16_to_f32_fast(w[i].d) * x[i].d * (float)dot32_i8_i8_avx2(w32, x32);
    }
    return total;
}

static float dot_row_q6_K_avx2(const block_q6_K* w, const block_q8_1* x, int K) {
    // Fallback scalar+dequant for rare Q6_K expert rows
    float tmp[QK_K];
    const int nb = K / QK_K;
    float total = 0.0f;
    for (int i = 0; i < nb; ++i) {
        dequant_row_host(GGML_TYPE_Q6_K, &w[i], tmp, QK_K);
        const block_q8_1* xb = x + i * 8;
        for (int s = 0; s < 8; ++s) {
            float acc = 0.0f;
            for (int l = 0; l < 32; ++l) acc += tmp[s * 32 + l] * (float)xb[s].qs[l];
            total += acc * xb[s].d;
        }
    }
    return total;
}

} // namespace

void quantize_f32_to_q8_1_cpu(const float* x, block_q8_1* y, int M, int K) {
    const int nb = K / 32;
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < nb; ++b) {
            const float* xp = x + ((size_t)m * nb + b) * 32;
            __m256 v0 = _mm256_loadu_ps(xp + 0);
            __m256 v1 = _mm256_loadu_ps(xp + 8);
            __m256 v2 = _mm256_loadu_ps(xp + 16);
            __m256 v3 = _mm256_loadu_ps(xp + 24);

            __m256 m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
            __m256 m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
            __m256 mm = _mm256_max_ps(m0, m1);
            __m128 mh = _mm_max_ps(_mm256_castps256_ps128(mm), _mm256_extractf128_ps(mm, 1));
            mh = _mm_max_ps(mh, _mm_movehl_ps(mh, mh));
            mh = _mm_max_ss(mh, _mm_shuffle_ps(mh, mh, 1));
            float amax = _mm_cvtss_f32(mh);

            float d = amax / 127.0f;
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            block_q8_1& dst = y[(size_t)m * nb + b];
            int sum_q = 0;
            for (int l = 0; l < 32; ++l) {
                int q = (int)std::lrintf(xp[l] * inv_d);
                q = std::max(-127, std::min(127, q));
                dst.qs[l] = (int8_t)q;
                sum_q += q;
            }
            dst.d = d;
            dst.s = d * (float)sum_q;
        }
    }
}

float dot_row_avx2(GGMLType type, const void* w_row, const block_q8_1* x_q8, int K) {
    switch (type) {
        case GGML_TYPE_IQ4_XS: return dot_row_iq4_xs_avx2((const block_iq4_xs*)w_row, x_q8, K);
        case GGML_TYPE_Q4_K:   return dot_row_q4_K_avx2((const block_q4_K*)w_row, x_q8, K);
        case GGML_TYPE_Q5_K:   return dot_row_q5_K_avx2((const block_q5_K*)w_row, x_q8, K);
        case GGML_TYPE_Q8_0:   return dot_row_q8_0_avx2((const block_q8_0*)w_row, x_q8, K);
        case GGML_TYPE_Q6_K:   return dot_row_q6_K_avx2((const block_q6_K*)w_row, x_q8, K);
        default: return 0.0f;
    }
}

void run_expert_avx2(
        const uint8_t* gate_ptr, GGMLType gate_type,
        const uint8_t* up_ptr,   GGMLType up_type,
        const uint8_t* down_ptr, GGMLType down_type,
        const block_q8_1* x_q8,
        const int32_t* tok_idx,
        const float*   weights,
        int n_toks,
        int K, int inter, int D,
        float* out_accum,
        const std::function<void(int, const std::function<void(int)>&)>& parallel_for_fn) {
    const size_t gate_rb = ggml_row_nbytes(gate_type, K);
    const size_t up_rb   = ggml_row_nbytes(up_type,   K);
    const size_t down_rb = ggml_row_nbytes(down_type, inter);
    const int nb_x = K / 32;
    const int nb_i = inter / 32;

    // Intermediate buffer for up to 8 tokens x 512 floats (16 KB on stack -> stays in L1 cache!)
    float inter_f32[8 * 512];
    block_q8_1 inter_q8[8 * 16];

    // Phase 1: Parallelize `inter` (512 rows) across 8 chunks (64 rows/chunk)!
    constexpr int N_CHUNKS_1 = 8;
    int rows_per_c1 = inter / N_CHUNKS_1;
    parallel_for_fn(N_CHUNKS_1, [&](int c) {
        int r0 = c * rows_per_c1;
        int r1 = r0 + rows_per_c1;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* gw = gate_ptr + (size_t)r * gate_rb;
            const uint8_t* uw = up_ptr   + (size_t)r * up_rb;
            for (int t = 0; t < n_toks; ++t) {
                const block_q8_1* xt = x_q8 + (size_t)tok_idx[t] * nb_x;
                float g = dot_row_avx2(gate_type, gw, xt, K);
                float u = dot_row_avx2(up_type,   uw, xt, K);
                inter_f32[t * inter + r] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    });

    // Quantize inter_f32 [n_toks, 512] -> inter_q8 [n_toks, 16] (< 1 us!)
    quantize_f32_to_q8_1_cpu(inter_f32, inter_q8, n_toks, inter);

    // Phase 2: Parallelize `D` (2048 rows) across 8 chunks (256 rows/chunk) -> disjoint output rows, zero races!
    constexpr int N_CHUNKS_2 = 8;
    int rows_per_c2 = D / N_CHUNKS_2;
    parallel_for_fn(N_CHUNKS_2, [&](int c) {
        int r0 = c * rows_per_c2;
        int r1 = r0 + rows_per_c2;
        for (int r = r0; r < r1; ++r) {
            const uint8_t* dw = down_ptr + (size_t)r * down_rb;
            for (int t = 0; t < n_toks; ++t) {
                float v = dot_row_avx2(down_type, dw, inter_q8 + (size_t)t * nb_i, inter);
                out_accum[(size_t)tok_idx[t] * D + r] += v * weights[t];
            }
        }
    });
}

} // namespace cpu_moe
