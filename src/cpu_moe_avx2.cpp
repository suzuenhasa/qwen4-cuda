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

// Fast AVX2 helpers returning un-reduced 8-lane int32 vector (ZERO per-subblock horizontal stalls!)
static inline __m256i dot32_i8_i8_vec(__m256i a, __m256i b, __m256i ones16) {
    __m256i abs_a = _mm256_sign_epi8(a, a);
    __m256i sgn_b = _mm256_sign_epi8(b, a);
    __m256i p16   = _mm256_maddubs_epi16(abs_a, sgn_b);
    return _mm256_madd_epi16(p16, ones16);
}

static inline __m256i dot32_u8_i8_vec(__m256i u, __m256i s, __m256i ones16) {
    __m256i p16 = _mm256_maddubs_epi16(u, s);
    return _mm256_madd_epi16(p16, ones16);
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
    const __m128i mask0f128 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 vtot = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const uint16_t sh = w[i].scales_h;
        const uint8_t* qs = w[i].qs;
        const block_q8_1* xb = x + i * 8;

        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((w[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            float sc = d * (float)(ls - 32) * xb[ib].d;

            __m128i q16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + ib * 16));
            __m128i lo  = _mm_and_si128(q16, mask0f128);
            __m128i hi  = _mm_and_si128(_mm_srli_epi16(q16, 4), mask0f128);
            __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);

            __m256i w32 = _mm256_shuffle_epi8(lut256, idx);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));

            __m256i p32 = dot32_i8_i8_vec(w32, x32, ones16);
            vtot = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

// 2-Row Simultaneous AVX2 IQ4_XS dot product (shares X loads + ZERO per-subblock horizontal stalls!)
static inline void dot2_row_iq4_xs_avx2(const block_iq4_xs* w0, const block_iq4_xs* w1,
                                        const block_q8_1* x, int K, float& out0, float& out1) {
    const int nb = K / QK_K;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i mask0f128 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 vtot0 = _mm256_setzero_ps();
    __m256 vtot1 = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d0 = fp16_to_f32_fast(w0[i].d);
        const float d1 = fp16_to_f32_fast(w1[i].d);
        const uint16_t sh0 = w0[i].scales_h;
        const uint16_t sh1 = w1[i].scales_h;
        const uint8_t* qs0 = w0[i].qs;
        const uint8_t* qs1 = w1[i].qs;
        const block_q8_1* xb = x + i * 8;

        for (int ib = 0; ib < 8; ++ib) {
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            float xd = xb[ib].d;

            int ls0 = ((w0[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh0 >> (2 * ib)) & 3) << 4);
            __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + ib * 16));
            __m256i idx0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q0, mask0f128)),
                                                   _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f128), 1);
            __m256i p0 = dot32_i8_i8_vec(_mm256_shuffle_epi8(lut256, idx0), x32, ones16);
            vtot0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (float)(ls0 - 32) * xd), _mm256_cvtepi32_ps(p0), vtot0);

            int ls1 = ((w1[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh1 >> (2 * ib)) & 3) << 4);
            __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + ib * 16));
            __m256i idx1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q1, mask0f128)),
                                                   _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f128), 1);
            __m256i p1 = dot32_i8_i8_vec(_mm256_shuffle_epi8(lut256, idx1), x32, ones16);
            vtot1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (float)(ls1 - 32) * xd), _mm256_cvtepi32_ps(p1), vtot1);
        }
    }
    out0 = hsum256_ps(vtot0);
    out1 = hsum256_ps(vtot1);
}

static float dot_row_q4_K_avx2(const block_q4_K* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 vtot = _mm256_setzero_ps();
    float msum = 0.0f;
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

            vtot = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)sc1 * xb[is + 0].d),
                                   _mm256_cvtepi32_ps(dot32_u8_i8_vec(w1, x1, ones16)), vtot);
            vtot = _mm256_fmadd_ps(_mm256_set1_ps(d * (float)sc2 * xb[is + 1].d),
                                   _mm256_cvtepi32_ps(dot32_u8_i8_vec(w2, x2, ones16)), vtot);
            msum -= dmin * ((float)m1 * xb[is + 0].s + (float)m2 * xb[is + 1].s);
        }
    }
    return hsum256_ps(vtot) + msum;
}

// Unpack-Once Multi-Token 2-Row AVX2 IQ4_XS dot product (ZERO per-subblock horizontal stalls!)
static inline void dot2_row_iq4_xs_multi_avx2(const block_iq4_xs* w0, const block_iq4_xs* w1,
                                              const block_q8_1* x_base, const int32_t* tok_idx,
                                              int n_toks, int nb_x, int K,
                                              float* out0, float* out1) {
    if (n_toks == 1) {
        dot2_row_iq4_xs_avx2(w0, w1, x_base + (size_t)tok_idx[0] * nb_x, K, out0[0], out1[0]);
        return;
    }
    const int nb = K / QK_K;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
    const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
    const __m128i mask0f128 = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    const block_q8_1* xptrs[8];
    __m256 vtot0[8], vtot1[8];
    for (int t = 0; t < n_toks; ++t) {
        xptrs[t] = x_base + (size_t)tok_idx[t] * nb_x;
        vtot0[t] = _mm256_setzero_ps();
        vtot1[t] = _mm256_setzero_ps();
    }

    for (int i = 0; i < nb; ++i) {
        const float d0 = fp16_to_f32_fast(w0[i].d);
        const float d1 = fp16_to_f32_fast(w1[i].d);
        const uint16_t sh0 = w0[i].scales_h;
        const uint16_t sh1 = w1[i].scales_h;
        const uint8_t* qs0 = w0[i].qs;
        const uint8_t* qs1 = w1[i].qs;

        for (int ib = 0; ib < 8; ++ib) {
            const int blk = i * 8 + ib;

            int ls0 = ((w0[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh0 >> (2 * ib)) & 3) << 4);
            float dl0 = d0 * (float)(ls0 - 32);
            __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs0 + ib * 16));
            __m256i idx0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q0, mask0f128)),
                                                   _mm_and_si128(_mm_srli_epi16(q0, 4), mask0f128), 1);
            __m256i wv0 = _mm256_shuffle_epi8(lut256, idx0);
            __m256i aw0 = _mm256_sign_epi8(wv0, wv0);

            int ls1 = ((w1[i].scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh1 >> (2 * ib)) & 3) << 4);
            float dl1 = d1 * (float)(ls1 - 32);
            __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs1 + ib * 16));
            __m256i idx1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q1, mask0f128)),
                                                   _mm_and_si128(_mm_srli_epi16(q1, 4), mask0f128), 1);
            __m256i wv1 = _mm256_shuffle_epi8(lut256, idx1);
            __m256i aw1 = _mm256_sign_epi8(wv1, wv1);

            for (int t = 0; t < n_toks; ++t) {
                const block_q8_1& xb = xptrs[t][blk];
                __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                float xd = xb.d;
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x32, wv0)), ones16);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x32, wv1)), ones16);
                vtot0[t] = _mm256_fmadd_ps(_mm256_set1_ps(dl0 * xd), _mm256_cvtepi32_ps(p0), vtot0[t]);
                vtot1[t] = _mm256_fmadd_ps(_mm256_set1_ps(dl1 * xd), _mm256_cvtepi32_ps(p1), vtot1[t]);
            }
        }
    }
    for (int t = 0; t < n_toks; ++t) { out0[t] = hsum256_ps(vtot0[t]); out1[t] = hsum256_ps(vtot1[t]); }
}

// 2-Row Shared-X AVX2 Q4_K dot product (ZERO per-subblock horizontal stalls!)
static inline void dot2_row_q4_K_avx2(const block_q4_K* w0, const block_q4_K* w1,
                                      const block_q8_1* x, int K, float& out0, float& out1) {
    const int nb = K / QK_K;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 vtot0 = _mm256_setzero_ps(), vtot1 = _mm256_setzero_ps();
    float msum0 = 0.0f, msum1 = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d0    = fp16_to_f32_fast(w0[i].d);
        const float dmin0 = fp16_to_f32_fast(w0[i].dmin);
        const float d1    = fp16_to_f32_fast(w1[i].d);
        const float dmin1 = fp16_to_f32_fast(w1[i].dmin);
        const uint8_t* q0 = w0[i].qs;
        const uint8_t* q1 = w1[i].qs;
        const block_q8_1* xb = x + i * 8;

        for (int pair = 0; pair < 4; ++pair) {
            int is = pair * 2;
            __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 0].qs));
            __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[is + 1].qs));
            float xd1 = xb[is + 0].d, xs1 = xb[is + 0].s;
            float xd2 = xb[is + 1].d, xs2 = xb[is + 1].s;

            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_host(is + 0, w0[i].scales, &sc1, &m1);
            get_scale_min_k4_host(is + 1, w0[i].scales, &sc2, &m2);
            __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q0 + pair * 32));
            vtot0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (float)sc1 * xd1),
                                    _mm256_cvtepi32_ps(dot32_u8_i8_vec(_mm256_and_si256(b0, mask0f), x1, ones16)), vtot0);
            vtot0 = _mm256_fmadd_ps(_mm256_set1_ps(d0 * (float)sc2 * xd2),
                                    _mm256_cvtepi32_ps(dot32_u8_i8_vec(_mm256_and_si256(_mm256_srli_epi16(b0, 4), mask0f), x2, ones16)), vtot0);
            msum0 -= dmin0 * ((float)m1 * xs1 + (float)m2 * xs2);

            get_scale_min_k4_host(is + 0, w1[i].scales, &sc1, &m1);
            get_scale_min_k4_host(is + 1, w1[i].scales, &sc2, &m2);
            __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q1 + pair * 32));
            vtot1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (float)sc1 * xd1),
                                    _mm256_cvtepi32_ps(dot32_u8_i8_vec(_mm256_and_si256(b1, mask0f), x1, ones16)), vtot1);
            vtot1 = _mm256_fmadd_ps(_mm256_set1_ps(d1 * (float)sc2 * xd2),
                                    _mm256_cvtepi32_ps(dot32_u8_i8_vec(_mm256_and_si256(_mm256_srli_epi16(b1, 4), mask0f), x2, ones16)), vtot1);
            msum1 -= dmin1 * ((float)m1 * xs1 + (float)m2 * xs2);
        }
    }
    out0 = hsum256_ps(vtot0) + msum0;
    out1 = hsum256_ps(vtot1) + msum1;
}

// Unpack-Once Multi-Token AVX2 Q4_K dot product (ZERO per-subblock horizontal stalls!)
static inline void dot_row_q4_K_multi_avx2(const block_q4_K* w, const block_q8_1* x_contig,
                                           int n_toks, int nb_x, int K, float* out) {
    if (n_toks == 1) {
        out[0] = dot_row_q4_K_avx2(w, x_contig, K);
        return;
    }
    const int nb = K / QK_K;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);

    __m256 vtot[8];
    float msum[8] = {};
    for (int t = 0; t < n_toks; ++t) vtot[t] = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_f32_fast(w[i].d);
        const float dmin = fp16_to_f32_fast(w[i].dmin);
        const uint8_t* q = w[i].qs;

        for (int pair = 0; pair < 4; ++pair) {
            int is = pair * 2;
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_host(is + 0, w[i].scales, &sc1, &m1);
            get_scale_min_k4_host(is + 1, w[i].scales, &sc2, &m2);
            float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;
            float ds2 = d * (float)sc2, dm2 = dmin * (float)m2;

            __m256i q32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + pair * 32));
            __m256i w1  = _mm256_and_si256(q32, mask0f);
            __m256i w2  = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask0f);

            int b0 = i * 8 + is;
            for (int t = 0; t < n_toks; ++t) {
                const block_q8_1* xb = x_contig + (size_t)t * nb_x + b0;
                __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[0].qs));
                __m256i x2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[1].qs));
                vtot[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds1 * xb[0].d),
                                          _mm256_cvtepi32_ps(dot32_u8_i8_vec(w1, x1, ones16)), vtot[t]);
                vtot[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds2 * xb[1].d),
                                          _mm256_cvtepi32_ps(dot32_u8_i8_vec(w2, x2, ones16)), vtot[t]);
                msum[t] -= dm1 * xb[0].s + dm2 * xb[1].s;
            }
        }
    }
    for (int t = 0; t < n_toks; ++t) out[t] = hsum256_ps(vtot[t]) + msum[t];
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

// Expand 4 sign bytes (s0, s1, s2, s3 -> 32 sign bits) into 32 bytes of {+1, -1} (bit==1 -> -1, bit==0 -> +1)
static inline __m256i expand_32_signs_avx2(uint32_t s4_bytes) {
    __m256i sv = _mm256_set1_epi32((int)s4_bytes);
    const __m256i shuf = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1,
        2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m256i bmask = _mm256_setr_epi8(
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128,
        1,2,4,8,16,32,64,(char)128, 1,2,4,8,16,32,64,(char)128);
    __m256i bcast = _mm256_shuffle_epi8(sv, shuf);
    __m256i eq    = _mm256_cmpeq_epi8(_mm256_and_si256(bcast, bmask), bmask);
    return _mm256_or_si256(eq, _mm256_set1_epi8(1));
}

static float dot_row_iq2_xxs_avx2(const block_iq2_xxs* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vtot = _mm256_setzero_ps();
    uint32_t aux32[2];
    const uint8_t* aux8 = (const uint8_t*)aux32;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const block_q8_1* xb = x + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            std::memcpy(aux32, w[i].qs + 4 * ib, 8);
            float sc = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f * xb[ib].d;
            __m256i w32 = _mm256_set_epi64x(
                (long long)H_IQ2XXS_GRID[aux8[3]], (long long)H_IQ2XXS_GRID[aux8[2]],
                (long long)H_IQ2XXS_GRID[aux8[1]], (long long)H_IQ2XXS_GRID[aux8[0]]);
            uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >>  0) & 127u]
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >>  7) & 127u] << 8)
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >> 14) & 127u] << 16)
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >> 21) & 127u] << 24);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, expand_32_signs_avx2(s4)), ones16);
            vtot = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

static float dot_row_iq2_xs_avx2(const block_iq2_xs* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vtot = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const block_q8_1* xb = x + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            float sc0 = d * (0.5f + (float)(w[i].scales[ib] & 0xFu)) * 0.25f * xb[ib].d;
            float sc1 = d * (0.5f + (float)(w[i].scales[ib] >>  4)) * 0.25f * xb[ib].d;
            uint16_t q0 = w[i].qs[4 * ib + 0], q1 = w[i].qs[4 * ib + 1];
            uint16_t q2 = w[i].qs[4 * ib + 2], q3 = w[i].qs[4 * ib + 3];
            __m256i w32 = _mm256_set_epi64x(
                (long long)H_IQ2XS_GRID[q3 & 511u], (long long)H_IQ2XS_GRID[q2 & 511u],
                (long long)H_IQ2XS_GRID[q1 & 511u], (long long)H_IQ2XS_GRID[q0 & 511u]);
            uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[q0 >> 9]
                        | ((uint32_t)H_KSIGNS_IQ2XS[q1 >> 9] << 8)
                        | ((uint32_t)H_KSIGNS_IQ2XS[q2 >> 9] << 16)
                        | ((uint32_t)H_KSIGNS_IQ2XS[q3 >> 9] << 24);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, expand_32_signs_avx2(s4)), ones16);
            __m256 vsc  = _mm256_setr_ps(sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1);
            vtot = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

static float dot_row_iq2_s_avx2(const block_iq2_s* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vtot = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const uint8_t* qs = w[i].qs;
        const uint8_t* qh = w[i].qh;
        const uint8_t* signs = qs + QK_K / 8;
        const block_q8_1* xb = x + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            float sc0 = d * (0.5f + (float)(w[i].scales[ib] & 0xFu)) * 0.25f * xb[ib].d;
            float sc1 = d * (0.5f + (float)(w[i].scales[ib] >>  4)) * 0.25f * xb[ib].d;
            uint32_t h = qh[ib];
            uint32_t g0 = qs[4 * ib + 0] | ((h << 8) & 0x300u);
            uint32_t g1 = qs[4 * ib + 1] | ((h << 6) & 0x300u);
            uint32_t g2 = qs[4 * ib + 2] | ((h << 4) & 0x300u);
            uint32_t g3 = qs[4 * ib + 3] | ((h << 2) & 0x300u);
            __m256i w32 = _mm256_set_epi64x(
                (long long)H_IQ2S_GRID[g3], (long long)H_IQ2S_GRID[g2],
                (long long)H_IQ2S_GRID[g1], (long long)H_IQ2S_GRID[g0]);
            uint32_t s4;
            std::memcpy(&s4, signs + 4 * ib, 4);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, expand_32_signs_avx2(s4)), ones16);
            __m256 vsc  = _mm256_setr_ps(sc0, sc0, sc0, sc0, sc1, sc1, sc1, sc1);
            vtot = _mm256_fmadd_ps(vsc, _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

static float dot_row_iq3_xxs_avx2(const block_iq3_xxs* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vtot = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const uint8_t* qs = w[i].qs;
        const uint8_t* ss = qs + QK_K / 4;
        const block_q8_1* xb = x + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux32;
            std::memcpy(&aux32, ss + 4 * ib, 4);
            float sc = d * (0.5f + (float)(aux32 >> 28)) * 0.5f * xb[ib].d;
            const uint8_t* qb = qs + 8 * ib;
            __m256i w32 = _mm256_set_epi32(
                (int)H_IQ3XXS_GRID[qb[7]], (int)H_IQ3XXS_GRID[qb[6]],
                (int)H_IQ3XXS_GRID[qb[5]], (int)H_IQ3XXS_GRID[qb[4]],
                (int)H_IQ3XXS_GRID[qb[3]], (int)H_IQ3XXS_GRID[qb[2]],
                (int)H_IQ3XXS_GRID[qb[1]], (int)H_IQ3XXS_GRID[qb[0]]);
            uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[(aux32 >>  0) & 127u]
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >>  7) & 127u] << 8)
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >> 14) & 127u] << 16)
                        | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >> 21) & 127u] << 24);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, expand_32_signs_avx2(s4)), ones16);
            vtot = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

static float dot_row_iq3_s_avx2(const block_iq3_s* w, const block_q8_1* x, int K) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 vtot = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_f32_fast(w[i].d);
        const uint8_t* qs = w[i].qs;
        const uint8_t* qh = w[i].qh;
        const uint8_t* signs = w[i].signs;
        const block_q8_1* xb = x + i * 8;
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc4 = (ib & 1) ? (w[i].scales[ib >> 1] >> 4) : (w[i].scales[ib >> 1] & 0xFu);
            float sc = d * (float)(1 + 2 * sc4) * xb[ib].d;
            uint32_t h = qh[ib];
            const uint8_t* qb = qs + 8 * ib;
            __m256i w32 = _mm256_set_epi32(
                (int)H_IQ3S_GRID[qb[7] | ((h << 1) & 256u)], (int)H_IQ3S_GRID[qb[6] | ((h << 2) & 256u)],
                (int)H_IQ3S_GRID[qb[5] | ((h << 3) & 256u)], (int)H_IQ3S_GRID[qb[4] | ((h << 4) & 256u)],
                (int)H_IQ3S_GRID[qb[3] | ((h << 5) & 256u)], (int)H_IQ3S_GRID[qb[2] | ((h << 6) & 256u)],
                (int)H_IQ3S_GRID[qb[1] | ((h << 7) & 256u)], (int)H_IQ3S_GRID[qb[0] | ((h << 8) & 256u)]);
            uint32_t s4;
            std::memcpy(&s4, signs + 4 * ib, 4);
            __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb[ib].qs));
            __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, expand_32_signs_avx2(s4)), ones16);
            vtot = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(p32), vtot);
        }
    }
    return hsum256_ps(vtot);
}

// Unpack-Once Multi-Token AVX2 dot for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S!
// Unpacks grid weights & signs ONCE per subblock and dots all n_toks tokens in L1!
template <GGMLType WTYPE>
static inline void dot_row_iq_multi_avx2(const void* w_ptr, const block_q8_1* x_base,
                                         const int32_t* tok_idx, int n_toks, int nb_x, int K, float* out) {
    const int nb = K / QK_K;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const block_q8_1* xptrs[8];
    __m256 vtot[8];
    for (int t = 0; t < n_toks; ++t) {
        xptrs[t] = x_base + (size_t)(tok_idx ? tok_idx[t] : t) * nb_x;
        vtot[t]  = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        if constexpr (WTYPE == GGML_TYPE_IQ2_XXS) {
            const auto& w = static_cast<const block_iq2_xxs*>(w_ptr)[i];
            const float d = fp16_to_f32_fast(w.d);
            uint32_t aux32[2]; const uint8_t* aux8 = (const uint8_t*)aux32;
            for (int ib = 0; ib < 8; ++ib) {
                std::memcpy(aux32, w.qs + 4 * ib, 8);
                float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                __m256i w32 = _mm256_set_epi64x((long long)H_IQ2XXS_GRID[aux8[3]], (long long)H_IQ2XXS_GRID[aux8[2]],
                                                (long long)H_IQ2XXS_GRID[aux8[1]], (long long)H_IQ2XXS_GRID[aux8[0]]);
                uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >>  0) & 127u]
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >>  7) & 127u] << 8)
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >> 14) & 127u] << 16)
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32[1] >> 21) & 127u] << 24);
                __m256i sgn = expand_32_signs_avx2(s4);
                int blk = i * 8 + ib;
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1& xb = xptrs[t][blk];
                    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, sgn), ones16);
                    vtot[t] = _mm256_fmadd_ps(_mm256_set1_ps(db * xb.d), _mm256_cvtepi32_ps(p32), vtot[t]);
                }
            }
        } else if constexpr (WTYPE == GGML_TYPE_IQ2_XS) {
            const auto& w = static_cast<const block_iq2_xs*>(w_ptr)[i];
            const float d = fp16_to_f32_fast(w.d);
            for (int ib = 0; ib < 8; ++ib) {
                float db0 = d * (0.5f + (float)(w.scales[ib] & 0xFu)) * 0.25f;
                float db1 = d * (0.5f + (float)(w.scales[ib] >>  4)) * 0.25f;
                uint16_t q0 = w.qs[4*ib+0], q1 = w.qs[4*ib+1], q2 = w.qs[4*ib+2], q3 = w.qs[4*ib+3];
                __m256i w32 = _mm256_set_epi64x((long long)H_IQ2XS_GRID[q3 & 511u], (long long)H_IQ2XS_GRID[q2 & 511u],
                                                (long long)H_IQ2XS_GRID[q1 & 511u], (long long)H_IQ2XS_GRID[q0 & 511u]);
                uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[q0 >> 9] | ((uint32_t)H_KSIGNS_IQ2XS[q1 >> 9] << 8)
                            | ((uint32_t)H_KSIGNS_IQ2XS[q2 >> 9] << 16) | ((uint32_t)H_KSIGNS_IQ2XS[q3 >> 9] << 24);
                __m256i sgn = expand_32_signs_avx2(s4);
                __m256 vdb  = _mm256_setr_ps(db0, db0, db0, db0, db1, db1, db1, db1);
                int blk = i * 8 + ib;
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1& xb = xptrs[t][blk];
                    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, sgn), ones16);
                    vtot[t] = _mm256_fmadd_ps(_mm256_mul_ps(vdb, _mm256_set1_ps(xb.d)), _mm256_cvtepi32_ps(p32), vtot[t]);
                }
            }
        } else if constexpr (WTYPE == GGML_TYPE_IQ2_S) {
            const auto& w = static_cast<const block_iq2_s*>(w_ptr)[i];
            const float d = fp16_to_f32_fast(w.d);
            const uint8_t* qs = w.qs; const uint8_t* signs = qs + QK_K / 8;
            for (int ib = 0; ib < 8; ++ib) {
                float db0 = d * (0.5f + (float)(w.scales[ib] & 0xFu)) * 0.25f;
                float db1 = d * (0.5f + (float)(w.scales[ib] >>  4)) * 0.25f;
                uint32_t h = w.qh[ib];
                __m256i w32 = _mm256_set_epi64x(
                    (long long)H_IQ2S_GRID[qs[4*ib+3] | ((h << 2) & 0x300u)],
                    (long long)H_IQ2S_GRID[qs[4*ib+2] | ((h << 4) & 0x300u)],
                    (long long)H_IQ2S_GRID[qs[4*ib+1] | ((h << 6) & 0x300u)],
                    (long long)H_IQ2S_GRID[qs[4*ib+0] | ((h << 8) & 0x300u)]);
                uint32_t s4; std::memcpy(&s4, signs + 4 * ib, 4);
                __m256i sgn = expand_32_signs_avx2(s4);
                __m256 vdb  = _mm256_setr_ps(db0, db0, db0, db0, db1, db1, db1, db1);
                int blk = i * 8 + ib;
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1& xb = xptrs[t][blk];
                    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, sgn), ones16);
                    vtot[t] = _mm256_fmadd_ps(_mm256_mul_ps(vdb, _mm256_set1_ps(xb.d)), _mm256_cvtepi32_ps(p32), vtot[t]);
                }
            }
        } else if constexpr (WTYPE == GGML_TYPE_IQ3_XXS) {
            const auto& w = static_cast<const block_iq3_xxs*>(w_ptr)[i];
            const float d = fp16_to_f32_fast(w.d);
            const uint8_t* qs = w.qs; const uint8_t* ss = qs + QK_K / 4;
            for (int ib = 0; ib < 8; ++ib) {
                uint32_t aux32; std::memcpy(&aux32, ss + 4 * ib, 4);
                float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                const uint8_t* qb = qs + 8 * ib;
                __m256i w32 = _mm256_set_epi32(
                    (int)H_IQ3XXS_GRID[qb[7]], (int)H_IQ3XXS_GRID[qb[6]], (int)H_IQ3XXS_GRID[qb[5]], (int)H_IQ3XXS_GRID[qb[4]],
                    (int)H_IQ3XXS_GRID[qb[3]], (int)H_IQ3XXS_GRID[qb[2]], (int)H_IQ3XXS_GRID[qb[1]], (int)H_IQ3XXS_GRID[qb[0]]);
                uint32_t s4 = (uint32_t)H_KSIGNS_IQ2XS[(aux32 >>  0) & 127u]
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >>  7) & 127u] << 8)
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >> 14) & 127u] << 16)
                            | ((uint32_t)H_KSIGNS_IQ2XS[(aux32 >> 21) & 127u] << 24);
                __m256i sgn = expand_32_signs_avx2(s4);
                int blk = i * 8 + ib;
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1& xb = xptrs[t][blk];
                    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, sgn), ones16);
                    vtot[t] = _mm256_fmadd_ps(_mm256_set1_ps(db * xb.d), _mm256_cvtepi32_ps(p32), vtot[t]);
                }
            }
        } else if constexpr (WTYPE == GGML_TYPE_IQ3_S) {
            const auto& w = static_cast<const block_iq3_s*>(w_ptr)[i];
            const float d = fp16_to_f32_fast(w.d);
            for (int ib = 0; ib < 8; ++ib) {
                uint8_t sc4 = (ib & 1) ? (w.scales[ib >> 1] >> 4) : (w.scales[ib >> 1] & 0xFu);
                float db = d * (float)(1 + 2 * sc4);
                uint32_t h = w.qh[ib]; const uint8_t* qb = w.qs + 8 * ib;
                __m256i w32 = _mm256_set_epi32(
                    (int)H_IQ3S_GRID[qb[7] | ((h << 1) & 256u)], (int)H_IQ3S_GRID[qb[6] | ((h << 2) & 256u)],
                    (int)H_IQ3S_GRID[qb[5] | ((h << 3) & 256u)], (int)H_IQ3S_GRID[qb[4] | ((h << 4) & 256u)],
                    (int)H_IQ3S_GRID[qb[3] | ((h << 5) & 256u)], (int)H_IQ3S_GRID[qb[2] | ((h << 6) & 256u)],
                    (int)H_IQ3S_GRID[qb[1] | ((h << 7) & 256u)], (int)H_IQ3S_GRID[qb[0] | ((h << 8) & 256u)]);
                uint32_t s4; std::memcpy(&s4, w.signs + 4 * ib, 4);
                __m256i sgn = expand_32_signs_avx2(s4);
                int blk = i * 8 + ib;
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1& xb = xptrs[t][blk];
                    __m256i x32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                    __m256i p32 = dot32_u8_i8_vec(w32, _mm256_sign_epi8(x32, sgn), ones16);
                    vtot[t] = _mm256_fmadd_ps(_mm256_set1_ps(db * xb.d), _mm256_cvtepi32_ps(p32), vtot[t]);
                }
            }
        }
    }
    for (int t = 0; t < n_toks; ++t) out[t] = hsum256_ps(vtot[t]);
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
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax = _mm256_set1_epi32(127);
    const __m256i ones16 = _mm256_set1_epi16(1);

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
            __m256 vinv = _mm256_set1_ps(inv_d);

            // Vectorized AVX2 round-to-nearest + clamp + pack to 32 int8s!
            __m256i i0 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv))));
            __m256i i1 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv))));
            __m256i i2 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv))));
            __m256i i3 = _mm256_min_epi32(vmax, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv))));

            __m256i sum32 = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            int32_t sum_q = hsum256_epi32(sum32);

            // Pack 4x8 int32 -> 2x16 int16 -> 32 int8 (accounting for AVX2 128-bit lane interleaving!)
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
            __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
            __m128i q0 = _mm_packs_epi16(p0, p1);
            __m128i q1 = _mm_packs_epi16(p2, p3);

            block_q8_1& dst = y[(size_t)m * nb + b];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 0),  q0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + 16), q1);
            dst.d = d;
            dst.s = d * (float)sum_q;
        }
    }
    (void)ones16;
}

void dot2_iq4_xs_avx2(const void* w0, const void* w1, const block_q8_1* x_q8, int K, float& out0, float& out1) {
    dot2_row_iq4_xs_avx2((const block_iq4_xs*)w0, (const block_iq4_xs*)w1, x_q8, K, out0, out1);
}

void dot2_q4_K_avx2(const void* w0, const void* w1, const block_q8_1* x_q8, int K, float& out0, float& out1) {
    dot2_row_q4_K_avx2((const block_q4_K*)w0, (const block_q4_K*)w1, x_q8, K, out0, out1);
}

void dot2_iq4_xs_multi_avx2(const void* w0, const void* w1, const block_q8_1* x_base,
                            const int32_t* tok_idx, int n_toks, int nb_x, int K,
                            float* out0, float* out1) {
    dot2_row_iq4_xs_multi_avx2((const block_iq4_xs*)w0, (const block_iq4_xs*)w1,
                               x_base, tok_idx, n_toks, nb_x, K, out0, out1);
}

void dot_q4_K_multi_avx2(const void* w, const block_q8_1* x_contig, int n_toks, int nb_x, int K, float* out) {
    dot_row_q4_K_multi_avx2((const block_q4_K*)w, x_contig, n_toks, nb_x, K, out);
}

void dot_row_multi_avx2(GGMLType type, const void* w_row, const block_q8_1* x_base,
                        const int32_t* tok_idx, int n_toks, int nb_x, int K, float* out) {
    if (n_toks == 1) {
        out[0] = dot_row_avx2(type, w_row, x_base + (size_t)(tok_idx ? tok_idx[0] : 0) * nb_x, K);
        return;
    }
    switch (type) {
        case GGML_TYPE_IQ2_XXS: dot_row_iq_multi_avx2<GGML_TYPE_IQ2_XXS>(w_row, x_base, tok_idx, n_toks, nb_x, K, out); return;
        case GGML_TYPE_IQ2_XS:  dot_row_iq_multi_avx2<GGML_TYPE_IQ2_XS> (w_row, x_base, tok_idx, n_toks, nb_x, K, out); return;
        case GGML_TYPE_IQ2_S:   dot_row_iq_multi_avx2<GGML_TYPE_IQ2_S>  (w_row, x_base, tok_idx, n_toks, nb_x, K, out); return;
        case GGML_TYPE_IQ3_XXS: dot_row_iq_multi_avx2<GGML_TYPE_IQ3_XXS>(w_row, x_base, tok_idx, n_toks, nb_x, K, out); return;
        case GGML_TYPE_IQ3_S:   dot_row_iq_multi_avx2<GGML_TYPE_IQ3_S>  (w_row, x_base, tok_idx, n_toks, nb_x, K, out); return;
        default:
            for (int t = 0; t < n_toks; ++t) {
                out[t] = dot_row_avx2(type, w_row, x_base + (size_t)(tok_idx ? tok_idx[t] : t) * nb_x, K);
            }
            return;
    }
}

float dot_row_avx2(GGMLType type, const void* w_row, const block_q8_1* x_q8, int K) {
    switch (type) {
        case GGML_TYPE_IQ4_XS:  return dot_row_iq4_xs_avx2((const block_iq4_xs*)w_row, x_q8, K);
        case GGML_TYPE_IQ2_XXS: return dot_row_iq2_xxs_avx2((const block_iq2_xxs*)w_row, x_q8, K);
        case GGML_TYPE_IQ2_XS:  return dot_row_iq2_xs_avx2((const block_iq2_xs*)w_row, x_q8, K);
        case GGML_TYPE_IQ2_S:   return dot_row_iq2_s_avx2((const block_iq2_s*)w_row, x_q8, K);
        case GGML_TYPE_IQ3_XXS: return dot_row_iq3_xxs_avx2((const block_iq3_xxs*)w_row, x_q8, K);
        case GGML_TYPE_IQ3_S:   return dot_row_iq3_s_avx2((const block_iq3_s*)w_row, x_q8, K);
        case GGML_TYPE_Q4_K:    return dot_row_q4_K_avx2((const block_q4_K*)w_row, x_q8, K);
        case GGML_TYPE_Q5_K:    return dot_row_q5_K_avx2((const block_q5_K*)w_row, x_q8, K);
        case GGML_TYPE_Q8_0:    return dot_row_q8_0_avx2((const block_q8_0*)w_row, x_q8, K);
        case GGML_TYPE_Q6_K:    return dot_row_q6_K_avx2((const block_q6_K*)w_row, x_q8, K);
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

    // Phase 1: Parallelize `inter` (512 rows) across 8 chunks; use 2-row shared-X IQ4_XS when gate+up are IQ4_XS!
    constexpr int N_CHUNKS_1 = 8;
    int rows_per_c1 = inter / N_CHUNKS_1;
    bool both_iq4xs = (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_IQ4_XS);
    parallel_for_fn(N_CHUNKS_1, [&](int c) {
        int r0 = c * rows_per_c1;
        int r1 = r0 + rows_per_c1;
        if (both_iq4xs) {
            for (int r = r0; r < r1; ++r) {
                const block_iq4_xs* gw = reinterpret_cast<const block_iq4_xs*>(gate_ptr + (size_t)r * gate_rb);
                const block_iq4_xs* uw = reinterpret_cast<const block_iq4_xs*>(up_ptr   + (size_t)r * up_rb);
                for (int t = 0; t < n_toks; ++t) {
                    const block_q8_1* xt = x_q8 + (size_t)tok_idx[t] * nb_x;
                    float g, u;
                    dot2_row_iq4_xs_avx2(gw, uw, xt, K, g, u);
                    inter_f32[t * inter + r] = (g / (1.0f + std::exp(-g))) * u;
                }
            }
        } else {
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
