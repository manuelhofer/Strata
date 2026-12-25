// strata/core/a770_logprob.hpp - log-softmax of one logits row on the host, for the "LP" lines (logprobs=K).
// The plain loops (scalar double exp over the vocabulary + an index sort) cost about 2.5 ms per token at 248320 ids; the same
// numbers come out of two vector passes. Only what is REPORTED passes through here, never the choice of a token.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace strata::core {

__attribute__((target("avx2,fma"))) inline double a770_lse_avx2(const float* x, size_t n) {
    size_t i = 0;
    __m256 m = _mm256_set1_ps(-INFINITY);
    __m256 bad = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        const __m256 f = _mm256_loadu_ps(x + i);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(f, f, _CMP_UNORD_Q));
        m = _mm256_max_ps(f, m);
    }
    if (_mm256_movemask_ps(bad) != 0) return NAN;   // broken logits stay visible in the printed numbers
    alignas(32) float t[8];
    _mm256_store_ps(t, m);
    float mx = -INFINITY;
    for (const float v : t) mx = std::max(mx, v);
    for (; i < n; ++i) mx = std::max(mx, x[i]);
    // exp(d), d <= 0, in double: 2^k * e^r with |r| <= ln2/2 and the Taylor series to r^11 (relative error < 1e-13)
    const __m256d M = _mm256_set1_pd((double) mx), L2 = _mm256_set1_pd(1.4426950408889634), HI = _mm256_set1_pd(6.93147180369123816490e-01),
                  LO = _mm256_set1_pd(1.90821492927058770002e-10), LOW = _mm256_set1_pd(-700.0), ONE = _mm256_set1_pd(1.0);
    static const double c[] = {1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0};
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    auto ex = [&](__m128 f) __attribute__((target("avx2,fma"), always_inline)) {
        const __m256d d = _mm256_max_pd(_mm256_sub_pd(_mm256_cvtps_pd(f), M), LOW);
        const __m256d k = _mm256_round_pd(_mm256_mul_pd(d, L2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256d r = _mm256_fnmadd_pd(k, LO, _mm256_fnmadd_pd(k, HI, d));
        __m256d p = _mm256_set1_pd(c[0]);
        for (int j = 1; j < 12; ++j) p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(c[j]));
        const __m256i e = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(k)), 52);
        return _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(p), e));
    };
    (void) ONE;
    for (i = 0; i + 8 <= n; i += 8) {
        const __m256 f = _mm256_loadu_ps(x + i);
        s0 = _mm256_add_pd(s0, ex(_mm256_castps256_ps128(f)));
        s1 = _mm256_add_pd(s1, ex(_mm256_extractf128_ps(f, 1)));
    }
    alignas(32) double q[4];
    _mm256_store_pd(q, _mm256_add_pd(s0, s1));
    double se = q[0] + q[1] + q[2] + q[3];
    for (; i < n; ++i) se += std::exp((double) x[i] - mx);
    return (double) mx + std::log(se);
}

/// log(sum(exp(x))): what every reported log-probability subtracts.
inline double a770_logsumexp(const float* x, size_t n) {
    static const bool fast = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (fast) return a770_lse_avx2(x, n);
    float mx = -INFINITY;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    double se = 0.0;
    for (size_t i = 0; i < n; ++i) se += std::exp((double) x[i] - mx);
    return (double) mx + std::log(se);
}

/// The ids of the k largest values, largest first (k <= 20; among equal values the smaller id first).
inline void a770_top_k(const float* x, size_t n, int k, int32_t* out) {
    float v[20];
    int m = 0;
    for (size_t i = 0; i < n; ++i) {
        const float f = x[i];
        if (m == k && !(f > v[m - 1])) continue;
        int j = m < k ? m++ : m - 1;
        for (; j > 0 && f > v[j - 1]; --j) { v[j] = v[j - 1]; out[j] = out[j - 1]; }
        v[j] = f;
        out[j] = (int32_t) i;
    }
}

}   // namespace strata::core
