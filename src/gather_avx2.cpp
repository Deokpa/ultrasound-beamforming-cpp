// AVX2 version of the delay-engine inner loop (compiled with -mavx2 -ffp-contract=off only for
// this file; selected at run time, so the library still runs on CPUs without AVX2).
//
// Eight depths per iteration: the fractional sample index stays in double (2 x 4 lanes), the
// integer parts index two 8-lane gathers (ch[i0], ch[i0 + 1]) and the interpolation runs in
// float. Invalid lanes (outside the aperture or the record) gather from index 0 and are masked
// to 0. Same float operations in the same order as accumulate_scalar: bit-identical results.
#include "gather.hpp"

#include <immintrin.h>

namespace usbf::detail {
namespace {

struct Lanes {
    __m128i i0;   // integer sample index (0 for invalid lanes)
    __m128 frac;  // fractional part
    __m128i ok;   // all-ones for valid lanes
};

inline Lanes lanes4(const double* ti, const double* rx, __m256d vmax) {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d r = _mm256_loadu_pd(rx);
    const __m256d idx = _mm256_add_pd(_mm256_loadu_pd(ti), r);
    const __m256d ok = _mm256_and_pd(_mm256_and_pd(_mm256_cmp_pd(r, zero, _CMP_GE_OQ),
                                                   _mm256_cmp_pd(idx, zero, _CMP_GE_OQ)),
                                     _mm256_cmp_pd(idx, vmax, _CMP_LT_OQ));
    const __m256d safe = _mm256_blendv_pd(zero, idx, ok);
    const __m128i i0 = _mm256_cvttpd_epi32(safe); // truncation == floor for idx >= 0
    const __m128 frac = _mm256_cvtpd_ps(_mm256_sub_pd(safe, _mm256_cvtepi32_pd(i0)));
    // 64-bit lane mask -> 32-bit lane mask
    const __m256i oki = _mm256_castpd_si256(ok);
    const __m128i m32 = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(_mm256_castsi256_si128(oki)),
                                                        _mm_castsi128_ps(_mm256_extracti128_si256(oki, 1)),
                                                        _MM_SHUFFLE(2, 0, 2, 0)));
    return {i0, frac, m32};
}

} // namespace

void accumulate_avx2(const float* ch, const double* ti, const double* rx, std::size_t n, double idx_max, float* acc) {
    const __m256d vmax = _mm256_set1_pd(idx_max);
    const __m256i one = _mm256_set1_epi32(1);
    std::size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        const Lanes lo = lanes4(ti + k, rx + k, vmax), hi = lanes4(ti + k + 4, rx + k + 4, vmax);
        const __m256i ok = _mm256_set_m128i(hi.ok, lo.ok);
        if (_mm256_testz_si256(ok, ok)) continue;
        const __m256i i0 = _mm256_set_m128i(hi.i0, lo.i0);
        const __m256 frac = _mm256_set_m128(hi.frac, lo.frac);
        const __m256 a = _mm256_i32gather_ps(ch, i0, 4);
        const __m256 b = _mm256_i32gather_ps(ch, _mm256_add_epi32(i0, one), 4);
        const __m256 v = _mm256_add_ps(a, _mm256_mul_ps(frac, _mm256_sub_ps(b, a)));
        const __m256 add = _mm256_and_ps(v, _mm256_castsi256_ps(ok));
        _mm256_storeu_ps(acc + k, _mm256_add_ps(_mm256_loadu_ps(acc + k), add));
    }
    accumulate_scalar(ch, ti + k, rx + k, n - k, idx_max, acc + k);
}

} // namespace usbf::detail
