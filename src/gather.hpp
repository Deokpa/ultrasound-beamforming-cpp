// Inner loop of the tiled delay engine, in a scalar and an AVX2 version (internal header).
//
//   for k in [0, n):  if rx[k] >= 0 and 0 <= ti[k] + rx[k] < idx_max:
//       idx = ti[k] + rx[k];  i0 = floor(idx);  f = float(idx - i0)
//       acc[k] += ch[i0] + f * (ch[i0 + 1] - ch[i0])
//
// Both versions do the same float operations in the same order (no FMA contraction), so their
// results are bit-identical.
#pragma once

#include <cstddef>

namespace usbf::detail {

using AccumulateFn = void (*)(const float* ch, const double* ti, const double* rx, std::size_t n, double idx_max,
                              float* acc);

void accumulate_scalar(const float* ch, const double* ti, const double* rx, std::size_t n, double idx_max, float* acc);

#ifdef USBF_HAS_AVX2
void accumulate_avx2(const float* ch, const double* ti, const double* rx, std::size_t n, double idx_max, float* acc);
#endif

// true when this binary has the AVX2 kernel and the CPU runs it.
bool avx2_available();

} // namespace usbf::detail
