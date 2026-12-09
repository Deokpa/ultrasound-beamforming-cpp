// Signal processing helpers: FFT, envelope detection, axial band-pass, log compression.
#pragma once

#include "usbf/types.hpp"

#include <complex>
#include <vector>

namespace usbf {

// In-place radix-2 FFT; size must be a power of two. inverse=true includes the 1/N scaling.
void fft(std::vector<std::complex<double>>& a, bool inverse);
std::size_t next_pow2(std::size_t n);

// Envelope of each A-line via the analytic signal (Hilbert transform along z).
Image envelope(const Image& rf);

// Gaussian band-pass along z, centred on spatial frequency kc [cycles/m] with -6 dB full width bw [cycles/m].
void axial_bandpass(Image& rf, double dz, double kc, double bw);

// 20*log10(env / max(env)), clipped to [-dynamic_range_db, 0].
Image log_compress(const Image& env, double dynamic_range_db);

} // namespace usbf
