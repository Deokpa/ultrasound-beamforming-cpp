#include "usbf/signal.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace usbf {

std::size_t next_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

void fft(std::vector<std::complex<double>>& a, bool inverse) {
    const std::size_t n = a.size();
    if (n == 0 || (n & (n - 1)) != 0) throw std::invalid_argument("fft: size must be a power of two");
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * std::numbers::pi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (std::size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (std::size_t k = 0; k < len / 2; ++k) {
                const auto u = a[i + k];
                const auto v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
    if (inverse)
        for (auto& v : a) v /= static_cast<double>(n);
}

Image envelope(const Image& rf) {
    Image env(rf.nx, rf.nz);
    const std::size_t n = next_pow2(rf.nz);
    const auto nx = static_cast<long long>(rf.nx);
#pragma omp parallel
    {
        std::vector<std::complex<double>> buf(n);
#pragma omp for
        for (long long ix = 0; ix < nx; ++ix) {
            const float* col = rf.column(static_cast<std::size_t>(ix));
            std::fill(buf.begin(), buf.end(), std::complex<double>{});
            for (std::size_t i = 0; i < rf.nz; ++i) buf[i] = col[i];
            fft(buf, false);
            // Analytic signal: keep DC and Nyquist, double positive, zero negative frequencies.
            for (std::size_t k = 1; k < n / 2; ++k) buf[k] *= 2.0;
            for (std::size_t k = n / 2 + 1; k < n; ++k) buf[k] = 0.0;
            fft(buf, true);
            float* out = env.column(static_cast<std::size_t>(ix));
            for (std::size_t i = 0; i < rf.nz; ++i) out[i] = static_cast<float>(std::abs(buf[i]));
        }
    }
    return env;
}

void axial_bandpass(Image& rf, double dz, double kc, double bw) {
    const std::size_t n = next_pow2(rf.nz);
    const double sigma = bw / (2.0 * std::sqrt(2.0 * std::log(2.0))); // -6 dB amplitude ~ FWHM of Gaussian
    std::vector<double> h(n);
    for (std::size_t k = 0; k < n; ++k) {
        const double kk = static_cast<double>(k <= n / 2 ? k : n - k) / (static_cast<double>(n) * dz);
        h[k] = std::exp(-0.5 * (kk - kc) * (kk - kc) / (sigma * sigma));
    }
    const auto nx = static_cast<long long>(rf.nx);
#pragma omp parallel
    {
        std::vector<std::complex<double>> buf(n);
#pragma omp for
        for (long long ix = 0; ix < nx; ++ix) {
            float* col = rf.column(static_cast<std::size_t>(ix));
            std::fill(buf.begin(), buf.end(), std::complex<double>{});
            for (std::size_t i = 0; i < rf.nz; ++i) buf[i] = col[i];
            fft(buf, false);
            for (std::size_t k = 0; k < n; ++k) buf[k] *= h[k];
            fft(buf, true);
            for (std::size_t i = 0; i < rf.nz; ++i) col[i] = static_cast<float>(buf[i].real());
        }
    }
}

Image log_compress(const Image& env, double dynamic_range_db) {
    Image out(env.nx, env.nz);
    const float mx = env.data.empty() ? 1.0f : *std::max_element(env.data.begin(), env.data.end());
    const double ref = mx > 0 ? mx : 1.0;
    for (std::size_t i = 0; i < env.data.size(); ++i) {
        const double v = 20.0 * std::log10(std::max(static_cast<double>(env.data[i]), 1e-30) / ref);
        out.data[i] = static_cast<float>(std::max(v, -dynamic_range_db));
    }
    return out;
}

} // namespace usbf
