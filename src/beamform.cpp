#include "usbf/beamform.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#ifdef USBF_HAS_OPENMP
#include <omp.h>
#endif

namespace usbf {

double time_of_flight(const Acquisition& acq, std::size_t tx, double x, double z, double xe, double c) {
    const double d_rx = std::hypot(x - xe, z);
    if (acq.mode == Mode::Photoacoustic) return d_rx / c;
    // Plane wave steered by theta, fired from the element row with delays >= 0 (Perrot et al. 2021, eq. 6).
    const double th = acq.angles[tx];
    const double half_l = 0.5 * acq.aperture_length();
    const double d_tx = x * std::sin(th) + z * std::cos(th) + half_l * std::abs(std::sin(th));
    return (d_tx + d_rx) / c;
}

namespace {

float apod_weight(Apodization a, double u /* in [-1, 1] */) {
    switch (a) {
    case Apodization::Boxcar: return 1.0f;
    case Apodization::Hann: {
        const double v = std::cos(0.5 * std::numbers::pi * u);
        return static_cast<float>(v * v);
    }
    case Apodization::Tukey50: {
        const double au = std::abs(u);
        if (au <= 0.5) return 1.0f;
        const double v = std::cos(std::numbers::pi * (au - 0.5));
        return static_cast<float>(0.5 * (1.0 + v));
    }
    }
    return 1.0f;
}

} // namespace

// v1 delay engine: the time of flight separates into a transmit term that depends on (tx, x, z)
// and a receive term that depends on (e, x, z):
//     idx(tx, e) = fs * (d_tx(tx, x, z) / c - t0[tx])  +  fs * d_rx(e, x, z) / c
// v0 evaluated both (one hypot, one sin and one cos) for every (pixel, element, transmit), i.e.
// 1408 times per pixel. v1 tabulates the transmit term per image column (n_tx x n_z, the
// steering sines and cosines once per frame), evaluates the receive term once per (pixel, element)
// and loops only over the elements inside the f-number aperture. Same arithmetic in double, so the
// output matches v0 to rounding.
Image beamform(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p) {
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, ns = acq.n_samp, ntx = acq.n_tx, nz = grid.nz();
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    const double fs_c = acq.fs / c;
    const double idx_max = static_cast<double>(ns - 1);
    Image rf(grid.nx(), nz);

    // Per-transmit steering constants (once per frame).
    std::vector<double> sin_t(ntx, 0.0), cos_t(ntx, 0.0), off_t(ntx, 0.0);
    const bool pa = acq.mode == Mode::Photoacoustic;
    const double half_l = 0.5 * acq.aperture_length();
    for (std::size_t tx = 0; tx < ntx; ++tx) {
        if (pa) continue;
        sin_t[tx] = std::sin(acq.angles[tx]);
        cos_t[tx] = std::cos(acq.angles[tx]);
        off_t[tx] = half_l * std::abs(sin_t[tx]);
    }
    // Elements must be sorted for the aperture search.
    const auto& ex = acq.elem_x;
    if (!std::is_sorted(ex.begin(), ex.end())) throw std::invalid_argument("beamform: elem_x must be ascending");

    const auto nx = static_cast<long long>(grid.nx());
#pragma omp parallel
    {
        std::vector<float> s(ne), w(ne);
        std::vector<double> tx_idx(ntx * nz); // [tx][iz], in samples, t0 removed
#pragma omp for schedule(dynamic, 4)
        for (long long ix = 0; ix < nx; ++ix) {
            const double x = grid.x[static_cast<std::size_t>(ix)];
            for (std::size_t tx = 0; tx < ntx; ++tx)
                for (std::size_t iz = 0; iz < nz; ++iz) {
                    const double d_tx = pa ? 0.0 : x * sin_t[tx] + grid.z[iz] * cos_t[tx] + off_t[tx];
                    tx_idx[tx * nz + iz] = d_tx * fs_c - acq.t0[tx] * acq.fs;
                }
            for (std::size_t iz = 0; iz < nz; ++iz) {
                const double z = grid.z[iz];
                const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                // Active elements: |xe - x| <= half_a.
                const auto e_lo = static_cast<std::size_t>(std::lower_bound(ex.begin(), ex.end(), x - half_a) - ex.begin());
                const auto e_hi = static_cast<std::size_t>(std::upper_bound(ex.begin(), ex.end(), x + half_a) - ex.begin());
                std::fill(s.begin(), s.end(), 0.0f);
                std::fill(w.begin(), w.end(), 0.0f);
                std::size_t n_active = 0;
                for (std::size_t e = e_lo; e < e_hi; ++e) {
                    const double u = (ex[e] - x) / half_a;
                    if (std::abs(u) > 1.0) continue;
                    const float we = apod_weight(p.apod, u);
                    if (we <= 0.0f) continue;
                    w[e] = we;
                    ++n_active;
                    const double rx = std::hypot(x - ex[e], z) * fs_c;
                    float acc = 0.0f;
                    for (std::size_t tx = 0; tx < ntx; ++tx) {
                        const double idx = tx_idx[tx * nz + iz] + rx;
                        if (idx < 0.0 || idx >= idx_max) continue;
                        const auto i0 = static_cast<std::size_t>(idx);
                        const float frac = static_cast<float>(idx - static_cast<double>(i0));
                        const float* ch = acq.channel(tx, e);
                        acc += ch[i0] + frac * (ch[i0 + 1] - ch[i0]);
                    }
                    s[e] = acc;
                }
                rf.at(static_cast<std::size_t>(ix), iz) =
                    n_active ? comb.combine(PixelChannels{s, w, n_active}) : 0.0f;
            }
        }
    }
    comb.postprocess(rf, acq, grid);
    return rf;
}

} // namespace usbf
