// v0 delay engine, kept unchanged as the correctness and speed reference for the optimised
// kernels (tests compare against it, bench/bench_beamform.cpp times it next to them).
#include "usbf/beamform.hpp"

#include <algorithm>
#include <cmath>
#include <vector>
#include <numbers>

namespace usbf {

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

Image beamform_reference(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p) {
    if (comb.needs_quadrature() && !acq.iq_interleaved)
        return beamform_reference(with_quadrature(acq), grid, comb, p);
    if (comb.needs_transmits()) return beamform_per_transmit(acq, grid, comb, p);
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem;
    const std::size_t ns = acq.n_samp;
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    Image rf(grid.nx(), grid.nz());

    const auto nx = static_cast<long long>(grid.nx());
#pragma omp parallel
    {
        std::vector<float> s(ne), w(ne);
#pragma omp for schedule(dynamic, 4)
        for (long long ix = 0; ix < nx; ++ix) {
            const double x = grid.x[static_cast<std::size_t>(ix)];
            for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                const double z = grid.z[iz];
                // Receive aperture from the f-number, never narrower than ~2 elements.
                const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                std::size_t n_active = 0;
                for (std::size_t e = 0; e < ne; ++e) {
                    const double u = (acq.elem_x[e] - x) / half_a;
                    s[e] = 0.0f;
                    if (std::abs(u) > 1.0) { w[e] = 0.0f; continue; }
                    w[e] = apod_weight(p.apod, u);
                    if (w[e] <= 0.0f) continue;
                    ++n_active;
                    float acc = 0.0f;
                    for (std::size_t tx = 0; tx < acq.n_tx; ++tx) {
                        const double t = time_of_flight(acq, tx, x, z, acq.elem_x[e], c) - acq.t0[tx];
                        const double idx = t * acq.fs;
                        if (idx < 0.0 || idx >= static_cast<double>(ns - 1)) continue;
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

Image beamform_per_transmit(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p) {
    if (comb.needs_quadrature() && !acq.iq_interleaved)
        return beamform_per_transmit(with_quadrature(acq), grid, comb, p);
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, nt = acq.n_tx, ns = acq.n_samp;
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    Image rf(grid.nx(), grid.nz());

    const auto nx = static_cast<long long>(grid.nx());
#pragma omp parallel
    {
        std::vector<float> s(nt * ne), w(ne);
#pragma omp for schedule(dynamic, 4)
        for (long long ix = 0; ix < nx; ++ix) {
            const double x = grid.x[static_cast<std::size_t>(ix)];
            for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                const double z = grid.z[iz];
                const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                std::size_t n_active = 0;
                std::fill(s.begin(), s.end(), 0.0f);
                for (std::size_t e = 0; e < ne; ++e) {
                    const double u = (acq.elem_x[e] - x) / half_a;
                    w[e] = std::abs(u) > 1.0 ? 0.0f : apod_weight(p.apod, u);
                    if (w[e] <= 0.0f) continue;
                    ++n_active;
                    for (std::size_t tx = 0; tx < nt; ++tx) {
                        const double t = time_of_flight(acq, tx, x, z, acq.elem_x[e], c) - acq.t0[tx];
                        const double idx = t * acq.fs;
                        if (idx < 0.0 || idx >= static_cast<double>(ns - 1)) continue;
                        const auto i0 = static_cast<std::size_t>(idx);
                        const float frac = static_cast<float>(idx - static_cast<double>(i0));
                        const float* ch = acq.channel(tx, e);
                        s[tx * ne + e] = ch[i0] + frac * (ch[i0 + 1] - ch[i0]);
                    }
                }
                rf.at(static_cast<std::size_t>(ix), iz) =
                    n_active ? comb.combine_transmits(TransmitChannels{s.data(), w, nt, ne, n_active}) : 0.0f;
            }
        }
    }
    comb.postprocess(rf, acq, grid);
    return rf;
}

} // namespace usbf
