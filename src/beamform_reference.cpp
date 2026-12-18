// v0 delay engine, kept unchanged as the correctness and speed reference for the optimised
// kernels (tests compare against it, bench/bench_beamform.cpp times it next to them).
#include "usbf/beamform.hpp"

#include "gather.hpp"

#include <algorithm>
#include <limits>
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
    if (comb.needs_transmits()) {
        BeamformParams p0 = p;
        p0.kernel = Kernel::V0Reference;  // the reference path stays the v0 loop
        return beamform_per_transmit(acq, grid, comb, p0);
    }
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
    if (p.kernel == Kernel::V2Tiled || p.kernel == Kernel::V3Simd)
        return detail::per_transmit_tiled(acq, grid, comb, p, p.kernel == Kernel::V3Simd);
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, nt = acq.n_tx, ns = acq.n_samp;
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    Image rf(grid.nx(), grid.nz());

    const auto nx = static_cast<long long>(grid.nx());
    if (p.kernel != Kernel::V0Reference) {
        // Tables instead of per-sample time_of_flight(): the transmit path is linear in depth
        // (x sin + z cos + L/2 |sin|), so it is one multiply-add per transmit and pixel; the
        // receive path is one hypot per element and pixel, shared by all transmits and by the I/Q
        // pair of an interleaved acquisition (same position). Only the aperture's element range is
        // visited. Same interpolation and apodization as the v0 loop below, so the images agree to
        // float rounding (test PerTransmit.TablesMatchTheV0Loop).
        std::vector<double> sin_t(nt), cos_t(nt), off_t(nt);
        const double half_l = 0.5 * acq.aperture_length();
        for (std::size_t tx = 0; tx < nt; ++tx) {
            sin_t[tx] = std::sin(acq.angles[tx]);
            cos_t[tx] = std::cos(acq.angles[tx]);
            off_t[tx] = half_l * std::abs(sin_t[tx]) - acq.t0[tx] * c;  // path offset incl. time origin
        }
        const bool pa = acq.mode == Mode::Photoacoustic;
        const double fs_c = acq.fs / c, max_idx = static_cast<double>(ns - 1);
        const bool sorted = std::is_sorted(acq.elem_x.begin(), acq.elem_x.end());
#pragma omp parallel
        {
            std::vector<float> s(nt * ne, 0.0f), w(ne, 0.0f);
            std::vector<double> path_tx(nt);
            std::size_t prev_lo = 0, prev_hi = 0;  // w's nonzero range, kept across columns
#pragma omp for schedule(dynamic, 4)
            for (long long ix = 0; ix < nx; ++ix) {
                const double x = grid.x[static_cast<std::size_t>(ix)];
                for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                    const double z = grid.z[iz];
                    const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                    for (std::size_t tx = 0; tx < nt; ++tx)
                        path_tx[tx] = pa ? -acq.t0[tx] * c : x * sin_t[tx] + z * cos_t[tx] + off_t[tx];
                    // Elements are sorted by position: the aperture is one contiguous range.
                    std::size_t lo = 0, hi = ne;
                    if (sorted) {
                        lo = static_cast<std::size_t>(std::lower_bound(acq.elem_x.begin(), acq.elem_x.end(), x - half_a) - acq.elem_x.begin());
                        hi = static_cast<std::size_t>(std::upper_bound(acq.elem_x.begin(), acq.elem_x.end(), x + half_a) - acq.elem_x.begin());
                    }
                    // Clear what the previous pixel left outside the new range.
                    for (std::size_t e = prev_lo; e < prev_hi; ++e)
                        if (e < lo || e >= hi) w[e] = 0.0f;
                    prev_lo = lo; prev_hi = hi;
                    std::size_t n_active = 0;
                    double last_xe = std::numeric_limits<double>::quiet_NaN(), d_rx = 0.0;
                    for (std::size_t e = lo; e < hi; ++e) {
                        const double xe = acq.elem_x[e];
                        const double u = (xe - x) / half_a;
                        w[e] = std::abs(u) > 1.0 ? 0.0f : apod_weight(p.apod, u);
                        if (w[e] <= 0.0f) continue;
                        ++n_active;
                        if (xe != last_xe) { d_rx = std::hypot(x - xe, z); last_xe = xe; }
                        for (std::size_t tx = 0; tx < nt; ++tx) {
                            const double idx = (path_tx[tx] + d_rx) * fs_c;
                            float& out = s[tx * ne + e];
                            if (idx < 0.0 || idx >= max_idx) { out = 0.0f; continue; }
                            const auto i0 = static_cast<std::size_t>(idx);
                            const float frac = static_cast<float>(idx - static_cast<double>(i0));
                            const float* ch = acq.channel(tx, e);
                            out = ch[i0] + frac * (ch[i0 + 1] - ch[i0]);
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
