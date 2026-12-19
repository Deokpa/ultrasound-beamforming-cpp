#include "usbf/beamform.hpp"

#include "gather.hpp"

#include "usbf/signal.hpp"

#include <algorithm>
#include <complex>
#include <cmath>
#include <numbers>
#include <stdexcept>
#if defined(_MSC_VER)
#include <intrin.h>  // __cpuid, _xgetbv for the run-time AVX2 check
#endif

#ifdef USBF_HAS_OPENMP
#include <omp.h>
#endif

namespace usbf {

namespace {

// Sets the OpenMP run-time schedule for `schedule(runtime)` loops and restores the caller's
// setting afterwards, so a BeamformParams choice does not leak into other code.
class ScheduleScope {
public:
    explicit ScheduleScope(const BeamformParams& p) {
#ifdef USBF_HAS_OPENMP
        omp_get_schedule(&old_kind_, &old_chunk_);
        const omp_sched_t kind = p.schedule == Schedule::Static   ? omp_sched_static
                                 : p.schedule == Schedule::Guided ? omp_sched_guided
                                                                  : omp_sched_dynamic;
        omp_set_schedule(kind, p.chunk);
#else
        (void)p;
#endif
    }
    ~ScheduleScope() {
#ifdef USBF_HAS_OPENMP
        omp_set_schedule(old_kind_, old_chunk_);
#endif
    }
    ScheduleScope(const ScheduleScope&) = delete;
    ScheduleScope& operator=(const ScheduleScope&) = delete;
private:
#ifdef USBF_HAS_OPENMP
    omp_sched_t old_kind_{};
    int old_chunk_ = 0;
#endif
};

} // namespace

double directivity_f_number(double element_width, double lambda_min, double threshold) {
    if (!(element_width > 0.0) || !(lambda_min > 0.0) || !(threshold > 0.0 && threshold < 1.0))
        throw std::invalid_argument("directivity_f_number: width, wavelength > 0 and 0 < threshold < 1");
    const double r = element_width / lambda_min;
    auto directivity = [&](double a) {
        const double u = std::numbers::pi * r * std::sin(a);
        return std::cos(a) * (u == 0.0 ? 1.0 : std::sin(u) / u);
    };
    // D falls monotonically from 1 at a = 0 to its first zero; bisect on [0, first zero or pi/2].
    double lo = 0.0, hi = r > 1.0 ? std::asin(1.0 / r) : 0.5 * std::numbers::pi;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        (directivity(mid) > threshold ? lo : hi) = mid;
    }
    return 1.0 / (2.0 * std::tan(0.5 * (lo + hi)));
}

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

// Apodization ROM: the window sampled at 4097 points of |u| in [0, 1] with linear interpolation
// (max error ~1e-7 for Hann), replacing a cos() per (pixel, element). Same idea as the
// apodization table of a hardware beamformer.
class ApodLut {
public:
    explicit ApodLut(Apodization a) : t_(kN + 1) {
        for (std::size_t i = 0; i <= kN; ++i) t_[i] = apod_weight(a, static_cast<double>(i) / kN);
    }
    float operator()(double u) const {
        const double f = std::abs(u) * kN;
        const auto i = std::min(static_cast<std::size_t>(f), kN - 1);
        const float r = static_cast<float>(f - static_cast<double>(i));
        return t_[i] + r * (t_[i + 1] - t_[i]);
    }
private:
    static constexpr std::size_t kN = 4096;
    std::vector<float> t_;
};

// v1 delay engine: the time of flight separates into a transmit term that depends on (tx, x, z)
// and a receive term that depends on (e, x, z):
//     idx(tx, e) = fs * (d_tx(tx, x, z) / c - t0[tx])  +  fs * d_rx(e, x, z) / c
// v0 evaluated both (one hypot, one sin and one cos) for every (pixel, element, transmit), i.e.
// 1408 times per pixel. v1 tabulates the transmit term per image column (n_tx x n_z, the
// steering sines and cosines once per frame), evaluates the receive term once per (pixel, element)
// and loops only over the elements inside the f-number aperture. Same arithmetic in double, so the
// output matches v0 to rounding.
Image beamform_v1(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p) {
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
    const ScheduleScope sched(p);
#pragma omp parallel
    {
        std::vector<float> s(ne), w(ne);
        std::vector<double> tx_idx(ntx * nz); // [tx][iz], in samples, t0 removed
#pragma omp for schedule(runtime)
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

// v2: the same arithmetic as v1, reordered. v1 walks pixel -> element -> transmit, so consecutive
// reads jump between channels (n_elem x n_samp floats, ~2 MB, between transmits). v2 takes a tile
// of tile_z consecutive depths in one column and walks element -> transmit -> depth: for a fixed
// (element, transmit) the sample indices of consecutive depths increase monotonically, so each RF
// channel is read as a short forward stream and the hardware prefetcher can follow it. The
// per-pixel channel vectors of the tile (tile_z x n_elem floats) stay in L1/L2 until the combiner
// runs. This is also the order an FPGA uses: one channel FIFO per element, read sequentially.
Image beamform_tiled(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p,
                     detail::AccumulateFn accumulate, bool fast_rx /* v3: sqrt + apodization LUT */) {
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, ns = acq.n_samp, ntx = acq.n_tx, nz = grid.nz();
    const std::size_t tz = std::max<std::size_t>(1, p.tile_z);
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    const double fs_c = acq.fs / c;
    const double idx_max = static_cast<double>(ns - 1);
    Image rf(grid.nx(), nz);

    std::vector<double> sin_t(ntx, 0.0), cos_t(ntx, 0.0), off_t(ntx, 0.0);
    const bool pa = acq.mode == Mode::Photoacoustic;
    const double half_l = 0.5 * acq.aperture_length();
    for (std::size_t tx = 0; tx < ntx; ++tx) {
        if (pa) continue;
        sin_t[tx] = std::sin(acq.angles[tx]);
        cos_t[tx] = std::cos(acq.angles[tx]);
        off_t[tx] = half_l * std::abs(sin_t[tx]);
    }
    const ApodLut lut(p.apod);
    const auto& ex = acq.elem_x;
    if (!std::is_sorted(ex.begin(), ex.end())) throw std::invalid_argument("beamform: elem_x must be ascending");

    // Work items: (column, depth tile). Combiners with an axial kernel get h extra rows on both
    // sides of the tile (computed but not output), so tiles stay independent.
    const std::size_t h = comb.axial_halfwidth();
    const std::size_t cap = tz + 2 * h;
    const std::size_t n_tiles_z = (nz + tz - 1) / tz;
    const auto n_items = static_cast<long long>(grid.nx() * n_tiles_z);
    const ScheduleScope sched(p);
#pragma omp parallel
    {
        std::vector<float> s(cap * ne), w(cap * ne);  // [row][e]
        std::vector<std::size_t> n_active(cap);
        std::vector<double> tx_idx(ntx * cap), rx(cap), half_a(cap);
        std::vector<float> acc(cap), out(tz);
#pragma omp for schedule(runtime)
        for (long long item = 0; item < n_items; ++item) {
            const std::size_t ix = static_cast<std::size_t>(item) / n_tiles_z;
            const std::size_t z0 = (static_cast<std::size_t>(item) % n_tiles_z) * tz;
            const std::size_t nt = std::min(tz, nz - z0);
            const std::size_t zs = z0 >= h ? z0 - h : 0;          // first computed row
            const std::size_t nr = std::min(nz, z0 + nt + h) - zs; // computed rows
            const double x = grid.x[ix];
            for (std::size_t tx = 0; tx < ntx; ++tx)
                for (std::size_t k = 0; k < nr; ++k) {
                    const double z = grid.z[zs + k];
                    const double d_tx = pa ? 0.0 : x * sin_t[tx] + z * cos_t[tx] + off_t[tx];
                    tx_idx[tx * cap + k] = d_tx * fs_c - acq.t0[tx] * acq.fs;
                }
            // Apodization of every (depth, element) of the tile and the union of the apertures.
            std::fill(s.begin(), s.begin() + static_cast<std::ptrdiff_t>(nr * ne), 0.0f);
            std::fill(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(nr * ne), 0.0f);
            std::size_t e_lo = ne, e_hi = 0;
            for (std::size_t k = 0; k < nr; ++k) {
                const double z = grid.z[zs + k];
                half_a[k] = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                const auto lo = static_cast<std::size_t>(std::lower_bound(ex.begin(), ex.end(), x - half_a[k]) - ex.begin());
                const auto hi = static_cast<std::size_t>(std::upper_bound(ex.begin(), ex.end(), x + half_a[k]) - ex.begin());
                n_active[k] = 0;
                for (std::size_t e = lo; e < hi; ++e) {
                    const double u = (ex[e] - x) / half_a[k];
                    if (std::abs(u) > 1.0) continue;
                    const float we = fast_rx ? lut(u) : apod_weight(p.apod, u);
                    if (we <= 0.0f) continue;
                    w[k * ne + e] = we;
                    ++n_active[k];
                }
                e_lo = std::min(e_lo, lo);
                e_hi = std::max(e_hi, hi);
            }
            for (std::size_t e = e_lo; e < e_hi; ++e) {
                for (std::size_t k = 0; k < nr; ++k) {
                    const double dx = x - ex[e], z = grid.z[zs + k];
                    // std::hypot guards against overflow and is ~10x slower than sqrt; the
                    // distances here are millimetres, so v3 uses the plain formula.
                    const double d = fast_rx ? std::sqrt(dx * dx + z * z) : std::hypot(dx, z);
                    rx[k] = w[k * ne + e] > 0.0f ? d * fs_c : -1.0;
                    acc[k] = 0.0f;
                }
                for (std::size_t tx = 0; tx < ntx; ++tx)
                    accumulate(acq.channel(tx, e), tx_idx.data() + tx * cap, rx.data(), nr, idx_max, acc.data());
                for (std::size_t k = 0; k < nr; ++k)
                    if (rx[k] >= 0.0) s[k * ne + e] = acc[k];
            }
            const ChannelTile tile{s.data(), w.data(), n_active.data(), ne, nr};
            comb.combine_rows(tile, z0 - zs, nt, out.data());
            for (std::size_t k = 0; k < nt; ++k) rf.at(ix, z0 + k) = out[k];
        }
    }
    comb.postprocess(rf, acq, grid);
    return rf;
}

// Per-transmit engine on depth tiles (combiners that need the transmits apart, JCF). Same tile and
// loop order as beamform_tiled(), but every transmit of a channel gets its own rows instead of a
// sum. Entries are defined where w > 0.
Image per_transmit_tiled_impl(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p,
                              detail::AccumulateFn accumulate, bool fast_rx) {
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, ns = acq.n_samp, ntx = acq.n_tx, nz = grid.nz();
    const std::size_t tz = std::max<std::size_t>(1, p.tile_z);
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    const double fs_c = acq.fs / c;
    const double idx_max = static_cast<double>(ns - 1);
    Image rf(grid.nx(), nz);

    std::vector<double> sin_t(ntx, 0.0), cos_t(ntx, 0.0), off_t(ntx, 0.0);
    const bool pa = acq.mode == Mode::Photoacoustic;
    const double half_l = 0.5 * acq.aperture_length();
    for (std::size_t tx = 0; tx < ntx; ++tx) {
        if (pa) continue;
        sin_t[tx] = std::sin(acq.angles[tx]);
        cos_t[tx] = std::cos(acq.angles[tx]);
        off_t[tx] = half_l * std::abs(sin_t[tx]);
    }
    const ApodLut lut(p.apod);
    const auto& ex = acq.elem_x;
    if (!std::is_sorted(ex.begin(), ex.end())) throw std::invalid_argument("beamform: elem_x must be ascending");

    const std::size_t n_tiles_z = (nz + tz - 1) / tz;
    const auto n_items = static_cast<long long>(grid.nx() * n_tiles_z);
    const ScheduleScope sched(p);
#pragma omp parallel
    {
        // s: [tx][e][row], so the accumulate kernel writes each channel's rows contiguously; the
        // combiner reads pixel k with stride tz. w: [row][e].
        std::vector<float> s(ntx * ne * tz), w(tz * ne);
        std::vector<std::size_t> n_active(tz);
        std::vector<double> tx_idx(ntx * tz), rx(tz);
#pragma omp for schedule(runtime)
        for (long long item = 0; item < n_items; ++item) {
            const std::size_t ix = static_cast<std::size_t>(item) / n_tiles_z;
            const std::size_t z0 = (static_cast<std::size_t>(item) % n_tiles_z) * tz;
            const std::size_t nr = std::min(tz, nz - z0);
            const double x = grid.x[ix];
            for (std::size_t tx = 0; tx < ntx; ++tx)
                for (std::size_t k = 0; k < nr; ++k) {
                    const double z = grid.z[z0 + k];
                    const double d_tx = pa ? 0.0 : x * sin_t[tx] + z * cos_t[tx] + off_t[tx];
                    tx_idx[tx * tz + k] = d_tx * fs_c - acq.t0[tx] * acq.fs;
                }
            std::fill(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(nr * ne), 0.0f);
            std::size_t e_lo = ne, e_hi = 0;
            for (std::size_t k = 0; k < nr; ++k) {
                const double z = grid.z[z0 + k];
                const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
                const auto lo = static_cast<std::size_t>(std::lower_bound(ex.begin(), ex.end(), x - half_a) - ex.begin());
                const auto hi = static_cast<std::size_t>(std::upper_bound(ex.begin(), ex.end(), x + half_a) - ex.begin());
                n_active[k] = 0;
                for (std::size_t e = lo; e < hi; ++e) {
                    const double u = (ex[e] - x) / half_a;
                    if (std::abs(u) > 1.0) continue;
                    const float we = fast_rx ? lut(u) : apod_weight(p.apod, u);
                    if (we <= 0.0f) continue;
                    w[k * ne + e] = we;
                    ++n_active[k];
                }
                e_lo = std::min(e_lo, lo);
                e_hi = std::max(e_hi, hi);
            }
            for (std::size_t e = e_lo; e < e_hi; ++e) {
                bool any = false;
                for (std::size_t k = 0; k < nr; ++k) {
                    const double dx = x - ex[e], z = grid.z[z0 + k];
                    const double d = fast_rx ? std::sqrt(dx * dx + z * z) : std::hypot(dx, z);
                    rx[k] = w[k * ne + e] > 0.0f ? d * fs_c : -1.0;
                    any = any || rx[k] >= 0.0;
                }
                if (!any) continue;
                for (std::size_t tx = 0; tx < ntx; ++tx) {
                    float* out = s.data() + (tx * ne + e) * tz;
                    std::fill(out, out + nr, 0.0f);
                    accumulate(acq.channel(tx, e), tx_idx.data() + tx * tz, rx.data(), nr, idx_max, out);
                }
            }
            for (std::size_t k = 0; k < nr; ++k)
                rf.at(ix, z0 + k) =
                    n_active[k] ? comb.combine_transmits(TransmitChannels{s.data() + k,
                                                                          std::span<const float>(w.data() + k * ne, ne),
                                                                          ntx, ne, n_active[k], tz})
                                : 0.0f;
        }
    }
    comb.postprocess(rf, acq, grid);
    return rf;
}

} // namespace

namespace detail {

Image per_transmit_tiled(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p,
                         bool simd) {
#ifdef USBF_HAS_AVX2
    if (simd && avx2_available()) return per_transmit_tiled_impl(acq, grid, comb, p, accumulate_avx2, true);
#endif
    return per_transmit_tiled_impl(acq, grid, comb, p, accumulate_scalar, simd);
}

void accumulate_scalar(const float* ch, const double* ti, const double* rx, std::size_t n, double idx_max, float* acc) {
    for (std::size_t k = 0; k < n; ++k) {
        if (rx[k] < 0.0) continue;
        const double idx = ti[k] + rx[k];
        if (idx < 0.0 || idx >= idx_max) continue;
        const auto i0 = static_cast<std::size_t>(idx);
        const float frac = static_cast<float>(idx - static_cast<double>(i0));
        acc[k] += ch[i0] + frac * (ch[i0 + 1] - ch[i0]);
    }
}

bool avx2_available() {
#if defined(USBF_HAS_AVX2) && (defined(__GNUC__) || defined(__clang__))
    static const bool ok = __builtin_cpu_supports("avx2");
    return ok;
#elif defined(USBF_HAS_AVX2) && defined(_MSC_VER)
    // CPUID leaf 7 EBX bit 5 (AVX2), and the OS must save the YMM state (OSXSAVE, XCR0 bits 1-2).
    static const bool ok = [] {
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        if ((r[2] & (1 << 27)) == 0) return false;
        if ((_xgetbv(0) & 0x6) != 0x6) return false;
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 5)) != 0;
    }();
    return ok;
#else
    return false;
#endif
}

} // namespace detail

bool simd_available() { return detail::avx2_available(); }

Acquisition with_quadrature(const Acquisition& acq) {
    acq.validate();
    if (acq.iq_interleaved) return acq;
    Acquisition out = acq;
    out.pitch = acq.pitch > 0 ? acq.pitch : (acq.n_elem > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3);
    out.allocate(acq.n_tx, 2 * acq.n_elem, acq.n_samp);
    out.elem_x.resize(2 * acq.n_elem);
    for (std::size_t e = 0; e < acq.n_elem; ++e) out.elem_x[2 * e] = out.elem_x[2 * e + 1] = acq.elem_x[e];
    out.iq_interleaved = true;
    const std::size_t n = next_pow2(2 * acq.n_samp);
    // One flat signed loop over (transmit, element): MSVC's -openmp:llvm rejects collapse(2)
    // over size_t indices (C7720) and crashes on the ptrdiff_t version (C1001).
    const auto n_ch = static_cast<std::ptrdiff_t>(acq.n_tx * acq.n_elem);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t k_ = 0; k_ < n_ch; ++k_) {
        const std::size_t tx = static_cast<std::size_t>(k_) / acq.n_elem;
        const std::size_t e = static_cast<std::size_t>(k_) % acq.n_elem;
        // Analytic signal: zero the negative frequencies, double the positive ones.
        std::vector<std::complex<double>> a(n, 0.0);
        const float* ch = acq.channel(tx, e);
        for (std::size_t i = 0; i < acq.n_samp; ++i) a[i] = ch[i];
        fft(a, false);
        for (std::size_t k = 1; k < n / 2; ++k) a[k] *= 2.0;
        for (std::size_t k = n / 2 + 1; k < n; ++k) a[k] = 0.0;
        fft(a, true);
        float* di = out.channel(tx, 2 * e);
        float* dq = out.channel(tx, 2 * e + 1);
        for (std::size_t i = 0; i < acq.n_samp; ++i) {
            di[i] = ch[i];
            dq[i] = static_cast<float>(a[i].imag());
        }
    }
    return out;
}

Image beamform(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p) {
    if (comb.needs_quadrature() && !acq.iq_interleaved) return beamform(with_quadrature(acq), grid, comb, p);
    if (comb.needs_transmits()) return beamform_per_transmit(acq, grid, comb, p);
    // Axial-kernel combiners need the tiled engine (the per-pixel kernels see one depth at a time).
    Kernel k = p.kernel;
    if (comb.axial_halfwidth() > 0 && (k == Kernel::V0Reference || k == Kernel::V1Tables)) k = Kernel::V3Simd;
    if (k == Kernel::V3Simd && !detail::avx2_available()) k = Kernel::V2Tiled;
    switch (k) {
    case Kernel::V0Reference: return beamform_reference(acq, grid, comb, p);
    case Kernel::V1Tables: return beamform_v1(acq, grid, comb, p);
    case Kernel::V2Tiled: return beamform_tiled(acq, grid, comb, p, detail::accumulate_scalar, false);
    case Kernel::V3Simd:
#ifdef USBF_HAS_AVX2
        return beamform_tiled(acq, grid, comb, p, detail::accumulate_avx2, true);
#else
        return beamform_tiled(acq, grid, comb, p, detail::accumulate_scalar, true);
#endif
    }
    throw std::invalid_argument("beamform: unknown kernel");
}

} // namespace usbf
