#include "usbf/doppler.hpp"

#include "usbf/signal.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numbers>
#include <random>
#include <stdexcept>

namespace usbf {

IqImage analytic(const Image& rf) {
    IqImage out(rf.nx, rf.nz);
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
            for (std::size_t k = 1; k < n / 2; ++k) buf[k] *= 2.0;
            for (std::size_t k = n / 2 + 1; k < n; ++k) buf[k] = 0.0;
            fft(buf, true);
            auto* o = out.data.data() + static_cast<std::size_t>(ix) * rf.nz;
            for (std::size_t i = 0; i < rf.nz; ++i) o[i] = std::complex<float>(buf[i]);
        }
    }
    return out;
}

std::vector<Acquisition> simulate_ensemble(const std::vector<Scatterer>& tissue,
                                           const std::vector<MovingScatterer>& blood, std::size_t n_frames,
                                           double prf, const SimParams& p) {
    std::vector<Acquisition> out;
    out.reserve(n_frames);
    std::vector<Scatterer> all(tissue);
    const std::size_t n_tissue = tissue.size();
    all.resize(n_tissue + blood.size());
    for (std::size_t n = 0; n < n_frames; ++n) {
        const double t = static_cast<double>(n) / prf;
        for (std::size_t i = 0; i < blood.size(); ++i) {
            const auto& b = blood[i];
            all[n_tissue + i] = {b.s.x + b.vx * t, b.s.z + b.vz * t, b.s.amp};
        }
        SimParams pn = p;
        pn.seed = p.seed + 7919 * n;
        out.push_back(simulate(all, pn));
    }
    return out;
}

double Vessel::distance(double x, double z) const {
    // Unit vector along the axis: (cos a, sin a) with z pointing down.
    const double ux = std::cos(angle), uz = std::sin(angle);
    const double dx = x - x0, dz = z - z0;
    return std::abs(dx * uz - dz * ux);
}

double Vessel::speed(double x, double z) const {
    const double r = distance(x, z) / radius;
    return r < 1.0 ? v_peak * (1.0 - r * r) : 0.0;
}

double Vessel::axial_velocity(double x, double z) const {
    // Motion along +axis has a z component speed*sin(angle) (deeper = away = negative).
    return -speed(x, z) * std::sin(angle);
}

FlowPhantom flow_phantom(const Vessel& v, double x_min, double x_max, double z_min, double z_max,
                         double density_per_mm2, double clutter_db, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ux(x_min, x_max), uz(z_min, z_max);
    std::normal_distribution<double> amp(0.0, 1.0);
    const double clutter = std::pow(10.0, clutter_db / 20.0);
    const auto n = static_cast<std::size_t>((x_max - x_min) * (z_max - z_min) * 1e6 * density_per_mm2);
    FlowPhantom ph;
    const double cx = std::cos(v.angle), cz = std::sin(v.angle);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = ux(rng), z = uz(rng), a = amp(rng);
        const double s = v.speed(x, z);
        if (v.distance(x, z) < v.radius)
            ph.blood.push_back({{x, z, a}, s * cx, s * cz});
        else
            ph.tissue.push_back({x, z, a * clutter});
    }
    return ph;
}

void wall_filter(std::vector<IqImage>& frames, int order) {
    if (order < 0) return;
    const std::size_t n = frames.size();
    if (static_cast<std::size_t>(order) + 1 >= n) throw std::invalid_argument("wall_filter: order too high for ensemble");
    // Orthonormal polynomial basis over slow time by Gram-Schmidt on 1, t, t^2, ...
    std::vector<std::vector<double>> basis;
    for (int k = 0; k <= order; ++k) {
        std::vector<double> b(n);
        for (std::size_t i = 0; i < n; ++i) {
            const double t = 2.0 * static_cast<double>(i) / static_cast<double>(n - 1) - 1.0;
            b[i] = std::pow(t, k);
        }
        for (const auto& q : basis) {
            double d = 0;
            for (std::size_t i = 0; i < n; ++i) d += b[i] * q[i];
            for (std::size_t i = 0; i < n; ++i) b[i] -= d * q[i];
        }
        double nrm = 0;
        for (double v : b) nrm += v * v;
        nrm = std::sqrt(nrm);
        for (double& v : b) v /= nrm;
        basis.push_back(std::move(b));
    }
    const auto npix = static_cast<long long>(frames.front().data.size());
#pragma omp parallel for
    for (long long px = 0; px < npix; ++px) {
        for (const auto& q : basis) {
            std::complex<double> d{};
            for (std::size_t i = 0; i < n; ++i) d += q[i] * std::complex<double>(frames[i].data[px]);
            for (std::size_t i = 0; i < n; ++i)
                frames[i].data[px] -= std::complex<float>(d * q[i]);
        }
    }
}

DopplerResult color_flow(const std::vector<IqImage>& frames, const DopplerParams& p) {
    if (frames.size() < 2) throw std::invalid_argument("color_flow: need at least two frames");
    if (p.f0 <= 0 || p.prf <= 0) throw std::invalid_argument("color_flow: f0 and prf must be positive");
    const bool loupas = p.estimator == VelocityEstimator::Loupas;
    if (loupas && p.dz <= 0) throw std::invalid_argument("color_flow: Loupas estimator needs dz");
    const std::size_t nx = frames[0].nx, nz = frames[0].nz, n = frames.size();
    DopplerResult r;
    r.velocity = Image(nx, nz);
    r.power_db = Image(nx, nz);
    r.gate = Image(nx, nz);
    if (loupas) r.mean_freq = Image(nx, nz);
    r.v_nyquist = p.c * p.prf / (4.0 * p.f0);
    const double scale = p.c * p.prf / (4.0 * std::numbers::pi * p.f0);
    const auto half = static_cast<long long>(p.axial_kernel / 2);

    // Per-pixel lag-0, slow-time lag-1 and axial lag-1 sums over the ensemble, then a sum over the
    // axial kernel.
    std::vector<double> r0(nx * nz);
    std::vector<std::complex<double>> r1(nx * nz), rz(nx * nz);
#pragma omp parallel for
    for (long long ix = 0; ix < static_cast<long long>(nx); ++ix) {
        std::vector<double> a0(nz);
        std::vector<std::complex<double>> a1(nz), az(nz);
        const std::size_t base = static_cast<std::size_t>(ix) * nz;
        for (std::size_t iz = 0; iz < nz; ++iz) {
            double s0 = 0;
            std::complex<double> s1{}, sz{};
            for (std::size_t k = 0; k < n; ++k) {
                const std::complex<double> x(frames[k].data[base + iz]);
                s0 += std::norm(x);
                if (k + 1 < n) s1 += std::complex<double>(frames[k + 1].data[base + iz]) * std::conj(x);
                if (loupas && iz + 1 < nz) sz += std::complex<double>(frames[k].data[base + iz + 1]) * std::conj(x);
            }
            a0[iz] = s0;
            a1[iz] = s1;
            az[iz] = sz;
        }
        for (long long iz = 0; iz < static_cast<long long>(nz); ++iz) {
            double s0 = 0;
            std::complex<double> s1{}, s2{};
            for (long long j = std::max(0LL, iz - half); j <= std::min<long long>(nz - 1, iz + half); ++j) {
                s0 += a0[j];
                s1 += a1[j];
                s2 += az[j];
            }
            r0[base + iz] = s0;
            r1[base + iz] = s1;
            rz[base + iz] = s2;
        }
    }
    const double mx = std::max(*std::max_element(r0.begin(), r0.end()), 1e-300);
    for (std::size_t i = 0; i < r0.size(); ++i) {
        const double pdb = 10.0 * std::log10(std::max(r0[i], 1e-300) / mx);
        r.power_db.data[i] = static_cast<float>(pdb);
        if (pdb >= p.power_threshold_db) {
            r.gate.data[i] = 1.0f;
            if (loupas) {
                // Axial phase per pixel -> spatial frequency k = arg / (2 pi dz) [cycles/m] of the
                // two-way RF -> f_mean = k c / 2.  v = c PRF arg(R1) / (4 pi f_mean).
                const double phz = std::arg(rz[i]);
                const double fm = phz * p.c / (4.0 * std::numbers::pi * p.dz);
                r.mean_freq.data[i] = static_cast<float>(fm);
                r.velocity.data[i] = fm > 0 ? static_cast<float>(p.c * p.prf * std::arg(r1[i]) /
                                                                 (4.0 * std::numbers::pi * fm))
                                            : 0.0f;
            } else {
                r.velocity.data[i] = static_cast<float>(scale * std::arg(r1[i]));
            }
        }
    }
    return r;
}

void write_color_flow_ppm(const std::string& path, const Image& bmode_db, double dr, const DopplerResult& d) {
    if (bmode_db.data.size() != d.velocity.data.size()) throw std::invalid_argument("color flow: size mismatch");
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << "P6\n" << bmode_db.nx << " " << bmode_db.nz << "\n255\n";
    for (std::size_t iz = 0; iz < bmode_db.nz; ++iz) {
        for (std::size_t ix = 0; ix < bmode_db.nx; ++ix) {
            const std::size_t i = ix * bmode_db.nz + iz;
            unsigned char rgb[3];
            if (d.gate.data[i] > 0.5f) {
                const double t = std::clamp(d.velocity.data[i] / d.v_nyquist, -1.0, 1.0);
                const auto m = static_cast<unsigned char>(std::lround(80 + 175 * std::abs(t)));
                rgb[0] = t > 0 ? m : 0;
                rgb[1] = static_cast<unsigned char>(std::lround(std::abs(t) > 0.8 ? 255 * (std::abs(t) - 0.8) / 0.2 : 0));
                rgb[2] = t < 0 ? m : 0;
            } else {
                const double g = std::clamp((bmode_db.data[i] + dr) / dr, 0.0, 1.0);
                rgb[0] = rgb[1] = rgb[2] = static_cast<unsigned char>(std::lround(255 * g));
            }
            f.write(reinterpret_cast<const char*>(rgb), 3);
        }
    }
}

} // namespace usbf
