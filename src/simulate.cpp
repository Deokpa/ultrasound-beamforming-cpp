#include "usbf/simulate.hpp"
#include "usbf/beamform.hpp"

#include <cmath>
#include <numbers>
#include <random>

namespace usbf {

Acquisition simulate(const std::vector<Scatterer>& scatterers, const SimParams& p) {
    Acquisition acq;
    acq.mode = p.mode;
    acq.fs = p.fs;
    acq.c = p.c;
    acq.f0 = p.f0;
    acq.pitch = p.pitch;
    acq.elem_x.resize(p.n_elem);
    for (std::size_t i = 0; i < p.n_elem; ++i)
        acq.elem_x[i] = p.pitch * (static_cast<double>(i) - 0.5 * static_cast<double>(p.n_elem - 1));
    if (p.mode == Mode::Photoacoustic) {
        acq.angles = {0.0};
    } else {
        for (double a : p.angles_deg) acq.angles.push_back(a * std::numbers::pi / 180.0);
    }
    const std::size_t n_tx = acq.angles.size();
    acq.t0.assign(n_tx, 0.0);

    const double two_way = p.mode == Mode::Photoacoustic ? 1.0 : 2.0;
    const double t_max = (two_way * p.max_depth + 0.5 * acq.aperture_length() * 2.0) / p.c + 2e-6;
    acq.allocate(n_tx, p.n_elem, static_cast<std::size_t>(std::ceil(t_max * p.fs)));

    // Gaussian-modulated pulse with the requested -6 dB fractional bandwidth.
    const double sigma_f = p.bandwidth * p.f0 / (2.0 * std::sqrt(2.0 * std::log(2.0)));
    const double sigma_t = 1.0 / (2.0 * std::numbers::pi * sigma_f);
    const double support = 4.0 * sigma_t;
    const double lambda = p.c / p.f0;

    for (std::size_t tx = 0; tx < n_tx; ++tx) {
        for (std::size_t e = 0; e < p.n_elem; ++e) {
            float* ch = acq.channel(tx, e);
            const double xe = acq.elem_x[e];
            for (const auto& s : scatterers) {
                const double tof = time_of_flight(acq, tx, s.x, s.z, xe, p.c);
                // Element directivity (soft baffle): sinc(w sin(phi) / lambda) * cos(phi).
                const double r = std::hypot(s.x - xe, s.z);
                const double sin_phi = (s.x - xe) / r, cos_phi = s.z / r;
                const double arg = std::numbers::pi * p.elem_width * sin_phi / lambda;
                const double dir = (std::abs(arg) < 1e-9 ? 1.0 : std::sin(arg) / arg) * cos_phi;
                double amp = s.amp * dir;
                if (p.attenuation_db_cm_mhz > 0.0) {
                    // Path length = c * time of flight (transmit + receive), in cm.
                    const double path_cm = tof * p.c * 100.0;
                    amp *= std::pow(10.0, -p.attenuation_db_cm_mhz * (p.f0 * 1e-6) * path_cm / 20.0);
                }
                const auto i0 = static_cast<long long>(std::ceil((tof - support) * p.fs));
                const auto i1 = static_cast<long long>(std::floor((tof + support) * p.fs));
                for (long long i = std::max(0LL, i0); i <= i1 && i < static_cast<long long>(acq.n_samp); ++i) {
                    const double t = static_cast<double>(i) / p.fs - tof;
                    ch[i] += static_cast<float>(amp * std::exp(-0.5 * t * t / (sigma_t * sigma_t)) *
                                                std::cos(2.0 * std::numbers::pi * p.f0 * t));
                }
            }
        }
    }
    if (std::isfinite(p.snr_db)) add_awgn(acq, p.snr_db, p.seed + 101);
    return acq;
}

void add_awgn(Acquisition& acq, double snr_db, std::uint64_t seed) {
    double power = 0.0;
    for (float v : acq.rf) power += static_cast<double>(v) * v;
    power /= static_cast<double>(acq.rf.size());
    const double noise_std = std::sqrt(power / std::pow(10.0, snr_db / 10.0));
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, noise_std);
    for (float& v : acq.rf) v += static_cast<float>(nd(rng));
}

std::vector<Scatterer> point_phantom(const std::vector<double>& xs, const std::vector<double>& zs) {
    std::vector<Scatterer> out;
    for (std::size_t i = 0; i < xs.size() && i < zs.size(); ++i) out.push_back({xs[i], zs[i], 1.0});
    return out;
}

std::vector<Scatterer> cyst_phantom(double x0, double x1, double z0, double z1, double density_per_mm2,
                                    const std::vector<double>& cx, const std::vector<double>& cz,
                                    const std::vector<double>& cr, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ux(x0, x1), uz(z0, z1);
    std::normal_distribution<double> amp(0.0, 1.0);
    const auto n = static_cast<std::size_t>((x1 - x0) * (z1 - z0) * 1e6 * density_per_mm2);
    std::vector<Scatterer> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = ux(rng), z = uz(rng);
        bool inside = false;
        for (std::size_t k = 0; k < cx.size(); ++k)
            if (std::hypot(x - cx[k], z - cz[k]) < cr[k]) inside = true;
        if (!inside) out.push_back({x, z, amp(rng)});
    }
    return out;
}

} // namespace usbf
