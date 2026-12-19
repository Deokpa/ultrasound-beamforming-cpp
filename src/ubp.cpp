// Universal back-projection (Xu & Wang 2005), see include/usbf/ubp.hpp.
#include "usbf/ubp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace usbf {

Acquisition ubp_filter(const Acquisition& acq) {
    acq.validate();
    Acquisition out = acq;
    const std::size_t ns = acq.n_samp;
    if (ns < 2) return out;
    for (std::size_t tx = 0; tx < acq.n_tx; ++tx)
        for (std::size_t e = 0; e < acq.n_elem; ++e) {
            const float* p = acq.channel(tx, e);
            float* b = out.channel(tx, e);
            for (std::size_t i = 0; i < ns; ++i) {
                // dp/dt by central differences (one-sided at the ends), in 1/s.
                double dp;
                if (i == 0) dp = (static_cast<double>(p[1]) - p[0]) * acq.fs;
                else if (i == ns - 1) dp = (static_cast<double>(p[ns - 1]) - p[ns - 2]) * acq.fs;
                else dp = 0.5 * (static_cast<double>(p[i + 1]) - p[i - 1]) * acq.fs;
                const double t = acq.t0[tx] + static_cast<double>(i) / acq.fs;
                b[i] = static_cast<float>(static_cast<double>(p[i]) - t * dp);
            }
        }
    return out;
}

Image ubp_reconstruct(const Acquisition& acq_in, const Grid& grid, const UbpParams& p) {
    if (acq_in.mode != Mode::Photoacoustic)
        throw std::invalid_argument("ubp_reconstruct: photoacoustic acquisitions only");
    const Acquisition acq = p.derivative ? ubp_filter(acq_in) : acq_in;
    acq.validate();
    const double c = p.c > 0 ? p.c : acq.c;
    const std::size_t ne = acq.n_elem, ns = acq.n_samp, nt = acq.n_tx;
    const double max_idx = static_cast<double>(ns - 1);
    const double pitch = acq.pitch > 0 ? acq.pitch : (ne > 1 ? std::abs(acq.elem_x[1] - acq.elem_x[0]) : 1e-3);
    Image img(grid.nx(), grid.nz());
    const auto nx = static_cast<long long>(grid.nx());
#pragma omp parallel for schedule(dynamic, 4)
    for (long long ix = 0; ix < nx; ++ix) {
        const double x = grid.x[static_cast<std::size_t>(ix)];
        for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
            const double z = grid.z[iz];
            if (z <= 0.0) continue;
            const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e300;
            double sum = 0.0, omega = 0.0;
            for (std::size_t e = 0; e < ne; ++e) {
                const double xe = acq.elem_x[e];
                if (std::abs(xe - x) > half_a) continue;
                const double r = std::hypot(x - xe, z);
                const double w = z / (r * r * r);  // cos(theta0) dS0 / R^2, dS0 = const
                omega += w;
                for (std::size_t tx = 0; tx < nt; ++tx) {
                    const double idx = (r / c - acq.t0[tx]) * acq.fs;
                    if (idx < 0.0 || idx >= max_idx) continue;
                    const auto i0 = static_cast<std::size_t>(idx);
                    const double frac = idx - static_cast<double>(i0);
                    const float* ch = acq.channel(tx, e);
                    sum += w * (ch[i0] + frac * (static_cast<double>(ch[i0 + 1]) - ch[i0]));
                }
            }
            img.at(static_cast<std::size_t>(ix), iz) = omega > 0 ? static_cast<float>(sum / omega) : 0.0f;
        }
    }
    return img;
}

} // namespace usbf
