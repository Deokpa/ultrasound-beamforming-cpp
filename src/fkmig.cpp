#include "usbf/fkmig.hpp"

#include "usbf/signal.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace usbf {

using cd = std::complex<double>;

Image fk_migrate(const Acquisition& acq, const Grid& grid, const FkParams& p) {
    acq.validate();
    if (acq.mode != Mode::PlaneWave) throw std::invalid_argument("fk_migrate: plane-wave data only");
    if (acq.n_elem < 2) throw std::invalid_argument("fk_migrate: needs at least two elements");
    const double c = p.c > 0.0 ? p.c : acq.c;
    const double pitch = acq.elem_x[1] - acq.elem_x[0];
    const double two_pi = 2.0 * std::numbers::pi;
    const std::size_t nt = next_pow2(std::max<std::size_t>(p.time_pad, 1) * acq.n_samp);
    const std::size_t nxf = next_pow2(std::max<std::size_t>(p.x_pad, 1) * acq.n_elem);
    const std::size_t up = std::max<std::size_t>(p.x_upsample, 1);
    const std::size_t nxo = nxf * up;      // lateral output samples (spacing pitch / up)
    const std::size_t nf = nt / 2 + 1;     // non-negative temporal frequencies
    const double df = acq.fs / static_cast<double>(nt);
    const double dz = c / (2.0 * acq.fs);  // output depth step: z = c t / 2

    // Only the depths the grid needs are transformed back to x and stored.
    const double z_need = grid.nz() ? *std::max_element(grid.z.begin(), grid.z.end()) : 0.0;
    const std::size_t nrow = std::min(nt, static_cast<std::size_t>(z_need / dz) + 3);

    // Compounded analytic image on the (x, z) FFT grid: x = elem_x[0] + i pitch / up, z = k dz.
    std::vector<cd> img(nxo * nrow, cd(0.0, 0.0));
    std::vector<cd> fx(nf * nxf);   // [f][x] then [f][kx]
    std::vector<cd> mig(nxf * nrow); // [kx][z] after the Stolt mapping and inverse FFT along f

    for (std::size_t tx = 0; tx < acq.n_tx; ++tx) {
        const double th = acq.angles[tx];
        const double s = std::sin(th), co = std::cos(th);
        const double v = c / std::sqrt(1.0 + co + s * s);
        const double beta = std::pow(1.0 + co, 1.5) / (1.0 + co + s * s);
        const double gamma = s / (2.0 - co);
        // Raw sample n is at model time t0 + n / fs - L/2 |sin| / c, where the model fires the
        // wavefront through x = 0 at t = 0 (time_of_flight() adds L/2 |sin| / c).
        const double tau = acq.t0[tx] - 0.5 * acq.aperture_length() * std::abs(s) / c;

        std::fill(fx.begin(), fx.end(), cd(0.0, 0.0));
        // 1) FFT along t per element; steering compensation g(t) = r(t + x sin / c - tau).
#pragma omp parallel for schedule(static)
        for (std::size_t e = 0; e < acq.n_elem; ++e) {
            const float* ch = acq.channel(tx, e);
            std::vector<cd> buf(nt, cd(0.0, 0.0));
            for (std::size_t n = 0; n < acq.n_samp; ++n) buf[n] = ch[n];
            fft(buf, false);
            const double shift = acq.elem_x[e] * s / c - tau;
            for (std::size_t k = 0; k < nf; ++k)
                fx[k * nxf + e] = buf[k] * std::polar(1.0, two_pi * static_cast<double>(k) * df * shift);
        }
        // 2) FFT along x (x index 0 is elem_x[0]).
#pragma omp parallel for schedule(static)
        for (std::size_t k = 0; k < nf; ++k) {
            std::vector<cd> row(fx.begin() + static_cast<std::ptrdiff_t>(k * nxf),
                                fx.begin() + static_cast<std::ptrdiff_t>((k + 1) * nxf));
            fft(row, false);
            std::copy(row.begin(), row.end(), fx.begin() + static_cast<std::ptrdiff_t>(k * nxf));
        }
        // 3) Stolt mapping per kx (linear interpolation in f, Jacobian f / f_kz);
        // 4) inverse FFT along f -> z; 5) lateral shift -gamma z as a phase ramp in kx.
#pragma omp parallel for schedule(static)
        for (std::size_t j = 0; j < nxf; ++j) {
            const double kx = (j < nxf / 2 ? static_cast<double>(j) : static_cast<double>(j) - static_cast<double>(nxf)) /
                              (static_cast<double>(nxf) * pitch);
            std::vector<cd> buf(nt, cd(0.0, 0.0));
            for (std::size_t k = 1; k < nf; ++k) {
                const double f = static_cast<double>(k) * df;
                const double kz = 2.0 * f / (beta * c);
                const double fkz = v * std::sqrt(kx * kx + kz * kz);
                const double idx = fkz / df;
                const auto i0 = static_cast<std::size_t>(idx);
                if (i0 + 1 >= nf) continue;
                const double w = idx - static_cast<double>(i0);
                const cd val = (1.0 - w) * fx[i0 * nxf + j] + w * fx[(i0 + 1) * nxf + j];
                double apod = 1.0;
                if (p.f_number > 0.0) {
                    const double phi = 2.0 * std::atan(kx * c / (2.0 * f)) - th;
                    const double u = 2.0 * p.f_number * std::tan(phi);
                    if (std::abs(phi) >= 0.5 * std::numbers::pi || std::abs(u) > 1.0) continue;
                    const double cw = std::cos(0.5 * std::numbers::pi * u);
                    apod = cw * cw;
                }
                buf[k] = 2.0 * apod * val * (f / fkz);  // x2: one-sided spectrum -> analytic signal
            }
            fft(buf, true);
            for (std::size_t iz = 0; iz < nrow; ++iz)
                mig[j * nrow + iz] = buf[iz] * std::polar(1.0, two_pi * kx * gamma * static_cast<double>(iz) * dz);
        }
        // 6) Inverse FFT along x with a zero-padded spectrum (lateral upsampling); compound.
#pragma omp parallel for schedule(static)
        for (std::size_t iz = 0; iz < nrow; ++iz) {
            std::vector<cd> col(nxo, cd(0.0, 0.0));
            for (std::size_t j = 0; j < nxf; ++j)
                col[j < nxf / 2 ? j : j + nxo - nxf] = mig[j * nrow + iz] * static_cast<double>(up);
            fft(col, true);
            for (std::size_t i = 0; i < nxo; ++i) img[i * nrow + iz] += col[i];
        }
    }

    // Bilinear interpolation of the real part onto the requested grid.
    Image out(grid.nx(), grid.nz());
    const double dxo = pitch / static_cast<double>(up);
    for (std::size_t ix = 0; ix < grid.nx(); ++ix) {
        const double fxp = (grid.x[ix] - acq.elem_x[0]) / dxo;
        if (fxp < 0.0 || fxp > static_cast<double>(nxo - 1)) continue;
        const auto i0 = std::min(static_cast<std::size_t>(fxp), nxo - 2);
        const double wx = fxp - static_cast<double>(i0);
        for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
            const double fz = grid.z[iz] / dz;
            if (fz < 0.0 || fz > static_cast<double>(nrow - 2)) continue;
            const auto k0 = static_cast<std::size_t>(fz);
            const double wz = fz - static_cast<double>(k0);
            const double a = (1 - wz) * img[i0 * nrow + k0].real() + wz * img[i0 * nrow + k0 + 1].real();
            const double b = (1 - wz) * img[(i0 + 1) * nrow + k0].real() + wz * img[(i0 + 1) * nrow + k0 + 1].real();
            out.at(ix, iz) = static_cast<float>((1 - wx) * a + wx * b);
        }
    }
    return out;
}

} // namespace usbf
