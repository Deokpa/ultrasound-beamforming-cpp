#include "usbf/types.hpp"

#include <cmath>

namespace usbf {

void Acquisition::validate() const {
    if (fs <= 0 || c <= 0 || f0 <= 0) throw std::invalid_argument("Acquisition: fs, c and f0 must be positive");
    if (elem_x.size() != n_elem) throw std::invalid_argument("Acquisition: elem_x size != n_elem");
    if (t0.size() != n_tx) throw std::invalid_argument("Acquisition: t0 size != n_tx");
    if (mode == Mode::PlaneWave && angles.size() != n_tx)
        throw std::invalid_argument("Acquisition: angles size != n_tx");
    if (rf.size() != n_tx * n_elem * n_samp) throw std::invalid_argument("Acquisition: rf size mismatch");
}

Grid Grid::uniform(double x0, double x1, double dx, double z0, double z1, double dz) {
    if (dx <= 0 || dz <= 0 || x1 < x0 || z1 < z0) throw std::invalid_argument("Grid::uniform: bad range");
    Grid g;
    const auto nx = static_cast<std::size_t>(std::floor((x1 - x0) / dx + 1e-9)) + 1;
    const auto nz = static_cast<std::size_t>(std::floor((z1 - z0) / dz + 1e-9)) + 1;
    g.x.resize(nx);
    g.z.resize(nz);
    for (std::size_t i = 0; i < nx; ++i) g.x[i] = x0 + dx * static_cast<double>(i);
    for (std::size_t i = 0; i < nz; ++i) g.z[i] = z0 + dz * static_cast<double>(i);
    return g;
}

} // namespace usbf
