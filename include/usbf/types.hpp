// Core data types shared by the simulator, beamformers and metrics.
#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace usbf {

// Acquisition geometry. PlaneWave = pulse-echo (two-way), Photoacoustic = one-way receive only.
enum class Mode : int { PlaneWave = 0, Photoacoustic = 1 };

// Channel data of one acquisition (one or more transmits) from a linear array on z = 0.
// Layout: rf[(tx * n_elem + elem) * n_samp + sample].
struct Acquisition {
    Mode mode = Mode::PlaneWave;
    double fs = 0.0;   // sampling frequency [Hz]
    double c = 1540.0; // speed of sound [m/s]
    double f0 = 0.0;   // transducer centre frequency [Hz]
    double pitch = 0.0;
    std::vector<double> elem_x; // element centres [m], x = 0 at array centre
    std::vector<double> angles; // plane-wave steering angle per transmit [rad]
    std::vector<double> t0;     // time of the first sample, per transmit [s]
    std::size_t n_tx = 0, n_elem = 0, n_samp = 0;
    std::vector<float> rf;
    // true when element 2k holds channel k and element 2k+1 its Hilbert transform (same position);
    // see with_quadrature() in beamform.hpp.
    bool iq_interleaved = false;

    // Targets of the phantom, used by the metrics (optional).
    std::vector<double> point_x, point_z;
    std::vector<double> cyst_x, cyst_z, cyst_r;

    void allocate(std::size_t tx, std::size_t elem, std::size_t samp) {
        n_tx = tx; n_elem = elem; n_samp = samp;
        rf.assign(tx * elem * samp, 0.0f);
    }
    const float* channel(std::size_t tx, std::size_t e) const { return rf.data() + (tx * n_elem + e) * n_samp; }
    float* channel(std::size_t tx, std::size_t e) { return rf.data() + (tx * n_elem + e) * n_samp; }
    double aperture_length() const { return elem_x.empty() ? 0.0 : elem_x.back() - elem_x.front(); }
    double wavelength() const { return c / f0; }
    void validate() const;
};

// Rectilinear reconstruction grid.
struct Grid {
    std::vector<double> x, z;
    std::size_t nx() const { return x.size(); }
    std::size_t nz() const { return z.size(); }
    double dx() const { return x.size() > 1 ? x[1] - x[0] : 0.0; }
    double dz() const { return z.size() > 1 ? z[1] - z[0] : 0.0; }
    static Grid uniform(double x0, double x1, double dx, double z0, double z1, double dz);
};

// Image stored column-major by A-line: data[ix * nz + iz], so each A-line (fixed x) is contiguous.
struct Image {
    std::size_t nx = 0, nz = 0;
    std::vector<float> data;
    Image() = default;
    Image(std::size_t nx_, std::size_t nz_) : nx(nx_), nz(nz_), data(nx_ * nz_, 0.0f) {}
    float& at(std::size_t ix, std::size_t iz) { return data[ix * nz + iz]; }
    float at(std::size_t ix, std::size_t iz) const { return data[ix * nz + iz]; }
    float* column(std::size_t ix) { return data.data() + ix * nz; }
    const float* column(std::size_t ix) const { return data.data() + ix * nz; }
};

} // namespace usbf
