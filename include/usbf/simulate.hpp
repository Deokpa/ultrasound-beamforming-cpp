// Lightweight point-scatterer simulator for unit tests and CI.
// The reference datasets of the study come from Field II and k-Wave (see matlab/); this simulator only
// exists so that every part of the pipeline can be tested without MATLAB.
#pragma once

#include "usbf/types.hpp"

#include <cstdint>
#include <limits>
#include <vector>

namespace usbf {

struct Scatterer {
    double x, z, amp;
};

struct SimParams {
    Mode mode = Mode::PlaneWave;
    std::size_t n_elem = 128;
    double pitch = 0.298e-3;     // L7-4-like
    double elem_width = 0.25e-3;
    double f0 = 5.208e6;
    double bandwidth = 0.7;      // fractional -6 dB bandwidth
    double fs = 50e6;
    double c = 1540.0;
    std::vector<double> angles_deg{0.0};
    double max_depth = 50e-3;
    // Frequency-dependent attenuation [dB/(cm MHz)], applied at f0 along the full propagation path
    // (narrow-band approximation). Soft tissue: ~0.5. 0 disables it.
    double attenuation_db_cm_mhz = 0.0;
    double snr_db = std::numeric_limits<double>::infinity(); // AWGN, relative to mean channel power
    // Near-field phase screen (thin aberrating layer at the array): an extra delay per element with
    // this RMS [s], Gaussian-correlated over aberration_corr_m. Receive adds the screen at the
    // element; transmit adds it where the plane-wave ray to the scatterer leaves the array
    // (x - z tan(theta)), to first order. 0 disables it.
    double aberration_rms_s = 0.0;
    double aberration_corr_m = 3e-3;
    std::uint64_t aberration_seed = 1;  // independent of the speckle seed
    std::uint64_t seed = 1;
};

// The delay screen simulate() applies, one value per element [s] (empty without aberration).
std::vector<double> aberration_screen(const SimParams& p);

Acquisition simulate(const std::vector<Scatterer>& scatterers, const SimParams& p);

// Phantoms (all coordinates in metres).
std::vector<Scatterer> point_phantom(const std::vector<double>& xs, const std::vector<double>& zs);
// Fully developed speckle in [x0,x1]x[z0,z1] with anechoic cysts (cx, cz, r), density per mm^2.
std::vector<Scatterer> cyst_phantom(double x0, double x1, double z0, double z1, double density_per_mm2,
                                    const std::vector<double>& cx, const std::vector<double>& cz,
                                    const std::vector<double>& cr, std::uint64_t seed);

void add_awgn(Acquisition& acq, double snr_db, std::uint64_t seed);

} // namespace usbf
