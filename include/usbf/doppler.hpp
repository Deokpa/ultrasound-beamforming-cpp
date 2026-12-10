// Colour-flow (velocity) and power Doppler from a plane-wave ensemble.
//
//   ensemble of N beamformed frames (slow time, 1/PRF apart)
//     -> analytic signal per frame (Hilbert along depth)
//     -> clutter (wall) filter along slow time: polynomial regression of order K
//     -> lag-0 / lag-1 autocorrelation averaged over an axial kernel (Kasai et al. 1985)
//     -> v = c * PRF / (4 pi f0) * arg(R1),  power = R0
//   Loupas et al. (1995) also correlate along depth: the axial lag-one phase gives the local mean
//   RF frequency, which replaces the nominal f0. The received mean frequency is below the nominal
//   one (bandwidth, receive obliquity, attenuation), so Kasai with nominal f0 underestimates |v|.
//
// Sign convention: positive velocity = motion towards the probe (shorter echo delay), as on a
// scanner's red colour. Nyquist velocity v_N = c * PRF / (4 f0); faster flow aliases.
//
// References
//   C. Kasai, K. Namekawa, A. Koyano, R. Omoto, "Real-time two-dimensional blood flow imaging using
//     an autocorrelation technique," IEEE Trans. Sonics Ultrason. 32(3), 458-464 (1985),
//     doi:10.1109/T-SU.1985.31615.
//   T. Loupas, J. T. Powers, R. W. Gill, "An axial velocity estimator for ultrasound blood flow
//     imaging, based on a full evaluation of the Doppler equation by means of a two-dimensional
//     autocorrelation approach," IEEE Trans. Ultrason. Ferroelectr. Freq. Control 42(4), 672-688
//     (1995), doi:10.1109/58.393110.
//   S. Bjaerum, H. Torp, K. Kristoffersen, "Clutter filter design for ultrasound color flow imaging,"
//     IEEE Trans. Ultrason. Ferroelectr. Freq. Control 49(2), 204-216 (2002), doi:10.1109/58.985705.
#pragma once

#include "usbf/simulate.hpp"
#include "usbf/types.hpp"

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

namespace usbf {

// Complex image, same layout as Image (data[ix * nz + iz]).
struct IqImage {
    std::size_t nx = 0, nz = 0;
    std::vector<std::complex<float>> data;
    IqImage() = default;
    IqImage(std::size_t nx_, std::size_t nz_) : nx(nx_), nz(nz_), data(nx_ * nz_) {}
};

// Analytic signal of each A-line (Hilbert transform along z). |analytic(rf)| == envelope(rf).
IqImage analytic(const Image& rf);

// ---- Simulation -------------------------------------------------------------------------------

struct MovingScatterer {
    Scatterer s;
    double vx = 0.0, vz = 0.0; // [m/s]; vz > 0 = away from the probe (deeper)
};

// One acquisition per slow-time sample n, with moving scatterers at s + v * n / prf.
// Static scatterers (tissue clutter) do not move. Each frame gets its own noise seed.
std::vector<Acquisition> simulate_ensemble(const std::vector<Scatterer>& tissue,
                                           const std::vector<MovingScatterer>& blood, std::size_t n_frames,
                                           double prf, const SimParams& p);

// A straight vessel through (x0, z0) at `angle` [rad] below the +x axis, radius r, laminar
// (parabolic) flow of peak speed v_peak along +axis direction (i.e. down-right for angle > 0).
struct Vessel {
    double x0 = 0.0, z0 = 20e-3;
    double angle = 0.0;
    double radius = 2e-3;
    double v_peak = 0.5;
    // Distance from the vessel axis and the true velocity at (x, z).
    double distance(double x, double z) const;
    double speed(double x, double z) const; // 0 outside
    double axial_velocity(double x, double z) const; // + towards the probe (sign convention above)
};

// Blood scatterers in the vessel over x in [x_min, x_max] (extend the range beyond the field of
// view so that scatterers flowing in keep the density), plus tissue speckle outside the vessel with
// amplitude scaled by `clutter_db` relative to blood.
struct FlowPhantom {
    std::vector<Scatterer> tissue;
    std::vector<MovingScatterer> blood;
};
FlowPhantom flow_phantom(const Vessel& v, double x_min, double x_max, double z_min, double z_max,
                         double density_per_mm2, double clutter_db, std::uint64_t seed);

// ---- Processing -------------------------------------------------------------------------------

// Polynomial-regression clutter filter: removes the projection of each pixel's slow-time signal onto
// the Legendre-like orthonormal polynomials of degree 0..order. order < 0 disables it; order 0 is
// mean removal. Needs order + 1 < N frames.
void wall_filter(std::vector<IqImage>& frames, int order);

enum class VelocityEstimator {
    Kasai,  // 1-D lag-one autocorrelation with the nominal centre frequency f0
    Loupas, // 2-D autocorrelation: per-pixel mean frequency from the axial lag (needs dz)
};

struct DopplerParams {
    VelocityEstimator estimator = VelocityEstimator::Loupas;
    double prf = 5000.0;           // [Hz]
    double f0 = 0.0;               // nominal centre frequency [Hz] (Kasai; also sets v_nyquist)
    double dz = 0.0;               // axial pixel spacing [m] (Loupas)
    double c = 1540.0;             // [m/s]
    std::size_t axial_kernel = 9;  // pixels averaged along z for R0 and R1 (odd)
    double power_threshold_db = -30.0; // colour gate relative to the maximum power
};

struct DopplerResult {
    Image velocity;  // [m/s], 0 where gated out
    Image power_db;  // R0 in dB re its maximum
    Image gate;      // 1 where the velocity estimate is displayed, else 0
    Image mean_freq; // Loupas only: local mean RF frequency [Hz]
    double v_nyquist = 0.0; // at the nominal f0
};

// Autocorrelation velocity/power estimator on wall-filtered analytic (RF, not demodulated) frames.
DopplerResult color_flow(const std::vector<IqImage>& frames, const DopplerParams& p);

// Colour-flow overlay: B-mode gray (dB image in [-dr, 0]) with velocity in red (towards) / blue
// (away) where gated, saturating at +-v_nyquist. Written as binary PPM (P6), one pixel per grid
// sample, rows = depth.
void write_color_flow_ppm(const std::string& path, const Image& bmode_db, double dr, const DopplerResult& d);

} // namespace usbf
