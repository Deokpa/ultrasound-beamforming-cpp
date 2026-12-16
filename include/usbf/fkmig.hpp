// Stolt's f-k migration for steered plane waves: a Fourier-domain alternative to delay-and-sum.
//
// D. Garcia, L. Le Tarnec, S. Muth, E. Montagnon, J. Poree, G. Cloutier, "Stolt's f-k migration
// for plane wave ultrasound imaging," IEEE TUFFC 60(9), 1853-1867 (2013),
// doi:10.1109/TUFFC.2013.2771.
//
// The echo of a point after a plane wave at angle theta is approximated by the hyperbola of an
// exploding reflector (ERM) with velocity v = c / sqrt(1 + cos(theta) + sin^2(theta)), at depth
// beta z with beta = (1 + cos(theta))^(3/2) / (1 + cos(theta) + sin^2(theta)) and shifted laterally
// by z sin(theta) / (2 - cos(theta)). These follow from matching value, slope and curvature of the
// two travel-time curves at the target's lateral position (see docs/fkmig.md). Per transmit:
// steering compensation and time origin as a phase ramp in (f, x); FFT along x; Stolt mapping
// f -> v sqrt(kx^2 + kz'^2) with kz' = 2 f / (beta c) and the Jacobian f / f_kz; inverse FFT to z;
// the depth-dependent lateral shift as a phase ramp in (kx, z); inverse FFT along x. Transmits are
// compounded coherently. Cost: O(N log N) per transmit, no per-pixel delay calculation.
#pragma once

#include "usbf/types.hpp"

namespace usbf {

struct FkParams {
    double c = 0.0;            // speed of sound; 0 = Acquisition::c
    std::size_t time_pad = 2;  // FFT length >= time_pad * n_samp (power of two)
    std::size_t x_pad = 2;     // FFT length >= x_pad * n_elem (power of two), avoids lateral wrap-around
    std::size_t x_upsample = 4; // output lateral sampling = pitch / x_upsample before interpolation to the grid
    // Receive-angle apodization in the migrated (kx, kz) spectrum, the f-k counterpart of DAS's
    // f-number aperture: a plane-wave component of the image with wavenumbers (kx, kz = 2f/c) after
    // a transmit at theta was received at phi = 2 atan(kx / kz) - theta, and gets the Hann weight
    // cos^2(pi/2 * 2 f# tan phi) for |2 f# tan phi| <= 1 (0 outside) - the weight DAS gives the
    // element at x + z tan phi. 0 = no apodization (full aperture, Garcia et al.).
    double f_number = 0.0;
};

// Plane-wave acquisitions only (uniform element pitch). Returns the compounded beamformed RF on
// `grid` (real part of the analytic image), so detect()/envelope() apply as for beamform().
Image fk_migrate(const Acquisition& acq, const Grid& grid, const FkParams& p = {});

} // namespace usbf
