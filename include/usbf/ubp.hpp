// Universal back-projection (UBP) for photoacoustic data.
//
// M. Xu, L. V. Wang, "Universal back-projection algorithm for photoacoustic computed tomography,"
// Phys. Rev. E 71, 016706 (2005), doi:10.1103/PhysRevE.71.016706 (Prakash et al. 2024, eq. 6).
//
//   p0(r) = integral over the detection surface of b(r0, t = |r - r0| / c) dOmega0 / Omega0,
//   b(r0, t) = 2 p(r0, t) - 2 t dp(r0, t)/dt,
//   dOmega0 = cos(theta0) dS0 / |r - r0|^2,  cos(theta0) = n0 . (r - r0) / |r - r0|.
//
// The back-projected quantity b is the "filtered" pressure: the t dp/dt term is a ramp filter
// that sharpens the image, and the solid angle dOmega0 weights each element by how much of the
// field of view it sees from the pixel. Here the detectors are the array elements on z = 0 with
// the normal along +z, so cos(theta0) dS0 / R^2 = z / R^3 per element. With a finite linear array
// the detection surface does not enclose the source (Omega0 < 2 pi), so the sum is normalized by
// the solid angle actually subtended, sum of z / R^3 over the elements used, as is usual for
// limited-view UBP. The time t is measured from the laser shot: t = t0 + i / fs.
#pragma once

#include "usbf/types.hpp"

namespace usbf {

struct UbpParams {
    double c = 0.0;          // speed of sound; 0 = Acquisition::c
    double f_number = 0.0;   // receive aperture half-width z / (2 f#); 0 = every element (as in the paper)
    bool derivative = true;  // false: back-project 2 p only (solid-angle weighted DAS), for ablation
};

// b(t) = p(t) - t dp/dt for every channel (central differences, one-sided at the ends; the factor
// 2 is dropped, it cancels in the normalized image). Exposed for tests.
Acquisition ubp_filter(const Acquisition& acq);

// Photoacoustic acquisitions only. Returns the back-projected initial pressure on `grid` (signed,
// RF-like), so envelope()/detect() apply as for beamform().
Image ubp_reconstruct(const Acquisition& acq, const Grid& grid, const UbpParams& p = {});

} // namespace usbf
