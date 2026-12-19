#include "usbf/ubp.hpp"
#include "usbf/beamform.hpp"
#include "usbf/metrics.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

using namespace usbf;

namespace {
SimParams pa_probe() {
    SimParams p;
    p.mode = Mode::Photoacoustic;
    p.n_elem = 64;
    p.max_depth = 25e-3;
    return p;
}
}  // namespace

TEST(Ubp, FilterIsPMinusTDpDt) {
    // p(t) = t^2 with the record starting at t0 = 1 us: b = p - t dp/dt = t^2 - 2 t^2 = -t^2.
    // Central differences are exact for a quadratic, so every interior sample matches.
    Acquisition acq;
    acq.mode = Mode::Photoacoustic;
    acq.fs = 50e6;
    acq.f0 = 5e6;
    acq.elem_x = {0.0};
    acq.angles = {0.0};
    acq.t0 = {1e-6};
    acq.allocate(1, 1, 64);
    float* ch = acq.channel(0, 0);
    for (std::size_t i = 0; i < 64; ++i) {
        const double t = (1e-6 + static_cast<double>(i) / acq.fs) * 1e6;  // in us, keeps floats O(1)
        ch[i] = static_cast<float>(t * t);
    }
    const Acquisition b = ubp_filter(acq);
    for (std::size_t i = 1; i < 63; ++i) {
        const double t = (1e-6 + static_cast<double>(i) / acq.fs) * 1e6;
        // t is in us and dp/dt in 1/s: t[s] * dp/dt = t[us] * (2 t[us]) as above.
        EXPECT_NEAR(b.channel(0, 0)[i], -t * t, 1e-4 * t * t) << i;
    }
}

TEST(Ubp, PlaneWaveDataIsRejected) {
    SimParams p = pa_probe();
    p.mode = Mode::PlaneWave;
    p.angles_deg = {0.0};
    const Acquisition acq = simulate(point_phantom({0.0}, {15e-3}), p);
    const Grid g = Grid::uniform(-1e-3, 1e-3, 1e-4, 14e-3, 16e-3, 1e-4);
    EXPECT_THROW(ubp_reconstruct(acq, g), std::invalid_argument);
}

TEST(Ubp, FocusesAbsorbersAtTheirPositions) {
    // Xu & Wang 2005: back-projecting b = p - t dp/dt with solid-angle weights reconstructs the
    // initial pressure at the source. With the full aperture the lateral width is below DAS at f# 1.5.
    const std::vector<double> xs = {-3e-3, 0.0, 2e-3}, zs = {10e-3, 15e-3, 20e-3};
    const Acquisition acq = simulate(point_phantom(xs, zs), pa_probe());
    const double lambda = acq.wavelength();
    const Grid g = Grid::uniform(-6e-3, 6e-3, lambda / 8, 6e-3, 24e-3, lambda / 16);
    const Image ubp = envelope(ubp_reconstruct(acq, g));
    UbpParams no_filter;
    no_filter.derivative = false;
    const Image bp_img = envelope(ubp_reconstruct(acq, g, no_filter));
    BeamformParams bp;
    bp.f_number = 1.5;
    const Image das = envelope(beamform(acq, g, *make_combiner("das"), bp));
    for (std::size_t i = 0; i < xs.size(); ++i) {
        for (const Image* im : {&ubp, &bp_img}) {
            const auto r = measure_psf(*im, g, xs[i], zs[i], 1e-3);
            ASSERT_TRUE(r.valid) << i;
            EXPECT_LT(std::abs(r.peak_x - xs[i]), lambda / 4) << i;
            EXPECT_LT(std::abs(r.peak_z - zs[i]), lambda / 4) << i;
        }
        EXPECT_LT(measure_psf(ubp, g, xs[i], zs[i], 1e-3).fwhm_lateral,
                  measure_psf(das, g, xs[i], zs[i], 1e-3).fwhm_lateral) << i;
    }
}

TEST(Ubp, FNumberLimitsTheAperture) {
    // With f# set, only elements within z / (2 f#) contribute: one element far outside must not
    // change the pixel.
    Acquisition acq = simulate(point_phantom({0.0}, {15e-3}), pa_probe());
    const Grid g = Grid::uniform(0.0, 0.0, 1e-4, 15e-3, 15e-3, 1e-4);
    UbpParams p;
    p.f_number = 1.5;
    const float before = ubp_reconstruct(acq, g, p).at(0, 0);
    float* edge = acq.channel(0, 0);  // element at -9.4 mm, outside the 5 mm half-aperture
    for (std::size_t i = 0; i < acq.n_samp; ++i) edge[i] += 1.0f;
    EXPECT_FLOAT_EQ(ubp_reconstruct(acq, g, p).at(0, 0), before);
    p.f_number = 0.0;
    EXPECT_NE(ubp_reconstruct(acq, g, p).at(0, 0), before);
}
