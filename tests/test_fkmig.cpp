#include "usbf/fkmig.hpp"
#include "usbf/beamform.hpp"
#include "usbf/metrics.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <cmath>

using namespace usbf;

namespace {
SimParams probe(std::vector<double> angles) {
    SimParams p;
    p.n_elem = 64;
    p.angles_deg = std::move(angles);
    p.max_depth = 25e-3;
    return p;
}
}  // namespace

TEST(FkMigration, FocusesPointsWhereDasDoes) {
    // Garcia et al. 2013: f-k migration of compounded steered plane waves puts each point target at
    // its true position, like DAS, but from a Fourier-domain remapping instead of per-pixel delays.
    const std::vector<double> xs = {-3e-3, 0.0, 2e-3}, zs = {10e-3, 15e-3, 20e-3};
    const Acquisition acq = simulate(point_phantom(xs, zs), probe({-6.0, 0.0, 6.0}));
    const double lambda = acq.wavelength();
    const Grid g = Grid::uniform(-6e-3, 6e-3, lambda / 8, 6e-3, 24e-3, lambda / 16);
    const Image fk = envelope(fk_migrate(acq, g));
    BeamformParams bp;
    bp.f_number = 1.5;
    const Image das = envelope(beamform(acq, g, *make_combiner("das"), bp));
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const auto r = measure_psf(fk, g, xs[i], zs[i], 1e-3);
        ASSERT_TRUE(r.valid);
        EXPECT_LT(std::abs(r.peak_x - xs[i]), lambda / 4) << i;
        EXPECT_LT(std::abs(r.peak_z - zs[i]), lambda / 8) << i;
        // Full aperture: narrower than DAS at f# 1.5.
        EXPECT_LT(r.fwhm_lateral, measure_psf(das, g, xs[i], zs[i], 1e-3).fwhm_lateral) << i;
    }
}

TEST(FkMigration, SteeringCompensationKeepsTheDepth) {
    // A single steered plane wave: the ERM depth scaling (beta) and the time origin must put the
    // target at the right depth, and the lateral shift (gamma z) must bring it back within lambda/2.
    const double z0 = 15e-3;
    for (double ang : {-10.0, 10.0}) {
        const Acquisition acq = simulate(point_phantom({0.0}, {z0}), probe({ang}));
        const double lambda = acq.wavelength();
        const Grid g = Grid::uniform(-4e-3, 4e-3, lambda / 8, z0 - 2e-3, z0 + 2e-3, lambda / 16);
        const auto r = measure_psf(envelope(fk_migrate(acq, g)), g, 0.0, z0, 1.5e-3);
        ASSERT_TRUE(r.valid);
        EXPECT_LT(std::abs(r.peak_z - z0), lambda / 8) << ang;
        EXPECT_LT(std::abs(r.peak_x), lambda / 2) << ang;
    }
}

TEST(FkMigration, RejectsPhotoacousticData) {
    SimParams p = probe({0.0});
    p.mode = Mode::Photoacoustic;
    const Acquisition acq = simulate(point_phantom({0.0}, {10e-3}), p);
    EXPECT_THROW(fk_migrate(acq, Grid::uniform(-1e-3, 1e-3, 1e-4, 9e-3, 11e-3, 1e-4)), std::invalid_argument);
}

TEST(FkMigration, AngularApodizationMatchesTheDasAperture) {
    // The Hann receive-angle window of FkParams::f_number is the f-k counterpart of DAS's Hann
    // f-number aperture: at the same f-number the lateral FWHM agrees with DAS within 10 %, and it
    // is wider than the unapodized full-aperture f-k image.
    const std::vector<double> xs = {-2e-3, 1e-3}, zs = {12e-3, 18e-3};
    const Acquisition acq = simulate(point_phantom(xs, zs), probe({-6.0, 0.0, 6.0}));
    const double lambda = acq.wavelength();
    const Grid g = Grid::uniform(-6e-3, 6e-3, lambda / 8, 8e-3, 22e-3, lambda / 16);
    FkParams fp;
    fp.f_number = 1.5;
    const Image fk_apod = envelope(fk_migrate(acq, g, fp));
    const Image fk_full = envelope(fk_migrate(acq, g));
    BeamformParams bp;
    bp.f_number = 1.5;
    const Image das = envelope(beamform(acq, g, *make_combiner("das"), bp));
    for (std::size_t i = 0; i < xs.size(); ++i) {
        const auto a = measure_psf(fk_apod, g, xs[i], zs[i], 1e-3);
        const auto d = measure_psf(das, g, xs[i], zs[i], 1e-3);
        ASSERT_TRUE(a.valid && d.valid);
        EXPECT_NEAR(a.fwhm_lateral / d.fwhm_lateral, 1.0, 0.10) << i;
        EXPECT_GT(a.fwhm_lateral, 1.2 * measure_psf(fk_full, g, xs[i], zs[i], 1e-3).fwhm_lateral) << i;
        EXPECT_LT(std::abs(a.peak_x - xs[i]), lambda / 4) << i;
    }
}
