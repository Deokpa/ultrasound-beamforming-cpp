// End-to-end checks: simulate a point target, beamform with every method, verify the PSF.
#include "usbf/beamform.hpp"
#include "usbf/metrics.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

using namespace usbf;

namespace {

SimParams small_probe(Mode mode) {
    SimParams p;
    p.mode = mode;
    p.n_elem = 64;
    p.angles_deg = {-5.0, 0.0, 5.0};
    p.max_depth = 25e-3;
    return p;
}

Grid local_grid(double x0, double z0, double lambda) {
    return Grid::uniform(x0 - 3e-3, x0 + 3e-3, lambda / 8, z0 - 2e-3, z0 + 2e-3, lambda / 8);
}

} // namespace

class AllMethods : public ::testing::TestWithParam<std::string> {};

TEST_P(AllMethods, PointTargetIsFocusedAtTheRightPlace) {
    const double x0 = 2e-3, z0 = 18e-3;
    for (Mode mode : {Mode::PlaneWave, Mode::Photoacoustic}) {
        const Acquisition acq = simulate(point_phantom({x0}, {z0}), small_probe(mode));
        const Grid g = local_grid(x0, z0, acq.wavelength());
        const auto comb = make_combiner(GetParam());
        const Image env = envelope(beamform(acq, g, *comb));
        const auto r = measure_psf(env, g, x0, z0, 1.5e-3);
        ASSERT_TRUE(r.valid) << GetParam();
        EXPECT_NEAR(r.peak_x, x0, acq.wavelength() / 4) << GetParam();
        EXPECT_NEAR(r.peak_z, z0, acq.wavelength() / 4) << GetParam();
        // Hann-apodized aperture of f-number 1.5: lateral FWHM ~ 2 * lambda * F# = 3 lambda.
        EXPECT_LT(r.fwhm_lateral, 3.5 * acq.wavelength()) << GetParam();
    }
}

INSTANTIATE_TEST_SUITE_P(Beamformers, AllMethods, ::testing::ValuesIn(available_methods()));

TEST(Beamform, CoherenceFactorIsOneForAPerfectlyAlignedTarget) {
    // At the target the delayed channels are identical, so DAS*CF == DAS at the peak.
    const double z0 = 15e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    Grid g;
    g.x = {0.0};
    g.z = {z0};
    BeamformParams bp;
    bp.apod = Apodization::Boxcar;
    const float das = beamform(acq, g, *make_combiner("das"), bp).data[0];
    const float cf = beamform(acq, g, *make_combiner("das_cf"), bp).data[0];
    EXPECT_NEAR(cf / das, 1.0, 0.05);
}

TEST(Beamform, NonlinearMethodsLowerTheSidelobes) {
    const double z0 = 20e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    Grid g = Grid::uniform(-6e-3, 6e-3, acq.wavelength() / 4, z0 - 1e-3, z0 + 1e-3, acq.wavelength() / 8);
    auto sidelobe_db = [&](const std::string& m) {
        const Image env = envelope(beamform(acq, g, *make_combiner(m)));
        const float peak = *std::max_element(env.data.begin(), env.data.end());
        float off = 0.0f; // max beyond 2 mm laterally
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            if (std::abs(g.x[ix]) > 2e-3)
                for (std::size_t iz = 0; iz < g.nz(); ++iz) off = std::max(off, env.at(ix, iz));
        return 20.0 * std::log10(off / peak);
    };
    const double das = sidelobe_db("das");
    EXPECT_LT(sidelobe_db("das_cf"), das);
    EXPECT_LT(sidelobe_db("fdmas"), das);
    EXPECT_LT(sidelobe_db("pdas"), das);
}

TEST(Beamform, WrongSpeedOfSoundDegradesResolution) {
    // Perrot et al. 2021: a mismatched speed of sound broadens the PSF.
    const double z0 = 20e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    // The wrong speed also shifts the target axially, so use a tall grid and a wide search window.
    const Grid g = Grid::uniform(-3e-3, 3e-3, acq.wavelength() / 8, z0 - 4e-3, z0 + 4e-3, acq.wavelength() / 8);
    auto fwhm = [&](double c) {
        BeamformParams bp;
        bp.c = c;
        bp.f_number = 0.8; // a wide aperture makes the focusing error visible
        bp.apod = Apodization::Boxcar;
        const auto r = measure_psf(envelope(beamform(acq, g, *make_combiner("das"), bp)), g, 0.0, z0, 3e-3);
        return r.fwhm_lateral;
    };
    EXPECT_GT(fwhm(1400.0), 1.2 * fwhm(1540.0));
}

// The optimised delay engine must reproduce the v0 reference for every method, mode and aperture.
struct RefCase {
    std::string method;
    Mode mode;
    Apodization apod;
    double f_number;
};

class MatchesReference : public ::testing::TestWithParam<RefCase> {};

TEST_P(MatchesReference, OptimisedKernelsEqualV0) {
    const auto& rc = GetParam();
    SimParams sp = small_probe(rc.mode);
    sp.angles_deg = {-6.0, 0.0, 4.0};
    const Acquisition acq = simulate(point_phantom({-3e-3, 0.0, 4e-3}, {10e-3, 15e-3, 20e-3}), sp);
    const double lam = acq.wavelength();
    const Grid g = Grid::uniform(-6e-3, 6e-3, lam / 2, 3e-3, 24e-3, lam / 4);
    BeamformParams bp;
    bp.apod = rc.apod;
    bp.f_number = rc.f_number;
    const auto comb = make_combiner(rc.method);
    const Image b = beamform_reference(acq, g, *comb, bp);
    // Every optimised kernel, and v2 with tiles that do and do not divide the depth count.
    struct K { Kernel k; std::size_t tile; };
    for (const K kk : {K{Kernel::V1Tables, 0}, K{Kernel::V2Tiled, 1}, K{Kernel::V2Tiled, 7},
                       K{Kernel::V2Tiled, 64}, K{Kernel::V2Tiled, 100000}}) {
        bp.kernel = kk.k;
        bp.tile_z = kk.tile;
        const Image a = beamform(acq, g, *comb, bp);
        ASSERT_EQ(a.data.size(), b.data.size());
        float mx = 0.0f, diff = 0.0f;
        for (std::size_t i = 0; i < a.data.size(); ++i) {
            mx = std::max(mx, std::abs(b.data[i]));
            diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
        }
        ASSERT_GT(mx, 0.0f);
        EXPECT_LT(diff / mx, 1e-5) << rc.method << " kernel " << static_cast<int>(kk.k) << " tile " << kk.tile;
    }
}

INSTANTIATE_TEST_SUITE_P(
    V1, MatchesReference,
    ::testing::Values(RefCase{"das", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"das", Mode::PlaneWave, Apodization::Boxcar, 0.0},
                      RefCase{"das", Mode::PlaneWave, Apodization::Tukey50, 1.0},
                      RefCase{"das", Mode::Photoacoustic, Apodization::Hann, 1.5},
                      RefCase{"das_cf", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"das_scf", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"pdas", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"dmas", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"fdmas", Mode::PlaneWave, Apodization::Hann, 1.5}));

TEST(MinimumVariance, UnitGainOnAlignedChannels) {
    // Identical channels: the distortionless constraint w^T 1 = 1 returns the common value.
    std::vector<float> s(32, 0.7f), w(32, 1.0f);
    for (const char* m : {"mv", "eigmv"})
        EXPECT_NEAR(make_combiner(m)->combine(PixelChannels{s, w, 32}), 0.7f, 1e-5f) << m;
}

TEST(MinimumVariance, ResolvesTwoPointsThatDasMerges) {
    // Two scatterers 0.5 mm apart laterally at 20 mm: below the DAS resolution (FWHM ~0.86 mm).
    const double z0 = 20e-3, sep = 0.5e-3;
    SimParams sp = small_probe(Mode::PlaneWave);
    sp.n_elem = 96;
    const Acquisition acq = simulate(point_phantom({-sep / 2, sep / 2}, {z0, z0}), sp);
    const Grid g = Grid::uniform(-1.5e-3, 1.5e-3, 0.02e-3, z0 - 0.3e-3, z0 + 0.3e-3, acq.wavelength() / 16);
    auto dip_db = [&](const std::string& m) {
        const Image env = envelope(beamform(acq, g, *make_combiner(m)));
        std::vector<float> lat(g.nx(), 0.0f); // max over depth per column
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            for (std::size_t iz = 0; iz < g.nz(); ++iz) lat[ix] = std::max(lat[ix], env.at(ix, iz));
        float peak = 0.0f, mid = 0.0f;
        for (std::size_t ix = 0; ix < g.nx(); ++ix) {
            if (std::abs(std::abs(g.x[ix]) - sep / 2) < 0.1e-3) peak = std::max(peak, lat[ix]);
            if (std::abs(g.x[ix]) < 0.02e-3) mid = std::max(mid, lat[ix]);
        }
        return 20.0 * std::log10(mid / peak); // < 0: a dip between the two points
    };
    const double das = dip_db("das"), mv = dip_db("mv"), eig = dip_db("eigmv");
    EXPECT_GT(das, -1.0) << "DAS " << das << " MV " << mv << " EIGMV " << eig; // merged
    EXPECT_LT(mv, -6.0); // resolved
    EXPECT_LT(eig, -3.0);
}

TEST(MinimumVariance, EigenspaceProjectionLowersTheBackground) {
    const double z0 = 20e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    Grid g = Grid::uniform(-5e-3, 5e-3, acq.wavelength() / 4, z0 - 1e-3, z0 + 1e-3, acq.wavelength() / 8);
    auto off_db = [&](const std::string& m) {
        const Image env = envelope(beamform(acq, g, *make_combiner(m)));
        const float peak = *std::max_element(env.data.begin(), env.data.end());
        double off = 0.0;
        std::size_t n = 0;
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            if (std::abs(g.x[ix]) > 1.5e-3)
                for (std::size_t iz = 0; iz < g.nz(); ++iz) { off += env.at(ix, iz); ++n; }
        return 20.0 * std::log10(off / n / peak);
    };
    const double mv = off_db("mv"), eig = off_db("eigmv");
    EXPECT_LT(eig, mv - 3.0) << "MV " << mv << " dB, EIGMV " << eig << " dB";
}
