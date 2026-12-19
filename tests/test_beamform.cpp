// End-to-end checks: simulate a point target, beamform with every method, verify the PSF.
#include "usbf/beamform.hpp"
#include "../src/gather.hpp"
#include "usbf/metrics.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <random>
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
    // Coherence images (SLSC) do not localise a noise-free point: every echo is fully coherent,
    // sidelobes included. They are tested on their own properties below.
    if (GetParam() == "slsc") GTEST_SKIP() << "coherence image";
    const double x0 = 2e-3, z0 = 18e-3;
    for (Mode mode : {Mode::PlaneWave, Mode::Photoacoustic}) {
        const Acquisition acq = simulate(point_phantom({x0}, {z0}), small_probe(mode));
        const Grid g = local_grid(x0, z0, acq.wavelength());
        const auto comb = make_combiner(GetParam());
        const Image env = detect(beamform(acq, g, *comb), *comb);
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
        const auto cm = make_combiner(m);
        const Image env = detect(beamform(acq, g, *cm), *cm);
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

TEST(Beamform, SpeedOfSoundSweepIsSharpestAtTheTrueSpeed) {
    // Ablation in the spirit of Perrot et al. 2021, Section 2E: the simulated medium has c = 1540 m/s,
    // so both a lower and a higher beamforming speed must widen the PSF. The target appears at
    // z c / c0, so the search window follows it.
    const double z0 = 20e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    const Grid g = Grid::uniform(-3e-3, 3e-3, acq.wavelength() / 8, z0 - 3e-3, z0 + 3e-3, acq.wavelength() / 8);
    auto fwhm = [&](double c) {
        BeamformParams bp;
        bp.c = c;
        bp.f_number = 1.0;
        bp.apod = Apodization::Boxcar;
        return measure_psf(envelope(beamform(acq, g, *make_combiner("das"), bp)), g, 0.0, z0 * c / acq.c, 1e-3)
            .fwhm_lateral;
    };
    const double at_true = fwhm(acq.c);
    EXPECT_GT(fwhm(acq.c - 60.0), at_true);
    EXPECT_GT(fwhm(acq.c + 60.0), at_true);
}

TEST(Beamform, DirectivityFNumberMatchesPerrot) {
    // Perrot et al. 2021, Section 2D: W/lambda = 1 gives f# ~ 1.2; their PICMUS probe (W/lambda ~ 1.17)
    // gives ~ 1.4. Narrower elements see wider angles and allow a smaller f-number.
    EXPECT_NEAR(directivity_f_number(1.0, 1.0), 1.19, 0.01);
    EXPECT_NEAR(directivity_f_number(1.17, 1.0), 1.37, 0.01);
    EXPECT_LT(directivity_f_number(0.5, 1.0), directivity_f_number(1.0, 1.0));
    // A stricter threshold (-1 dB) narrows the accepted cone: larger f-number.
    EXPECT_GT(directivity_f_number(1.0, 1.0, 0.89), directivity_f_number(1.0, 1.0));
    EXPECT_THROW(directivity_f_number(0.0, 1.0), std::invalid_argument);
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
                       K{Kernel::V2Tiled, 64}, K{Kernel::V2Tiled, 100000}, K{Kernel::V3Simd, 7},
                       K{Kernel::V3Simd, 64}}) {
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
                      RefCase{"fdmas", Mode::PlaneWave, Apodization::Hann, 1.5},
                      RefCase{"das_pcf", Mode::PlaneWave, Apodization::Hann, 1.5}));

TEST(MinimumVariance, UnitGainOnAlignedChannels) {
    // Identical channels: the distortionless constraint w^T 1 = 1 returns the common value.
    std::vector<float> s(32, 0.7f), w(32, 1.0f);
    for (const char* m : {"mv", "eigmv", "gsc"})
        EXPECT_NEAR(make_combiner(m)->combine(PixelChannels{s, w, 32}), 0.7f, 1e-5f) << m;
}

TEST(GeneralizedSidelobeCanceller, EqualsMinimumVariancePerPixel) {
    // Griffiths & Jim 1982: w = w_q - B w_a with B^T a = 0 is the same constrained minimum as
    // Capon's w = R^-1 a / (a^T R^-1 a) for the same R. Random channels, several aperture sizes.
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    const auto mv = make_combiner("mv"), gsc = make_combiner("gsc");
    for (std::size_t m : {8u, 17u, 32u, 64u}) {
        for (int trial = 0; trial < 20; ++trial) {
            std::vector<float> s(m), w(m, 1.0f);
            for (auto& v : s) v = nd(rng);
            const float a = mv->combine(PixelChannels{s, w, m}), b = gsc->combine(PixelChannels{s, w, m});
            EXPECT_NEAR(b, a, 1e-5f * (1.0f + std::abs(a))) << m << " " << trial;
        }
    }
}

TEST(GeneralizedSidelobeCanceller, ImageMatchesMinimumVariance) {
    // Same image as MV on simulated points (both in double inside, float output).
    const Acquisition acq = simulate(point_phantom({-1e-3, 0.5e-3}, {15e-3, 18e-3}), small_probe(Mode::PlaneWave));
    const Grid g = Grid::uniform(-3e-3, 3e-3, 0.05e-3, 13e-3, 20e-3, acq.wavelength() / 8);
    const Image a = beamform(acq, g, *make_combiner("mv")), b = beamform(acq, g, *make_combiner("gsc"));
    float peak = 0.0f, diff = 0.0f;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        peak = std::max(peak, std::abs(a.data[i]));
        diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
    }
    EXPECT_LT(20.0 * std::log10(diff / peak), -80.0);
}

TEST(MinimumVariance, ResolvesTwoPointsThatDasMerges) {
    // Two scatterers 0.5 mm apart laterally at 20 mm: below the DAS resolution (FWHM ~0.86 mm).
    const double z0 = 20e-3, sep = 0.5e-3;
    SimParams sp = small_probe(Mode::PlaneWave);
    sp.n_elem = 96;
    const Acquisition acq = simulate(point_phantom({-sep / 2, sep / 2}, {z0, z0}), sp);
    const Grid g = Grid::uniform(-1.5e-3, 1.5e-3, 0.02e-3, z0 - 0.3e-3, z0 + 0.3e-3, acq.wavelength() / 16);
    auto dip_db = [&](const std::string& m) {
        const auto cm = make_combiner(m);
        const Image env = detect(beamform(acq, g, *cm), *cm);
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

namespace {
// Interleaved I/Q channels (as with_quadrature() delivers them) with all apodization weights 1.
PixelChannels iq_pixel(const std::vector<std::complex<double>>& x, std::vector<float>& s, std::vector<float>& w) {
    s.clear();
    w.clear();
    for (const auto& v : x) {
        s.push_back(static_cast<float>(v.real()));
        s.push_back(static_cast<float>(v.imag()));
        w.push_back(1.0f);
        w.push_back(1.0f);
    }
    return PixelChannels{s, w, 2 * x.size()};
}

// Reference complex MV with Gaussian elimination on std::complex: |w^H xbar|.
double mv_iq_reference(const std::vector<std::complex<double>>& x, double frac, double delta) {
    using C = std::complex<double>;
    const std::size_t m = x.size(), l = static_cast<std::size_t>(std::lround(frac * m)), k = m - l + 1;
    std::vector<C> r(l * l), xbar(l), y(l, C(1.0));
    for (std::size_t s0 = 0; s0 < k; ++s0)
        for (std::size_t i = 0; i < l; ++i) {
            xbar[i] += x[s0 + i] / static_cast<double>(k);
            for (std::size_t j = 0; j < l; ++j) r[i * l + j] += x[s0 + i] * std::conj(x[s0 + j]) / static_cast<double>(k);
        }
    double tr = 0.0;
    for (std::size_t i = 0; i < l; ++i) tr += r[i * l + i].real();
    for (std::size_t i = 0; i < l; ++i) r[i * l + i] += delta * tr / static_cast<double>(l);
    for (std::size_t c = 0; c < l; ++c) // no pivoting needed: Hermitian positive definite
        for (std::size_t i = c + 1; i < l; ++i) {
            const C f = r[i * l + c] / r[c * l + c];
            for (std::size_t j = c; j < l; ++j) r[i * l + j] -= f * r[c * l + j];
            y[i] -= f * y[c];
        }
    for (std::size_t i = l; i-- > 0;) {
        for (std::size_t j = i + 1; j < l; ++j) y[i] -= r[i * l + j] * y[j];
        y[i] /= r[i * l + i];
    }
    C den(0.0), out(0.0);
    for (std::size_t i = 0; i < l; ++i) { den += y[i]; out += std::conj(y[i]) * xbar[i]; }
    return std::abs(out) / den.real();
}
} // namespace

TEST(MinimumVarianceIq, CoherentChannelsGiveTheirAmplitudeAtAnyPhase) {
    std::vector<float> s, w;
    const auto mv = make_combiner("mv_iq");
    for (double phi : {0.0, 0.7, 2.0, -2.9}) {
        const std::vector<std::complex<double>> x(40, std::polar(0.6, phi));
        EXPECT_NEAR(mv->combine(iq_pixel(x, s, w)), 0.6, 1e-5) << phi;
    }
}

TEST(MinimumVarianceIq, MatchesAComplexSolverAndIgnoresACommonPhase) {
    // Random analytic channels: the real 2L x 2L embedding must equal the complex solution, and
    // a common phase rotation of all channels must not change the output (it does for real MV).
    std::mt19937 rng(7);
    std::normal_distribution<double> g;
    std::vector<float> s, w;
    const auto mv = make_combiner("mv_iq");
    for (std::size_t m : {9u, 24u, 61u}) {
        std::vector<std::complex<double>> x(m);
        for (auto& v : x) v = {g(rng), g(rng)};
        const double ref = mv_iq_reference(x, 0.5, 0.01);
        EXPECT_NEAR(mv->combine(iq_pixel(x, s, w)), ref, 1e-4 * ref) << m;
        for (auto& v : x) v *= std::polar(1.0, 1.3);
        EXPECT_NEAR(mv->combine(iq_pixel(x, s, w)), ref, 1e-4 * ref) << m;
    }
}

TEST(MinimumVarianceIq, TemporalAveragingOfIdenticalRowsChangesNothing) {
    // Every row of the tile carries the same channels: R averaged over rows equals R of one row.
    std::mt19937 rng(3);
    std::normal_distribution<double> g;
    const std::size_t ne = 2 * 30, rows = 17;
    std::vector<float> s(rows * ne), w(rows * ne, 1.0f);
    std::vector<std::size_t> na(rows, ne);
    for (std::size_t e = 0; e < ne; ++e) {
        const auto v = static_cast<float>(g(rng));
        for (std::size_t r = 0; r < rows; ++r) s[r * ne + e] = v;
    }
    const float one = make_combiner("mv_iq")->combine(PixelChannels{std::span<const float>(s.data(), ne), std::span<const float>(w.data(), ne), ne});
    float avg = 0.0f;
    make_combiner("mv_iq_ta")->combine_rows(ChannelTile{s.data(), w.data(), na.data(), ne, rows}, 8, 1, &avg);
    EXPECT_NEAR(avg, one, 1e-5f * std::abs(one));
}

TEST(MinimumVarianceIq, RunningWindowMatchesARecomputedWindow) {
    // Random tile whose aperture widens with depth (the channel set changes on some rows):
    // the running sum over the axial window must give what a fresh sum per row gives.
    std::mt19937 rng(11);
    std::normal_distribution<double> g;
    const std::size_t ne = 2 * 40, rows = 60;
    std::vector<float> s(rows * ne), w(rows * ne, 0.0f);
    std::vector<std::size_t> na(rows, 0);
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t half = 10 + r / 6; // channels active around the centre, growing with depth
        for (std::size_t c = 0; c < ne / 2; ++c) {
            s[r * ne + 2 * c] = static_cast<float>(g(rng));
            s[r * ne + 2 * c + 1] = static_cast<float>(g(rng));
            if (c + half >= 20 && c < 20 + half) { w[r * ne + 2 * c] = w[r * ne + 2 * c + 1] = 1.0f; na[r] += 2; }
        }
    }
    const auto mv = make_combiner("mv_iq_ta");
    const ChannelTile t{s.data(), w.data(), na.data(), ne, rows};
    std::vector<float> run(rows);
    mv->combine_rows(t, 0, rows, run.data());
    for (std::size_t r = 0; r < rows; ++r) {
        float one = 0.0f;
        mv->combine_rows(t, r, 1, &one);
        EXPECT_NEAR(run[r], one, 1e-4f * std::max(1.0f, std::abs(one))) << r;
    }
}

TEST(MinimumVarianceIq, TwoTargetsInQuadratureStayTwoTargets) {
    // Second target lambda/8 deeper (90 degrees two-way), 0.2 mm apart laterally. Real-valued MV
    // breaks this pair into several maxima, one of them between the targets; MV on the analytic
    // signal shows two, near the targets (docs/validation.md section 3.1).
    // Geometry of `usbf sparrow`: default probe (128 elements, 11 plane waves), 27.5 mm.
    const double z0 = 27.5e-3, sep = 0.2e-3;
    SimParams sp;
    sp.angles_deg = {-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0};
    sp.max_depth = z0 + 2e-3;
    const double lambda = sp.c / sp.f0;
    const Acquisition acq = simulate(point_phantom({-sep / 2, sep / 2}, {z0, z0 + lambda / 8}), sp);
    const Grid g = Grid::uniform(-0.5e-3, 0.5e-3, lambda / 40, z0 - 1e-3, z0 + 1e-3, lambda / 16);
    const double zc = z0 + lambda / 16;
    auto peaks = [&](const char* m, Image& env) {
        const auto cm = make_combiner(m);
        env = detect(beamform(acq, g, *cm), *cm);
        return count_peaks(env, g, -sep / 2 - lambda / 2, sep / 2 + lambda / 2, zc - lambda, zc + lambda, 0.5);
    };
    Image env, env_rf;
    const std::size_t n_rf = peaks("mv", env_rf), n_iq = peaks("mv_iq", env);
    EXPECT_GT(n_rf, 2u);
    EXPECT_EQ(n_iq, 2u);
    std::vector<double> prof(g.nx(), 0.0);
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz)
            if (std::abs(g.z[iz] - zc) <= lambda) prof[ix] = std::max(prof[ix], static_cast<double>(env.at(ix, iz)));
    EXPECT_GT(pair_dip(prof, g.x, sep), 0.19);
}

TEST(MinimumVariance, EigenspaceProjectionLowersTheBackground) {
    const double z0 = 20e-3;
    const Acquisition acq = simulate(point_phantom({0.0}, {z0}), small_probe(Mode::PlaneWave));
    Grid g = Grid::uniform(-5e-3, 5e-3, acq.wavelength() / 4, z0 - 1e-3, z0 + 1e-3, acq.wavelength() / 8);
    auto off_db = [&](const std::string& m) {
        const auto cm = make_combiner(m);
        const Image env = detect(beamform(acq, g, *cm), *cm);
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

TEST(Slsc, FullyCoherentChannelsGiveTheNumberOfLags) {
    // Identical channels: R(m) = 1 for every lag, so SLSC = M = round(0.2 N).
    const std::size_t ne = 40, rows = 17;
    std::vector<float> s(rows * ne), w(rows * ne, 1.0f);
    std::vector<std::size_t> na(rows, ne);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t e = 0; e < ne; ++e) s[r * ne + e] = std::sin(0.7f * static_cast<float>(r));
    const auto slsc = make_combiner("slsc");
    float out = 0.0f;
    slsc->combine_rows(ChannelTile{s.data(), w.data(), na.data(), ne, rows}, 8, 1, &out);
    EXPECT_NEAR(out, 8.0f, 1e-4f);
}

TEST(Slsc, IncoherentNoiseGivesNearZero) {
    const std::size_t ne = 64, rows = 17;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> nd;
    std::vector<float> s(rows * ne), w(rows * ne, 1.0f);
    std::vector<std::size_t> na(rows, ne);
    for (auto& v : s) v = nd(rng);
    float out = 0.0f;
    make_combiner("slsc")->combine_rows(ChannelTile{s.data(), w.data(), na.data(), ne, rows}, 8, 1, &out);
    EXPECT_LT(out, 0.15f * 13.0f); // M = 13 lags; independent channels average to ~0
}

TEST(Slsc, KeepsCystContrastInChannelNoise) {
    // Speckle with a 3 mm anechoic cyst, channel SNR 0 dB: DAS fills the cyst with noise, SLSC
    // does not because noise is spatially incoherent (Lediju et al. 2011).
    SimParams sp = small_probe(Mode::PlaneWave);
    sp.angles_deg = {-4.0, 0.0, 4.0};
    sp.snr_db = 0.0;
    const double cz = 16e-3, r = 3e-3;
    const auto ph = cyst_phantom(-7e-3, 7e-3, 10e-3, 22e-3, 5.0, {0.0}, {cz}, {r}, 2);
    const Acquisition acq = simulate(ph, sp);
    const double lam = acq.wavelength();
    const Grid g = Grid::uniform(-6e-3, 6e-3, lam / 3, 11e-3, 21e-3, lam / 16);
    auto g_cnr = [&](const std::string& m) {
        const auto cm = make_combiner(m);
        const Image img = detect(beamform(acq, g, *cm), *cm);
        return gcnr(sample_disc(img, g, 0.0, cz, 0.8 * r), sample_annulus(img, g, 0.0, cz, 1.2 * r, 1.8 * r));
    };
    const double das = g_cnr("das"), slsc = g_cnr("slsc");
    EXPECT_GT(slsc, das + 0.15) << "DAS " << das << ", SLSC " << slsc;
}

TEST(Slsc, ResultDoesNotDependOnTheDepthTiling) {
    // The axial kernel crosses tile boundaries through the halo rows: any tile size gives the
    // same image.
    SimParams sp = small_probe(Mode::PlaneWave);
    const Acquisition acq = simulate(cyst_phantom(-4e-3, 4e-3, 12e-3, 20e-3, 5.0, {}, {}, {}, 4), sp);
    const double lam = acq.wavelength();
    const Grid g = Grid::uniform(-3e-3, 3e-3, lam / 2, 13e-3, 19e-3, lam / 16);
    const auto cm = make_combiner("slsc");
    BeamformParams bp;
    bp.tile_z = 100000;
    const Image ref = beamform(acq, g, *cm, bp);
    for (std::size_t t : {1u, 7u, 64u}) {
        bp.tile_z = t;
        const Image a = beamform(acq, g, *cm, bp);
        float diff = 0.0f;
        for (std::size_t i = 0; i < a.data.size(); ++i) diff = std::max(diff, std::abs(a.data[i] - ref.data[i]));
        EXPECT_LT(diff, 1e-4f) << "tile " << t;
    }
}

TEST(Simd, AvxGatherIsBitIdenticalToScalar) {
#ifdef USBF_HAS_AVX2
    if (!simd_available()) GTEST_SKIP() << "no AVX2 on this machine";
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> ud(-20.0, 1100.0);
    std::normal_distribution<float> nd;
    std::vector<float> ch(1000);
    for (auto& v : ch) v = nd(rng);
    for (std::size_t n : {0u, 1u, 7u, 8u, 9u, 64u, 133u}) {
        std::vector<double> ti(n), rx(n);
        for (std::size_t k = 0; k < n; ++k) {
            ti[k] = ud(rng);
            rx[k] = (k % 5 == 3) ? -1.0 : 0.5 * std::abs(ud(rng)) * 0.01; // some lanes outside the aperture
        }
        std::vector<float> a(n, 0.25f), b(n, 0.25f);
        detail::accumulate_scalar(ch.data(), ti.data(), rx.data(), n, 999.0, a.data());
        detail::accumulate_avx2(ch.data(), ti.data(), rx.data(), n, 999.0, b.data());
        for (std::size_t k = 0; k < n; ++k) EXPECT_EQ(a[k], b[k]) << "n " << n << " k " << k;
    }
#else
    GTEST_SKIP() << "built without the AVX2 kernel";
#endif
}

TEST(Simd, V3MatchesV2) {
    // v3 = v2 + AVX2 gather (bit-identical) + sqrt instead of hypot + apodization LUT (~1e-7).
    SimParams sp = small_probe(Mode::PlaneWave);
    sp.angles_deg = {-8.0, 0.0, 6.0};
    sp.snr_db = 20.0;
    const Acquisition acq = simulate(cyst_phantom(-6e-3, 6e-3, 4e-3, 24e-3, 5.0, {0.0}, {14e-3}, {2e-3}, 9), sp);
    const double lam = acq.wavelength();
    // Grid wider and deeper than the data so that out-of-record and out-of-aperture lanes occur.
    const Grid g = Grid::uniform(-12e-3, 12e-3, lam / 2, 1e-3, 30e-3, lam / 8);
    for (const char* m : {"das", "dmas", "slsc"}) {
        const auto cm = make_combiner(m);
        BeamformParams a, b;
        a.kernel = Kernel::V2Tiled;
        b.kernel = Kernel::V3Simd;
        const Image x = beamform(acq, g, *cm, a), y = beamform(acq, g, *cm, b);
        float mx = 0.0f, diff = 0.0f;
        for (std::size_t i = 0; i < x.data.size(); ++i) {
            mx = std::max(mx, std::abs(x.data[i]));
            diff = std::max(diff, std::abs(x.data[i] - y.data[i]));
        }
        EXPECT_LT(diff / mx, 1e-5) << m;
    }
}

// ---- Noise robustness (usbf noise) ----

TEST(Noise, AddAwgnReachesTheRequestedSnr) {
    // SNR is defined against the mean power of all channel samples.
    const Acquisition clean = simulate(point_phantom({0.0, 2e-3}, {12e-3, 18e-3}), small_probe(Mode::PlaneWave));
    double ps = 0.0;
    for (float v : clean.rf) ps += static_cast<double>(v) * v;
    for (double snr : {20.0, 0.0, -10.0}) {
        Acquisition a = clean;
        add_awgn(a, snr, 7);
        double pn = 0.0;
        for (std::size_t i = 0; i < a.rf.size(); ++i) {
            const double d = static_cast<double>(a.rf[i]) - clean.rf[i];
            pn += d * d;
        }
        EXPECT_NEAR(10.0 * std::log10(ps / pn), snr, 0.1) << "requested " << snr << " dB";
        Acquisition b = clean;
        add_awgn(b, snr, 7);
        EXPECT_EQ(a.rf, b.rf) << "same seed must give the same noise";
    }
}

TEST(Noise, CoherenceWeightingLowersTheNoiseFloor) {
    // A single point in strong channel noise: the coherence factor suppresses the incoherent noise
    // floor far below DAS, while DAS's floor rises 1 dB per dB of added noise.
    SimParams sp = small_probe(Mode::PlaneWave);
    const Acquisition clean = simulate(point_phantom({0.0}, {15e-3}), sp);
    const double lam = clean.wavelength();
    const Grid g = Grid::uniform(-5e-3, 5e-3, lam / 3, 10e-3, 20e-3, lam / 8);
    auto floor_db = [&](const Acquisition& acq, const std::string& m) {
        const auto cm = make_combiner(m);
        Image env = detect(beamform(acq, g, *cm), *cm);
        const float mx = *std::max_element(env.data.begin(), env.data.end());
        double s = 0.0;
        std::size_t n = 0;
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            for (std::size_t iz = 0; iz < g.nz(); ++iz)
                if (std::hypot(g.x[ix], g.z[iz] - 15e-3) > 3e-3) { s += env.at(ix, iz) / mx; ++n; }
        return 20.0 * std::log10(s / static_cast<double>(n));
    };
    Acquisition m10 = clean, m20 = clean;
    add_awgn(m10, -10.0, 3);
    add_awgn(m20, -20.0, 3);
    const double das10 = floor_db(m10, "das"), das20 = floor_db(m20, "das"), cf20 = floor_db(m20, "das_cf");
    EXPECT_NEAR(das20 - das10, 10.0, 2.5) << "DAS floor should follow the noise level";
    EXPECT_LT(cf20, das20 - 10.0) << "DAS " << das20 << " dB, CF " << cf20 << " dB";
}

// ---- SNR-dependent coherence factor (das_snrd) ----

namespace {
float combine_one(const std::string& m, const std::vector<float>& s) {
    const std::vector<float> w(s.size(), 1.0f);
    return make_combiner(m)->combine(PixelChannels{s, w, s.size()});
}
} // namespace

TEST(Snrd, EqualsDasForFullyCoherentChannels) {
    const std::vector<float> s(32, 0.7f);
    EXPECT_FLOAT_EQ(combine_one("das_snrd", s), combine_one("das", s));
}

TEST(Snrd, LiesBetweenCfAndDas) {
    // The weight is CF / (CF + eta (1 - CF)) with eta in [1/N, 1], so |CF·DAS| <= |SNRD| <= |DAS|.
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int trial = 0; trial < 200; ++trial) {
        const float mean = 0.05f * static_cast<float>(trial % 40);
        std::vector<float> s(48);
        for (auto& v : s) v = mean + nd(rng);
        const float das = combine_one("das", s), cf = combine_one("das_cf", s), snrd = combine_one("das_snrd", s);
        EXPECT_LE(std::abs(cf), std::abs(snrd) + 1e-5f) << "trial " << trial;
        EXPECT_LE(std::abs(snrd), std::abs(das) + 1e-5f) << "trial " << trial;
    }
}

TEST(Snrd, BehavesLikeCfInNoiseAndLikeDasOnSignal) {
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    // Pure noise: Ps/Pn ~ 1/N, eta ~ 0.96, so the weight stays within 10 % of CF.
    double ratio_noise = 0.0;
    for (int t = 0; t < 100; ++t) {
        std::vector<float> s(64);
        for (auto& v : s) v = nd(rng);
        ratio_noise += combine_one("das_snrd", s) / combine_one("das_cf", s);
    }
    EXPECT_NEAR(ratio_noise / 100.0, 1.0, 0.1);
    // Signal at channel SNR 10 dB (CF ~ 0.9): SNRD keeps > 95 % of DAS, CF loses ~10 %.
    std::vector<float> s(64);
    for (auto& v : s) v = 1.0f + 0.316f * nd(rng);
    const float das = combine_one("das", s);
    EXPECT_GT(combine_one("das_snrd", s) / das, 0.95f);
    EXPECT_LT(combine_one("das_cf", s) / das, 0.95f);
}

TEST(Parallel, LoopScheduleDoesNotChangeTheImage) {
    // Work items are independent, so every OpenMP schedule must give a bit-identical image.
    const Acquisition acq = simulate(point_phantom({0.0, 2e-3}, {14e-3, 18e-3}), small_probe(Mode::PlaneWave));
    const Grid g = Grid::uniform(-4e-3, 4e-3, acq.wavelength() / 2, 12e-3, 20e-3, acq.wavelength() / 8);
    for (const std::string m : {"das", "slsc"}) {
        const auto cm = make_combiner(m);
        BeamformParams bp;
        bp.tile_z = 16;
        const Image ref = beamform(acq, g, *cm, bp);
        for (Schedule s : {Schedule::Static, Schedule::Guided, Schedule::Dynamic})
            for (int chunk : {0, 1, 7}) {
                bp.schedule = s;
                bp.chunk = chunk;
                EXPECT_EQ(beamform(acq, g, *cm, bp).data, ref.data) << m << " chunk " << chunk;
            }
    }
}

TEST(Gcf, LiesBetweenCfAndDas) {
    // GCF adds the |k| = 1 aperture frequencies to the DC term of CF, so CF <= GCF <= 1.
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int trial = 0; trial < 200; ++trial) {
        const float mean = 0.05f * static_cast<float>(trial % 40);
        std::vector<float> s(40);
        for (auto& v : s) v = mean + nd(rng);
        const float das = combine_one("das", s), cf = combine_one("das_cf", s), gcf = combine_one("das_gcf", s);
        EXPECT_LE(std::abs(cf), std::abs(gcf) + 1e-5f) << "trial " << trial;
        EXPECT_LE(std::abs(gcf), std::abs(das) + 1e-5f) << "trial " << trial;
    }
}

TEST(Gcf, KeepsOneCycleApertureVariationThatCfRejects) {
    // A DC offset plus exactly one cosine cycle across the aperture: all energy is at |k| <= 1, so
    // GCF (M0 = 1) = 1 and the pixel keeps its DAS value, while CF = mean^2 / mean of squares < 1.
    const std::size_t n = 32;
    std::vector<float> s(n);
    for (std::size_t i = 0; i < n; ++i)
        s[i] = 1.0f + 0.8f * static_cast<float>(std::cos(2.0 * std::numbers::pi * static_cast<double>(i) / n));
    EXPECT_NEAR(combine_one("das_gcf", s), combine_one("das", s), 1e-4f);
    EXPECT_LT(combine_one("das_cf", s), 0.8f * combine_one("das", s));
}

// ---- Phase coherence factor (das_pcf) and the quadrature path ----

TEST(Quadrature, HilbertOfACosineBurstIsTheSine) {
    // Element 2k+1 of with_quadrature() is the Hilbert transform of channel k: for a long cosine
    // burst it is the sine, so I^2 + Q^2 is flat in the middle of the burst.
    Acquisition acq;
    acq.fs = 40e6; acq.f0 = 5e6; acq.c = 1540.0; acq.pitch = 0.3e-3;
    acq.elem_x = {0.0}; acq.angles = {0.0}; acq.t0 = {0.0};
    acq.allocate(1, 1, 512);
    for (std::size_t i = 0; i < 512; ++i)
        acq.channel(0, 0)[i] = static_cast<float>(std::cos(2.0 * std::numbers::pi * 5e6 * static_cast<double>(i) / 40e6));
    const Acquisition iq = with_quadrature(acq);
    ASSERT_EQ(iq.n_elem, 2u);
    EXPECT_TRUE(iq.iq_interleaved);
    EXPECT_DOUBLE_EQ(iq.elem_x[0], iq.elem_x[1]);
    for (std::size_t i = 128; i < 384; ++i) {
        const double s = std::sin(2.0 * std::numbers::pi * 5e6 * static_cast<double>(i) / 40e6);
        EXPECT_NEAR(iq.channel(0, 1)[i], s, 0.02) << i;
    }
}

namespace {
float pcf_of(const std::vector<double>& phases) {
    std::vector<float> s, w;
    for (double ph : phases) {
        s.push_back(static_cast<float>(std::cos(ph)));
        s.push_back(static_cast<float>(std::sin(ph)));
        w.push_back(1.0f);
        w.push_back(1.0f);
    }
    double das = 0.0;
    for (double ph : phases) das += std::cos(ph);
    const float out = make_combiner("das_pcf")->combine(PixelChannels{s, w, s.size()});
    return das != 0.0 ? static_cast<float>(out / das) : 0.0f;
}
} // namespace

TEST(Pcf, OneForEqualPhasesAlsoAcrossThePiWrap) {
    EXPECT_NEAR(pcf_of(std::vector<double>(32, 0.3)), 1.0f, 1e-5f);
    // Phases scattered tightly around +-pi: the plain standard deviation is ~pi, the auxiliary
    // phase (shifted by pi) sees the true small spread, so PCF stays close to 1.
    std::vector<double> wrap;
    for (int i = 0; i < 32; ++i) wrap.push_back((i % 2 ? 1.0 : -1.0) * (std::numbers::pi - 0.02));
    EXPECT_GT(pcf_of(wrap), 0.95f);
}

TEST(Pcf, ZeroForUniformlySpreadPhases) {
    // Phases uniform on (-pi, pi]: std = pi / sqrt(3) = sigma_0, so PCF = 0.
    std::vector<double> ph;
    for (int i = 0; i < 400; ++i) ph.push_back(-std::numbers::pi + (i + 0.5) * 2.0 * std::numbers::pi / 400.0);
    std::vector<float> s, w;
    for (double p : ph) { s.push_back(static_cast<float>(std::cos(p))); s.push_back(static_cast<float>(std::sin(p))); w.push_back(1.0f); w.push_back(1.0f); }
    EXPECT_NEAR(make_combiner("das_pcf")->combine(PixelChannels{s, w, s.size()}), 0.0f, 1e-3f);
}

// ---- Joint coherence factor (das_jcf) and the per-transmit path ----

namespace {
// Delayed I/Q matrix [m][2e], [2e+1] for the combiner, from complex samples z[m][e].
std::vector<float> interleave(const std::vector<std::vector<std::complex<double>>>& z) {
    std::vector<float> s;
    for (const auto& row : z)
        for (const auto& v : row) { s.push_back(static_cast<float>(v.real())); s.push_back(static_cast<float>(v.imag())); }
    return s;
}
} // namespace

TEST(Jcf, AlphaTwoIsTheProductOfTransmitAndReceiveCoherenceFactors) {
    // Khetan & Mertz eq. 4 with a = 2: w_mn = CF over transmits of column n x CF over elements
    // of row m. Check the combiner against that closed form on a random complex matrix.
    const std::size_t M = 5, N = 7;
    std::mt19937 rng(3);
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<std::vector<std::complex<double>>> z(M, std::vector<std::complex<double>>(N));
    for (auto& row : z)
        for (auto& v : row) v = {1.0 + 0.6 * g(rng), 0.6 * g(rng)};
    const std::vector<float> s = interleave(z), w(2 * N, 1.0f);
    std::complex<double> b = 0.0;
    for (std::size_t m = 0; m < M; ++m)
        for (std::size_t n = 0; n < N; ++n) {
            std::complex<double> r = 0.0, c = 0.0;
            double re = 0.0, ce = 0.0;
            for (std::size_t k = 0; k < N; ++k) { r += z[m][k]; re += std::norm(z[m][k]); }
            for (std::size_t k = 0; k < M; ++k) { c += z[k][n]; ce += std::norm(z[k][n]); }
            const double cf_rx = std::norm(r) / (N * re), cf_tx = std::norm(c) / (M * ce);
            EXPECT_LE(cf_rx * cf_tx, 1.0);
            b += cf_rx * cf_tx * z[m][n];
        }
    const float expect = static_cast<float>(std::abs(b) / (M * N));
    const float got = make_combiner("das_jcf")->combine_transmits(TransmitChannels{s.data(), w, M, 2 * N, 2 * N});
    EXPECT_NEAR(got, expect, 1e-5f * expect);
}

TEST(Jcf, OneForACoherentMatrixAndSmallForRandomPhases) {
    const std::size_t M = 9, N = 32;
    std::vector<std::vector<std::complex<double>>> z(M, std::vector<std::complex<double>>(N, std::polar(0.8, 0.4)));
    std::vector<float> s = interleave(z), w(2 * N, 1.0f);
    const auto jcf = make_combiner("das_jcf");
    EXPECT_NEAR(jcf->combine_transmits(TransmitChannels{s.data(), w, M, 2 * N, 2 * N}), 0.8f, 1e-5f);
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> ph(-std::numbers::pi, std::numbers::pi);
    for (auto& row : z)
        for (auto& v : row) v = std::polar(0.8, ph(rng));
    s = interleave(z);
    // |DAS| / MN of random phases is ~ 0.8 / sqrt(MN) = 0.047; the weights push it far lower.
    EXPECT_LT(jcf->combine_transmits(TransmitChannels{s.data(), w, M, 2 * N, 2 * N}), 0.005f);
}

namespace {
// Plain DAS written against the per-transmit interface: sum over transmits and elements of the
// in-phase samples. beamform_per_transmit() with it must equal the v0 engine with "das".
class PerTransmitDas final : public Combiner {
public:
    std::string name() const override { return "per_transmit_das"; }
    bool needs_quadrature() const override { return true; }
    bool needs_transmits() const override { return true; }
    float combine(const PixelChannels&) const override { return 0.0f; }
    float combine_transmits(const TransmitChannels& px) const override {
        double acc = 0.0;
        for (std::size_t m = 0; m < px.n_tx; ++m)
            for (std::size_t e = 0; e < px.n_elem; e += 2) acc += px.w[e] * px.at(m, e);
        return static_cast<float>(acc);
    }
};
} // namespace

TEST(Jcf, PerTransmitPathMatchesTheReferenceDelays) {
    const double x0 = 1e-3, z0 = 16e-3;
    const Acquisition acq = simulate(point_phantom({x0}, {z0}), small_probe(Mode::PlaneWave));
    const Grid g = local_grid(x0, z0, acq.wavelength());
    const Image a = beamform(acq, g, PerTransmitDas{});
    const Image b = beamform_reference(acq, g, *make_combiner("das"));
    float mx = 0.0f, diff = 0.0f;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        mx = std::max(mx, std::abs(b.data[i]));
        diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
    }
    ASSERT_GT(mx, 0.0f);
    EXPECT_LT(diff / mx, 1e-5f);
}

// The table path of beamform_per_transmit() (every kernel but V0Reference) must give the v0 loop's
// image. The grid spans enough depth that each column ends with a wider aperture than the next
// one starts with, which catches weights left over from the previous column; JCF is sensitive
// to that because one stray channel changes its row and column weights.
TEST(PerTransmit, TablesMatchTheV0Loop) {
    const double x0 = 1e-3, z0 = 16e-3;
    const Acquisition acq = simulate(point_phantom({x0}, {z0}), small_probe(Mode::PlaneWave));
    const Grid g = Grid::uniform(-2e-3, 4e-3, 4e-5, 12e-3, 20e-3, 2e-5);
    const auto comb = make_combiner("das_jcf");
    for (const double fnum : {1.5, 0.0}) {
        BeamformParams ref;
        ref.f_number = fnum;
        ref.kernel = Kernel::V0Reference;
        const Image b = beamform(acq, g, *comb, ref);
        // v1: tables per pixel; v2/v3: depth tiles (tile of 16 so that columns span several tiles).
        for (const Kernel k : {Kernel::V1Tables, Kernel::V2Tiled, Kernel::V3Simd}) {
            BeamformParams fast = ref;
            fast.kernel = k;
            fast.tile_z = 16;
            const Image a = beamform(acq, g, *comb, fast);
            float mx = 0.0f, diff = 0.0f;
            for (std::size_t i = 0; i < a.data.size(); ++i) {
                mx = std::max(mx, std::abs(b.data[i]));
                diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
            }
            ASSERT_GT(mx, 0.0f);
            EXPECT_LT(diff / mx, 1e-5f) << "f# " << fnum << ", kernel " << static_cast<int>(k);
        }
    }
}

// ---- Two-point resolution: physics of the Sparrow conditions (usbf sparrow --dphase, --z) ----

namespace {
// DAS lateral profile (envelope max over +-lambda in depth) of two targets at +-s/2, depth z0,
// the second shifted axially by dz.
double das_pair_dip(double s, double z0, double dz) {
    SimParams sp = small_probe(Mode::PlaneWave);
    sp.max_depth = z0 + 5e-3;
    const double lambda = sp.c / sp.f0;
    const Acquisition acq = simulate(point_phantom({-s / 2, s / 2}, {z0, z0 + dz}), sp);
    const Grid g = Grid::uniform(-s / 2 - 1.5e-3, s / 2 + 1.5e-3, lambda / 20, z0 - 1.5e-3, z0 + 1.5e-3, lambda / 16);
    const auto comb = make_combiner("das");
    const Image env = detect(beamform(acq, g, *comb), *comb);
    std::vector<double> p(g.nx(), 0.0);
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz)
            if (std::abs(g.z[iz] - z0) <= lambda) p[ix] = std::max(p[ix], static_cast<double>(env.at(ix, iz)));
    return pair_dip(p, g.x, s);
}
} // namespace

TEST(TwoPoint, AntiphaseTargetsAreSeparatedMoreEasilyThanInPhaseTargets) {
    // A lambda/4 axial offset is a 180 degree two-way phase shift: the two lobes cancel between
    // the targets, so the dip at the same separation is much deeper than for in-phase targets.
    const double lambda = SimParams{}.c / SimParams{}.f0, s = 0.6e-3, z0 = 18e-3;
    const double in_phase = das_pair_dip(s, z0, 0.0);
    const double anti = das_pair_dip(s, z0, lambda / 4);
    EXPECT_GT(anti, in_phase + 0.3) << "in phase " << in_phase << ", antiphase " << anti;
}

TEST(TwoPoint, DynamicFNumberKeepsTheSeparationIndependentOfDepth) {
    // The receive aperture grows with depth (z / 2f#), so the lateral PSF and the dip at a given
    // separation stay the same from 12 to 24 mm.
    const double s = 0.8e-3;
    EXPECT_NEAR(das_pair_dip(s, 12e-3, 0.0), das_pair_dip(s, 24e-3, 0.0), 0.08);
}

// ---- Near-field phase screen (SimParams::aberration_rms_s) ----

TEST(Aberration, ScreenHasTheRequestedRmsAndCorrelation) {
    SimParams p;
    p.aberration_rms_s = 40e-9;
    p.aberration_corr_m = 3e-3;  // about 10 elements
    const auto s = aberration_screen(p);
    ASSERT_EQ(s.size(), p.n_elem);
    double mean = 0, ss = 0, lag1 = 0;
    for (std::size_t i = 0; i < s.size(); ++i) {
        mean += s[i];
        ss += s[i] * s[i];
        if (i + 1 < s.size()) lag1 += s[i] * s[i + 1];
    }
    EXPECT_NEAR(mean / s.size(), 0.0, 1e-15);
    EXPECT_NEAR(std::sqrt(ss / s.size()), 40e-9, 1e-12);
    EXPECT_GT(lag1 / ss, 0.9);  // neighbouring elements see almost the same delay
    p.aberration_rms_s = 0;
    EXPECT_TRUE(aberration_screen(p).empty());
}

TEST(Aberration, ShiftsEachEchoByTheScreenOnBothPaths) {
    SimParams p = small_probe(Mode::PlaneWave);
    p.angles_deg = {0.0};
    const double z0 = 15e-3;
    const Acquisition clean = simulate(point_phantom({0.0}, {z0}), p);
    p.aberration_rms_s = 30e-9;
    const Acquisition ab = simulate(point_phantom({0.0}, {z0}), p);
    const auto screen = aberration_screen(p);
    // Transmit ray at 0 deg leaves the array at x = 0, between the two centre elements.
    const std::size_t mid = p.n_elem / 2;
    const double s_tx = 0.5 * (screen[mid - 1] + screen[mid]);
    for (std::size_t e : {std::size_t{5}, std::size_t{20}, std::size_t{40}, std::size_t{60}}) {
        // Cross-correlation peak with parabolic interpolation: delay of ab relative to clean.
        const float* a = clean.channel(0, e);
        const float* b = ab.channel(0, e);
        const long long n = static_cast<long long>(clean.n_samp), max_lag = 10;
        std::vector<double> xc;
        for (long long lag = -max_lag; lag <= max_lag; ++lag) {
            double acc = 0;
            for (long long i = 0; i < n; ++i)
                if (i + lag >= 0 && i + lag < n) acc += static_cast<double>(a[i]) * b[i + lag];
            xc.push_back(acc);
        }
        const auto k = static_cast<std::size_t>(std::max_element(xc.begin(), xc.end()) - xc.begin());
        ASSERT_GT(k, 0u);
        ASSERT_LT(k + 1, xc.size());
        const double d = 0.5 * (xc[k - 1] - xc[k + 1]) / (xc[k - 1] - 2 * xc[k] + xc[k + 1]);
        const double shift = (static_cast<double>(k) - max_lag + d) / p.fs;
        EXPECT_NEAR(shift, screen[e] + s_tx, 2e-9) << "element " << e;
    }
}

TEST(Aberration, DefocusesDas) {
    SimParams p = small_probe(Mode::PlaneWave);
    const double z0 = 16e-3;
    const Acquisition clean = simulate(point_phantom({0.0}, {z0}), p);
    p.aberration_rms_s = 50e-9;
    const Acquisition ab = simulate(point_phantom({0.0}, {z0}), p);
    const Grid g = local_grid(0.0, z0, clean.wavelength());
    const auto das = make_combiner("das");
    const Image e0 = detect(beamform(clean, g, *das), *das), e1 = detect(beamform(ab, g, *das), *das);
    const auto r0 = measure_psf(e0, g, 0.0, z0, 1e-3), r1 = measure_psf(e1, g, 0.0, z0, 1e-3);
    ASSERT_TRUE(r0.valid && r1.valid);
    EXPECT_LT(*std::max_element(e1.data.begin(), e1.data.end()), 0.9f * *std::max_element(e0.data.begin(), e0.data.end()));
    EXPECT_GT(r1.fwhm_lateral, r0.fwhm_lateral);
}
