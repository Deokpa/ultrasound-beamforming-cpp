// Doppler: Kasai velocity accuracy, aliasing, clutter filtering, analytic signal.
#include "usbf/beamform.hpp"
#include "usbf/doppler.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

using namespace usbf;

namespace {

constexpr double kPrf = 5000.0;
constexpr std::size_t kFrames = 12;

SimParams probe() {
    SimParams p;
    p.n_elem = 64;
    p.angles_deg = {0.0};
    p.max_depth = 26e-3;
    return p;
}

// Speckle block [-3, 3] x [14, 22] mm moving with (vx, vz); optional static clutter around it.
struct Case {
    double vx = 0.0, vz = 0.0;
    double clutter_db = -1000.0; // static tissue amplitude re blood; very negative = none
};

std::vector<IqImage> acquire(const Case& c, const Grid& g, std::uint64_t seed = 3) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> ux(-4e-3, 4e-3), uz(12e-3, 24e-3);
    std::normal_distribution<double> amp(0.0, 1.0);
    std::vector<MovingScatterer> blood;
    std::vector<Scatterer> tissue;
    const double clutter = std::pow(10.0, c.clutter_db / 20.0);
    for (int i = 0; i < 8 * 12 * 10; ++i) { // 10 per mm^2
        const double x = ux(rng), z = uz(rng), a = amp(rng);
        blood.push_back({{x, z, a}, c.vx, c.vz});
        if (c.clutter_db > -100.0) tissue.push_back({ux(rng), uz(rng), clutter * amp(rng)});
    }
    const auto acqs = simulate_ensemble(tissue, blood, kFrames, kPrf, probe());
    std::vector<IqImage> frames;
    const auto das = make_combiner("das");
    for (const auto& a : acqs) frames.push_back(analytic(beamform(a, g, *das)));
    return frames;
}

double mean_velocity(const DopplerResult& d, const Grid& g) {
    double s = 0;
    int n = 0;
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz)
            if (std::abs(g.x[ix]) < 1.5e-3 && std::abs(g.z[iz] - 18e-3) < 2e-3) { s += d.velocity.at(ix, iz); ++n; }
    return s / n;
}

DopplerParams params(double f0, double dz, VelocityEstimator e = VelocityEstimator::Loupas) {
    DopplerParams p;
    p.estimator = e;
    p.dz = dz;
    p.prf = kPrf;
    p.f0 = f0;
    p.power_threshold_db = -200.0;
    return p;
}

Grid roi(double lambda) { return Grid::uniform(-2e-3, 2e-3, lambda / 2, 15e-3, 21e-3, lambda / 8); }

} // namespace

TEST(Doppler, AnalyticSignalMagnitudeIsTheEnvelope) {
    Image rf(2, 256);
    for (std::size_t i = 0; i < 256; ++i) {
        const double t = (static_cast<double>(i) - 128.0) / 20.0;
        rf.at(0, i) = static_cast<float>(std::exp(-t * t) * std::cos(0.8 * static_cast<double>(i)));
        rf.at(1, i) = rf.at(0, i);
    }
    const IqImage a = analytic(rf);
    const Image e = envelope(rf);
    for (std::size_t i = 0; i < a.data.size(); ++i) EXPECT_NEAR(std::abs(a.data[i]), e.data[i], 1e-5);
    // Positive-frequency convention: the phase advances with depth for a carrier at +0.8 rad/sample.
    EXPECT_GT(std::arg(a.data[129] * std::conj(a.data[128])), 0.0);
}

TEST(Doppler, WallFilterRemovesPolynomialsAndKeepsOscillations) {
    const std::size_t n = 10;
    std::vector<IqImage> f(n, IqImage(1, 2));
    for (std::size_t k = 0; k < n; ++k) {
        const double t = static_cast<double>(k);
        f[k].data[0] = {static_cast<float>(3.0 + 0.5 * t - 0.02 * t * t), 1.0f};      // degree-2 clutter
        f[k].data[1] = std::polar(1.0f, static_cast<float>(0.5 * std::numbers::pi * t)); // fs/4 "blood"
    }
    wall_filter(f, 2);
    double res = 0, kept = 0;
    for (const auto& im : f) { res += std::norm(im.data[0]); kept += std::norm(im.data[1]); }
    EXPECT_LT(res, 1e-8);
    EXPECT_GT(kept / n, 0.5);
}

TEST(Doppler, NyquistVelocity) {
    DopplerParams p = params(5.208e6, 1e-5);
    const IqImage z(1, 1);
    const auto d = color_flow({z, z}, p);
    EXPECT_NEAR(d.v_nyquist, 1540.0 * kPrf / (4.0 * 5.208e6), 1e-9); // 0.37 m/s
}

class FlowVelocity : public ::testing::TestWithParam<double> {};

TEST_P(FlowVelocity, LoupasWithin3PercentKasaiReadsLow) {
    const double v_toward = GetParam(); // + towards the probe
    const SimParams sp = probe();
    const Grid g = roi(sp.c / sp.f0);
    auto frames = acquire({0.0, -v_toward}, g);
    wall_filter(frames, 0);
    const double v_loupas = mean_velocity(color_flow(frames, params(sp.f0, g.dz())), g);
    const double v_kasai = mean_velocity(color_flow(frames, params(sp.f0, g.dz(), VelocityEstimator::Kasai)), g);
    EXPECT_NEAR(v_loupas, v_toward, 0.03 * std::abs(v_toward) + 0.002); // 3 % + 2 mm/s
    // Kasai with the nominal f0: the received mean frequency is lower, so |v| comes out ~5% low.
    EXPECT_LT(std::abs(v_kasai), std::abs(v_toward));
    EXPECT_NEAR(v_kasai, v_toward, 0.10 * std::abs(v_toward));
    EXPECT_GT(v_kasai * v_toward, 0.0);
}

INSTANTIATE_TEST_SUITE_P(Doppler, FlowVelocity, ::testing::Values(-0.25, -0.1, 0.05, 0.1, 0.25));

TEST(Doppler, VelocityAboveNyquistAliases) {
    const SimParams sp = probe();
    const Grid g = roi(sp.c / sp.f0);
    auto frames = acquire({0.0, -0.5}, g); // 0.5 m/s towards the probe, v_N = 0.37 m/s
    wall_filter(frames, 0);
    const auto d = color_flow(frames, params(sp.f0, g.dz()));
    EXPECT_NEAR(mean_velocity(d, g), 0.5 - 2.0 * d.v_nyquist, 0.05);
}

TEST(Doppler, LateralMotionGivesNoAxialVelocity) {
    const SimParams sp = probe();
    const Grid g = roi(sp.c / sp.f0);
    auto frames = acquire({0.2, 0.0}, g);
    wall_filter(frames, 0);
    EXPECT_NEAR(mean_velocity(color_flow(frames, params(sp.f0, g.dz())), g), 0.0, 0.02);
}

TEST(Doppler, WallFilterRecoversFlowUnder40dBClutter) {
    const SimParams sp = probe();
    const Grid g = roi(sp.c / sp.f0);
    const auto raw = acquire({0.0, -0.2, 40.0}, g);
    auto none = raw;
    const double v_none = mean_velocity(color_flow(none, params(sp.f0, g.dz())), g);
    auto filt = raw;
    wall_filter(filt, 2);
    const double v_filt = mean_velocity(color_flow(filt, params(sp.f0, g.dz())), g);
    EXPECT_LT(std::abs(v_none), 0.05) << "clutter should bias the unfiltered estimate towards 0";
    EXPECT_NEAR(v_filt, 0.2, 0.02);
}
