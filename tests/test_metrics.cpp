#include "usbf/metrics.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

using namespace usbf;

TEST(ProfileWidth, GaussianFwhm) {
    const double sigma = 10.0;
    std::vector<double> v(201);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double t = static_cast<double>(i) - 100.0;
        v[i] = std::exp(-0.5 * t * t / (sigma * sigma));
    }
    const double expected = 2.0 * std::sqrt(2.0 * std::log(2.0)) * sigma; // 23.55
    EXPECT_NEAR(profile_width(v, 100, 1.0, 0.5), expected, 0.05);
}

TEST(ProfileWidth, OpenLobeReturnsZero) {
    std::vector<double> v(10, 1.0);
    EXPECT_EQ(profile_width(v, 5, 1.0, 0.5), 0.0);
}

TEST(MeasurePsf, Gaussian2D) {
    const Grid g = Grid::uniform(-5e-3, 5e-3, 0.05e-3, 10e-3, 20e-3, 0.025e-3);
    Image env(g.nx(), g.nz());
    const double sx = 0.3e-3, sz = 0.15e-3, x0 = 1e-3, z0 = 15e-3;
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz) {
            const double dx = g.x[ix] - x0, dz = g.z[iz] - z0;
            env.at(ix, iz) = static_cast<float>(std::exp(-0.5 * (dx * dx / (sx * sx) + dz * dz / (sz * sz))));
        }
    const auto r = measure_psf(env, g, x0, z0, 1e-3);
    ASSERT_TRUE(r.valid);
    EXPECT_NEAR(r.fwhm_lateral, 2.3548 * sx, 0.01e-3);
    EXPECT_NEAR(r.fwhm_axial, 2.3548 * sz, 0.01e-3);
    EXPECT_NEAR(r.peak_x, x0, 0.05e-3);
}

TEST(Contrast, CnrAndGcnr) {
    std::mt19937 rng(3);
    std::normal_distribution<double> a(0.0, 1.0), b(10.0, 1.0);
    std::vector<double> in, out;
    for (int i = 0; i < 20000; ++i) { in.push_back(a(rng)); out.push_back(b(rng)); }
    EXPECT_NEAR(cnr(in, out), 10.0 / std::sqrt(2.0), 0.1);
    EXPECT_GT(gcnr(in, out), 0.99);           // fully separable
    EXPECT_LT(gcnr(in, in), 0.01);            // identical distributions
}

TEST(Contrast, GcnrOfHighDynamicRangeAmplitudesIsNotABinningArtefact) {
    // Rayleigh speckle vs a region 30 dB lower. Raising both to the 6th power (a ~180 dB range,
    // like a strongly weighted coherence image) is monotonic, so the true gCNR does not change;
    // with linear bins nearly all samples would fall into the lowest bin.
    std::mt19937 rng(5);
    std::normal_distribution<double> n(0.0, 1.0);
    std::vector<double> in, out, in6, out6;
    for (int i = 0; i < 20000; ++i) {
        const double s = std::hypot(n(rng), n(rng)), c = 0.0316 * std::hypot(n(rng), n(rng));
        out.push_back(s); in.push_back(c);
        out6.push_back(std::pow(s, 6)); in6.push_back(std::pow(c, 6));
    }
    const double g = gcnr(in, out);
    EXPECT_GT(g, 0.9);
    EXPECT_NEAR(gcnr(in6, out6), g, 0.01);
}

TEST(Contrast, Sbr) {
    EXPECT_NEAR(sbr({4.0, 4.0}, {1.0, 3.0}), 4.0 / std::sqrt(2.0), 1e-12);
}

namespace {
// Two equal Gaussians (sigma) at +-d/2, sampled every 0.1 on [-40, 40].
std::vector<double> gauss_pair(double d, double sigma, std::vector<double>& x) {
    std::vector<double> v(801);
    x.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        x[i] = static_cast<double>(i) * 0.1 - 40.0;
        v[i] = std::exp(-0.5 * (x[i] - d / 2) * (x[i] - d / 2) / (sigma * sigma)) +
               std::exp(-0.5 * (x[i] + d / 2) * (x[i] + d / 2) / (sigma * sigma));
    }
    return v;
}
}  // namespace

TEST(PairDip, SparrowLimitOfTwoGaussiansIsTwoSigma) {
    // The sum of two equal Gaussians has a central dip only for d > 2 sigma.
    const double sigma = 10.0;
    std::vector<double> x;
    EXPECT_NEAR(pair_dip(gauss_pair(1.9 * sigma, sigma, x), x, 1.9 * sigma), 0.0, 1e-9);
    EXPECT_GT(pair_dip(gauss_pair(2.2 * sigma, sigma, x), x, 2.2 * sigma), 1e-3);
    EXPECT_GT(pair_dip(gauss_pair(4.0 * sigma, sigma, x), x, 4.0 * sigma), 0.5);
}

TEST(PairDip, RippleAwayFromTheTargetsDoesNotCount) {
    // One lobe plus a far side lobe: a dip exists in the profile, but not between +-s.
    std::vector<double> x(801), v(801);
    for (std::size_t i = 0; i < v.size(); ++i) {
        x[i] = static_cast<double>(i) * 0.1 - 40.0;
        v[i] = std::exp(-0.5 * x[i] * x[i] / 25.0) + 0.5 * std::exp(-0.5 * (x[i] - 25.0) * (x[i] - 25.0) / 4.0);
    }
    EXPECT_NEAR(pair_dip(v, x, 4.0), 0.0, 1e-12);
}

TEST(LobeDip, SingleLobeIsZeroAndTwinPeakIsNot) {
    std::vector<double> x;
    const auto one = gauss_pair(0.0, 10.0, x);
    EXPECT_NEAR(lobe_dip(one, 400), 0.0, 1e-12);
    const auto twin = gauss_pair(25.0, 10.0, x);  // twin peak, dip ~ 8 % inside the -6 dB lobe
    const auto pk = static_cast<std::size_t>(std::max_element(twin.begin(), twin.end()) - twin.begin());
    EXPECT_GT(lobe_dip(twin, pk), 0.05);
}
