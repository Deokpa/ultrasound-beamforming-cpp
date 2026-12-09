#include "usbf/metrics.hpp"

#include <gtest/gtest.h>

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

TEST(Contrast, Sbr) {
    EXPECT_NEAR(sbr({4.0, 4.0}, {1.0, 3.0}), 4.0 / std::sqrt(2.0), 1e-12);
}
