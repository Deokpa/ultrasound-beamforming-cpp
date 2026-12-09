#include "usbf/signal.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>

using namespace usbf;

TEST(Fft, RoundTrip) {
    std::vector<std::complex<double>> a(64);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = {std::sin(0.3 * i), std::cos(0.1 * i)};
    const auto orig = a;
    fft(a, false);
    fft(a, true);
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(std::abs(a[i] - orig[i]), 0.0, 1e-12);
}

TEST(Fft, RejectsNonPowerOfTwo) {
    std::vector<std::complex<double>> a(10);
    EXPECT_THROW(fft(a, false), std::invalid_argument);
}

TEST(Envelope, RecoversGaussianEnvelope) {
    // A Gaussian-modulated cosine: the envelope must be the Gaussian itself.
    Image rf(1, 512);
    const double sigma = 20.0, f = 0.1;
    for (std::size_t i = 0; i < rf.nz; ++i) {
        const double t = static_cast<double>(i) - 256.0;
        rf.at(0, i) = static_cast<float>(std::exp(-0.5 * t * t / (sigma * sigma)) * std::cos(2 * std::numbers::pi * f * t));
    }
    const Image env = envelope(rf);
    for (std::size_t i = 200; i < 312; ++i) {
        const double t = static_cast<double>(i) - 256.0;
        EXPECT_NEAR(env.at(0, i), std::exp(-0.5 * t * t / (sigma * sigma)), 0.02) << "i=" << i;
    }
}

TEST(LogCompress, ClipsToDynamicRange) {
    Image env(1, 3);
    env.data = {1.0f, 0.1f, 1e-6f};
    const Image db = log_compress(env, 60.0);
    EXPECT_NEAR(db.data[0], 0.0, 1e-6);
    EXPECT_NEAR(db.data[1], -20.0, 1e-4);
    EXPECT_NEAR(db.data[2], -60.0, 1e-6);
}

TEST(AxialBandpass, RemovesDc) {
    Image rf(1, 256);
    const double dz = 1.0, kc = 0.2;
    for (std::size_t i = 0; i < rf.nz; ++i)
        rf.at(0, i) = static_cast<float>(1.0 + std::cos(2 * std::numbers::pi * kc * static_cast<double>(i)));
    axial_bandpass(rf, dz, kc, 0.1);
    double mean = 0.0;
    for (std::size_t i = 64; i < 192; ++i) mean += rf.at(0, i);
    EXPECT_NEAR(mean / 128.0, 0.0, 0.02);
}
