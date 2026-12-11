#include "usbf/linalg.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <random>

using namespace usbf;

namespace {
std::vector<double> random_symmetric(std::size_t n, std::uint64_t seed, double spd_shift = 0.0) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd;
    std::vector<double> b(n * n), a(n * n, 0.0);
    for (auto& v : b) v = nd(rng);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
            for (std::size_t k = 0; k < n; ++k) a[i * n + j] += b[i * n + k] * b[j * n + k] / static_cast<double>(n);
            if (spd_shift == 0.0) a[i * n + j] = 0.5 * (b[i * n + j] + b[j * n + i]);
        }
    for (std::size_t i = 0; i < n; ++i) a[i * n + i] += spd_shift;
    return a;
}
} // namespace

TEST(Linalg, CholeskySolvesSpdSystems) {
    for (std::size_t n : {1u, 2u, 7u, 40u}) {
        const auto a0 = random_symmetric(n, n, 0.1);
        std::vector<double> x(n), b(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) x[i] = std::sin(static_cast<double>(i) + 1.0);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) b[i] += a0[i * n + j] * x[j];
        auto a = a0;
        ASSERT_TRUE(la::cholesky_solve(a, n, b));
        for (std::size_t i = 0; i < n; ++i) EXPECT_NEAR(b[i], x[i], 1e-8) << n;
    }
    std::vector<double> neg = {1.0, 2.0, 2.0, 1.0}, b = {1.0, 1.0};
    EXPECT_FALSE(la::cholesky_solve(neg, 2, b));
}

TEST(Linalg, SymmetricEigenReconstructsAndIsOrthonormal) {
    for (std::size_t n : {1u, 2u, 3u, 10u, 33u, 64u}) {
        const auto a0 = random_symmetric(n, 100 + n);
        auto v = a0;
        std::vector<double> lam;
        la::symmetric_eigen(v, n, lam);
        double err = 0.0, orth = 0.0, scale = 0.0;
        for (double x : a0) scale = std::max(scale, std::abs(x));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                double r = 0.0, o = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    r += v[i * n + k] * lam[k] * v[j * n + k];
                    o += v[k * n + i] * v[k * n + j];
                }
                err = std::max(err, std::abs(r - a0[i * n + j]));
                orth = std::max(orth, std::abs(o - (i == j ? 1.0 : 0.0)));
            }
        EXPECT_LT(err, 1e-10 * std::max(1.0, scale) * static_cast<double>(n)) << n;
        EXPECT_LT(orth, 1e-10 * static_cast<double>(n)) << n;
        for (std::size_t k = 1; k < n; ++k) EXPECT_GE(lam[k - 1], lam[k]);
    }
}

TEST(Linalg, RankOneMatrixHasOneNonzeroEigenvalue) {
    const std::size_t n = 16;
    std::vector<double> a(n * n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) a[i * n + j] = 1.0; // 1 1^T: lambda = n, rest 0
    std::vector<double> lam;
    la::symmetric_eigen(a, n, lam);
    EXPECT_NEAR(lam[0], 16.0, 1e-10);
    for (std::size_t k = 1; k < n; ++k) EXPECT_NEAR(lam[k], 0.0, 1e-10);
    for (std::size_t i = 0; i < n; ++i) EXPECT_NEAR(std::abs(a[i * n]), 0.25, 1e-10);
}
