// GPU DAS: the kernel's pixel function (emulated on the host) against the CPU DAS, the FP16 rounding,
// and, when a CUDA device is present, the device result against the emulation.
#include <gtest/gtest.h>

#include "usbf/beamform.hpp"
#include "usbf/gpu.hpp"
#include "usbf/simulate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

using namespace usbf;

namespace {

Acquisition point_data(Mode mode) {
    SimParams p;
    p.mode = mode;
    p.n_elem = 64;
    p.angles_deg = {-5.0, 0.0, 5.0};
    p.max_depth = 25e-3;
    p.snr_db = 30.0;  // speckle-free but with noise, so every pixel has signal to compare
    return simulate(point_phantom({1e-3}, {16e-3}), p);
}

Grid wide_grid(const Acquisition& acq) {
    const double lambda = acq.wavelength();
    return Grid::uniform(-6e-3, 6e-3, lambda / 4, 8e-3, 22e-3, lambda / 8);
}

// Largest |a - b| relative to max |b|, in dB.
double max_error_db(const Image& a, const Image& b) {
    float mx = 0.0f, diff = 0.0f;
    for (std::size_t i = 0; i < b.data.size(); ++i) {
        mx = std::max(mx, std::abs(b.data[i]));
        diff = std::max(diff, std::abs(a.data[i] - b.data[i]));
    }
    return 20.0 * std::log10(std::max(diff, 1e-30f) / mx);
}

} // namespace

TEST(Gpu, RoundToHalfMatchesIeeeBinary16) {
    EXPECT_EQ(round_to_half(1.0f), 1.0f);
    EXPECT_EQ(round_to_half(-2.5f), -2.5f);
    EXPECT_EQ(round_to_half(65504.0f), 65504.0f);                          // largest finite
    EXPECT_EQ(round_to_half(65519.0f), 65504.0f);
    EXPECT_TRUE(std::isinf(round_to_half(65520.0f)));                      // ties to even -> inf
    EXPECT_EQ(round_to_half(1.0f + std::ldexp(1.0f, -11)), 1.0f);          // tie, even mantissa
    EXPECT_EQ(round_to_half(1.0f + 3 * std::ldexp(1.0f, -11)), 1.0f + std::ldexp(1.0f, -9));  // tie, odd
    EXPECT_EQ(round_to_half(std::ldexp(1.0f, -24)), std::ldexp(1.0f, -24));  // smallest subnormal
    EXPECT_EQ(round_to_half(std::ldexp(1.0f, -25)), 0.0f);                  // tie -> even (0)
    EXPECT_EQ(round_to_half(std::ldexp(1.5f, -25)), std::ldexp(1.0f, -24));
    EXPECT_EQ(round_to_half(std::ldexp(3.0f, -24)), std::ldexp(3.0f, -24));  // subnormal, exact
    EXPECT_EQ(round_to_half(0.1f), 0.0999755859375f);                       // 0x2E66
}

// Single-precision delays against the CPU path's double precision: only rounding differences.
class GpuEmulation : public ::testing::TestWithParam<std::tuple<Mode, Apodization, double>> {};

TEST_P(GpuEmulation, MatchesTheCpuDas) {
    const auto [mode, apod, fnum] = GetParam();
    const Acquisition acq = point_data(mode);
    const Grid g = wide_grid(acq);
    BeamformParams p;
    p.apod = apod;
    p.f_number = fnum;
    const Image cpu = beamform(acq, g, *make_combiner("das"), p);
    const Image emu = beamform_das_gpu_emulated(acq, g, p);
    EXPECT_LT(max_error_db(emu, cpu), -70.0);
}

INSTANTIATE_TEST_SUITE_P(Gpu, GpuEmulation,
                         ::testing::Values(std::make_tuple(Mode::PlaneWave, Apodization::Hann, 1.5),
                                           std::make_tuple(Mode::PlaneWave, Apodization::Boxcar, 1.0),
                                           std::make_tuple(Mode::PlaneWave, Apodization::Tukey50, 0.0),
                                           std::make_tuple(Mode::Photoacoustic, Apodization::Hann, 1.5)));

// FP16 storage: 11 significant bits, so about -66 dB per sample; the sum over channels averages it.
TEST(Gpu, Fp16StorageCostsOnlyRounding) {
    const Acquisition acq = point_data(Mode::PlaneWave);
    const Grid g = wide_grid(acq);
    const Image cpu = beamform(acq, g, *make_combiner("das"));
    const double e32 = max_error_db(beamform_das_gpu_emulated(acq, g, {}, GpuStorage::FP32), cpu);
    const double e16 = max_error_db(beamform_das_gpu_emulated(acq, g, {}, GpuStorage::FP16), cpu);
    EXPECT_LT(e16, -55.0);
    EXPECT_GT(e16, e32);  // the rounding is visible: the emulation really stores FP16
}

TEST(Gpu, DeviceMatchesTheEmulation) {
    if (!gpu_available()) {
        EXPECT_THROW(beamform_das_gpu(point_data(Mode::PlaneWave), Grid::uniform(0, 1e-3, 1e-4, 1e-2, 2e-2, 1e-4)),
                     std::runtime_error);
        GTEST_SKIP() << gpu_device_name();
    }
    const Acquisition acq = point_data(Mode::PlaneWave);
    const Grid g = wide_grid(acq);
    for (GpuStorage st : {GpuStorage::FP32, GpuStorage::FP16}) {
        const GpuRun run = beamform_das_gpu(acq, g, {}, st, 2);
        ASSERT_EQ(run.kernel_ms.size(), 2u);
        // Device sqrtf/cosf/division may differ from the host's by an ulp.
        EXPECT_LT(max_error_db(run.rf, beamform_das_gpu_emulated(acq, g, {}, st)), -80.0);
    }
}
