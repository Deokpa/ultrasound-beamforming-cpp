// B-mode chain: TGC vs simulated attenuation, log compression, gray mapping, scan conversion.
#include "usbf/beamform.hpp"
#include "usbf/bmode.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>

using namespace usbf;

namespace {

// Peak of the envelope within +-1 mm of (x0, z0).
float local_peak(const Image& env, const Grid& g, double x0, double z0) {
    float pk = 0.0f;
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz)
            if (std::abs(g.x[ix] - x0) < 1e-3 && std::abs(g.z[iz] - z0) < 1e-3) pk = std::max(pk, env.at(ix, iz));
    return pk;
}

} // namespace

TEST(Tgc, GainIsLinearInDepthAndFrequency) {
    Tgc t;
    t.alpha_db_cm_mhz = 0.5;
    // 0.5 dB/cm/MHz * 5 MHz * (2 * 3 cm) = 15 dB
    EXPECT_NEAR(t.gain_db(0.03, 5e6, true), 15.0, 1e-9);
    EXPECT_NEAR(t.gain_db(0.03, 5e6, false), 7.5, 1e-9);
    EXPECT_NEAR(t.gain_db(0.0, 5e6, true), 0.0, 1e-12);
}

TEST(Tgc, CurveIsInterpolatedAndHeldAtTheEnds) {
    Tgc t;
    t.curve = {{0.01, 0.0}, {0.03, 20.0}};
    EXPECT_NEAR(t.gain_db(0.000, 5e6, true), 0.0, 1e-12);
    EXPECT_NEAR(t.gain_db(0.020, 5e6, true), 10.0, 1e-9);
    EXPECT_NEAR(t.gain_db(0.025, 5e6, true), 15.0, 1e-9);
    EXPECT_NEAR(t.gain_db(0.050, 5e6, true), 20.0, 1e-12);
}

TEST(Tgc, CompensatesSimulatedAttenuation) {
    // Two identical points at 10 and 35 mm. The deep/shallow amplitude ratio also depends on the
    // aperture growth and directivity, so compare it against the same phantom without attenuation:
    // with 0.5 dB/cm/MHz the deep point loses ~13 dB more; TGC with the same alpha removes that.
    SimParams sp;
    sp.n_elem = 64;
    sp.angles_deg = {0.0};
    sp.max_depth = 40e-3;
    const double z1 = 10e-3, z2 = 35e-3;
    const auto phantom = point_phantom({0.0, 0.0}, {z1, z2});
    const Acquisition ref = simulate(phantom, sp);
    sp.attenuation_db_cm_mhz = 0.5;
    const Acquisition att = simulate(phantom, sp);
    const double lam = ref.wavelength();
    const Grid g = Grid::uniform(-2e-3, 2e-3, lam / 3, 5e-3, 38e-3, lam / 16);
    const auto das = make_combiner("das");

    auto deep_vs_shallow_db = [&](Image rf) {
        const Image env = envelope(rf);
        return 20.0 * std::log10(local_peak(env, g, 0.0, z2) / local_peak(env, g, 0.0, z1));
    };
    const double ref_db = deep_vs_shallow_db(beamform(ref, g, *das));
    Image rf = beamform(att, g, *das);
    const double raw_db = deep_vs_shallow_db(rf) - ref_db;

    Tgc tgc;
    tgc.alpha_db_cm_mhz = sp.attenuation_db_cm_mhz;
    apply_tgc(rf, g, tgc, att.f0, true);
    const double tgc_db = deep_vs_shallow_db(rf) - ref_db;

    const double expected_loss = 0.5 * (att.f0 * 1e-6) * 2.0 * (z2 - z1) * 100.0; // ~13 dB
    EXPECT_NEAR(raw_db, -expected_loss, 1.5);
    EXPECT_NEAR(tgc_db, 0.0, 1.0) << "uncompensated " << raw_db << " dB";
}

TEST(BMode, LogCompressionNormalisesAppliesGainAndClips) {
    Image env(1, 4);
    env.data = {1.0f, 0.1f, 1e-4f, 0.0f};
    BModeParams p;
    p.dynamic_range_db = 60.0;
    const Image db = log_compress(env, p);
    EXPECT_NEAR(db.data[0], 0.0, 1e-5);
    EXPECT_NEAR(db.data[1], -20.0, 1e-4);
    EXPECT_NEAR(db.data[2], -60.0, 1e-4); // -80 dB clipped
    EXPECT_NEAR(db.data[3], -60.0, 1e-4); // zero is finite and clipped
    p.gain_db = 10.0;
    const Image db2 = log_compress(env, p);
    EXPECT_NEAR(db2.data[0], 0.0, 1e-5);  // saturates at 0 dB
    EXPECT_NEAR(db2.data[1], -10.0, 1e-4);
}

TEST(BMode, GrayMappingSpansFullRange) {
    Image db(1, 3);
    db.data = {0.0f, -30.0f, -60.0f};
    const auto g = to_gray8(db, 60.0);
    EXPECT_EQ(g[0], 255);
    EXPECT_EQ(g[1], 128);
    EXPECT_EQ(g[2], 0);
}

TEST(ScanConversion, ProducesSquarePixelsAndPreservesARamp) {
    // 0.1 mm lateral x 0.025 mm axial grid -> 0.05 mm square pixels.
    const Grid g = Grid::uniform(-2e-3, 2e-3, 0.1e-3, 10e-3, 14e-3, 0.025e-3);
    std::vector<std::uint8_t> gray(g.nx() * g.nz());
    for (std::size_t ix = 0; ix < g.nx(); ++ix)
        for (std::size_t iz = 0; iz < g.nz(); ++iz)
            gray[ix * g.nz() + iz] = static_cast<std::uint8_t>(std::lround(200.0 * ix / (g.nx() - 1)));
    const LinearScanConverter sc(0.05e-3);
    const DisplayImage d = sc.convert(gray, g);
    EXPECT_EQ(d.width, 81u);
    EXPECT_EQ(d.height, 81u);
    EXPECT_DOUBLE_EQ(d.x0, g.x.front());
    for (std::size_t r : {0u, 40u, 80u}) {
        EXPECT_NEAR(d.data[r * d.width + 0], 0, 1);
        EXPECT_NEAR(d.data[r * d.width + 40], 100, 1);
        EXPECT_NEAR(d.data[r * d.width + 80], 200, 1);
    }
}

TEST(ScanConversion, WritesAValidPgm) {
    DisplayImage d;
    d.width = 3;
    d.height = 2;
    d.data = {0, 1, 2, 3, 4, 5};
    const std::string path = ::testing::TempDir() + "usbf_test.pgm";
    write_pgm(path, d);
    std::ifstream f(path, std::ios::binary);
    std::string magic;
    std::size_t w = 0, h = 0, mx = 0;
    f >> magic >> w >> h >> mx;
    f.get();
    std::vector<char> px(6);
    f.read(px.data(), 6);
    EXPECT_EQ(magic, "P5");
    EXPECT_EQ(w, 3u);
    EXPECT_EQ(h, 2u);
    EXPECT_EQ(mx, 255u);
    EXPECT_EQ(px[5], 5);
    std::remove(path.c_str());
}
