#include "usbf/beamform.hpp"
#include "usbf/fixed_point.hpp"
#include "usbf/simulate.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

using namespace usbf;

namespace {

struct Case {
    Acquisition acq;
    Grid grid;
    BeamformParams bp;
    Case() {
        SimParams p;
        p.n_elem = 32;
        p.angles_deg = {-4.0, 0.0, 4.0};
        p.max_depth = 14e-3;
        acq = simulate(point_phantom({0.5e-3}, {10e-3}), p);
        const double l = acq.wavelength();
        grid = Grid::uniform(-1e-3, 2e-3, l / 3, 9e-3, 11e-3, l / 8);
    }
    std::vector<float> float_das() const { return beamform(acq, grid, *make_combiner("das"), bp).data; }
    std::vector<float> fixed_das(const fx::FixedConfig& c) const {
        const auto q = fx::quantize_rf(acq, c);
        const auto r = fx::beamform_das_fixed(acq, q, grid, bp, c);
        std::vector<float> out(r.out_q.size());
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(r.out_q[i] * r.to_float);
        return out;
    }
};

const Case& the_case() {
    static const Case c;
    return c;
}

} // namespace

TEST(FixedPoint, HighPrecisionMatchesFloat) {
    fx::FixedConfig c{16, 10, 15, 32};
    EXPECT_GT(fx::sqnr_db(the_case().float_das(), the_case().fixed_das(c)), 60.0);
}

TEST(FixedPoint, SqnrGrowsWithAdcBits) {
    const auto ref = the_case().float_das();
    double prev = -1e9;
    for (int bits : {6, 8, 10, 12}) {
        fx::FixedConfig c;
        c.rf_bits = bits;
        c.delay_frac_bits = 8;
        c.apod_bits = 12;
        const double s = fx::sqnr_db(ref, the_case().fixed_das(c));
        EXPECT_GT(s, prev + 3.0) << bits << " bits";
        prev = s;
    }
}

TEST(FixedPoint, IntegerDelaysCostAccuracy) {
    const auto ref = the_case().float_das();
    fx::FixedConfig coarse, fine;
    coarse.delay_frac_bits = 0;
    fine.delay_frac_bits = 4;
    EXPECT_GT(fx::sqnr_db(ref, the_case().fixed_das(fine)), fx::sqnr_db(ref, the_case().fixed_das(coarse)) + 6.0);
}

TEST(FixedPoint, DefaultConfigNeverSaturatesAndIsDeterministic) {
    const fx::FixedConfig c;
    const auto q = fx::quantize_rf(the_case().acq, c);
    const auto a = fx::beamform_das_fixed(the_case().acq, q, the_case().grid, the_case().bp, c);
    const auto b = fx::beamform_das_fixed(the_case().acq, q, the_case().grid, the_case().bp, c);
    EXPECT_EQ(a.saturations, 0u);
    EXPECT_EQ(a.out_q, b.out_q);
}

TEST(FixedPoint, QuantizationUsesFullScaleAndSaturates) {
    fx::FixedConfig c;
    c.rf_bits = 8;
    const auto q = fx::quantize_rf(the_case().acq, c);
    std::int16_t mx = 0, mn = 0;
    for (auto v : q.rf_q) { mx = std::max(mx, v); mn = std::min(mn, v); }
    EXPECT_EQ(std::max<int>(mx, -mn), 127);
    EXPECT_GE(mn, -128);
}

// An independent, deliberately naive re-implementation that only reads the exported text files,
// exactly as an RTL testbench would. It must reproduce expected_out.txt bit for bit.
TEST(FixedPoint, ExportedVectorsAreSelfConsistent) {
    const auto dir = (std::filesystem::temp_directory_path() / "usbf_vectors").string();
    const fx::FixedConfig c;
    const auto& k = the_case();
    fx::export_test_vectors(dir, k.acq, fx::quantize_rf(k.acq, c), k.grid, k.bp, c);

    auto read = [&](const std::string& f) {
        std::ifstream in(dir + "/" + f);
        std::vector<long long> v;
        for (long long x; in >> x;) v.push_back(x);
        return v;
    };
    const auto rf = read("rf_q.txt"), dl = read("delay_q.txt"), ap = read("apod_q.txt"), ex = read("expected_out.txt");
    const std::size_t nt = k.acq.n_tx, ne = k.acq.n_elem, ns = k.acq.n_samp, np = k.grid.nx() * k.grid.nz();
    ASSERT_EQ(rf.size(), nt * ne * ns);
    ASSERT_EQ(dl.size(), np * nt * ne);
    ASSERT_EQ(ex.size(), np);
    const int F = c.delay_frac_bits, shift = fx::output_shift(k.acq, c);
    for (std::size_t px = 0; px < np; ++px) {
        long long acc = 0;
        for (std::size_t j = 0; j < nt * ne; ++j) {
            const long long d = dl[px * nt * ne + j];
            if (d < 0) continue;
            const long long i0 = d >> F, fr = d & ((1 << F) - 1);
            const long long x0 = rf[j * ns + i0], x1 = rf[j * ns + i0 + 1];
            const long long s = x0 + (((x1 - x0) * fr + (1LL << (F - 1))) >> F);
            acc += s * ap[px * nt * ne + j];
        }
        long long out = shift > 0 ? (acc + (1LL << (shift - 1))) >> shift : acc;
        const long long hi = (1LL << (c.out_bits - 1)) - 1, lo = -(1LL << (c.out_bits - 1));
        out = std::min(std::max(out, lo), hi);
        ASSERT_EQ(out, ex[px]) << "pixel " << px;
    }
    std::filesystem::remove_all(dir);
}
