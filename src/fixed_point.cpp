#include "usbf/fixed_point.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <stdexcept>

namespace usbf::fx {
namespace {

std::int64_t saturate(std::int64_t v, int bits) {
    const std::int64_t hi = (std::int64_t{1} << (bits - 1)) - 1;
    const std::int64_t lo = -(std::int64_t{1} << (bits - 1));
    return std::clamp(v, lo, hi);
}

// Arithmetic right shift with round-half-up (add half an LSB, then floor), as in RTL.
std::int64_t round_shift(std::int64_t v, int shift) {
    if (shift <= 0) return v;
    return (v + (std::int64_t{1} << (shift - 1))) >> shift;
}

void check(const FixedConfig& c) {
    if (c.rf_bits < 2 || c.rf_bits > 16) throw std::invalid_argument("rf_bits must be in [2, 16]");
    if (c.apod_bits < 1 || c.apod_bits > 16) throw std::invalid_argument("apod_bits must be in [1, 16]");
    if (c.delay_frac_bits < 0 || c.delay_frac_bits > 12) throw std::invalid_argument("delay_frac_bits in [0, 12]");
    if (c.out_bits < 8 || c.out_bits > 32) throw std::invalid_argument("out_bits must be in [8, 32]");
}

float hann(double u) {
    const double v = std::cos(0.5 * std::numbers::pi * u);
    return static_cast<float>(v * v);
}

} // namespace

QuantizedRf quantize_rf(const Acquisition& acq, const FixedConfig& cfg) {
    check(cfg);
    QuantizedRf q;
    float mx = 0.0f;
    for (float v : acq.rf) mx = std::max(mx, std::abs(v));
    const double full = static_cast<double>((1 << (cfg.rf_bits - 1)) - 1);
    q.rf_scale = mx > 0 ? full / mx : 1.0;
    q.rf_q.resize(acq.rf.size());
    for (std::size_t i = 0; i < acq.rf.size(); ++i)
        q.rf_q[i] = static_cast<std::int16_t>(
            saturate(std::llround(static_cast<double>(acq.rf[i]) * q.rf_scale), cfg.rf_bits));
    return q;
}

void delay_words(const Acquisition& acq, double x, double z, const BeamformParams& p, const FixedConfig& cfg,
                 std::vector<DelayWord>& out) {
    const double c = p.c > 0 ? p.c : acq.c;
    const double pitch = acq.pitch > 0 ? acq.pitch : acq.elem_x[1] - acq.elem_x[0];
    const double half_a = p.f_number > 0 ? std::max(z / (2.0 * p.f_number), pitch) : 1e9;
    const double one = static_cast<double>(1 << cfg.delay_frac_bits);
    const double wmax = static_cast<double>((1 << cfg.apod_bits) - 1);
    out.resize(acq.n_tx * acq.n_elem);
    for (std::size_t e = 0; e < acq.n_elem; ++e) {
        const double u = (acq.elem_x[e] - x) / half_a;
        std::uint16_t w = 0;
        if (std::abs(u) <= 1.0) {
            const double wf = p.apod == Apodization::Boxcar ? 1.0 : hann(u);
            w = static_cast<std::uint16_t>(std::lround(wf * wmax));
        }
        for (std::size_t tx = 0; tx < acq.n_tx; ++tx) {
            const double samples = (time_of_flight(acq, tx, x, z, acq.elem_x[e], c) - acq.t0[tx]) * acq.fs;
            const auto d = static_cast<std::int32_t>(std::lround(samples * one));
            const bool valid = w > 0 && d >= 0 && (d >> cfg.delay_frac_bits) + 1 < static_cast<std::int32_t>(acq.n_samp);
            out[tx * acq.n_elem + e] = DelayWord{valid ? d : -1, valid ? w : std::uint16_t{0}};
        }
    }
}

int output_shift(const Acquisition& acq, const FixedConfig& cfg) {
    const auto terms = static_cast<double>(acq.n_tx * acq.n_elem);
    const int growth = (cfg.rf_bits - 1) + cfg.apod_bits + static_cast<int>(std::ceil(std::log2(terms))) + 1;
    return std::max(0, growth - cfg.out_bits);
}

FixedResult beamform_das_fixed(const Acquisition& acq, const QuantizedRf& rf, const Grid& grid,
                               const BeamformParams& p, const FixedConfig& cfg) {
    check(cfg);
    acq.validate();
    if (p.apod != Apodization::Boxcar && p.apod != Apodization::Hann)
        throw std::invalid_argument("fixed-point DAS supports Boxcar and Hann apodization");
    FixedResult res;
    res.out_shift = output_shift(acq, cfg);
    res.to_float = std::ldexp(1.0, res.out_shift) / (rf.rf_scale * static_cast<double>((1 << cfg.apod_bits) - 1));
    res.out_q.assign(grid.nx() * grid.nz(), 0);

    const int F = cfg.delay_frac_bits;
    const std::int32_t mask = (1 << F) - 1;
    const auto nx = static_cast<long long>(grid.nx());
    std::size_t sat_total = 0;
#pragma omp parallel reduction(+ : sat_total)
    {
        std::vector<DelayWord> words;
#pragma omp for schedule(dynamic, 4)
        for (long long ix = 0; ix < nx; ++ix) {
            for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                delay_words(acq, grid.x[static_cast<std::size_t>(ix)], grid.z[iz], p, cfg, words);
                std::int64_t acc = 0;
                for (std::size_t tx = 0; tx < acq.n_tx; ++tx) {
                    for (std::size_t e = 0; e < acq.n_elem; ++e) {
                        const DelayWord& dw = words[tx * acq.n_elem + e];
                        if (dw.delay_q < 0) continue;
                        const std::int16_t* ch = rf.rf_q.data() + (tx * acq.n_elem + e) * acq.n_samp;
                        const auto i0 = static_cast<std::size_t>(dw.delay_q >> F);
                        const std::int32_t frac = dw.delay_q & mask;
                        const std::int32_t x0 = ch[i0], x1 = ch[i0 + 1];
                        // Linear interpolation in integer arithmetic: rf_bits + 1 bit wide result.
                        const auto s = static_cast<std::int32_t>(
                            x0 + round_shift(static_cast<std::int64_t>(x1 - x0) * frac, F));
                        acc += static_cast<std::int64_t>(s) * dw.apod_q;
                    }
                }
                const std::int64_t shifted = round_shift(acc, res.out_shift);
                const std::int64_t sat = saturate(shifted, cfg.out_bits);
                if (sat != shifted) ++sat_total;
                res.out_q[static_cast<std::size_t>(ix) * grid.nz() + iz] = static_cast<std::int32_t>(sat);
            }
        }
    }
    res.saturations = sat_total;
    return res;
}

double sqnr_db(const std::vector<float>& ref, const std::vector<float>& test) {
    if (ref.size() != test.size()) throw std::invalid_argument("sqnr_db: size mismatch");
    double ps = 0.0, pn = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        ps += static_cast<double>(ref[i]) * ref[i];
        const double d = static_cast<double>(ref[i]) - test[i];
        pn += d * d;
    }
    return pn > 0 ? 10.0 * std::log10(ps / pn) : INFINITY;
}

void export_test_vectors(const std::string& dir, const Acquisition& acq, const QuantizedRf& rf, const Grid& grid,
                         const BeamformParams& p, const FixedConfig& cfg) {
    namespace fs = std::filesystem;
    fs::create_directories(dir);
    const FixedResult res = beamform_das_fixed(acq, rf, grid, p, cfg);

    std::ofstream cfg_out(fs::path(dir) / "config.json");
    cfg_out << "{\n  \"n_tx\": " << acq.n_tx << ",\n  \"n_elem\": " << acq.n_elem << ",\n  \"n_samp\": " << acq.n_samp
            << ",\n  \"nx\": " << grid.nx() << ",\n  \"nz\": " << grid.nz() << ",\n  \"rf_bits\": " << cfg.rf_bits
            << ",\n  \"delay_frac_bits\": " << cfg.delay_frac_bits << ",\n  \"apod_bits\": " << cfg.apod_bits
            << ",\n  \"out_bits\": " << cfg.out_bits << ",\n  \"out_shift\": " << res.out_shift
            << ",\n  \"order\": {\"rf_q\": \"tx, elem, sample\", \"delay_q/apod_q\": \"ix, iz, tx, elem\","
               " \"expected_out\": \"ix, iz\"}\n}\n";

    std::ofstream rf_out(fs::path(dir) / "rf_q.txt");
    for (auto v : rf.rf_q) rf_out << v << '\n';

    std::ofstream d_out(fs::path(dir) / "delay_q.txt"), a_out(fs::path(dir) / "apod_q.txt");
    std::vector<DelayWord> words;
    for (std::size_t ix = 0; ix < grid.nx(); ++ix)
        for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
            delay_words(acq, grid.x[ix], grid.z[iz], p, cfg, words);
            for (const auto& w : words) {
                d_out << w.delay_q << '\n';
                a_out << w.apod_q << '\n';
            }
        }

    std::ofstream e_out(fs::path(dir) / "expected_out.txt");
    for (auto v : res.out_q) e_out << v << '\n';
}

} // namespace usbf::fx
