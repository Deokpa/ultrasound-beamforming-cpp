// Bit-accurate fixed-point DAS: the golden reference model for an FPGA implementation.
//
// Every arithmetic step uses integers with explicit widths, rounding and saturation, so an RTL
// design that follows docs/fixed_point.md must reproduce the output of beamform_das_fixed() bit
// for bit. The floating-point beamformer (beamform.hpp) is the "ideal" reference; the error of
// this model against it is what the bit widths cost.
#pragma once

#include "usbf/beamform.hpp"
#include "usbf/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace usbf::fx {

struct FixedConfig {
    int rf_bits = 14;          // signed ADC sample width (two's complement)
    int delay_frac_bits = 4;   // fractional bits of the delay in samples (1/16 sample)
    int apod_bits = 8;         // unsigned apodization weight width, Q0.apod_bits
    int out_bits = 24;         // signed beamformer output width
};

// Quantized channel data: rf_q[(tx * n_elem + e) * n_samp + k], plus the scale rf = rf_q / rf_scale.
struct QuantizedRf {
    std::vector<std::int16_t> rf_q;
    double rf_scale = 1.0;
};

// Quantize RF to cfg.rf_bits with round-to-nearest and saturation; full scale = max |rf|.
QuantizedRf quantize_rf(const Acquisition& acq, const FixedConfig& cfg);

// Per-pixel delay / weight description, as an FPGA delay generator would produce it.
struct DelayWord {
    std::int32_t delay_q;  // delay in samples, Q(.delay_frac_bits); < 0 means "no sample"
    std::uint16_t apod_q;  // weight, Q0.apod_bits; 0 = element outside the aperture
};

// Delay/apodization words for one pixel, ordered [tx][elem].
void delay_words(const Acquisition& acq, double x, double z, const BeamformParams& p, const FixedConfig& cfg,
                 std::vector<DelayWord>& out);

struct FixedResult {
    std::vector<std::int32_t> out_q;  // [ix * nz + iz], out_bits wide
    int out_shift = 0;                // accumulator right shift applied before saturation
    double to_float = 1.0;            // multiply out_q by this to compare with the float DAS
    std::size_t saturations = 0;      // number of saturated outputs (should be 0)
};

// The fixed-point DAS. Interpolation: s = x0 + round((x1 - x0) * frac / 2^F).
// Accumulation: acc += s * w over all transmits and elements in int64 (no overflow possible for
// <= 16-bit operands and < 2^31 terms). Output: round-half-up >> out_shift, then saturation.
FixedResult beamform_das_fixed(const Acquisition& acq, const QuantizedRf& rf, const Grid& grid,
                               const BeamformParams& p, const FixedConfig& cfg);

// Accumulator right shift that maps the worst-case accumulator growth onto out_bits.
int output_shift(const Acquisition& acq, const FixedConfig& cfg);

// Signal-to-quantization-noise ratio [dB] of `test` against `ref` (same size).
double sqnr_db(const std::vector<float>& ref, const std::vector<float>& test);

// Write FPGA test vectors (plain text, one integer per line) for a small grid into `dir`:
// config.json, rf_q.txt, delay_q.txt, apod_q.txt, expected_out.txt.
void export_test_vectors(const std::string& dir, const Acquisition& acq, const QuantizedRf& rf, const Grid& grid,
                         const BeamformParams& p, const FixedConfig& cfg);

} // namespace usbf::fx
