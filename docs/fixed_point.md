# Fixed-point DAS: golden reference for an FPGA beamformer

`usbf::fx::beamform_das_fixed()` (`src/fixed_point.cpp`) is a **bit-accurate** model of a DAS
receive beamformer. Every step uses integers of a declared width with defined rounding and
saturation, so an RTL implementation that follows this page must reproduce its output bit for
bit. The floating-point `beamform()` is the ideal reference; the difference between the two is
the price of the chosen bit widths.

## Data path

```
ADC sample      rf_q      int(rf_bits)            round-to-nearest, saturate, full scale = max|rf|
delay word      delay_q   uint, Q(.F)             F = delay_frac_bits; i0 = d >> F, frac = d & (2^F-1)
interpolation   s         int(rf_bits+1)          s = x0 + ((x1-x0)*frac + 2^(F-1)) >> F
apodization     w         uint(apod_bits)         Hann weight * (2^apod_bits - 1), 0 outside aperture
accumulate      acc       int64                   acc += s * w over transmits x elements
output          y         int(out_bits)           y = sat((acc + 2^(k-1)) >> k), k = out_shift
```

* `out_shift k` = worst-case accumulator growth − `out_bits`, growth =
  (rf_bits − 1) + apod_bits + ⌈log2(n_tx · n_elem)⌉ + 1, so the output cannot saturate.
* Right shifts are arithmetic and round half up (add half an LSB, then floor), the cheapest
  rounding in RTL.
* The delay generator is modelled at its output: the exact time of flight
  (`time_of_flight()`, plane wave or photoacoustic) rounded to `F` fractional sample bits. An
  RTL delay generator (incremental or table based) is verified separately against `delay_q`.

## Bit-width study (Field II point phantom, 128 elements, 11 plane waves, fs = 50 MHz)

`usbf fixedpoint --in data/fieldii_points.h5` beamforms the full image with each configuration.
SQNR is measured on the beamformed RF against the float DAS; "max env. error" is the largest
envelope error relative to the image peak, i.e. how deep in a log display the error first shows.

| ADC bits | delay frac bits | apod bits | out bits | SQNR [dB] | max env. error [dB re peak] | lateral FWHM [mm] (float 0.860088) | saturations |
|---|---|---|---|---|---|---|---|
| 8 | 4 | 8 | 24 | 36.8 | -48.2 | 0.860 | 0 |
| 10 | 4 | 8 | 24 | 43.6 | -61.4 | 0.860 | 0 |
| 12 | 4 | 8 | 24 | 49.2 | -63.3 | 0.860 | 0 |
| 14 | 4 | 8 | 24 | 50.5 | -62.6 | 0.860 | 0 |
| 16 | 4 | 8 | 24 | 50.6 | -62.6 | 0.860 | 0 |
| 14 | 0 | 8 | 24 | 26.4 | -33.8 | 0.860 | 0 |
| 14 | 1 | 8 | 24 | 32.6 | -37.7 | 0.861 | 0 |
| 14 | 2 | 8 | 24 | 38.7 | -45.2 | 0.858 | 0 |
| 14 | 3 | 8 | 24 | 44.7 | -53.0 | 0.861 | 0 |
| 14 | 6 | 8 | 24 | 60.6 | -64.0 | 0.860 | 0 |
| 14 | 4 | 4 | 24 | 41.4 | -45.8 | 0.862 | 0 |
| 14 | 4 | 6 | 24 | 48.8 | -55.0 | 0.860 | 0 |
| 14 | 4 | 10 | 24 | 50.6 | -63.2 | 0.860 | 0 |
| 14 | 4 | 8 | 16 | 46.4 | -62.7 | 0.860 | 0 |
| 14 | 4 | 8 | 20 | 50.5 | -62.6 | 0.860 | 0 |
| 12 | 6 | 8 | 20 | 57.5 | -64.4 | 0.860 | 0 |

### What the numbers say

* **Delay resolution, not ADC width, limits accuracy.** Each fractional delay bit adds ≈ 6 dB
  of SQNR (26 → 61 dB from 0 to 6 bits), because the interpolation error of a delay quantized to
  1/2^F sample falls by half per bit. With F = 4 the SQNR saturates at ≈ 50 dB whatever the ADC.
* **ADC bits beyond 12 buy nothing here**: 12 → 16 bits moves the SQNR by 1.4 dB, because
  coherent summation of 1408 samples averages the ADC quantization noise (≈ +31 dB array gain).
* **Integer delays (F = 0) are not acceptable**: the envelope error reaches −34 dB, visible in a
  60 dB display, even though the lateral FWHM is unchanged. FWHM alone would hide the problem.
* **8-bit apodization is enough**; 4 bits shows errors at −46 dB.
* No configuration saturated, as guaranteed by the output-shift rule.

**Recommended FPGA configuration:** 12-bit ADC, 6 fractional delay bits, 8-bit apodization,
20-bit output → 57.5 dB SQNR, envelope error below −64 dB, i.e. invisible in a 60 dB display,
with narrower multipliers (13 × 8 bit) than a 14-bit design.

## Test vectors for an RTL testbench

```bash
./build/usbf export-vectors --out testvectors
```

writes a small synthetic case (32 elements, 3 plane waves, 21 × 28 pixels) as plain text, one
integer per line: `rf_q.txt` (order tx, element, sample), `delay_q.txt` and `apod_q.txt` (order
pixel x, pixel z, tx, element), `expected_out.txt` (order x, z) and `config.json`. The unit test
`FixedPoint.ExportedVectorsAreSelfConsistent` re-implements the data path naively from these
files alone and must match `expected_out.txt` exactly, as a testbench would. CI uploads the
vectors as the `fpga-test-vectors` artifact.
