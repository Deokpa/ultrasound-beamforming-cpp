# Ultrasound Beamforming Library (C++)

[![CI](https://github.com/Deokpa/ultrasound-beamforming-cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/Deokpa/ultrasound-beamforming-cpp/actions/workflows/ci.yml)

C++20 beamformers for plane-wave ultrasound and photoacoustics, from DAS to adaptive and
coherence-based methods. Each one is checked against an independent implementation and against
the papers it comes from. It is also the golden reference for an FPGA beamformer. The method set
follows Prakash, Manwar & Avanaki, J. Biophotonics 2024 (ten reconstruction algorithms for
photoacoustic imaging); the DAS baseline follows Perrot et al., Ultrasonics 2021.

## Key results

1. **Correct, and shown to be.** 17 beamformers share one delay engine, plus time reversal in
   k-Wave. Every one is re-implemented independently in NumPy from its paper, and lateral FWHM
   agrees within 0.003 mm. On the PICMUS benchmark, DAS gives 0.56 / 0.42 mm lateral / axial
   resolution against the published 0.56 / 0.40 mm.
2. **Fast, with every step measured.** Delay tables, cache tiling and AVX2 gathers make DAS
   8.3× faster than the naive engine (48 ms per frame on 4 cores). CUDA on an RTX 4060 is 24×
   faster than that AVX2 CPU code, and matches its image to −82 dB or better.
3. **Paper results reproduced, and the disagreements explained.** Prakash's rankings for side
   lobes and noise tolerance are reproduced. Their resolution ranking (DAS above MV) is not.
   The repository traces why (real-valued MV images break up; MV on the analytic signal does
   not) and shows the ranking holds on k-Wave photoacoustic data too
   ([validation.md](docs/validation.md)).

Also included: a bit-accurate fixed-point DAS that exports RTL test vectors for the FPGA, and a
B-mode and colour Doppler chain.

![DAS, F-DMAS, MV and SLSC on Field II point targets and an anechoic cyst](docs/results/hero.png)

*Four of the 17 methods on Field II data. Adaptive MV narrows a point 6× compared with DAS;
SLSC makes the cyst black (gCNR 1.00) but widens points. Every method:
[point targets](docs/results/fieldii_points.png), [cysts](docs/results/fieldii_cyst.png).*

| DAS engine | Hardware, frame | Time per frame | Speed-up |
|---|---|---|---|
| v0: naive, per-sample delays | 4-core cloud VM, 128 × 1024 px, 11 tx | 333–366 ms | 1.0× |
| v1: delay tables | same | 110 ms | 3.0× |
| v2: + depth tiles (streamed channel reads) | same | 65 ms | 5.7× |
| v3: + AVX2 gathers | same | 48 ms | 8.3× |
| v3: AVX2 CPU | i5-12400F, 383 × 2223 px, 11 tx | 115 ms | 1.0× |
| v5: CUDA, FP32 | RTX 4060, same frame | 4.8 ms | 24× over v3 |

Each speed-up is measured against the row it is compared with, in the same run. Details:
[benchmarks.md](docs/benchmarks.md), [gpu.md](docs/gpu.md).

![Probe sweep over a simulated phantom, beamformed on an RTX 4060, with each frame's measured timings](docs/results/demo.gif)

*A probe sweep over a simulated phantom (`usbf demo`, 60 frames, 384 × 1894 px, 11 plane waves).
Each frame shows its own measured times. Median per frame on an RTX 4060 + i5-12400F: CUDA DAS
3.8 ms, upload 4.1 ms, CPU envelope + log + scan conversion 19 ms, so about 27 ms (≈36 frames/s)
from channel data to display image, not counting the image copy back (not timed). The same frame on
the AVX2 CPU DAS takes 91 ms. GPU and CPU images agree to −80 dB or better. The GIF's playback speed
is fixed and is not the measured frame rate. Per-frame data: [demo_rtx4060.csv](docs/results/demo_rtx4060.csv).*

| I want to… | Read |
|---|---|
| understand what each method does and when to use it | [docs/algorithms.md](docs/algorithms.md) |
| know whether the numbers are right | [docs/validation.md](docs/validation.md) |
| see the optimisation steps and timings | [docs/benchmarks.md](docs/benchmarks.md), GPU: [docs/gpu.md](docs/gpu.md) |
| see the fixed-point FPGA data path | [docs/fixed_point.md](docs/fixed_point.md) |
| read the code structure | [docs/DESIGN.md](docs/DESIGN.md) |

Quick start, with no MATLAB needed (built-in simulator):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
./build/usbf simulate --phantom points --out data/synth_points.h5
./build/usbf run --in data/synth_points.h5 --out results/synth_points --methods all
```

## Why this repository

* **Shared delay engine.** Time of flight, interpolation and apodization are shared;
  each method only implements how the delayed channel samples of a pixel are combined. The
  comparison is fair by construction and the timings isolate the combining step.
* **Reproducible end to end.** `scripts/run_all.sh` builds, tests, beamforms every dataset,
  computes the metrics and regenerates the figures and the table below. CI runs the same pipeline
  on synthetic data at every push.
* **Fixed post-processing.** Prakash et al. show that dynamic range, thresholds and weighting
  change SBR by orders of magnitude, so envelope detection, normalisation, dynamic range and ROIs
  are fixed in code for every method.

## Methods

| Status | Method | Reference eq. (Prakash et al.) |
|---|---|---|
| ✅ | DAS (plane-wave compounding, Hann apodization, dynamic f-number) | 5 |
| ✅ | DAS + coherence factor (CF) | 15 |
| ✅ | DAS + generalized coherence factor (GCF, M0 = 1; Li & Li 2003, not in Prakash) | – |
| ✅ | Joint coherence factor (JCF, α = 2; Khetan & Mertz 2025, transmit × receive coherence per sample) | – |
| ✅ | DAS + phase coherence factor (PCF, γ = 1; Camacho 2009, delayed analytic channels) | – |
| ✅ | DAS + sign coherence factor (SCF) | 19 |
| ✅ | DAS + SNR-dependent coherence factor (SNRD) | 17 |
| ✅ | pDAS (p = 2, 3) | 7 |
| ✅ | DMAS and filtered DMAS (F-DMAS, band-pass at 2 f0) | 8 |
| ✅ | Bit-accurate fixed-point DAS (FPGA golden model, test-vector export) | 5 |
| ✅ | B-mode chain: TGC, envelope, log compression, gray mapping, scan conversion | – |
| ✅ | Colour/power Doppler: regression clutter filter, Kasai and Loupas 2-D autocorrelation | – |
| ✅ | MV and EIGMV (subarray averaging, diagonal loading, signal-subspace projection); MV on the analytic signal (`mv_iq`) and with temporal averaging (`mv_iq_ta`) | 9, 10, 21, 22 |
| ✅ | SLSC (short-lag spatial coherence, axial kernel across depth tiles) | 11 |
| ✅ | GSC (generalized sidelobe canceller, Griffiths & Jim 1982; equals MV for the same covariance, [details](docs/adaptive.md#generalized-sidelobe-canceller-gsc-eq-12)) | 12 |
| ✅ | Fourier-domain (Stolt f-k migration for steered plane waves, Garcia 2013) | 14 |
| ✅ | UBP (universal back-projection, photoacoustic mode; Xu & Wang 2005, [details](docs/ubp.md)) | 6 |
| ✅ | TR (time reversal, photoacoustic mode; k-Wave, measured with the C++ metric definitions; Xu & Wang 2004, [details](docs/tr.md)) | 13 |

## Fixed-point model (FPGA golden reference)

A bit-accurate fixed-point DAS (`src/fixed_point.cpp`) defines the integer data path of an FPGA
beamformer and exports test vectors for an RTL testbench. A bit-width study on Field II data shows
that **delay resolution, not ADC width, limits accuracy** (≈ 6 dB SQNR per fractional delay bit;
12 → 16 ADC bits adds 1.4 dB). Recommended: 12-bit ADC, 6 fractional delay bits, 8-bit
apodization → 57.5 dB SQNR. Details: [docs/fixed_point.md](docs/fixed_point.md).

## Validation

Every combiner was re-implemented independently in NumPy from its paper's equations: lateral
FWHM agrees with the C++ images to within 0.003 mm for all 17 combiners. DAS matches first-principles
predictions: axial FWHM 0.223 mm vs a raw pulse width of 0.226 mm, and lateral 0.86 mm vs
0.93 mm from the effective aperture. The relative effects agree with Matrone 2015 (F-DMAS),
Lediju 2011 (SLSC) and the SBR and noise rankings of Prakash 2024.

On the PICMUS benchmark (Liebgott et al. 2016; independent Field II data from the challenge, 75
plane waves over ±16°), DAS with the challenge's reference settings (f# 1.75, no apodization)
reproduces the published resolution. Lateral/axial FWHM is 0.76/0.41 mm with 1 transmit
(published 0.74–0.82/0.40) and 0.56/0.42 mm with 75 (published 0.56/0.40). The targets lie within
0.04 mm of their lateral positions, and the method rankings found on our Field II data hold
([docs/validation.md](docs/validation.md#32-picmus-simulation-benchmark), `scripts/picmus.sh`;
the PICMUS files are not redistributed).

Prakash's two-point (Sparrow) test, repeated here, shows that single-point FWHM overstates MV's
resolution: two targets are separated at 0.33 mm, against 0.15 mm FWHM. A second finding came from
checking an outlier. With targets 90° out of phase, MV seemed to separate them at 0.034 mm. The
image showed why: real-valued MV breaks the pair up into 8 maxima, the brightest off both targets,
and an independent NumPy MV gives the same. Capon's method is narrowband with complex weights, so
MV was added on the analytic signal (`mv_iq`). Its image of the pair is clean (2 maxima), it
separates the targets at 0.24 mm in phase and 0.14 mm at 90°, and its FWHM on the Field II wires is
0.115 mm. MV stays the best method here (DAS 0.75 mm), while Prakash ranks DAS above MV. Depth
(15–40 mm) and channel noise down to −30 dB do not change that ranking. The relative phase of the
two targets changes every amplitude method's result 2.7–8×, so photoacoustic sources were tested
next: k-Wave simulations of two disc absorbers (`matlab/kwave_pa_twopoint.m`, one-way propagation,
evaluated with `usbf pa-twopoint`). The ranking does not flip there either: DAS separates them at
1.12 mm, CF 0.95, F-DMAS 0.64, MV 0.32 and MV (I/Q) 0.25 mm. The remaining differences from Prakash
are their in-vitro tube sources, their MV settings and how Sparrow is read off measured images, so
the disagreement stays open. Details: [docs/validation.md](docs/validation.md#31-two-point-resolution-sparrow-study).
On the same k-Wave data, Prakash's ratings for side lobes (SBR) and noise tolerance mostly hold:
F-DMAS and pDAS have the highest SBR, DAS and MV the lowest, and SLSC, DMAS and pDAS stay usable to
the lowest SNR, while MV and EIGMV fail first. Time reversal (k-Wave, [docs/tr.md](docs/tr.md))
behaves like full-aperture back-projection: two absorbers separate at 0.43 mm, and point gCNR
falls below 0.5 at −24.4 dB channel SNR, 3 dB before DAS. A summary table and a figure of the 0.6 mm pair are
in [docs/validation.md](docs/validation.md#prakash-table-2-in-their-own-modality-k-wave-pa-summary).

Parameter ablation after Perrot 2021 ([docs/ablation.md](docs/ablation.md)) checks the delays and
looks for the best settings.
* **Speed of sound:** a sweep from 1460 to 1620 m/s gives the sharpest DAS, CF and MV images at
  1540 m/s, the speed used in the simulation. A 5 % error widens DAS by 24–44 %. MV is more
  sensitive: a 2.6 % error nearly doubles its width.
* **f-number:**
  * Perrot's element-directivity rule gives f# 0.99 for this probe.
  * Hann DAS reaches its best CNR at f# 0.7 (3.60, against 3.04 at the default 1.5).
  * DAS+CF prefers about f# 2.
  * MV prefers the full aperture.

Universal back-projection (UBP, Xu & Wang 2005), the analytic photoacoustic reconstruction, has an
independent NumPy implementation that agrees to −65 dB or better ([docs/ubp.md](docs/ubp.md)). On
the k-Wave absorbers it separates two sources at 0.39 mm, against 1.12 mm for DAS at f# 1.5. Most
of that gain comes from using every element: DAS with the full aperture reaches 0.41 mm. The
t ∂p/∂t filter adds 8–12 %, and the background rises (SBR 41 vs 50).

Stolt's f-k migration (Garcia 2013) is the Fourier-domain alternative to DAS, with an independent
NumPy implementation ([docs/fkmig.md](docs/fkmig.md)).
* **Agreement:** it places the wires within 18 µm of the DAS peaks. NumPy and C++ agree to
  −40 dB.
* **Resolution:** lateral FWHM is 0.52 mm, between DAS at f# 1.5 (0.86 mm) and full-aperture DAS
  (0.37 mm). The exploding-reflector approximation loses coherence beyond about f# 1.
* **Contrast:** without apodization its CNR is below DAS (2.58 vs 3.04). A Hann window on the
  receive angle in the f-k spectrum, matched to the DAS f-number, closes most of the gap (2.93 vs
  3.04, gCNR 0.960 vs 0.962 at f# 1.5): f-k is comparable to DAS up to about f# 1, as Garcia et
  al. report, and falls behind at wider apertures.

## Optimization roadmap

The **v0 baseline** (scalar, per-sample time of flight, OpenMP over columns) stays in the library
as `beamform_reference()`, and every later kernel stays selectable (`BeamformParams::kernel`). Each step below is a separate pull request; the tests check that the
optimised kernel reproduces v0 (< 1e-5 of the image maximum), and Google Benchmark times both
kernels in the same run (`bench/bench_beamform.cpp`, standard frame of 128 x 1024 pixels x 1408
delayed samples, minimum of 5 repetitions on a 4-core cloud VM).
Full numbers: [docs/benchmarks.md](docs/benchmarks.md).

| Step | Change | Speed-up vs v0 |
|---|---|---|
| v0 | Naive scalar delay engine + OpenMP | 1.0× (DAS 333–366 ms/frame on 4 cores, 1248–1414 ms on 1, depending on the day) |
| v1 | Transmit-delay tables per column, receive delay once per element, aperture-only loop | **3.0×** on 4 threads (110 ms), **3.8×** on 1 thread (331 ms) |
| v2 | Loop reordering over 64-depth tiles: each RF channel read as a forward stream | **5.7×** on 4 threads (65 ms), **5.1×** on 1 thread (277 ms); 1.9× over v1 |
| v3 | AVX2 8-lane gather (chosen at run time), apodization lookup table, sqrt receive distance | **8.3×** on 4 threads (48 ms), **8.9×** on 1 thread (185 ms); 1.5× over v2 |
| v4 | OpenMP scaling study (1–4 threads) and loop schedule, no kernel change ([details](docs/bench/scaling.md)) | 3.9–4.2× from 1 to 4 threads for DAS, MV and SLSC (≥ 98 % efficiency); static schedule 18–23 % slower than dynamic |
| v5 | CUDA DAS, one thread per pixel, delays on the fly, FP32 or FP16 RF (optional `-DUSBF_WITH_CUDA=ON`, [details](docs/gpu.md)) | RTX 4060: 4.8 ms per frame (383 × 2223 px, 11 tx), 24× the 6-core AVX2 CPU DAS (115 ms) in the same run; matches the CPU image to −87.5 dB (FP32) / −86.0 dB (FP16) |

## Results (Field II, 128-element L7-4-like probe, 11 plane waves from −10° to 10°)

<!-- results-table:begin -->
| Method | Lateral FWHM [mm] | Axial FWHM [mm] | SBR | CNR | gCNR | Time [s] |
|---|---|---|---|---|---|---|
| DAS | 0.861 | 0.236 | 105.6 | 3.04 | 0.96 | 0.24 |
| DAS+CF | 0.693 | 0.236 | 857.5 | 3.05 | 0.96 | 0.25 |
| DAS+GCF | 0.840 | 0.235 | 640.2 | 3.59 | 0.98 | 0.41 |
| DAS+JCF | 0.493 | 0.194 | 20984.3 | 1.09 | 0.96 | 1.35 |
| DAS+PCF | 0.479 | 0.231 | 652.5 | 2.98 | 0.96 | 1.01 |
| DAS+SCF | 0.501 | 0.213 | 400.1 | 1.97 | 0.89 | 0.30 |
| DAS+SNRD | 0.713 | 0.237 | 768.5 | 2.62 | 0.95 | 0.27 |
| pDAS (p=2) | 0.652 | 0.238 | 501.0 | 3.21 | 0.97 | 0.46 |
| pDAS (p=3) | 0.591 | 0.237 | 646.7 | 1.86 | 0.91 | 0.42 |
| DMAS | 0.735 | 0.084 | 35.0 | 1.16 | 0.63 | 0.27 |
| F-DMAS | 0.664 | 0.227 | 358.7 | 2.88 | 0.96 | 0.30 |
| MV | 0.222 | 0.135 | 40.0 | 1.61 | 0.76 | 2.28 |
| MV (I/Q) | 0.115 | 0.252 | 56.9 | 1.50 | 0.73 | 7.73 |
| MV (I/Q, TA) | 0.143 | 0.240 | 72.9 | 2.74 | 0.94 | 11.68 |
| EIGMV | 0.223 | 0.141 | 126.2 | 2.85 | 0.94 | 38.94 |
| GSC | 0.222 | 0.135 | 40.0 | 1.61 | 0.76 | 2.26 |
| SLSC | 1.950 | 1.786 | 72.3 | 10.11 | 1.00 | 0.82 |
<!-- results-table:end -->

![Point targets](docs/results/fieldii_points.png)
![Cysts](docs/results/fieldii_cyst.png)

Observations so far:
* Every nonlinear combiner narrows the lateral main lobe (DAS 0.86 mm → DAS+SCF 0.50 mm) and raises
  SBR, as reported for photoacoustics by Prakash et al.
* In speckle the picture changes: SCF, pDAS (p=3) and unfiltered DMAS darken and fragment the
  speckle, so CNR/gCNR drop below DAS, while CF, pDAS (p=2) and F-DMAS keep gCNR ≈ 0.96.
* The adaptive MV beamformer narrows the main lobe 3.9× (0.86 → 0.22 mm) but, without temporal
  averaging, raises the background and loses cyst contrast (gCNR 0.76). Projecting its weights on
  the signal subspace (EIGMV) keeps the resolution and restores gCNR to 0.94, at roughly 130–190× the cost of
  DAS with the v3 kernel (38.9 s vs 0.24 s in the run behind the table; 34–43 s across recent
  runs on this noisy VM). MV on the analytic signal with temporal averaging (R averaged over 17
  depth rows, Synnevåg et al. 2009) gets the same gCNR (0.94, CNR 2.74) with a lateral FWHM of
  0.14 mm, at ~50× DAS, because it needs no eigen-decomposition. Details: [docs/adaptive.md](docs/adaptive.md#temporal-averaging-mv_iq_ta).
  The generalized sidelobe canceller (GSC) splits the same constrained problem into a fixed DAS
  path and an adaptive path that cancels what the blocked channels predict. For the same
  covariance it is the MV solution: its images equal MV's to −253 dB (points) and bit for bit
  (cysts), at 1.1–1.2× MV's time in the same run ([docs/adaptive.md](docs/adaptive.md#generalized-sidelobe-canceller-gsc-eq-12)).
* SLSC images coherence instead of amplitude: cysts become black (CNR 10.1 vs 3.0 for DAS,
  gCNR 1.00) and channel noise is suppressed (synthetic cyst at 0 dB channel SNR: gCNR 0.75 vs
  0.50), but a point target is 2.3× wider because every echo of a single scatterer is coherent.
  Details: [docs/slsc.md](docs/slsc.md).
* The SNR-dependent coherence factor (SNRD) softens CF where the channels are coherent: it sits
  between DAS and CF in main-lobe width (0.71 mm) and cyst contrast (−32.7 dB vs −34.3 dB for CF);
  on this clean data it does not beat CF on gCNR (0.95 vs 0.96).
  Details: [docs/snrd.md](docs/snrd.md).
* The generalized coherence factor (GCF, M0 = 1) counts the aperture energy at spatial
  frequencies |k| ≤ 1 as coherent, not only the DC term as CF does, so speckle is darkened less.
  It gives the best cyst CNR of the amplitude-domain methods (3.59 vs 3.04 for DAS and 3.05 for
  CF; gCNR 0.98, contrast −36.7 dB) with DAS-like main-lobe width (0.84 mm), and the same noise
  tolerance as CF (gCNR < 0.5 at −10.8 dB). Details: [docs/gcf.md](docs/gcf.md).
* The phase coherence factor (PCF) uses only the phases of the delayed analytic channels (a
  Hilbert-transformed copy of every channel goes through the same delay engine). It gives the
  narrowest main lobe of the coherence factors (0.48 mm, SCF 0.50, CF 0.69) and keeps the DAS cyst
  CNR (2.98) and gCNR (0.96), where its 1-bit version SCF drops to CNR 1.97. It costs about 3–5× DAS (Hilbert transform plus the I/Q channel pair; the range is run-to-run noise).
  Details: [docs/pcf.md](docs/pcf.md).
* The joint coherence factor (JCF, α = 2) is the only method here that keeps the transmits apart:
  each delayed analytic sample s_mn (transmit m, element n) is weighted by the coherence of its
  transmit row and of its element column, which for α = 2 is exactly CF_receive × CF_transmit.
  It gives the highest SBR (21 000 vs 106 for DAS), a narrow main lobe (0.49 mm) and the shortest
  axial FWHM of the amplitude methods (0.19 mm), with gCNR equal to DAS (0.965 vs 0.962). Its
  60 dB CNR (1.09) is low because the speckle background sits ~50 dB below the image maximum, so
  most of it is clipped at the display floor (the dynamic-range effect of Rindal et al. 2019).
  The paper reports a clear gCNR gain over DAS (75 angles over ±24°, phantom and in vivo); on this
  clean 11-angle simulation there is none. With 75 angles over ±24° (built-in simulator) JCF is
  the only coherence weight that does not lose gCNR against DAS (0.920 vs 0.907; CF 0.879). With a
  simulated aberrating layer, the gain grows with the aberration and holds in every realisation
  (mean +0.030, at most +0.063 at 50 ns RMS), while CF loses. The direction matches the paper, but
  the size is smaller, and CF is better under channel noise. It costs ~4–6× DAS (per-transmit engine with delay tables, depth tiles and AVX2; ~26× with per-sample delays). Details: [docs/jcf.md](docs/jcf.md).
* Unfiltered DMAS is kept on purpose: its baseband (DC) term smears every target axially, which is
  why the band-pass of F-DMAS around 2 f0 is required in pulse-echo ultrasound.

### Noise robustness

The same data with white noise added to every channel (20 → −30 dB channel SNR, 3 noise
realisations). Channel SNR at which the cyst gCNR falls below 0.5:

| DAS | DAS+CF | DAS+SNRD | F-DMAS | p-DAS (p=3) | DMAS | DAS+JCF | MV | SLSC |
|---|---|---|---|---|---|---|---|---|
| −8.9 dB | −10.9 dB | −11.1 dB | −10.8 dB | −10.6 dB | −8.2 dB | −7.5 dB | −0.3 dB | **−17.0 dB** |

SLSC tolerates about 8 dB more noise than DAS because noise is spatially incoherent. MV is the
least robust: it estimates its covariance from a single pixel, so noise goes straight into the
weights. Coherence weighting (CF, F-DMAS) gains only 1–2 dB in gCNR but keeps the noise floor
around point targets 20–35 dB below DAS. JCF has the lowest floor of all (−112 dB) yet loses the
cyst 1.4 dB before DAS: suppressing empty regions is not the same as separating speckle from a
noisy cyst.

Repeated on a k-Wave photoacoustic absorber, the setting of Prakash et al., with the point gCNR
(absorber disc vs surrounding annulus) as the metric. SLSC (−36.5 dB), DMAS/F-DMAS (−34) and pDAS
p = 3 (−33) again lead, and DAS sits at −27.4. MV (−15.9) and EIGMV (−24.5) are worse than DAS, as
Prakash reports. UBP is the least noise-tolerant non-adaptive method (−11.8 dB): its t ∂p/∂t
ramp filter amplifies white noise.
Details, figure and full tables: [docs/noise.md](docs/noise.md).

Metrics: lateral/axial FWHM of point targets, SBR (mean in a 0.5 mm disc / std in a 1.5–2.5 mm
annulus, Prakash et al. eq. 20), CNR on the log-compressed image and gCNR on the envelope (histogram in log amplitude) for
3 mm anechoic cysts, single-thread-pool wall time of the beamforming step.

## Build

Requirements: CMake ≥ 3.20, a C++20 compiler, HDF5 (C library), optionally OpenMP. GoogleTest and
Google Benchmark are used from the system or downloaded automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/usbf_bench                      # Google Benchmark suite
```

Optional CUDA DAS (needs nvcc; CUDA 11.8 or later): add `-DUSBF_WITH_CUDA=ON`, then
`./build/usbf gpu --in data/fieldii_points.h5 --out gpu.csv` ([docs/gpu.md](docs/gpu.md)).

## Usage

```bash
# Synthetic data from the built-in point-scatterer simulator (no MATLAB needed)
./build/usbf simulate --phantom points --out data/synth_points.h5
./build/usbf run --in data/synth_points.h5 --out results/synth_points --methods all

# Field II data (MATLAB + Field II): writes data/fieldii_points.h5 and data/fieldii_cyst.h5
matlab -batch "run('matlab/run_fieldii.m')"
scripts/run_all.sh fieldii

# B-mode image with attenuation and TGC (writes a PGM)
./build/usbf simulate --phantom cyst --atten 0.5 --out data/cyst_att.h5
./build/usbf bmode --in data/cyst_att.h5 --out bmode.pgm --tgc-alpha 0.5 --dr 60

# Colour-flow Doppler on a simulated vessel under 40 dB tissue clutter
./build/usbf doppler --out results/doppler --vpeak 0.5 --angle 30 --prf 5000 --frames 16 --wall 2
```

See [docs/bmode.md](docs/bmode.md) for the display chain (TGC, log compression, scan conversion)
and [docs/doppler.md](docs/doppler.md) for colour flow (Loupas estimator: 6.5 % RMS velocity
error in the vessel vs 9.3 % for Kasai with nominal f0 and 80 % without the clutter filter).

Noise-robustness sweep (one CSV row per method, SNR and noise realisation):
`./build/usbf noise --in data/fieldii_cyst.h5 --out noise.csv --snr inf,20,10,0,-10,-20,-30 --seeds 3`,
then `python3 scripts/plot_noise.py` ([docs/noise.md](docs/noise.md)).

Fourier-domain reconstruction (Stolt's f-k migration, Garcia 2013), compared with DAS on the same
data: `./build/usbf run --in data/fieldii_points.h5 --out results/fk --methods fkmig,das`
([docs/fkmig.md](docs/fkmig.md)).

Photoacoustic universal back-projection: `./build/usbf simulate --phantom points --mode pa --out
data/pa_points.h5`, then `./build/usbf run --in data/pa_points.h5 --out results/pa_points --methods
das,ubp,bp` and `python3 scripts/validate/ubp_check.py` ([docs/ubp.md](docs/ubp.md)).

Two-point resolution and parameter ablation: `./build/usbf sparrow --out sparrow.csv` (add
`--mode pa` for one-way photoacoustic sources; k-Wave pairs: `./build/usbf pa-twopoint --dir
data/kwave_pa --out pa.csv` after `matlab/kwave_pa_twopoint.m`) and
`./build/usbf ablation --points data/fieldii_points.h5 --cyst data/fieldii_cyst.h5 --out ablation.csv`
([docs/validation.md](docs/validation.md), [docs/ablation.md](docs/ablation.md)).

Options of `usbf run`: `--methods das,das_cf,...|all` (plus `fkmig`, `fkmig_apod`, and for photoacoustic data `ubp`, `bp`), `--apod hann|boxcar|tukey`, `--fnum 1.5`, `--c 1540` (beamforming
speed of sound), `--dx`, `--dz`, `--zmin`, `--zmax`, `--dr 60`.

## Layout

```
include/usbf/   public headers (types, beamform, signal, metrics, simulate, io, bmode, doppler, fixed_point)
src/            implementation; combiners.cpp holds every method; gpu/ the optional CUDA DAS
apps/usbf.cpp   command-line tool (simulate, run, gpu, bmode, doppler, noise, sparrow, pa-twopoint, ablation, fixedpoint, export-vectors)
matlab/         Field II and k-Wave data generation
scripts/        pipeline and plotting
tests/          GoogleTest unit and end-to-end tests
docs/           design notes, data format, generated figures
```

See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) for the HDF5 schema shared with MATLAB.

## References

Every method, metric and simulation setting is traced back to its source; equation numbers in the
code (`src/combiners.cpp`) refer to Table 1 / Section 2.3 of [1].

1. R. Prakash, R. Manwar, K. Avanaki, "Evaluation of 10 current image reconstruction algorithms for
   linear array photoacoustic imaging," *J. Biophotonics* 17(3), e202300117 (2024).
   [doi:10.1002/jbio.202300117](https://doi.org/10.1002/jbio.202300117) — algorithm set, SBR metric,
   noise and Sparrow-resolution protocols.
2. V. Perrot, M. Polichetti, F. Varray, D. Garcia, "So you think you can DAS? A viewpoint on
   delay-and-sum beamforming," *Ultrasonics* 111, 106309 (2021).
   [doi:10.1016/j.ultras.2020.106309](https://doi.org/10.1016/j.ultras.2020.106309) — plane-wave
   time of flight, f-number, speed-of-sound effects.
3. G. Matrone, A. S. Savoia, G. Caliano, G. Magenes, "The delay multiply and sum beamforming
   algorithm in ultrasound B-mode medical imaging," *IEEE Trans. Med. Imaging* 34(4), 940–949 (2015).
   [doi:10.1109/TMI.2014.2371235](https://doi.org/10.1109/TMI.2014.2371235) — DMAS / F-DMAS.
4. A. Rodriguez-Molares et al., "The generalized contrast-to-noise ratio: a formal definition for
   lesion detectability," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 67(4), 745–759 (2020).
   [doi:10.1109/TUFFC.2019.2956855](https://doi.org/10.1109/TUFFC.2019.2956855) — gCNR.
5. J. A. Jensen, "Field: A program for simulating ultrasound systems," *Med. Biol. Eng. Comput.*
   34(Suppl. 1), 351–353 (1996); J. A. Jensen, N. B. Svendsen, "Calculation of pressure fields from
   arbitrarily shaped, apodized, and excited ultrasound transducers," *IEEE Trans. Ultrason.
   Ferroelectr. Freq. Control* 39(2), 262–267 (1992). — Field II simulator
   ([field-ii.dk](https://field-ii.dk)); required citations for Field II data.
6. B. E. Treeby, B. T. Cox, "k-Wave: MATLAB toolbox for the simulation and reconstruction of
   photoacoustic wave fields," *J. Biomed. Opt.* 15(2), 021314 (2010).
   [doi:10.1117/1.3360308](https://doi.org/10.1117/1.3360308) — k-Wave (photoacoustic mode, TR).
7. C. Kasai, K. Namekawa, A. Koyano, R. Omoto, "Real-time two-dimensional blood flow imaging using
   an autocorrelation technique," *IEEE Trans. Sonics Ultrason.* 32(3), 458–464 (1985).
   [doi:10.1109/T-SU.1985.31615](https://doi.org/10.1109/T-SU.1985.31615) — colour flow (Kasai).
8. T. Loupas, J. T. Powers, R. W. Gill, "An axial velocity estimator for ultrasound blood flow
   imaging, based on a full evaluation of the Doppler equation by means of a two-dimensional
   autocorrelation approach," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 42(4), 672–688
   (1995). [doi:10.1109/58.393110](https://doi.org/10.1109/58.393110) — 2-D autocorrelation.
9. S. Bjærum, H. Torp, K. Kristoffersen, "Clutter filter design for ultrasound color flow imaging,"
   *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 49(2), 204–216 (2002).
   [doi:10.1109/58.985705](https://doi.org/10.1109/58.985705) — regression clutter filter.
10. J.-F. Synnevåg, A. Austeng, S. Holm, "Adaptive beamforming applied to medical ultrasound
   imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 54(8), 1606–1613 (2007).
   [doi:10.1109/TUFFC.2007.431](https://doi.org/10.1109/TUFFC.2007.431) — MV.
11. B. M. Asl, A. Mahloojifar, "Eigenspace-based minimum variance beamforming applied to medical
   ultrasound imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 57(11), 2381–2390
   (2010). [doi:10.1109/TUFFC.2010.1706](https://doi.org/10.1109/TUFFC.2010.1706) — EIGMV.
12. M. A. Lediju, G. E. Trahey, B. C. Byram, J. J. Dahl, "Short-lag spatial coherence of
   backscattered echoes: imaging characteristics," *IEEE Trans. Ultrason. Ferroelectr. Freq.
   Control* 58(7), 1377–1388 (2011). [doi:10.1109/TUFFC.2011.1957](https://doi.org/10.1109/TUFFC.2011.1957) — SLSC.
13. O. M. H. Rindal, A. Austeng, A. Fatemi, A. Rodriguez-Molares, "The effect of dynamic range
   alterations in the estimation of contrast," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control*
   66(7), 1198–1208 (2019). [doi:10.1109/TUFFC.2019.2911267](https://doi.org/10.1109/TUFFC.2019.2911267)
   — why gCNR is used to compare nonlinear beamformers.
14. Y.-H. Wang, P.-C. Li, "SNR-dependent coherence-based adaptive imaging for high-frame-rate
   ultrasonic and photoacoustic imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control*
   61(8), 1419–1432 (2014). [doi:10.1109/TUFFC.2014.3051](https://doi.org/10.1109/TUFFC.2014.3051) — SNRD.
15. A. J. Zimbico et al., "Eigenspace generalized sidelobe canceller combined with SNR dependent
   coherence factor for plane wave imaging," *BioMedical Engineering OnLine* 17 (2018).
   [doi:10.1186/s12938-018-0541-1](https://doi.org/10.1186/s12938-018-0541-1) — SNRD parameters for plane waves.
16. D. Garcia, L. Le Tarnec, S. Muth, E. Montagnon, J. Porée, G. Cloutier, "Stolt's f-k migration
   for plane wave ultrasound imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 60(9),
   1853–1867 (2013). [doi:10.1109/TUFFC.2013.2771](https://doi.org/10.1109/TUFFC.2013.2771) — f-k migration.
17. P.-C. Li, M.-L. Li, "Adaptive imaging using the generalized coherence factor," *IEEE Trans.
   Ultrason. Ferroelectr. Freq. Control* 50(2), 128–141 (2003).
   [doi:10.1109/TUFFC.2003.1182117](https://doi.org/10.1109/TUFFC.2003.1182117) — GCF.
18. J. Camacho, M. Parrilla, C. Fritsch, "Phase coherence imaging," *IEEE Trans. Ultrason.
   Ferroelectr. Freq. Control* 56(5), 958–974 (2009).
   [doi:10.1109/TUFFC.2009.1128](https://doi.org/10.1109/TUFFC.2009.1128) — PCF (and SCF).
19. N. Khetan, J. Mertz, "Plane-wave compounding with adaptive joint coherence factor weighting,"
   *Ultrasonics* 149, 107573 (2025); preprint arXiv:2404.12533.
   [doi:10.48550/arXiv.2404.12533](https://doi.org/10.48550/arXiv.2404.12533) — JCF.
20. H. Liebgott, A. Rodriguez-Molares, F. Cervenansky, J. A. Jensen, O. Bernard, "Plane-Wave Imaging
   Challenge in Medical Ultrasound," *2016 IEEE International Ultrasonics Symposium (IUS)*, 1–4.
   [doi:10.1109/ULTSYM.2016.7728908](https://doi.org/10.1109/ULTSYM.2016.7728908) — PICMUS benchmark data.
21. I. K. Holfort, F. Gran, J. A. Jensen, "Broadband minimum variance beamforming for ultrasound
   imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 56(2), 314–325 (2009).
   [doi:10.1109/TUFFC.2009.1040](https://doi.org/10.1109/TUFFC.2009.1040) — MV as a narrowband method with complex weights (`mv_iq`).
22. J.-F. Synnevåg, A. Austeng, S. Holm, "Benefits of minimum-variance beamforming in medical ultrasound
   imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 56(9), 1868–1879 (2009).
   [doi:10.1109/TUFFC.2009.1263](https://doi.org/10.1109/TUFFC.2009.1263) — temporal averaging of the MV covariance (`mv_iq_ta`).
23. M. Xu, L. V. Wang, "Universal back-projection algorithm for photoacoustic computed tomography,"
   *Phys. Rev. E* 71, 016706 (2005).
   [doi:10.1103/PhysRevE.71.016706](https://doi.org/10.1103/PhysRevE.71.016706) — universal back-projection (`ubp`).
24. L. J. Griffiths, C. W. Jim, "An alternative approach to linearly constrained adaptive beamforming,"
   *IEEE Trans. Antennas Propag.* 30(1), 27–34 (1982).
   [doi:10.1109/TAP.1982.1142739](https://doi.org/10.1109/TAP.1982.1142739) — generalized sidelobe canceller (`gsc`).
25. M. Xu, L. V. Wang, "Time reversal and its application to tomography with diffracting sources,"
   *Phys. Rev. Lett.* 92, 033902 (2004).
   [doi:10.1103/PhysRevLett.92.033902](https://doi.org/10.1103/PhysRevLett.92.033902) — time reversal ([docs/tr.md](docs/tr.md)).

The papers are cited, not redistributed: no PDF, figure or text from them is included in this
repository. All figures here are produced by this code.
