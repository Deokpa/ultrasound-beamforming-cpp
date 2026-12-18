# Joint coherence factor (JCF)

N. Khetan, J. Mertz, "Plane-wave compounding with adaptive joint coherence factor weighting,"
*Ultrasonics* 149, 107573 (2025); preprint arXiv:2404.12533, doi:10.48550/arXiv.2404.12533.

## Definition

Every other coherence factor in this repository (CF, GCF, PCF, SCF, SNRD) sees the channels
*after* the plane-wave transmits are summed. JCF keeps them apart. Let s_mn be the delayed
analytic sample of transmit m (of M) on receive element n (of N), apodization included. Eq. 4 of
the paper:

```
w_mn = |Σ_m' s_m'n|^α · |Σ_n' s_mn'|^α / ( (MN)^(α−1) · Σ_m' |s_m'n|^α · Σ_n' |s_mn'|^α )
B    = (1/MN) Σ_mn w_mn s_mn,        pixel value |B|
```

* The first factor measures how coherent element n is **across transmits** (its column of the
  M × N matrix); the second how coherent transmit m is **across elements** (its row).
* For α = 2 the weight is exactly CF_transmit(n) × CF_receive(m), the Mallart–Fink coherence
  factor along each direction. The unit test `Jcf.AlphaTwoIsTheProductOfTransmitAndReceive
  CoherenceFactors` checks the C++ code against that closed form.
* α = 0 gives |DAS|/MN. For α ≥ 1 every weight lies in [0, 1] (power-mean inequality).
* The weight factorises as a_m · b_n, so B costs O(MN) per pixel, not O(M²N²).
* α = 2 here, the value of the paper's example images. The paper omits receive apodization "for
  brevity"; here the same Hann f# 1.5 aperture as every other method is used, so that only the
  weighting differs.

## Implementation

* `Combiner::needs_transmits()` makes `beamform()` call `beamform_per_transmit()`. It keeps an
  n_tx × n_elem matrix per pixel and passes it to `combine_transmits()`. Two loops fill it with the
  same delays and interpolation: the v0 loop (`Kernel::V0Reference`, used by `beamform_reference()`)
  calls `time_of_flight()` for every sample, and the default table loop (see Cost below).
* JCF also sets `needs_quadrature()`, so the matrix holds I and Q of every channel, from the same
  `with_quadrature()` path as PCF.
* A test combiner that just sums the in-phase samples of that matrix reproduces the v0 DAS image
  to 1e-5 (`Jcf.PerTransmitPathMatchesTheReferenceDelays`), which checks the new engine's delays.
* `PerTransmit.TablesMatchTheV0Loop` checks that the table loop gives the v0 loop's JCF image to
  1e-5, on a grid where each column ends with a wider aperture than the next one starts with.

## Cost

* Profiling the first version (v0 loop only) on the Field II cyst, 4 threads: about 5.8 s of 6 s
  went to the per-sample `time_of_flight()` calls and only about 0.2 s to the JCF weights. The
  delays, not the combiner, were the bottleneck.
* The table loop removes that work, as v1 did for DAS. The transmit path x·sinθ + z·cosθ + L/2·|sinθ|
  is one multiply-add per transmit and pixel. The receive distance is one `hypot` per element and
  pixel, shared by all transmits and by the I/Q pair (same position). Only the aperture's element
  range (binary search on the sorted element positions) is visited.
* Same run, Field II cyst, 4 threads: v0 loop 6.44 s, table loop 1.79 s (3.6×), identical checksum.
* The per-transmit engine now follows the DAS kernel ladder (`BeamformParams::kernel`):
  * **v1** is the table loop above.
  * **v2** works on 64-row depth tiles. For each element and transmit it fills a strided
    `[transmit][element][row]` block with the shared `accumulate` routine, so each RF channel is
    read as a forward stream. `TransmitChannels::stride` lets the combiner read that block in place.
  * **v3** uses the same tiles with the AVX2 gather of the DAS v3 kernel.
  * The JCF combiner makes two passes over the block (transmit sums, then the element sums of
    their CF-weighted values) and needs no scratch buffer.
* Same run, Field II cyst, 4 threads, identical checksum: v0 7.13 s, v1 1.62 s, v2 1.50 s,
  v3 1.08 s (v3 is 1.5× v1 and 6.6× v0).
* In the run behind the README table, JCF took 1.16 s against 0.26 s for DAS (~4.5×; 1.46 s vs
  0.23 s, ~6×, in the run before, which shows the VM's noise). It was 2.03 s, ~7×, with the table
  loop, and 8.1 s, ~26×, at first. This includes the Hilbert transform
  (about 0.2 s), which DAS does not need. The paper reports 3–4× DAS on its system. What remains
  is the work itself: 11 transmits × I/Q, instead of one sum per element.

## Checks

* **Unit tests:** the closed form for α = 2 on a random complex matrix; |B| = amplitude for a
  fully coherent matrix; |B| < 0.005 for random phases (|DAS|/MN is ~0.047 there); the per-transmit
  engine against v0 DAS; the point target focused within λ/4 (`AllMethods`).
* **Independent NumPy implementation** (`scripts/validate/methods_check.py`): the channel cube
  keeps its transmit axis and eq. 4 is written with NumPy row and column sums. Lateral FWHM
  0.493 mm in both; largest difference near the wires −136 dB (no Hilbert step after
  beamforming, so only float32 rounding remains).

## Results (Field II, 11 plane waves −10° … 10°, f# 1.5)

| | DAS | DAS+CF | JCF α = 0.5 | JCF α = 1 | JCF α = 2 |
|---|---|---|---|---|---|
| Lateral FWHM (mm) | 0.861 | 0.693 | 0.703 | 0.606 | **0.493** |
| Axial FWHM (mm) | 0.236 | 0.236 | 0.214 | 0.204 | **0.194** |
| SBR | 106 | 858 | 256 | 873 | **20 984** |
| Cyst gCNR | 0.962 | 0.962 | 0.968 | 0.968 | 0.965 |
| Cyst contrast, no display floor (dB) | −27.5 | −40.6 | −33.9 | −40.9 | **−55.8** |
| Speckle median below image maximum (dB) | 14.6 | 22.3 | 24.3 | 32.5 | 50.1 |
| Cyst CNR on the 60 dB image | 3.04 | 3.05 | 3.37 | 2.64 | 1.09 |

α = 0.5 and 1 were run by changing the factory value; only α = 2 is registered (`das_jcf`).
Contrast without a floor and the speckle median come from the envelope directly; the README
table's contrast and CNR use the 60 dB log-compressed image.

* **Resolution and side lobes:** JCF at α = 2 gives the highest SBR of all methods here (200×
  DAS, 24× CF) and the shortest axial FWHM of the amplitude methods. Weighting by the transmit
  coherence acts along depth as well: off-axis and off-depth echoes do not line up across angles.
  The paper reports peak widths "similar" to DAS; here they are narrower. Its widths were read
  from contrast-matched display images, not from FWHM, so the two are not directly comparable.
* **Contrast:** the weights push speckle down as well as clutter: the speckle median sits 50 dB
  below the image maximum. On a 60 dB display most of the background is clipped at the floor,
  so CNR on that image collapses (1.09) while gCNR, which ignores any monotonic grey-level
  mapping, is unchanged (0.965). This is the dynamic-range effect of Rindal et al. 2019. The paper
  avoids it by matching display gamma to DAS before comparing.
* **gCNR:** the paper reports a clear gCNR gain over DAS and over other coherence weights, on a
  phantom and in vivo, with 45–75 angles over ±10–24°. On this clean simulation (11 angles over
  ±10°, no aberration, anechoic cysts where DAS already reaches 0.96) there is essentially none
  (+0.003 to +0.006). More angles are tested below; clutter and aberration remain an open
  item in [validation.md](validation.md).
* **Noise:** the noise floor around point targets is the lowest of all methods (−112 dB clean
  and −74 dB at −10 dB channel SNR; DAS −70 and −39 dB), but the cyst gCNR falls
  below 0.5 at −7.5 dB channel SNR, 1.4 dB earlier than DAS (−8.9 dB) and 3.4 dB earlier than CF
  (−10.9 dB). Suppressing empty regions and separating speckle from a noisy cyst are different
  things: JCF does the first very well and the second worse than DAS here. Details:
  [noise.md](noise.md).

## More transmit angles (built-in simulator)

The paper used 45–75 angles over ±10–24°, while the Field II data above have 11 over ±10°. To see
whether the number or span of angles explains the missing gCNR gain, the built-in simulator's cyst
phantom (two 3 mm anechoic cysts at 15 and 30 mm in speckle) was run with four angle sets. Each
set was beamformed clean and with channel noise at 0 and −10 dB, using two noise seeds per level.
Reproduce with `scripts/jcf_angles.sh` (about 10 minutes); data:
[results/jcf_angles.csv](results/jcf_angles.csv).

Cyst gCNR (mean of both cysts):

| Angles | SNR | DAS | CF | PCF | JCF | JCF − DAS |
|---|---|---|---|---|---|---|
| 11 over ±10° | clean | 0.849 | 0.840 | 0.813 | 0.840 | −0.009 |
| 45 over ±10° | clean | 0.897 | 0.907 | 0.884 | 0.897 | 0.000 |
| 11 over ±24° | clean | 0.819 | 0.729 | 0.760 | **0.844** | +0.025 |
| 75 over ±24° | clean | 0.907 | 0.879 | 0.872 | **0.920** | +0.013 |
| 11 over ±10° | 0 dB | 0.606 | **0.696** | 0.621 | 0.555 | −0.051 |
| 45 over ±10° | 0 dB | 0.761 | **0.792** | 0.754 | 0.763 | +0.002 |
| 11 over ±24° | 0 dB | 0.446 | **0.601** | 0.495 | 0.502 | +0.056 |
| 75 over ±24° | 0 dB | 0.682 | **0.726** | 0.699 | 0.717 | +0.035 |
| 11 over ±10° | −10 dB | 0.310 | **0.377** | 0.330 | 0.283 | −0.027 |
| 75 over ±24° | −10 dB | 0.430 | **0.504** | 0.475 | 0.426 | −0.004 |

The built-in simulator gives lower absolute gCNR than Field II (DAS 0.85 against 0.96 for the
same 11 angles), so only compare values within this table.

* **A wide angle span helps JCF relative to the other coherence weights.** Over ±24°, CF and PCF
  lose 0.03–0.09 gCNR against DAS on clean data, while JCF gains 0.01–0.03. This matches the
  paper's statement that other coherence weights do not raise gCNR but JCF does. A likely reason,
  not tested here: at wide angles each transmit sees the speckle differently. A receive-only
  factor computed after compounding then reads that as incoherence and darkens the speckle, while
  JCF's transmit term weighs it per angle.
* **The gain over DAS stays small.** JCF − DAS is at most +0.056 (11 angles over ±24°, 0 dB), and
  it is zero or negative with ±10° spans and at −10 dB. The paper describes a clear gain. That
  part is still not reproduced.
* **Under noise CF is better in every set-up** (0.03–0.10 above JCF at 0 and −10 dB).
* **What still differs from the paper:**
  * There is no tissue clutter, aberration or motion here. The paper names exactly these as what
    JCF suppresses.
  * Simulated speckle around an anechoic cyst is a nearly ideal case for DAS.
  * The paper reads gCNR off gamma-matched display images. gCNR itself does not change under
    gamma, but the regions they chose are not known.
  * Testing the claim needs data with clutter or aberration. The next section adds a simulated
    aberrating layer.

## Aberration (near-field phase screen)

The paper names aberration among the effects JCF suppresses. The built-in simulator now has a
thin delay screen at the array (`SimParams::aberration_rms_s`, `usbf simulate --aberration`):

* **The screen:** each element gets an extra delay, a Gaussian-correlated random profile with a
  3 mm correlation length, scaled to the requested RMS.
* **Receive:** the screen value at the element is added.
* **Transmit:** to first order, the plane-wave ray to a scatterer leaves the array at
  x − z·tan θ, and the screen value there is added.

Tests check the screen's RMS and correlation, that each echo moves by exactly the transmit plus
receive screen delay (within 2 ns), and that DAS defocuses.

The set-up is the cyst phantom with 11 angles over ±10° and the paper's 75 angles over ±24°. The
screen RMS is 0, 25 or 50 ns, which is 0, 47° and 94° of phase at 5.2 MHz, with four screen
realisations over the same speckle. Reproduce with `scripts/jcf_aberration.sh` (about 7 minutes);
data: [results/jcf_aberration.csv](results/jcf_aberration.csv).

Cyst gCNR, mean of 4 screens. The brackets give the paired gain over DAS: the lowest and highest
over the 4 screens.

| Angles | Screen RMS | DAS | CF | PCF | JCF |
|---|---|---|---|---|---|
| 11 over ±10° | 0 | 0.850 | 0.846 | 0.815 | 0.839 |
| 11 over ±10° | 25 ns | 0.822 | 0.822 [−0.013, +0.021] | 0.811 [−0.025, +0.010] | 0.808 [−0.023, −0.007] |
| 11 over ±10° | 50 ns | 0.772 | 0.786 [−0.005, +0.040] | 0.783 [−0.012, +0.027] | 0.770 [−0.011, +0.015] |
| 75 over ±24° | 0 | 0.909 | 0.880 | 0.870 | **0.920** (+0.011) |
| 75 over ±24° | 25 ns | 0.882 | 0.865 [−0.025, −0.011] | 0.873 [−0.047, +0.020] | **0.898** [+0.010, +0.031] |
| 75 over ±24° | 50 ns | 0.836 | 0.819 [−0.022, −0.006] | 0.841 [−0.017, +0.022] | **0.866** [+0.011, +0.063] |

* **In the paper's set-up (75 angles over ±24°), JCF beats DAS in every realisation.** Its mean
  gain grows with the aberration: +0.011 without, +0.016 at 25 ns and +0.030 at 50 ns. CF loses
  against DAS in every realisation, and PCF is mixed. This is the paper's qualitative claim:
  JCF keeps or improves gCNR where receive-only coherence weights lose it, and more so with
  aberration.
* **With 11 angles over ±10°, nothing is consistent.** No method gains in every realisation.
  JCF's transmit coherence needs a wide angle span to tell clutter from speckle.
* **The size of the gain is still smaller than the paper's.** It is at most +0.063 over DAS on
  this simple simulator, and the paper describes a clear gain. The remaining differences: no
  reverberation clutter or motion here, a single thin screen instead of a distributed body wall,
  and only 4 realisations (the spread between screens, up to 0.05, is as large as the gain).

## gCNR estimator fix found on the way

The first JCF run reported gCNR 0.72. The histogram used 256 linear bins between the smallest
and largest envelope value. JCF images span ~100 dB, so almost every speckle and cyst sample fell
into the lowest bin and the overlap was grossly overestimated. gCNR is invariant to monotonic
transforms, so `gcnr()` now bins non-negative data in log amplitude (test
`Contrast.GcnrOfHighDynamicRangeAmplitudesIsNotABinningArtefact`). For the other methods the
change is at most +0.014 (SCF 0.879 → 0.893); for JCF it is 0.72 → 0.965. The README table and
the noise sweep were regenerated with it.
