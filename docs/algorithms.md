# How the beamformers work

This page explains every reconstruction method in the library: the equation, the idea behind it,
what it costs, and how it behaved on the Field II data of the README table. It is for a reader
who knows what an ultrasound image is but has not met these methods. The per-method pages
(linked in each section) hold the derivations, the checks and the full numbers.

Notation used throughout:

* Element n (of N active elements) receives the delayed sample s_n of one pixel. "Delayed" means
  the sample was taken at the time of flight from the transmit to the pixel and back to that
  element, so an echo from the pixel lines up across all channels.
* w_n is the receive apodization (a Hann window over the f-number aperture).
* For plane-wave compounding the samples of the M transmit angles are summed per element before
  the combiner sees them. The exception is JCF, which needs them apart.

All numbers below come from the README table (Field II, 128-element probe, 11 plane waves
−10°…10°, f# 1.5, anechoic 3 mm cysts, point wires). Times are per frame on a 4-core VM.

## 1. The shared pipeline

Every method except f-k migration and UBP uses the same five steps, so the comparison only differs in
step 3 ([DESIGN.md](DESIGN.md)).

1. **Time of flight.** For a plane wave steered by θ and a pixel (x, z):
   `τ = (x sin θ + z cos θ + (L/2)|sin θ|) / c + sqrt((x − x_n)² + z²) / c`, where L is the array
   length (the term (L/2)|sin θ| makes the first element fire at t = 0).
2. **Delay and interpolate.** Read channel n at τ·f_s with linear interpolation. The receive
   aperture is |x_n − x| ≤ z / (2 f#), never narrower than about two elements.
3. **Combine** the delayed samples of the pixel. This is the method.
4. **Detect.** Take the envelope with a Hilbert transform along depth. Coherence images (SLSC)
   and amplitude outputs (JCF) skip this step.
5. **Display.** Normalise to the image maximum, log-compress to 60 dB, then compute the metrics
   on fixed regions.

Steps 1–2 are the expensive part and are shared. They are the target of the optimisation
roadmap: v0 → v3 is 8.3× faster for the same image (README, [benchmarks.md](benchmarks.md)).

## 2. Delay-and-sum (DAS), the baseline

`y = Σ_n w_n s_n`

* **Idea:** echoes from the pixel add in phase. Echoes from elsewhere arrive at different delays
  on each element and partly cancel.
* **Cost:** one multiply-add per channel and transmit. The whole image takes 48 ms with the AVX2
  kernel (v3).
* **Here:** lateral FWHM 0.86 mm (theory for this aperture: 0.93 mm), CNR 3.04, gCNR 0.96.
* **Limits:** side lobes and clutter are only as low as the apodization makes them. Resolution is
  set by the aperture (f-number) and the pulse length.
* **Sources:** Perrot et al. 2021, Prakash et al. eq. 5. Checked against first principles in
  [validation.md](validation.md).

## 3. Coherence-weighted DAS

These methods multiply DAS by a number between 0 and 1 that says how much the channels agree.
Where the channels agree (a real echo) the weight is near 1. Where they disagree (side lobes,
clutter, noise) it is small. They keep the DAS delays and add little cost, which is why
commercial and FPGA beamformers use them.

| Method | Weight | What "agree" means | Lateral FWHM | CNR | gCNR | Time |
|---|---|---|---|---|---|---|
| DAS | 1 | – | 0.861 | 3.04 | 0.96 | 0.24 s |
| CF | \|Σ v\|² / (N Σ v²) | coherent vs total energy | 0.693 | 3.05 | 0.96 | 0.25 s |
| GCF (M0 = 1) | energy at \|k\| ≤ M0 of the aperture spectrum / total | low spatial frequencies count as coherent | 0.840 | **3.59** | **0.98** | 0.41 s |
| SNRD | CF / (CF + η(1 − CF)) | CF softened where the SNR is high | 0.713 | 2.62 | 0.95 | 0.27 s |
| SCF | \|1 − sqrt(1 − mean(sign s)²)\| | signs agree (1-bit) | 0.501 | 1.97 | 0.89 | 0.30 s |
| PCF | 1 − std(phase) / (π/√3) | phases agree | **0.479** | 2.98 | 0.96 | 1.01 s |
| JCF (α = 2) | CF across transmits × CF across elements, per sample | both transmit and receive agree | 0.493 | 1.09 | 0.96 | 1.35 s |

v_n = w_n s_n. CNR is on the 60 dB image, gCNR on the envelope. Times are from the run behind the
README table (4-core VM, ±10 % between runs).

* **CF** (Mallart & Fink 1994; Prakash eq. 15) is the ratio of coherent to incoherent energy. It
  is the reference that the others refine.
* **GCF** (Li & Li 2003) computes the FFT of the aperture data and counts the lowest spatial
  frequencies (|k| ≤ 1) as coherent, not just DC. Speckle is only partly coherent, so it is
  darkened less than by CF. The result is the best amplitude-domain CNR here (+18 %; the paper
  reports +16 to +41 %). [gcf.md](gcf.md)
* **SNRD** (Wang & Li 2014; Prakash eq. 17) estimates the SNR from CF and relaxes the weight where
  the signal is strong, so speckle is not darkened as much as with CF. [snrd.md](snrd.md)
* **SCF** (Camacho 2009; Prakash eq. 19) uses only the sign bit of each channel. It is cheap in
  hardware and narrows the main lobe a lot, but it roughens speckle (CNR 1.97).
* **PCF** (Camacho 2009) uses the phase of the delayed analytic signal. Each channel's Hilbert
  transform is delayed by the same engine, as a second "element" at the same position. It gives
  the narrowest main lobe of this family and keeps the DAS CNR. [pcf.md](pcf.md)
* **JCF** (Khetan & Mertz 2025) is the only method that looks at the transmits separately. Each
  sample s_mn (transmit m, element n) is weighted by the coherence of its row and of its column.
  For α = 2 the weight is exactly CF_transmit × CF_receive, so the computation factorises and
  costs O(MN) per pixel. It gives the highest SBR of all methods (21 000 vs 106 for DAS).
  * Speckle drops 50 dB below the maximum, so on a 60 dB display it is clipped and CNR collapses
    (1.09), while gCNR, which does not depend on the display mapping, is unchanged.
  * The paper's gCNR gain did not appear on this clean 11-angle data (open item). [jcf.md](jcf.md)

**Takeaway:** coherence weights suppress side lobes and noise in empty regions very well. The
noise floor around point targets is 20–35 dB lower than DAS ([noise.md](noise.md)). They do not
make speckle and a noisy cyst easier to separate: gCNR breaks down at about the same channel SNR
as DAS (CF −10.9 dB, DAS −8.9 dB, JCF −7.5 dB).

## 4. Nonlinear channel compression: pDAS, DMAS, F-DMAS

These methods change the samples before summing them, so coherent echoes gain relative to
incoherent ones.

* **pDAS** (Shen & Hsieh 2015; Prakash eq. 7): `y = sign(S)|S|^p`, where
  `S = Σ_n sign(v_n)|v_n|^(1/p)` and v_n = w_n s_n. Taking the p-th root compresses large samples, and the
  p-th power restores the scale after the sum.
  * p = 2: FWHM 0.65 mm, CNR 3.21 (better than DAS).
  * p = 3: FWHM 0.59 mm, CNR 1.86 (speckle fragments).
* **DMAS** (Matrone et al. 2015; Prakash eq. 8): `y = Σ_{i<j} ŝ_i ŝ_j`, where ŝ = sign(v)·sqrt|v| and v_n = w_n s_n.
  Every pair of channels is multiplied, which acts like a correlation over the aperture and
  squares the effective aperture.
  * The double sum is computed in O(N) as ((Σ ŝ)² − Σ ŝ²)/2. That is an interview-grade identity:
    O(N²) pairs, O(N) work.
  * Multiplying two signals at f0 gives components at 0 and 2 f0. Without a filter, the baseband
    part smears every target in depth (gCNR 0.63).
  * **F-DMAS** band-passes the beamformed RF around 2 f0 to remove it: FWHM 0.66 mm, CNR 2.88,
    gCNR 0.96.

## 5. Adaptive beamforming: MV, EIGMV and GSC

Instead of a fixed window, MV (Capon; Synnevåg et al. 2007; Prakash eq. 9) chooses per pixel the
weights that minimise the output power while keeping unit gain on the pixel:

`w = R⁻¹ a / (aᵀ R⁻¹ a)`, with a = 1 because the samples are already delayed.

* **Covariance R.** It is estimated from overlapping subarrays of length L = N/2 (spatial
  smoothing). Diagonal loading of 0.01·tr(R)/L keeps it invertible.
* **Solver.** The code uses its own Cholesky solve, with no LAPACK dependency.
* **EIGMV** (Asl & Mahloojifar 2010; Prakash eq. 10) projects w onto the dominant eigenvectors of
  R (those with λ ≥ 0.5·λ_max), using the library's own Householder + QR eigensolver.

Results here:

* MV gives the narrowest main lobe of all methods: lateral FWHM 0.22 mm, 3.9× narrower than DAS.
* The two-point test shows FWHM overstates MV's resolution by 2.2×: two wires are separated at
  0.33 mm, not 0.15 mm ([validation.md §3.1](validation.md#31-two-point-resolution-sparrow-study)).
* Without temporal averaging, MV's speckle is poor (gCNR 0.76). EIGMV restores it (0.94) but is
  the slowest method (~35 s per frame), because it runs an eigen-decomposition per pixel.
* **MV on the analytic signal** (`mv_iq`; Holfort et al. 2009 treat MV as a narrowband method
  with complex weights) uses the Hilbert-transformed channels and a Hermitian covariance.
  Real-valued MV breaks the image of two targets that are not in phase into several maxima;
  `mv_iq` keeps two. It separates two in-phase targets at 0.24 mm (MV 0.33, DAS 0.75) and has
  FWHM 0.115 mm on the wires, at ~30× the cost of DAS.
  [adaptive.md](adaptive.md#mv-on-the-analytic-signal-mv_iq)
* **Temporal averaging** (`mv_iq_ta`; Synnevåg et al. 2009) also averages R over 17 depth rows
  (about one pulse length). This fixes the speckle (gCNR 0.73 → 0.94, CNR 1.50 → 2.74) and keeps
  a 6× narrower main lobe than DAS (0.143 mm). It is EIGMV's speckle quality without the
  eigen-decomposition (~50× DAS against ~160×). [adaptive.md](adaptive.md#temporal-averaging-mv_iq_ta)
* **GSC** (Griffiths & Jim 1982; Prakash eq. 12) writes MV as a fixed DAS path minus an
  adaptive path. A blocking matrix (Bᵀa = 0) removes the focus signal, and a Wiener filter
  predicts the DAS output from what is left. For the same covariance it gives exactly MV's
  weights: images equal to −253 dB at 1.1–1.2× the cost. It is the form used for LMS and hardware
  adaptation. [adaptive.md](adaptive.md#generalized-sidelobe-canceller-gsc-eq-12)
* MV is the least noise-robust method: its gCNR falls below 0.5 already at −0.3 dB channel SNR,
  because the covariance of one pixel is mostly noise. [adaptive.md](adaptive.md)

## 6. Coherence imaging: SLSC

SLSC (Lediju et al. 2011; Prakash eq. 11) does not display amplitude at all. It displays how
similar neighbouring channels are:

`R(m) = mean_i corr(s_i, s_{i+m})` over an axial kernel, and `SLSC = Σ_{m=1..M} R(m)` with
M = 0.2·N (short lags only).

* **Why it helps:** speckle is partially coherent at short lags (van Cittert–Zernike theorem).
  Noise and the inside of an anechoic cyst are not, whatever their amplitude.
* **Results here:** cysts turn black (CNR 10.1, gCNR 1.00), and SLSC is by far the most
  noise-robust method (gCNR collapses at −17 dB, about 8 dB after DAS).
* **Price:** a point target is wide (1.95 mm), because every echo of one scatterer is coherent,
  side lobes included.
* **Implementation:** prefix sums along depth make the axial kernel O(1) per row. [slsc.md](slsc.md)

## 7. Fourier domain: Stolt f-k migration

f-k migration (Garcia et al. 2013) reconstructs in the frequency domain, without per-pixel
delays:

1. FFT the channel data in time and along the array.
2. Remap the temporal frequency to depth wavenumber. An "exploding reflector" model makes a
   steered plane wave look like a one-way problem.
3. Inverse FFT.

* **Cost:** O(N log N) instead of pixels × channels. Here it takes 0.71 s against 0.29 s for the
  optimised DAS, with the default 2× zero padding in time and along the array and 4× lateral upsampling.
* **Results here:** lateral FWHM 0.52 mm, wires within 18 µm of the DAS peaks, CNR 2.58.
* **Limit:** the exploding-reflector approximation loses coherence at wide apertures (beyond
  about f# 1). Without apodization its CNR is below DAS (2.58). With a Hann window on the receive
  angle in the f-k spectrum, matched to the DAS f-number, it is comparable to DAS (CNR 2.93 vs 3.04
  at f# 1.5). [fkmig.md](fkmig.md)

### Photoacoustic: universal back-projection (UBP)

UBP (Xu & Wang 2005) is the analytic reconstruction for photoacoustic data: one-way, no transmit.
Two changes from DAS:

* It back-projects b = p − t ∂p/∂t: a time-weighted derivative, i.e. a ramp filter.
* It weights each element by the solid angle it subtends at the pixel (z/R³ for a linear array)
  instead of an apodization window, normally over the full aperture.

* **Results here:** k-Wave absorbers at 27.5 mm separate at 0.39 mm, against 1.12 mm for DAS at
  f# 1.5 and 0.41 mm for DAS with every element. Most of the gain is the aperture; the filter
  adds 8–12 %. The background is higher (SBR 41 vs 50). [ubp.md](ubp.md)

## 8. Which one to use

| Goal | Method | Why |
|---|---|---|
| Real-time, FPGA, golden reference | DAS (fixed point: [fixed_point.md](fixed_point.md)) | Linear, cheapest; 12-bit ADC + 6 fractional delay bits give 57.5 dB SQNR |
| Cleaner image at almost no cost | CF or GCF | One extra ratio per pixel; GCF keeps speckle better |
| Sharpest points, few targets (wires, defects, NDT flaws) | PCF, JCF, or MV | Narrowest lobes, highest SBR; MV resolves two wires at 0.33 mm |
| Lesion detection in speckle, low SNR | SLSC | Highest CNR and noise tolerance; poor point resolution |
| Smooth speckle with some resolution gain | pDAS (p = 2), F-DMAS | CNR at or above DAS, main lobe 20–25 % narrower |
| Large data, frequency-domain processing | f-k migration | No per-pixel delays; check the aperture limit |
| Photoacoustic data, analytic reference | UBP | Paper-standard PA reconstruction; full aperture and ramp filter, higher background |

## 9. The metrics

* **FWHM:** −6 dB width of a point target, laterally and axially. It measures resolution for an
  isolated point only; see the Sparrow test for two points.
* **SBR:** mean in a 0.5 mm disc on the point / std of a 1.5–2.5 mm annulus (Prakash eq. 20). It
  measures how far the side lobes and clutter sit below the target.
* **CNR:** |μ_in − μ_out| / sqrt(σ_in² + σ_out²) on the 60 dB log image. It depends on the display
  dynamic range (Rindal et al. 2019).
* **gCNR:** 1 − overlap of the inside and outside histograms (0 = indistinguishable,
  1 = perfectly separable). It does not change under any monotonic display mapping, so it is the
  fairest contrast metric for nonlinear methods. Envelopes are binned in log amplitude for that
  reason ([jcf.md](jcf.md#gcnr-estimator-fix-found-on-the-way)).
* **Sparrow two-point resolution:** the smallest separation at which two equal targets show a
  dip between them (Prakash §2.6).
