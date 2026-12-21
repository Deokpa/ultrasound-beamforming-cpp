# Validation: are the beamformers right?

Before speed, the question is whether each method computes what its paper defines, and whether
the numbers it gives are physically plausible and in line with the literature. This page
collects four kinds of evidence, from strongest to weakest:

1. **Physics:** DAS against first-principles predictions of the point-spread function (PSF).
2. **Independent re-implementation:** every combiner rewritten in NumPy directly from the
   papers' equations, sharing no code with `src/`, and compared with the C++ images.
3. **Literature trends:** relative effects (method vs DAS) compared with the original
   ultrasound papers and with Prakash et al. 2024.
4. **Open items:** what cannot be checked yet and what it needs.

Data: the Field II point and cyst phantoms used throughout (128 elements, 0.298 mm pitch,
5.208 MHz, 11 plane waves from −10° to 10°, f-number 1.5, Hann receive window).

```bash
python3 scripts/validate/das_check.py       # 1 + DAS part of 2
python3 scripts/validate/methods_check.py   # 2 for all methods (about 20 s)
```

## 1. DAS against physics

| Quantity | C++ (mean of targets) | Independent NumPy DAS | Prediction | Agreement |
|---|---|---|---|---|
| Lateral FWHM | 0.861 mm (0.78–0.90) | 0.858 mm | 0.926 mm (effective aperture) | −7 % on average, −3 to −16 % per target |
| Axial FWHM | 0.223 mm (6 isolated targets) | 0.222 mm | 0.226 mm (raw echo width × c/2) | −1 % |
| Peak position | lateral −15 to +36 µm, axial −10 to +42 µm | – | true target position | < λ/7 (λ = 0.296 mm) |

* **Axial resolution** of DAS should equal the length of the two-way pulse. The prediction is
  the −6 dB width of the envelope of the raw echo on the element above the target, before any
  beamforming, times c/2. It varies with depth (0.18–0.26 mm, Field II's near-field pulse shape),
  and the image follows it target by target: 0.209/0.209, 0.216/0.224, 0.179/0.179,
  0.255/0.261, 0.244/0.244 and 0.237/0.237 mm (image/pulse). Targets on the 25 mm row are left
  out of this comparison because echoes of neighbouring targets overlap their raw pulse.
* **Lateral resolution** is predicted from the two-way effective aperture. The prediction is the
  transmit angular span of the 11 plane waves combined with the Hann-weighted receive aperture at
  f-number 1.5, summed over the measured echo spectrum. It ignores element directivity and the
  near field, so it is the same at every depth. The measured width is 3–16 % narrower and varies
  with depth, which is the size of effect those simplifications can explain.
* **Positions:** peaks fall within one grid step (λ/3 laterally, λ/16 axially) of the true
  targets, so the delay model (steered plane wave, t0 per transmit, receive path) is right.

Absolute numbers from other ultrasound studies do not transfer, because probe, frequency,
f-number and compounding all differ. For scale: Matrone et al. 2015 report 0.21 mm (−6 dB) for
a focused 12 MHz linear array with 64 receive elements at 15 mm. Our 5.2 MHz, f-number 1.5
plane-wave setup gives 0.86 mm, and λ·F# scales the 12 MHz value by about 3.4.

## 2. Independent re-implementation (all methods)

`scripts/validate/methods_check.py` builds the delayed channel data in NumPy (float64), applies
each combiner as written in its paper, and runs on the C++ image grid around every point target.

* The DMAS double sum is computed explicitly over i < j, while C++ uses the O(N) identity.
* SLSC correlations are computed per lag with plain loops.
* PCF takes the phases from `scipy.signal.hilbert` + the same delays; C++ delays a Hilbert-
  transformed copy of every channel through the unchanged delay engine (`with_quadrature`).
* JCF keeps the transmits apart (`channel_cube` returns s[x, z, transmit, element]) and forms the
  row and column sums of eq. 4 with NumPy reductions; C++ uses the per-transmit scalar engine
  (`beamform_per_transmit`).
* MV uses `numpy.linalg.solve`, while C++ uses its own Cholesky solver.
* EIGMV uses `numpy.linalg.eigh` (LAPACK), while C++ uses its own Householder + implicit-QR eigensolver.

| Method | Lateral FWHM, C++ | Lateral FWHM, NumPy | Largest image difference near the targets |
|---|---|---|---|
| DAS | 0.861 mm | 0.861 mm | −76 dB |
| DAS+CF | 0.693 | 0.693 | −60 dB |
| DAS+GCF | 0.840 | 0.840 | −65 dB |
| DAS+JCF | 0.493 | 0.493 | −136 dB |
| DAS+PCF | 0.479 | 0.479 | −68 dB |
| DAS+SCF | 0.501 | 0.502 | −48 dB |
| DAS+SNRD | 0.713 | 0.713 | −56 dB |
| p-DAS (p=2) | 0.652 | 0.653 | −56 dB |
| p-DAS (p=3) | 0.591 | 0.591 | −52 dB |
| DMAS | 0.735 | 0.733 | −20 dB (edge of window; median −51 to −73 dB) |
| F-DMAS | 0.664 | 0.664 | −84 dB |
| MV | 0.222 | 0.225 | −20 dB (isolated pixels; median −86 dB, 99th percentile −39 dB) |
| MV (I/Q) | 0.115 | 0.116 | −25 dB (isolated pixels, as for MV) |
| MV (I/Q, TA) | 0.143 | 0.143 | −30 dB |
| EIGMV | 0.223 | 0.226 | −20 dB (isolated pixels; median −90 dB, 99th percentile −41 dB) |
| SLSC | 1.956 | 1.956 | −132 dB |

The image difference is the largest |NumPy − C++| within ±0.5 mm of each target, both images
normalised to their local peak. JCF and SLSC are compared without a Hilbert envelope (their
output is already an amplitude), so only float32 rounding remains.

* **SLSC (fixed 12-15):** after the PCF change the script built its cube from the analytic signal
  and took its real part. The FFT round trip leaves ~1e-16 where every channel is zero, and
  SLSC's normalised correlation turns that into ±1, so the check reported −25 dB. The real part
  is now kept bit-exact and the check is back at −132 dB. The C++ SLSC was never affected.

* **DMAS:** the −20 dB is at the axial edge of the local window. Unfiltered DMAS has a large
  baseband term, and the Hilbert transform of a short window differs there from that of the full
  column. Elsewhere the median difference is below −50 dB.
* **MV:** a few pixels differ by up to 10 %. Part of this is the aperture edge: an element whose
  Hann weight is ~1e-8 counts as active in one implementation and not in the other. MV is
  unapodized and its subarray length is half the active count, so one extra element changes the
  solution. Excluding weights below 1e-4 brings the worst pixel from −29 to −33 dB. The rest is
  float32 (C++) vs float64 (NumPy) on an ill-conditioned covariance. Resolution is not affected
  (0.222 vs 0.225 mm).
* **EIGMV:** the differences match MV's. The worst pixels are the same, and only 0.9 % of
  pixels (MV 1.1 %) differ by more than −40 dB. EIGMV can also differ where an eigenvalue lies near
  the threshold γ·λmax: there, float32 (C++ delayed samples) vs float64 can change the subspace size. Near the targets,
  2.9 % of pixels have an eigenvalue within 1 % of the threshold. The signal subspace kept with
  γ = 0.5 is small: 1 eigenvector in 37 % of the pixels, 2 in 48 %, 3–4 in 14 %, 5 or more in 1 %.
  EIGMV therefore projects the MV weights onto one or two dominant directions. This is consistent
  with its speckle being closer to DAS (gCNR 0.94 vs MV 0.76) while the main lobe stays as narrow
  as MV's.

Conclusion: every method computes its published definition. The resolution numbers in the
README are not artefacts of the C++ implementation.

### Definitions checked against the papers

| Method | Definition implemented | Source |
|---|---|---|
| CF | \|Σv\|² / (N Σv²) × DAS | Prakash eq. 15 |
| GCF | Σ_{\|k\|≤M0} \|P(k)\|² / (N Σv²) × DAS, P = DFT across the active aperture, M0 = 1 | Li & Li 2003 |
| PCF | max(0, 1 − γ min(std φ, std φᵃ) / (π/√3)) × DAS, φ = phase of the delayed analytic channels, γ = 1 | Camacho et al. 2009 |
| SCF | \|1 − √(1 − b̄²)\|^p × DAS, b = sign of the channel, p = 1 | Prakash eq. 19 |
| SNRD | CF / (CF + η(1 − CF)), η from tanh of Ps/Pn | Wang & Li 2014; Prakash eqs. 17–18 |
| p-DAS | (Σ sign·\|v\|^(1/p))^p with sign restored | Prakash eq. 7 |
| DMAS / F-DMAS | Σ_{i<j} sign(v_i v_j)√\|v_i v_j\|; F-DMAS adds a band-pass at 2 f0 | Matrone et al. 2015; Prakash eq. 8 |
| MV / EIGMV | Subarray L = M/2, loading 0.01·tr(R)/L, a = 1; EIGMV keeps λ ≥ 0.5 λmax | Synnevåg et al. 2007; Asl & Mahloojifar 2010 |
| MV (I/Q) | Same on the delayed analytic signal: Hermitian R, output \|wᴴx̄\| | Holfort et al. 2009 (MV as narrowband, complex weights) |
| MV (I/Q, TA) | MV (I/Q) with R also averaged over 2K+1 = 17 depth rows (about one wavelength) | Synnevåg et al. 2009 (temporal averaging) |
| SLSC | Σ_{m=1..M} mean normalised correlation at lag m, M = 0.2 N, kernel ≈ 1 λ | Lediju et al. 2011; Prakash eq. 11 |

Deliberate deviations from the papers:

* **MV:** no temporal (axial) averaging of the covariance (Synnevåg et al. average over a few
  samples). This lowers speckle quality (MV gCNR 0.76) and noise robustness, as
  [docs/noise.md](noise.md) shows.
* **SLSC:** the kernel is given in rows, so it equals one wavelength only on the λ/16 grid that
  `usbf run` uses.

## 3. Literature trends

### Original ultrasound papers (direction and size of the effect vs DAS)

| Effect | Paper (their setup) | This repository | Consistent? |
|---|---|---|---|
| F-DMAS −6 dB lateral width | Matrone 2015: 0.21 → 0.20 mm at focus, 0.39 → 0.35 mm at 30 mm (−5 to −10 %) | 0.86 → 0.66 mm (−23 %) | Same direction, larger here (weaker transmit focus of ±10° plane waves) |
| F-DMAS cyst contrast | Matrone 2015: −44.4 → −60.9 dB (deeper) | −27.3 → −28.9 dB | Same direction |
| F-DMAS CNR | Matrone 2015: 1.8 → 1.3 (lower) | 3.04 → 2.88 (lower) | Yes |
| SLSC CNR on a 3 mm lesion | Lediju 2011, phantom: 1.6 → 6.0–6.9 (×4) | 3.0 → 10.1 (×3.3), anechoic Field II cyst | Yes |
| SLSC under channel noise | Lediju 2011: B-mode CNR unchanged, SLSC CNR 1.2 → 2.2 with noise 10 dB below the signal | SLSC keeps gCNR 1.00 to 0 dB SNR, DAS falls to 0.84 | Yes |
| SLSC on point targets | Lediju 2011: points "largely absent", low conspicuity | Point FWHM 2.3× DAS, SBR lower than DAS | Yes (same mechanism: coherence is amplitude-independent) |
| GCF cyst CNR | Li & Li 2003, M0 = 1–2: CNR +16 to +41 % (simulation and phantom, with and without phase aberration; conference version, IUS 2002) | 3.04 → 3.59 (+18 %), contrast −27.3 → −36.7 dB | Yes (same range; no aberration here) |
| JCF gCNR | Khetan & Mertz 2025: gCNR rises clearly with α, other coherence weights do not raise it (phantom and in vivo, 45–75 angles over ±10–24°; values only in their figures) | Field II 11 angles: 0.962 → 0.965. Built-in simulator, 75 angles over ±24°: DAS 0.907, CF 0.879, JCF 0.920 (clean); 0.682 / 0.726 / 0.717 at 0 dB | Partly: over wide spans JCF is the only coherence weight that does not lose gCNR; the clear gain over DAS is not reproduced (open) |
| JCF resolution | Khetan & Mertz 2025: peak widths similar to DAS | Lateral FWHM 0.86 → 0.49 mm, axial 0.24 → 0.19 mm, SBR 106 → 21 000 | Different: narrower here |
| PCF side lobes and beam width | Camacho 2009: grating and side lobes suppressed, narrower beam | FWHM 0.86 → 0.48 mm, SBR 106 → 653, CNR kept (3.04 → 2.98) | Same direction (their numbers not re-checked) |
| MV main lobe | Synnevåg 2007: much narrower than DAS; speckle needs temporal averaging | 0.86 → 0.22 mm; gCNR 0.76 without averaging. With temporal averaging over 17 rows (MV on the analytic signal, `mv_iq_ta`): gCNR 0.94 and CNR 2.74 (DAS 0.96, 3.04) at lateral FWHM 0.14 mm | Yes (qualitative; their numbers not re-checked here) |

### Prakash et al. 2024 (photoacoustic, in-vitro tubes, Table 2 star ratings)

Prakash et al. image photoacoustic sources with one-way propagation, in vitro, and report SBR
and a Sparrow two-point resolution only as star ratings and figures. Their absolute numbers
cannot be compared with pulse-echo ultrasound, so this table compares rankings only.

| Criterion | Prakash 2024 | This repository (plane-wave US, Field II) | Agree? |
|---|---|---|---|
| Highest SBR | pDAS, DMAS (★★★★) | DAS+CF 858, pDAS3 647, pDAS 501, F-DMAS 359 | Yes for pDAS. Their images are band-passed after reconstruction, so their DMAS matches our F-DMAS; our unfiltered DMAS is lowest (35) |
| Lowest SBR | DAS, MV, EIGMV, SLSC (★) | DAS 106, SLSC 72, MV 40 | Yes |
| Noise tolerance good | pDAS, DMAS, SLSC, GSC, FD | SLSC best (−17 dB), CF/F-DMAS/pDAS 1–2 dB better than DAS | Yes, except GSC: with MV's covariance and loading it is the MV solution (images equal to −253 dB), so it shares MV's poor noise tolerance; their GSC settings are not given ([adaptive.md](adaptive.md#generalized-sidelobe-canceller-gsc-eq-12)) |
| Noise tolerance poor | DAS, MV, EIGMV, TR | MV worst (−0.3 dB), DAS −8.9 dB. On a k-Wave PA absorber (point gCNR): MV −15.9 dB, EIGMV −24.5, DAS −27.4, against SLSC −36.5 and F-DMAS −34.1 ([noise.md](noise.md#photoacoustic-sources-k-wave-the-setting-of-prakash-et-al)) | Yes for MV and EIGMV. DAS ranks above MV and EIGMV in both studies, not at the bottom |
| Best resolution | DAS, UBP, pDAS (★★★★, Sparrow) | MV/EIGMV best by FWHM and by two-point dip; DAS and SLSC among the widest by two-point dip | **No** for MV, see below |

**The resolution disagreement is partly a difference of metric.** Prakash et al. use Sparrow's
criterion (two point sources moved apart in 1 µm steps until a dip appears between them) and
argue that single-point FWHM is biased for nonlinear and adaptive methods. Section 3.1 repeats
their two-point test.

### 3.1 Two-point resolution (Sparrow study)

`usbf sparrow` simulates two equal point targets at 27.5 mm depth (11 plane waves −10°…10°,
f# 1.5, noise-free built-in simulator), separated laterally by *s*. The lateral profile is the
envelope maximum over ±λ in depth, sampled every λ/40 (7.7 µm). The dip is
1 − valley / min(left peak, right peak). The peaks are taken over s/4 ≤ |x| ≤ s and the valley
over |x| ≤ s/4, so ripple elsewhere cannot count as a resolved pair (`pair_dip`). The smallest *s*
with a dip above a level is found by a 50 µm scan, then bisection to 1 µm. Data:
[results/sparrow.csv](results/sparrow.csv). Reproduce with `./build/usbf sparrow`.

Two levels are reported:

* **Sparrow** is the first dip above 0.1 %. Sparrow's criterion assumes a single-peaked main
  lobe. It is left empty when one target alone already has a dip of 0.1 % or more inside its
  −6 dB lobe (`lobe_dip`, last column). Otherwise the test cannot tell two targets from the
  method's own ripple.
* **19 % dip** is the dip of two incoherent sinc² PSFs at Rayleigh's separation. It is defined for
  every method, so the comparison below uses it.

| Method | Single-point FWHM (mm) | Sparrow (mm) | 19 % dip (mm) | 19 % dip / FWHM | Single-target lobe dip |
|---|---|---|---|---|---|
| DAS | 0.683 | 0.559 | 0.748 | 1.10 | 0 |
| DAS+CF | 0.563 | 0.258 | 0.622 | 1.11 | 0 |
| DAS+GCF | 0.662 | 0.539 | 0.719 | 1.09 | 0 |
| DAS+JCF | 0.403 | – | 0.683 | **1.69** | 1.2 % |
| DAS+PCF | 0.366 | 0.470 | 0.505 | **1.38** | 0 |
| DAS+SCF | 0.448 | – | 0.491 | 1.09 | 4.0 % |
| DAS+SNRD | 0.655 | 0.532 | 0.690 | 1.05 | 0 |
| pDAS (p=2) | 0.564 | 0.478 | 0.606 | 1.08 | 0.05 % |
| pDAS (p=3) | 0.508 | – | 0.545 | 1.07 | 1.2 % |
| DMAS | 0.560 | 0.477 | 0.598 | 1.07 | 0 |
| F-DMAS | 0.588 | – | 0.555 | 0.94 | 5.2 % |
| MV | 0.148 | – | 0.327 | **2.20** | 1.8 % |
| MV (I/Q) | 0.047 | 0.208 | 0.238 | **5.09** | 0 |
| MV (I/Q, TA) | 0.050 | 0.216 | 0.306 | **6.19** | 0 |
| EIGMV | 0.149 | – | 0.335 | **2.25** | 1.9 % |
| SLSC | 1.614 | – | 0.752 | **0.47** | 4.6 % |

Findings:

* **FWHM overstates MV's resolution by a factor of 2.2.** By FWHM, MV is 4.6× sharper than DAS.
  By the two-point test it is 2.3× better (0.33 vs 0.75 mm). For the linear and mildly nonlinear
  methods (DAS, CF, GCF, SNRD, pDAS, DMAS), the two-point distance is 1.05–1.11× FWHM. This
  supports Prakash's point that single-point FWHM is biased for adaptive methods.
* **The same bias hits the strongest coherence weights.** JCF's FWHM (0.40 mm) suggests it is 1.7×
  sharper than DAS, but two targets are separated at 0.68 mm, only 9 % better than DAS. PCF keeps
  more of its advantage (0.50 mm, 1.38× its FWHM). A weight computed from the coherence of the
  whole aperture is high on each target and low between them only when the two echoes do not
  overlap on the channels. Once they overlap, the weight is low on both, so the pair is not
  separated earlier than in DAS. That reading fits the numbers but was not tested separately.
* **MV and EIGMV still resolve two points best here.** The ranking does not flip to Prakash's
  "DAS among the best". Likely reasons, not tested here: Prakash et al. image photoacoustic sources
  (one-way, no plane-wave compounding, broadband sources) with a different array and depth. Their
  MV may also be set up differently (subarray length, loading). This disagreement stays open.
* **SLSC is the opposite case.** Its FWHM (1.61 mm) is wide because the coherence is computed over
  an axial kernel, but two targets are separated at 0.75 mm, about the same distance as DAS.
* **Sparrow (dip > 0.1 %) is fragile for nonlinear methods.** Seven of the 15 methods show a small
  dip (1–5 %) inside the main lobe of a single target, so Sparrow's limit is not defined for them.
  For DAS+CF the dip is not monotonic in *s*: a 0.1–1 % dip appears at 0.26 mm, but 19 % is only
  reached at 0.62 mm. Prakash et al. report Sparrow for all methods; whether their
  images had the same in-lobe ripple is not known here.
* Limits of the table above: one depth, noise-free and coherent targets (in phase at equal
  depth). The profile takes the maximum over ±λ in depth, which favours methods whose peak moves
  slightly in depth. The next subsection varies these conditions.

#### Depth, relative phase and channel noise

`scripts/sparrow_sweep.sh` repeats the test at 15 and 40 mm, with the second target shifted in
depth by λ/8 or λ/4 (90° and 180° two-way phase, `--dphase`), and with channel noise at −10, −20
and −30 dB (`--snr`, seed 1). The noise SNR is defined, as in [noise.md](noise.md), against the
mean power of all channel samples, silence included. For sparse point data the echoes therefore
stand well above the noise. For scale, in the Field II noise sweep −30 dB puts the DAS noise floor
around the wires 20 dB below their peak. Data: [results/sparrow_conditions.csv](results/sparrow_conditions.csv).

Separation (mm) at which the dip reaches 19 %:

| Method | 27.5 mm | 15 mm | 40 mm | 90° | 180° | −10 dB | −20 dB | −30 dB |
|---|---|---|---|---|---|---|---|---|
| DAS | 0.748 | 0.749 | 0.749 | 0.594 | 0.181 | 0.752 | 0.758 | 0.767 |
| DAS+CF | 0.622 | 0.621 | 0.623 | 0.411 | 0.134 | 0.624 | 0.626 | 0.624 |
| DAS+PCF | 0.505 | 0.498 | 0.507 | 0.274 | 0.085 | 0.498 | 0.492 | 0.476 |
| DAS+JCF | 0.683 | 0.680 | 0.683 | 0.487 | 0.108 | 0.686 | 0.697 | 0.702 |
| F-DMAS | 0.555 | 0.552 | 0.556 | 0.344 | 0.209 | 0.555 | 0.555 | 0.536 |
| MV | 0.327 | 0.346 | 0.313 | 0.034\* | 0.041\* | 0.333 | 0.391 | 0.303 |
| MV (I/Q) | 0.238 | 0.272 | 0.221 | 0.135 | 0.015 | 0.251 | 0.281 | 0.366 |
| MV (I/Q, TA) | 0.306 | 0.303 | 0.315 | 0.179 | 0.029 | 0.302 | 0.348 | 0.480 |
| EIGMV | 0.335 | 0.354 | 0.323 | 0.034\* | 0.041\* | 0.341 | 0.407 | 0.318 |
| SLSC | 0.752 | 0.686 | 0.745 | 0.863 | 0.947 | 0.677 | 0.600 | 0.582 |

\* Not a resolution: the real-valued MV image of these pairs breaks up into several maxima (see
"MV at 90°" below).

* **Depth:** the dynamic f-number keeps the aperture proportional to depth, so the separation of
  the linear and coherence-weighted methods does not change from 15 to 40 mm (DAS 0.748–0.749 mm).
  This is also a unit test (`TwoPoint.DynamicFNumberKeepsTheSeparationIndependentOfDepth`). MV
  varies by ±6 %.
* **Phase dominates.** In-phase targets (the table above) are the hardest case. At 180° the echoes
  cancel midway, so every amplitude method separates them far below its FWHM (DAS 0.18 mm). This
  is a property of the targets, not of resolution (unit test
  `TwoPoint.AntiphaseTargetsAreSeparatedMoreEasilyThanInPhaseTargets`). A two-point result is
  therefore only comparable when the targets' relative phase is known.
  * Prakash et al. image photoacoustic absorbers, whose relative phase is not controlled in the
    same way. This is one more condition that differs from theirs.
* **MV at 90°: the 0.034 mm was an artefact of real-valued MV, not resolution.** This was the
  open item of the previous version.
  * *The C++ result is what the method gives.* The independent NumPy MV (`methods_check.py`, real
    RF samples) on the same channel data gives the same 21 % dip at s = 34 µm as the C++ code.
  * *The image is not two targets.* `count_peaks` counts the local maxima above −6 dB within λ/2
    of the pair and ±λ in depth (`peaks_at_dip19` in the CSV). The MV image of the 90° pair at
    34 µm has 8 such maxima, spread over 180 µm in depth. One of them is the brightest pixel, and
    none sits on a target. The profile, which takes the maximum over depth per column, finds a dark
    column between two of these fragments. The in-phase pair breaks up too (7 maxima at 0.327 mm;
    at 0.35 mm the brightest pixel lies midway between the targets). Its numbers are less extreme,
    but they come from the same kind of image, so the MV (I/Q) row is the one to compare.
  * *Why.* Capon's beamformer is a narrowband method with complex weights. Holfort et al. (2009)
    apply it per frequency subband for that reason. Our `mv` uses one real RF sample per channel.
    Its covariance then depends on the instantaneous phase of each echo at that depth, so two
    overlapping echoes that are not in phase give weights that change sign from pixel to pixel.
    A single target is not affected, because there is only one echo phase.
  * *The fix: MV on the analytic signal* (`mv_iq`, [adaptive.md](adaptive.md#mv-on-the-analytic-signal-mv_iq)).
    It uses the Hilbert-transformed channels, a Hermitian covariance and |wᴴx̄| as the envelope.
    Its output does not depend on a common phase of the channels (unit test). The 90° pair has 2
    maxima, one near each target, and is separated at 0.135 mm. That is 0.57× its in-phase
    distance, the same direction as DAS (0.79×) and CF (0.66×).
  * At 180° every amplitude method separates the targets far below its FWHM, because the echoes
    cancel midway. MV (I/Q) does so at 15 µm.
  * The peak count is not a general criterion. Coherence weights (CF, JCF, SCF), pDAS/DMAS and
    SLSC also have several maxima in the window, from ripple inside the main lobe (`lobe_dip`) and
    close side lobes, mostly at the targets' depth. Only for MV do the maxima spread in depth and
    take the brightest pixel off the targets.
* **MV (I/Q) resolves best, so the ranking against Prakash's does not change.** In phase, MV (I/Q)
  separates two targets at 0.238 mm, against 0.327 mm for real-valued MV and 0.748 mm for DAS. Its
  single-point FWHM (0.047 mm noise-free) is 5× smaller than that, so FWHM overstates its
  resolution even more than for real-valued MV. Under noise it degrades faster than real-valued
  MV: 0.366 mm at −30 dB, and the image has 20 maxima there. On the Field II wires its FWHM is
  0.115 mm (MV 0.222), but its speckle is as poor as MV's (gCNR 0.73) and it costs ~30× DAS. Averaging its covariance
  over 17 depth rows (`mv_iq_ta`) restores gCNR to 0.94 at FWHM 0.143 mm, but the two-point
  distance grows to 0.306 mm (table above).
* **SLSC is the reverse.** SLSC images coherence, not amplitude, so the antiphase null between the
  targets does not show up and separation gets worse (0.75 → 0.95 mm). Noise lowers the coherence
  between the targets more than on them, so SLSC separates them earlier as noise grows
  (0.75 → 0.58 mm at −30 dB).
* **Noise down to −30 dB changes little for the others.**
  * DAS goes from 0.748 to 0.767 mm.
  * MV fluctuates between 0.30 and 0.39 mm. At −20 dB a second noise seed gives 0.349 mm instead
    of 0.391 mm, so the MV values carry about ±0.04 mm of noise.
  * MV stays the best method under every noise level tried.
* **Net effect on the Prakash disagreement.** Depth and noise do not reverse the ranking: MV
  remains about 2× better than DAS in two-point separation, and MV on the analytic signal about
  3× (0.238 vs 0.748 mm). The relative phase of the targets
  changes the amplitude methods' results 2.7–8× between in phase and antiphase, so it is the most likely of the tested conditions to
  explain a different ranking. The photoacoustic source model is tested next.

#### Photoacoustic sources (k-Wave)

The one condition of Prakash et al. not tested above was the source. A photoacoustic (PA) absorber
emits once, the wave travels one way, there is no plane-wave compounding, and the pulse is the
absorber's own broadband N-shaped wave rather than a transmitted pulse.

* **Simulation.** `matlab/kwave_pa_twopoint.m` uses k-Wave 1.4 in 2-D, a homogeneous medium at
  1540 m/s and a 50 µm grid (15 MHz maximum). Each absorber is a disc 0.1 mm across at 27.5 mm depth.
  * The probe is L7-4-like: 128 line elements 0.25 mm wide at 0.298 mm pitch, placed off-grid with
    `kWaveArray`.
  * The receive response is the same two-cycle Hann-weighted impulse at 5.2 MHz as the Field II
    script.
  * One absorber is simulated per run, at x = 0, 50, …, 600 µm. 13 runs took 55 s on the desktop
    GPU (RTX 4060).
* **Forming pairs.** Propagation is linear and the array is symmetric about x = 0, so
  `usbf pa-twopoint` builds the pair (−d, +d) as the file for +d plus the same file with its
  elements reversed. This gives separations of 0.1 to 1.2 mm in 0.1 mm steps. The 19 % crossing is
  interpolated linearly between steps.
  * Check on the built-in simulator: this procedure gives DAS 1.022 mm, and `usbf sparrow --mode pa`
    (bisection to 1 µm) gives 1.023 mm.
  * Sparrow (0.1 %) is poorly resolved by 0.1 mm steps, so only the 19 % dip is compared.
* **Data.** [results/kwave_pa_twopoint.csv](results/kwave_pa_twopoint.csv) and
  [results/kwave_pa_pairs.csv](results/kwave_pa_pairs.csv). For the built-in PA simulator (Gaussian
  pulse, point receivers): [results/sparrow_pa_builtin.csv](results/sparrow_pa_builtin.csv). The
  k-Wave files themselves are not committed.

Separation (mm) at which the dip reaches 19 %, PA sources at 27.5 mm, f# 1.5, noise-free:

| Method | k-Wave PA | Built-in PA | Plane-wave US (11 angles) |
|---|---|---|---|
| DAS | 1.121 | 1.023 | 0.748 |
| DAS+CF | 0.952 | 0.885 | 0.622 |
| DAS+PCF | 0.619 | 0.510 | 0.505 |
| DAS+SCF | 0.528 | 0.477 | 0.491 |
| pDAS (p=2) | 0.761 | 0.712 | 0.606 |
| DMAS | 0.771 | 0.676 | 0.598 |
| F-DMAS | 0.638 | 0.617 | 0.555 |
| MV | 0.318\* | 0.285\* | 0.327\* |
| MV (I/Q) | **0.248** | **0.241** | **0.238** |
| MV (I/Q, TA) | 0.294 | 0.244 | 0.306 |
| EIGMV | 0.333\* | 0.306\* | 0.335\* |
| SLSC | > 1.2 | 1.183 | 0.752 |
| UBP (all elements; [ubp.md](ubp.md)) | 0.385 | 0.359 | – |
| DAS, all elements | 0.410 | 0.363 | – |
| TR (k-Wave time reversal; [tr.md](tr.md)) | 0.427 | – | – |

\* Real-valued MV: the pair images break up into 3–8 maxima (`peaks` in the pairs CSV), as in
the pulse-echo case. MV (I/Q) has 1–2 at every separation.

* **The ranking does not flip with PA sources.** MV (I/Q) still separates two absorbers about
  4.5× closer than DAS (0.25 vs 1.12 mm). Every adaptive and coherence method stays ahead of DAS.
  With k-Wave's realistic source, element width and bandwidth, every method is 5–20 % wider than
  with the built-in simulator. The order is the same.
* PA is harder than plane-wave pulse-echo for the linear methods (DAS 1.12 vs 0.75 mm): one-way
  propagation halves the phase that the aperture sees, and there is no compounding. MV (I/Q) is
  almost unchanged (0.25 vs 0.24 mm), because its weights adapt to the data, not to a fixed window.
* JCF reduces to CF with a single PA "transmit", so it is not listed.
* Universal back-projection (UBP, the paper's PA reconstruction) is the best non-adaptive method
  here, at 0.385 mm. It uses every element, and DAS with every element is close behind (0.410 mm),
  so most of its gain over DAS at f# 1.5 is the aperture, not the t ∂p/∂t filter (8–12 %). An
  independent NumPy UBP agrees with the C++ image to −65 dB or better ([ubp.md](ubp.md)).
* **What this leaves for the Prakash disagreement.** Depth, channel noise, the relative phase of
  the targets and now the PA source model and one-way geometry all keep MV ahead of DAS.
  Prakash et al. rank DAS above MV for resolution. The differences that remain untested
  here are their in-vitro data (tubes, i.e. extended sources, not points), their MV settings,
  which are not fully specified, and how they read the Sparrow limit off measured images. These
  cannot be reproduced without their data, so the disagreement is documented, not resolved.

#### Grid check: 50 µm vs 25 µm k-Wave grid

The k-Wave data above use a 50 µm grid: 15 MHz at most, about six points per wavelength at
5.2 MHz. To see whether the grid biases the comparison, three absorber positions (x = 0, 0.2 and
0.3 mm, giving pairs 0.4 and 0.6 mm apart) were simulated again at 25 µm.

* **How.** `scripts/kwave_pa_forward.py` is a k-wave-python port of `kwave_pa_twopoint.m`
  (NumPy solver, 49 min per position on one core). At 50 µm it reproduces the MATLAB file to
  −76 dB.
* **The two runs differ in more than the grid.** A disc of radius 1 px at 50 µm spans 150 µm; the
  closest disc at 25 µm (radius 2 px) spans 125 µm. A smaller absorber emits more high-frequency
  energy, so this is a combined sensitivity check of grid and discrete source size.
* **Data.** [results/kwave_pa_grid.csv](results/kwave_pa_grid.csv), from `usbf pa-twopoint` and
  `usbf noise --snr inf` on both sets.

| Method | FWHM 50 → 25 µm (mm) | SBR 50 → 25 µm | Dip at 0.4 mm | Dip at 0.6 mm |
|---|---|---|---|---|
| DAS | 1.029 → 0.931 | 51 → 62 | 0 → 0 | 0 → 0 |
| DAS+CF | 0.692 → 0.627 | 928 → 1070 | 0 → 0 | 0 → 0 |
| DAS+SCF | 0.368 → 0.441 | 410 → 390 | 0.10 → 0.07 | 0.50 → 0.70 |
| pDAS (p = 2) | 0.651 → 0.589 | 584 → 609 | 0.00 → 0.01 | 0.01 → 0.07 |
| DMAS | 0.693 → 0.629 | 35 → 36 | 0 → 0 | 0 → 0.02 |
| F-DMAS | 0.711 → 0.660 | 5226 → 6050 | 0.03 → 0.04 | 0.10 → 0.16 |
| MV | 0.118 → 0.113 | 19 → 21 | 0.59 → 0.66 | 0.44 → 0.55 |
| MV (I/Q) | 0.107 → 0.108 | 25 → 25 | 0.72 → 0.78 | 0.79 → 0.77 |
| MV (I/Q, TA) | 0.112 → 0.114 | 32 → 34 | 0.48 → 0.51 | 0.62 → 0.62 |
| EIGMV | 0.120 → 0.115 | 250 → 251 | 0.57 → 0.64 | 0.44 → 0.51 |
| UBP | 0.339 → 0.313 | 41 → 42 | 0.22 → 0.37 | 0.87 → 0.90 |
| BP | 0.387 → 0.355 | 42 → 42 | 0.08 → 0.18 | 0.66 → 0.78 |

* **Linear and coherence-weighted methods narrow by 7–10 %** at 25 µm (DAS 1.03 → 0.93 mm,
  UBP 0.34 → 0.31 mm). SCF is the exception: it widens (0.37 → 0.44 mm). This is the size expected from the extra bandwidth of the smaller source.
  The MV family is within 5 %, because its width is set by the adaptive weights, not the band.
* **The order of the methods does not change.** The MV family stays at 0.11 mm and DAS stays
  widest. The only swaps are between near-equal neighbours: MV and MV (I/Q, TA) by FWHM, and
  BP and SCF.
* **Effect on the two-point table above.** The 50 µm separations are slightly pessimistic for
  the linear methods, by up to about 10 %. Every conclusion drawn from it still holds: MV (I/Q)
  ahead of UBP, and UBP ahead of DAS by a factor of about 3. SCF's dip at 0.6 mm moves most
  (0.50 → 0.70), because its weight is a sign count and is sensitive to the waveform.

#### Prakash Table 2 in their own modality (k-Wave PA summary)

The same k-Wave absorber data, read the way Prakash et al. rate methods: side-lobe level (SBR,
noise-free single absorber), two-point resolution (19 % dip) and noise tolerance (channel SNR at
which point gCNR falls below 0.5). Sources: [results/noise_kwave_pa.csv](results/noise_kwave_pa.csv)
(SBR and noise) and the table above (19 % dip).

| Prakash rating | Their methods | k-Wave PA here | Agree? |
|---|---|---|---|
| Highest SBR | pDAS, DMAS | F-DMAS 5226, SNRD 1060, CF 928, pDAS3 799, GCF 598, pDAS 584 | Yes (their DMAS is band-passed, i.e. our F-DMAS) |
| Lowest SBR | DAS, MV, EIGMV, SLSC | MV 19, MV (I/Q) 25, DMAS (unfiltered) 35, TR 36, UBP 41, BP 42, DAS 51; EIGMV 250; SLSC has no peak on clean data | Yes for DAS and MV. EIGMV is mid-table here |
| Best resolution | DAS, UBP, pDAS | MV (I/Q) 0.25, MV 0.32, UBP 0.39 mm … DAS 1.12 mm | Yes for UBP (best non-adaptive). **No** for DAS and MV, as in §3.1 |
| Most noise tolerant | pDAS, DMAS, SLSC | SLSC −36.5, DMAS −34.4, F-DMAS −34.1, pDAS3 −32.8 dB | Yes |
| Least noise tolerant | DAS, MV, EIGMV, TR | MV (I/Q) −6.7, UBP −11.8, MV −15.9, TR −24.4, EIGMV −24.5, DAS −27.4 dB | Yes for MV and EIGMV; TR and DAS are below the coherence methods but not at the bottom. UBP's ramp-like filter amplifies noise |

Two of their five ratings hold in full, two hold for most methods, and resolution holds only for
UBP. The figure shows why the resolution rating differs: at 0.6 mm DAS and SLSC show one blob,
while UBP, BP and MV (I/Q) show two spots. Real-valued MV breaks the pair into several maxima.

![Two k-Wave PA absorbers 0.6 mm apart, 11 methods](results/kwave_pa_pair_0p6.png)

*Two 0.1 mm absorbers at x = ±0.3 mm, 27.5 mm deep (k-Wave, mirrored pair), 40 dB display,
f# 1.5 except UBP and BP (all elements). SLSC is white because coherence is not defined where
there is no signal. Last panel: lateral profiles, maximum over ±0.15 mm in depth. Made with
`scripts/plot_pa_pair.py`.*

### 3.2 PICMUS simulation benchmark

PICMUS (Liebgott et al. 2016) is the standard plane-wave benchmark: an L11-4v-like probe (128
elements, 0.3 mm pitch, 5.208 MHz), 75 plane waves from −16° to 16°, simulated with Field II by
the challenge organisers. It is an independent data set: different probe, angles, sampling
(20.832 MHz) and simulator settings from the Field II data used elsewhere on this page.

```bash
# PICMUS_simulation_resolution_distortion.uff and PICMUS_simulation_contrast_speckle.uff
# from the USTB dataset list, in data/picmus/ (not committed)
scripts/picmus.sh     # converts 1, 11 and 75 transmits, runs DAS and all methods -> docs/results/picmus.csv
```

`scripts/picmus_to_h5.py` converts the USTB UFF file. USTB starts the clock when a plane wave
crosses the origin, while usbf starts it when the first element fires. The converter therefore sets
t0 = initial_time + L/2·|sin θ|/c. The files hold no target list. The point grid (5 mm steps) and
the cysts (x = −12, 0, 12 mm; z = 18, 30, 42 mm; r ≈ 3.5 mm from the intensity profile) were read
off the USTB reference image stored in the same file. They only place the measurement windows.

**Delays.**

* **Lateral position:** the 20 point targets peak within 0.04 mm of the 5 mm grid laterally
  (75 transmits).
* **Axial position:** every target sits 0.18–0.21 mm deeper than its nominal depth. The USTB image
  in the file shows the same shift (0.15–0.23 mm), so the shift is in the data: the pulse delay is
  not removed in PICMUS. It is not a delay error of this code.
* **Image agreement:** the 75-transmit DAS image correlates with the stored USTB image at 0.97 (dB
  images over 60 dB). USTB's exact settings for that image are not stored.

**DAS against published PICMUS values.** The published DAS reference uses f# 1.75 and no receive
apodization, and the first rows below use the same settings.

| Transmits | Lateral FWHM [mm] | Axial FWHM [mm] | Published DAS (lateral / axial) | CNR | gCNR |
|---|---|---|---|---|---|
| 1 | 0.76 | 0.41 | 0.74 / 0.40 [iMAP]; 0.82 / 0.40 [ICA] | 2.03 | 0.88 |
| 11 | 0.54 | 0.42 | – | 2.85 | 0.96 |
| 75 | 0.56 | 0.42 | 0.56 / 0.40 [ICA] | 4.91 | 0.997 |

* **Resolution:** DAS reproduces the published resolution within 0.02 mm laterally and 0.02 mm
  axially. The 1-transmit lateral value lies between the two published ones.
* **Contrast:** the published CNR values use other definitions (2.57 dB at 1 transmit [iMAP];
  9.95 → 15.55 from 1 to 75 transmits [ICA]). Only the trend compares: contrast rises steeply with
  compounding, here CNR 2.03 → 4.91 and gCNR 0.88 → 0.997.
* **Lateral FWHM:** 11 transmits are already as narrow as 75 (0.54 vs 0.56 mm), because they span
  the same ±16°. The extra transmits improve clutter and contrast (SBR 147 → 233, CNR 2.85 → 4.91),
  not the main lobe.

**All methods, 75 transmits, this repository's defaults (Hann, f# 1.5):**
[docs/results/picmus.csv](results/picmus.csv). The rankings found on the Field II data hold on
PICMUS:

* **Resolution:**
  * MV and EIGMV are sharpest (lateral 0.20 mm against 0.63 for DAS).
  * The coherence factors narrow the main lobe: JCF 0.37, PCF 0.41, SCF 0.42 and CF 0.54 mm.
  * SLSC widens it (1.40 mm).
* **Contrast:**
  * SLSC has the highest CNR (12.9).
  * GCF is the only amplitude method that raises DAS's CNR (5.27 vs 5.15), as on the Field II
    data (+18 % there, +2 % here).
  * MV without temporal averaging loses CNR (1.53), as on the Field II data.
  * gCNR saturates near 1 for most methods, because 75 transmits leave little clutter in a noise-free
    simulation.
* **Unfiltered DMAS:** it has the axial artefacts known from the Field II data: axial FWHM 0.06 mm
  and gCNR 0.72.

[iMAP] R. Chernyakova et al., "iMAP Beamforming for High Quality High Frame Rate Imaging",
arXiv:1806.03526, Table I (PICMUS simulation, 1 transmit; f# 1.75, no receive apodization).
[ICA] "Plane-Wave Ultrasound Beamforming Through Independent Component Analysis",
arXiv:2012.00151, Table I (PICMUS simulation, 1 and 75 transmits; the table states no units).

## 4. Open items

| Check | Status | What it needs |
|---|---|---|
| PICMUS benchmark data (in-silico resolution and contrast phantoms) with published DAS reference values | Done (§3.2): DAS lateral/axial FWHM 0.76/0.41 mm at 1 transmit and 0.56/0.42 mm at 75, against published 0.74–0.82/0.40 and 0.56/0.40; peaks within 0.04 mm laterally; method rankings as on the Field II data | PICMUS experimental and in vivo data (not tried yet) |
| Two-point resolution at other depths, with noise, and with non-coherent targets | Done (§3.1): depth and noise do not change the ranking; relative target phase changes the amplitude methods' results 2.7–8×. MV's 0.034 mm at 90° was an artefact of real-valued MV (the image breaks up into 8 maxima, NumPy gives the same); MV on the analytic signal (`mv_iq`) gives 2 clean maxima and 0.135 mm | Done for PA point sources (k-Wave, next row): ranking unchanged |
| Photoacoustic mode on Prakash's geometry (L7-4, 27.5 mm, k-Wave) | Done (§3.1, k-Wave PA): the ranking does not flip. MV (I/Q) separates two absorbers at 0.25 mm, UBP at 0.39 mm, DAS at 1.12 mm. UBP checked against NumPy (−65 to −110 dB). Grid check at 25 µm: linear methods 7–10 % narrower, MV family within 5 %, same order | Prakash's in-vitro data (extended tube sources) to test the remaining difference |
| Stolt f-k migration (Garcia 2013) vs DAS, independent NumPy implementation | Done, [fkmig.md](fkmig.md): NumPy vs C++ −40 dB, peaks within 18 µm of DAS. The CNR gap was mostly missing apodization: with the same Hann f# 1.5 window, CNR 2.93 vs 3.04 and gCNR 0.960 vs 0.962, comparable as in the paper; beyond f# ~1 the ERM approximation leaves f-k behind DAS | – |
| JCF gCNR gain (Khetan & Mertz 2025) | Angles and a simulated aberrating layer tested, [jcf.md](jcf.md#aberration-near-field-phase-screen): with the paper's 75 angles over ±24°, JCF beats DAS in every realisation and the gain grows with aberration (+0.011 → +0.030 mean at 50 ns RMS, at most +0.063), while CF loses; the direction matches the paper, the size is smaller | Data with reverberation clutter (PICMUS in vivo or experimental) |
| Time reversal (Prakash eq. 13), the last of their methods | Done, [tr.md](tr.md): k-Wave TR (k-wave-python, forward model matches the MATLAB data to −76 dB). 19 % dip 0.427 mm, SBR 36, noise breakdown −24.4 dB, close to full-aperture back-projection | – |
| f-number and speed-of-sound ablation (Perrot 2021) | Done, [ablation.md](ablation.md): best c = simulated 1540 m/s for DAS, CF and MV; f-number optimum depends on the method | – |

## References

* H. Liebgott, A. Rodriguez-Molares, F. Cervenansky, J. A. Jensen, O. Bernard, "Plane-Wave Imaging
  Challenge in Medical Ultrasound", *2016 IEEE International Ultrasonics Symposium (IUS)*, 1–4,
  doi:10.1109/ULTSYM.2016.7728908.
* G. Matrone, A. S. Savoia, G. Caliano, G. Magenes, *IEEE Trans. Med. Imaging* 34(4), 940–949
  (2015), doi:10.1109/TMI.2014.2371235.
* M. A. Lediju, G. E. Trahey, B. C. Byram, J. J. Dahl, *IEEE TUFFC* 58(7), 1377–1388 (2011),
  doi:10.1109/TUFFC.2011.1957.
* J.-F. Synnevåg, A. Austeng, S. Holm, *IEEE TUFFC* 54(8), 1606–1613 (2007),
  doi:10.1109/TUFFC.2007.431.
* R. Prakash, R. Manwar, K. Avanaki, *J. Biophotonics* 17(3), e202300117 (2024),
  doi:10.1002/jbio.202300117.
* V. Perrot, M. Polichetti, F. Varray, D. Garcia, *Ultrasonics* 111, 106309 (2021),
  doi:10.1016/j.ultras.2020.106309.
