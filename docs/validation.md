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
* MV uses `numpy.linalg.solve`, while C++ uses its own Cholesky solver.

| Method | Lateral FWHM, C++ | Lateral FWHM, NumPy | Largest image difference near the targets |
|---|---|---|---|
| DAS | 0.861 mm | 0.861 mm | −76 dB |
| DAS+CF | 0.693 | 0.693 | −60 dB |
| DAS+SCF | 0.501 | 0.502 | −48 dB |
| DAS+SNRD | 0.713 | 0.713 | −56 dB |
| p-DAS (p=2) | 0.652 | 0.653 | −56 dB |
| p-DAS (p=3) | 0.591 | 0.591 | −52 dB |
| DMAS | 0.735 | 0.733 | −20 dB (edge of window; median −51 to −73 dB) |
| F-DMAS | 0.664 | 0.664 | −84 dB |
| MV | 0.222 | 0.225 | −20 dB (isolated pixels; median −82 to −93 dB) |
| SLSC | 1.956 | 1.956 | −132 dB |

The image difference is the largest |NumPy − C++| within ±0.5 mm of each target, both images
normalised to their local peak.

* **DMAS:** the −20 dB is at the axial edge of the local window. Unfiltered DMAS has a large
  baseband term, and the Hilbert transform of a short window differs there from that of the full
  column. Elsewhere the median difference is below −50 dB.
* **MV:** a few pixels differ by up to 10 %. Part of this is the aperture edge: an element whose
  Hann weight is ~1e-8 counts as active in one implementation and not in the other. MV is
  unapodized and its subarray length is half the active count, so one extra element changes the
  solution. Excluding weights below 1e-4 brings the worst pixel from −29 to −33 dB. The rest is
  float32 (C++) vs float64 (NumPy) on an ill-conditioned covariance. Resolution is not affected
  (0.222 vs 0.225 mm).

Conclusion: every method computes its published definition. The resolution numbers in the
README are not artefacts of the C++ implementation.

### Definitions checked against the papers

| Method | Definition implemented | Source |
|---|---|---|
| CF | \|Σv\|² / (N Σv²) × DAS | Prakash eq. 15 |
| SCF | \|1 − √(1 − b̄²)\|^p × DAS, b = sign of the channel, p = 1 | Prakash eq. 19 |
| SNRD | CF / (CF + η(1 − CF)), η from tanh of Ps/Pn | Wang & Li 2014; Prakash eqs. 17–18 |
| p-DAS | (Σ sign·\|v\|^(1/p))^p with sign restored | Prakash eq. 7 |
| DMAS / F-DMAS | Σ_{i<j} sign(v_i v_j)√\|v_i v_j\|; F-DMAS adds a band-pass at 2 f0 | Matrone et al. 2015; Prakash eq. 8 |
| MV / EIGMV | Subarray L = M/2, loading 0.01·tr(R)/L, a = 1; EIGMV keeps λ ≥ 0.5 λmax | Synnevåg et al. 2007; Asl & Mahloojifar 2010 |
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
| MV main lobe | Synnevåg 2007: much narrower than DAS; speckle needs temporal averaging | 0.86 → 0.22 mm; gCNR 0.76 without averaging | Yes (qualitative; their numbers not re-checked here) |

### Prakash et al. 2024 (photoacoustic, in-vitro tubes, Table 2 star ratings)

Prakash et al. image photoacoustic sources with one-way propagation, in vitro, and report SBR
and a Sparrow two-point resolution only as star ratings and figures. Their absolute numbers
cannot be compared with pulse-echo ultrasound, so this table compares rankings only.

| Criterion | Prakash 2024 | This repository (plane-wave US, Field II) | Agree? |
|---|---|---|---|
| Highest SBR | pDAS, DMAS (★★★★) | DAS+CF 858, pDAS3 647, pDAS 501, F-DMAS 359 | Yes for pDAS. Their images are band-passed after reconstruction, so their DMAS matches our F-DMAS; our unfiltered DMAS is lowest (35) |
| Lowest SBR | DAS, MV, EIGMV, SLSC (★) | DAS 106, SLSC 72, MV 40 | Yes |
| Noise tolerance good | pDAS, DMAS, SLSC, GSC, FD | SLSC best (−17 dB), CF/F-DMAS/pDAS 1–2 dB better than DAS | Yes |
| Noise tolerance poor | DAS, MV, EIGMV, TR | MV worst (−0.2 dB), DAS −8.9 dB | Yes |
| Best resolution | DAS, UBP, pDAS (★★★★, Sparrow) | MV best by FWHM (0.22 mm); DAS among the widest | **No**, see below |

**The resolution disagreement is a difference of metric, not necessarily of implementation.**
Prakash et al. use Sparrow's criterion: two point sources moved apart in 1 µm steps until the
dip between them appears. They argue that FWHM of a single point is biased for nonlinear and
adaptive methods. We report single-point FWHM. Whether MV really resolves two points better is
the next experiment (Sparrow study, below).

## 4. Open items

| Check | Status | What it needs |
|---|---|---|
| PICMUS benchmark data (in-silico resolution and contrast phantoms) with published DAS reference values | Not run: the PICMUS servers (creatis.insa-lyon.fr, ustb.no) are not reachable from the CI/cloud environment | The two simulation HDF5 files downloaded once on a PC and provided to the repository (not committed) |
| Sparrow two-point resolution (Prakash §2.6) | Next development step | Nothing: the C++ simulator can generate the point pairs |
| Photoacoustic mode on Prakash's geometry (L7-4, 27.5 mm, k-Wave) | Planned | k-Wave run on a PC with MATLAB |
| EIGMV in the independent check | Not included (slow in pure NumPy) | – |

## References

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
