# Noise robustness

How does each beamformer behave when the channel data get noisier? The same Field II
acquisitions as in the main results table are re-beamformed after adding white Gaussian noise to
every channel sample, at channel SNRs from 20 dB down to −30 dB, with three independent noise
realisations per level.

```bash
M=das,das_cf,das_gcf,das_jcf,das_pcf,das_scf,das_snrd,pdas,pdas3,dmas,fdmas,mv,slsc
./build/usbf noise --in data/fieldii_points.h5 --out docs/results/noise_fieldii_points.csv \
    --snr inf,20,10,0,-10,-20,-30 --seeds 3 --methods $M
./build/usbf noise --in data/fieldii_cyst.h5 --out docs/results/noise_fieldii_cyst.csv \
    --snr inf,20,10,0,-10,-20,-30 --seeds 3 --methods $M
python3 scripts/plot_noise.py --points docs/results/noise_fieldii_points.csv \
    --cyst docs/results/noise_fieldii_cyst.csv --out docs/results
```

The sweep is 13 methods × 19 runs × 2 datasets and takes about 15 minutes on a 4-core VM, most of it JCF
(~10 s per frame). EIGMV is left out (~35 s per frame); add it to `--methods` if needed.

## Definitions

* **Channel SNR** = mean power of all channel samples (every transmit, element and time sample)
  divided by the noise power (`add_awgn`, `src/simulate.cpp`). It is a property of the raw data,
  so all methods see exactly the same noisy input; the difference in output quality is the
  method's own noise rejection. Because the mean includes the quiet parts of each record, sparse
  point data tolerate lower SNRs than speckle data at the same nominal value.
* **gCNR** (Rodriguez-Molares et al. 2020) on the envelope of the two 3 mm cysts: the overlap of
  the inside and outside histograms. It does not depend on the display dynamic range, so it is the
  fair metric for comparing linear and nonlinear beamformers (Rindal et al. 2019).
* **Cyst contrast** = mean inside − mean outside on the log image (60 dB) and **noise floor** =
  mean envelope more than 3 mm away from every point target, in dB re the image peak. Both are
  reported, but they depend on how each method maps amplitude, so compare their *trends with SNR*
  across methods, not their absolute values.
* **Lateral FWHM** of the point targets. A point counts only if its peak is at least 6 dB above
  the local background (all 11 points pass at every level here).

## Results (Field II, mean of 3 noise realisations; standard deviations in the CSVs)

![Noise robustness](results/noise_fieldii.png)

| Method | gCNR clean | 0 dB | −10 dB | −20 dB | SNR where gCNR < 0.5 |
|---|---|---|---|---|---|
| DAS | 0.96 | 0.84 | 0.46 | 0.10 | −8.9 dB |
| DAS+CF | 0.96 | 0.88 | 0.53 | 0.14 | −10.9 dB |
| DAS+GCF | 0.97 | 0.89 | 0.53 | 0.13 | −10.8 dB |
| DAS+JCF | 0.96 | 0.81 | 0.40 | 0.09 | −7.5 dB |
| DAS+PCF | 0.96 | 0.86 | 0.51 | 0.13 | −10.2 dB |
| DAS+SCF | 0.89 | 0.84 | 0.53 | 0.14 | −10.7 dB |
| DAS+SNRD | 0.95 | 0.88 | 0.54 | 0.14 | −11.1 dB |
| p-DAS (p=2) | 0.97 | 0.85 | 0.50 | 0.13 | −9.9 dB |
| p-DAS (p=3) | 0.91 | 0.85 | 0.52 | 0.13 | −10.6 dB |
| DMAS (no band-pass) | 0.63 | 0.62 | 0.47 | 0.12 | −8.2 dB |
| F-DMAS | 0.96 | 0.88 | 0.53 | 0.14 | −10.8 dB |
| MV | 0.76 | 0.51 | 0.27 | 0.08 | −0.3 dB |
| SLSC | 1.00 | 1.00 | 0.93 | 0.32 | −17.0 dB |

Full tables (CNR, contrast, noise floor, FWHM at every level):
[results/noise_fieldii_tables.md](results/noise_fieldii_tables.md).

## What the numbers say

1. **SLSC is the most noise-robust method by a wide margin.** gCNR stays at 1.00 down to 0 dB and
   is still 0.93 at −10 dB; it falls below 0.5 about 8 dB later than DAS. Noise is spatially
   incoherent, so it averages out of the short-lag correlation, while the speckle signal stays
   coherent (Lediju et al. 2011). The price is still resolution (point FWHM 1.9 mm vs 0.86 mm).
2. **Coherence-weighted and nonlinear DAS variants gain only 1–2 dB.** CF, F-DMAS, SCF and
   p-DAS hold gCNR a little longer than DAS (−10.9 vs −8.9 dB), and the noise floor around point
   targets stays 20–35 dB lower than DAS at every SNR. Their advantage is noise *suppression* in
   empty regions, not a better separation of cyst and speckle once noise and speckle overlap.
3. **MV is the least robust.** Its gCNR is already lower than DAS on clean data (0.76) and falls
   below 0.5 at 0 dB, about 9 dB before DAS. The sample covariance is estimated from one pixel's
   subarrays without temporal averaging, so noise enters the weights directly; diagonal loading
   (0.01·tr R / L) limits this but does not remove it. Its point resolution survives noise
   (0.20 → 0.30 mm at −30 dB) because a strong point still dominates the covariance.
4. **DAS's noise floor follows the noise one-to-one** (−65 → −20 dB from 20 → −30 dB), the
   expected linear behaviour; this is also checked by a unit test.
5. **JCF is the exception among the coherence weights.** Around point targets it has the lowest
   noise floor of all methods (−112 dB clean, −74 dB at −10 dB SNR), but its cyst gCNR falls below
   0.5 at −7.5 dB, 1.4 dB *before* DAS. A likely reason, not tested here: at low SNR the transmit
   and receive coherences of speckle drop together, and their product (α = 2) pushes speckle
   pixels down towards the noise-only cyst. See [jcf.md](jcf.md).
6. **Unfiltered DMAS looks flat down to 0 dB** only because its baseband term already limits it
   (gCNR 0.62 on clean data); with the band-pass (F-DMAS) it behaves like the other DAS variants.

Caveat: at −20 dB and below, the lateral FWHM of several nonlinear methods *shrinks*
(e.g. DAS+SCF 0.51 → 0.30 mm). This is not better resolution: noise lowers the coherence weight
on the flanks of the main lobe more than at its peak, and SBR has dropped to 3–5, so the points
are barely visible. Read FWHM only down to about −10 dB.

## Photoacoustic sources (k-Wave), the setting of Prakash et al.

Prakash et al. rank noise tolerance on photoacoustic (PA) data. The sweep above is pulse-echo, so
it was repeated on a PA source: the k-Wave absorber at x = 0, 27.5 mm depth, from
[validation.md §3.1](validation.md#photoacoustic-sources-k-wave). The settings were 17 methods,
channel SNR from 20 to −40 dB, and 3 noise realisations per level:

```bash
M=das,das_cf,das_gcf,das_pcf,das_scf,das_snrd,pdas,pdas3,dmas,fdmas,mv,mv_iq,mv_iq_ta,eigmv,slsc,ubp,bp
./build/usbf noise --in data/kwave_pa/pa_x0000um.h5 --out docs/results/noise_kwave_pa.csv \
    --snr inf,20,10,0,-10,-20,-30,-40 --seeds 3 --methods $M
```

The run took 8 minutes on 4 cores. The data are in
[results/noise_kwave_pa.csv](results/noise_kwave_pa.csv).

There is one target and no speckle, so the metric is **point gCNR**: the histogram overlap of the
envelope in a 0.5 mm disc at the true absorber position and in the annulus 1.5–2.5 mm around it.
Like the cyst gCNR it does not depend on how a method maps amplitude. 1 means the absorber stands
clear of the background, 0 means it cannot be told from noise. The channel SNR averages over the
whole record, and a single absorber fills little of it. The nominal SNRs are therefore far lower
than in the pulse-echo study, so compare the order of the methods, not the dB values across the
two studies. Across realisations the standard deviation of point gCNR is at most 0.06.

| Method | Clean | 0 dB | −10 dB | −20 dB | −30 dB | SNR where point gCNR < 0.5 |
|---|---|---|---|---|---|---|
| SLSC | 0.87 | 0.99 | 0.96 | 0.88 | 0.72 | −36.5 dB |
| DMAS (no band-pass) | 0.97 | 0.98 | 0.97 | 0.96 | 0.69 | −34.4 dB |
| F-DMAS | 1.00 | 1.00 | 1.00 | 0.91 | 0.63 | −34.1 dB |
| pDAS (p = 3) | 0.98 | 0.98 | 0.95 | 0.83 | 0.58 | −32.8 dB |
| DAS+SCF | 0.92 | 0.95 | 0.93 | 0.83 | 0.56 | −32.4 dB |
| DAS+SNRD | 0.98 | 0.97 | 0.96 | 0.84 | 0.57 | −32.4 dB |
| DAS+CF | 0.98 | 0.96 | 0.90 | 0.77 | 0.54 | −31.6 dB |
| DAS+GCF | 0.93 | 0.96 | 0.89 | 0.74 | 0.53 | −31.1 dB |
| DAS+PCF | 0.91 | 0.96 | 0.89 | 0.72 | 0.50 | −29.8 dB |
| pDAS (p = 2) | 0.96 | 0.93 | 0.85 | 0.69 | 0.49 | −29.4 dB |
| DAS | 0.87 | 0.81 | 0.77 | 0.65 | 0.45 | −27.4 dB |
| EIGMV | 0.94 | 0.71 | 0.66 | 0.57 | 0.41 | −24.5 dB |
| TR (k-Wave time reversal, [tr.md](tr.md)) | 0.93 | 0.92 | 0.89 | 0.61 | 0.36 | −24.4 dB |
| BP (solid angle, no filter) | 0.90 | 0.88 | 0.81 | 0.58 | 0.37 | −23.6 dB |
| MV | 0.77 | 0.65 | 0.59 | 0.44 | 0.32 | −15.9 dB |
| MV (I/Q, TA) | 0.90 | 0.79 | 0.58 | 0.40 | 0.34 | −14.6 dB |
| UBP | 0.94 | 0.87 | 0.53 | 0.35 | 0.26 | −11.8 dB |
| MV (I/Q) | 0.79 | 0.62 | 0.44 | 0.29 | 0.27 | −6.7 dB |

GSC equals MV for the same covariance ([adaptive.md](adaptive.md#generalized-sidelobe-canceller-gsc-eq-12)),
so it is not run separately. SLSC's clean value is below 1 because, without noise, the coherence
of the empty background is undefined and noisy. Its point is not "found" there by the 6 dB test.

How this compares with Prakash et al. Their Table 2 rates pDAS, DMAS, SLSC, GSC and FD as
noise-tolerant, and DAS, MV, EIGMV and TR as poor.

* **Agrees:** SLSC, DMAS/F-DMAS and pDAS (p = 3) are the most noise-tolerant here, 5–9 dB better
  than DAS. MV and EIGMV are worse than DAS, MV by 11.5 dB. The coherence factors (CF, SCF, SNRD)
  sit between, 4–5 dB better than DAS.
* **Differs:** DAS is in the middle here, not at the bottom. GSC cannot be better than MV with the
  same covariance (above). pDAS with p = 2 gains only 2 dB.
* **UBP is the least noise-tolerant non-adaptive method (−11.8 dB, 15.6 dB worse than DAS).** The
  t ∂p/∂t term is a ramp filter. It amplifies white noise in proportion to frequency, and at 0 dB
  the noise floor is already 4 dB above DAS (−40.2 vs −44.5 dB). Without the filter (BP) the
  tolerance is close to DAS (−23.6 dB). This is the cost of UBP's sharper images
  ([ubp.md](ubp.md)).
* **MV on the analytic signal is the least tolerant of all (−6.7 dB).** Its Hermitian covariance
  is estimated from the same single snapshot with twice the real unknowns. A likely reason (not
  tested separately) is that noise dominates that estimate sooner. Temporal averaging
  (`mv_iq_ta`) recovers 8 dB, as more snapshots would predict.

## Tests

* `Noise.AddAwgnReachesTheRequestedSnr`: the measured SNR is within 0.1 dB of the request at 20,
  0 and −10 dB, and the same seed gives the same noise.
* `Noise.CoherenceWeightingLowersTheNoiseFloor`: on a single point, the DAS noise floor rises
  10 ± 2.5 dB when the noise rises 10 dB, and CF stays more than 10 dB below DAS at −20 dB.

## References

* A. Rodriguez-Molares et al., "The generalized contrast-to-noise ratio: a formal definition for
  lesion detectability," *IEEE TUFFC* 67(4), 745–759 (2020), doi:10.1109/TUFFC.2019.2956855.
* O. M. H. Rindal, A. Austeng, A. Fatemi, A. Rodriguez-Molares, "The effect of dynamic range
  alterations in the estimation of contrast," *IEEE TUFFC* 66(7), 1198–1208 (2019),
  doi:10.1109/TUFFC.2019.2911267.
* M. A. Lediju, G. E. Trahey, B. C. Byram, J. J. Dahl, "Short-lag spatial coherence of
  backscattered echoes: imaging characteristics," *IEEE TUFFC* 58(7), 1377–1388 (2011),
  doi:10.1109/TUFFC.2011.1957.
