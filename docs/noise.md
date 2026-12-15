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
