# Phase coherence factor (PCF)

J. Camacho, M. Parrilla, C. Fritsch, "Phase coherence imaging," *IEEE TUFFC* 56(5), 958–974
(2009), doi:10.1109/TUFFC.2009.1128. The same paper introduces the sign coherence factor (SCF,
`das_scf`), the 1-bit version of the PCF.

## Definition

CF and GCF measure coherence from amplitudes. The PCF uses only the **phase** of each delayed
channel, so a strong off-axis echo cannot dominate the measure:

* φ_n = atan2(Q_n, I_n) is the instantaneous phase of the delayed analytic signal I + jQ of
  channel n.
* φ_n^a = φ_n − π for φ_n ≥ 0 and φ_n + π otherwise. This auxiliary phase moves the ±π wrap to 0,
  so phases clustered around ±π are not counted as spread.
* s_f = min(std(φ), std(φ^a)).
* PCF = max(0, 1 − γ s_f / σ0). Here σ0 = π/√3 is the standard deviation of a phase uniform on
  (−π, π], that is, of fully incoherent channels. γ = 1.

The pixel value is PCF × DAS, where DAS is the apodized sum of the in-phase samples. Like CF and
SCF here, the factor is not smoothed: no moving-maximum or moving-average filter is applied.

## Quadrature channels without a second delay engine

The phase needs the quadrature (Hilbert-transformed) signal of every delayed channel.
`with_quadrature(acq)` builds an acquisition with 2N elements:

* element 2k holds channel k;
* element 2k+1 holds its Hilbert transform along time;
* both sit at the same position.

All delay engines (v0–v3) apply the same time of flight to both elements of a pair. Each pixel
therefore sees the delayed analytic signal, with no change to the engines. This works because a
time shift commutes with the Hilbert transform. A combiner asks for this layout with
`needs_quadrature()`, and `beamform()` switches to it automatically. The cost is twice the
channels plus one `atan2` per channel and pixel: 0.95 s against 0.25 s for DAS in the run behind
the README table.

## Checks

* **Unit tests:**
  * The quadrature of a cosine burst is the sine, within 0.02.
  * PCF = 1 for equal phases, including phases clustered across the ±π wrap (the auxiliary phase).
  * PCF = 0 for phases spread uniformly.
  * The v3 kernel matches the v0 reference on the quadrature path.
* **Independent NumPy implementation** (`scripts/validate/methods_check.py`):
  * `scipy.signal.hilbert` on the raw channels, then the same delays, then `numpy.angle`.
  * Lateral FWHM is 0.479 mm in both. The largest image difference near the wires is −68 dB.

## Results (Field II, 11 plane waves, f# 1.5)

| | DAS | DAS+CF | DAS+SCF | DAS+PCF |
|---|---|---|---|---|
| Lateral FWHM (mm) | 0.861 | 0.693 | 0.501 | **0.479** |
| SBR | 105.6 | 857.5 | 400.1 | 652.5 |
| Cyst CNR | 3.04 | 3.05 | 1.97 | 2.98 |
| Cyst gCNR | 0.96 | 0.96 | 0.89 | 0.96 |
| Cyst contrast (dB) | −27.3 | −34.3 | −24.5 | −31.9 |
| Channel SNR at which gCNR < 0.5 | −8.9 dB | −10.9 dB | −10.7 dB | −10.2 dB |

* **Resolution and side lobes:**
  * PCF gives the narrowest main lobe of the coherence-factor family: 44 % narrower than DAS and
    slightly narrower than its 1-bit version SCF.
  * SBR is 6× DAS.
  * This matches the direction of Camacho et al. (side-lobe and grating-lobe suppression,
    narrower beam). Their numbers are not re-checked here.
* **Contrast:**
  * Unlike SCF, PCF keeps the DAS cyst CNR (2.98 vs 3.04) and gCNR (0.96) while deepening the
    cyst by 4.6 dB.
  * A likely reason, not tested here: the 1-bit SCF throws away the phase detail. A speckle
    pixel with modest phase spread is then pushed further down, which roughens the background
    (SCF CNR 1.97).
* **Noise:**
  * Like CF and SCF, PCF tolerates about 1.3 dB more channel noise than DAS before gCNR falls
    below 0.5.
  * Under strong noise (−30 dB), its lateral FWHM narrows from 0.48 to 0.40 mm. As noted for the
    other coherence factors in [noise.md](noise.md), this is a bias of the measurement, not real
    resolution.
