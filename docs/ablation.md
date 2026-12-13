# f-number and speed-of-sound ablation

Perrot et al. 2021 ("So you think you can DAS?", Ultrasonics 111:106309,
doi:10.1016/j.ultras.2020.106309) list the DAS parameters that change image quality most: the
receive f-number and the speed of sound. This page repeats both sweeps on our Field II data and
compares the trends with the paper.

Reproduce:

```bash
./build/usbf ablation --methods das --apods hann,boxcar --out docs/results/ablation_das.csv
./build/usbf ablation --methods das_cf,mv --apods hann --out docs/results/ablation_adaptive.csv
```

Setup: Field II point phantom (11 wires) and cyst phantom, 128 elements, 0.298 mm pitch, 0.25 mm
element width, 11 plane waves from −10° to 10°, simulated with c = 1540 m/s, no noise. Lateral and
axial FWHM are averaged over the wires; CNR, gCNR and contrast over the cysts (same definitions as
`usbf run`). The f-number sweep uses c = 1540 m/s; the speed-of-sound sweep uses f# 1.5. With a
wrong c a target at depth z appears at about z·c/1540, so the measurement windows follow it.
Data: [results/ablation_das.csv](results/ablation_das.csv),
[results/ablation_adaptive.csv](results/ablation_adaptive.csv).

## 1. Speed of sound

| Beamforming c (m/s) | 1460 | 1500 | 1520 | **1540** | 1560 | 1580 | 1620 |
|---|---|---|---|---|---|---|---|
| DAS Hann lateral FWHM (mm) | 1.117 | 0.897 | 0.868 | **0.860** | 0.876 | 0.906 | 1.063 |
| DAS Hann CNR | 2.28 | 2.81 | 2.98 | 3.04 | 3.04 | 2.95 | 2.54 |
| DAS boxcar lateral FWHM (mm) | 0.913 | 0.686 | 0.648 | **0.632** | 0.644 | 0.674 | 0.910 |
| DAS boxcar CNR | 2.08 | 2.72 | 2.96 | **3.04** | 2.99 | 2.81 | 2.23 |
| DAS+CF CNR | 2.30 | 2.78 | 2.96 | **3.07** | 3.03 | 2.83 | 2.40 |
| MV lateral FWHM (mm) | 0.600 | 0.383 | 0.227 | **0.195** | 0.240 | 0.369 | 0.542 |

* **The sharpest image is at the true speed.** For DAS, DAS+CF and MV, lateral FWHM and the
  DAS/CF CNR are best at 1540 m/s, the speed used in the simulation. DAS Hann CNR peaks at
  1550 m/s, 0.01 above 1540 m/s, which is within the measurement noise.
* **Error tolerance.** A ±20 m/s error (1.3 %) changes DAS FWHM and CNR by at most 2.5 %. A
  ±80 m/s error (5 %) widens DAS by 24–30 % (Hann) and 44 % (boxcar). MV is much more
  sensitive: a ±20 m/s error widens it by 16–23 %, and ±40 m/s nearly doubles it. Its adaptive
  weights rely on well-aligned channels.
* **Comparison with Perrot.** On the PICMUS CIRS phantom, Perrot et al. found the brute-force
  optimum at about 1550–1600 m/s, and 1570 m/s with their phase-based estimate, not at the 1540 m/s
  usually assumed. The principle is the same here: the best speed is the medium's true speed. In
  simulation that speed is known, so the sweep is a check that our delays are correct. We do not
  reproduce their 1550–1600 m/s, which is a property of the phantom.
* **A metric that fails.** MV's CNR and gCNR peak at 1590 m/s, not 1540 m/s (CNR 1.76 vs 1.61).
  MV's cyst metrics are low and noisy because the covariance is not averaged over depth (see
  [adaptive.md](adaptive.md)), so they should not be used to choose c. MV's axial FWHM also drops
  when c is wrong (0.06 vs 0.16 mm), because the PSF breaks into narrow fragments. Lateral FWHM is
  the reliable indicator for MV.

## 2. Receive f-number

Perrot et al. (Section 2D, eqs. 11–14) choose the f-number from element directivity:
D(α) = cos α · sinc(π W/λ sin α), α where D falls to 0.71 (−3 dB), f# = 1/(2 tan α), with the
shortest wavelength of the band λ_min = c/(f0 + B/2). `directivity_f_number()` implements this
(unit test: W/λ = 1 → 1.19, the paper's "f# ≈ 1.2").

For our data:
* The measured −6 dB band of the Field II echoes is 2.9–5.0 MHz (peak 3.7 MHz). This is lower than the
  nominal 5.2 MHz because of the one-cycle excitation and the two-cycle impulse response.
  W/λ_min = 0.81 gives **f# = 0.99**.
* The nominal probe numbers (5.2 MHz, 65 % bandwidth as for Perrot's L7-4) would give W/λ_min = 1.12
  and f# 1.32.

| f-number | 0.5 | 0.7 | 1.0 | 1.2 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---|---|---|---|---|---|---|---|
| DAS Hann lateral FWHM (mm) | 0.469 | 0.554 | 0.687 | 0.764 | 0.860 | 0.966 | 1.029 | 1.067 |
| DAS Hann CNR | 3.51 | **3.60** | 3.38 | 3.22 | 3.04 | 2.85 | 2.70 | 2.56 |
| DAS boxcar lateral FWHM (mm) | 0.381 | 0.413 | 0.486 | 0.544 | 0.632 | 0.765 | 0.860 | 0.931 |
| DAS boxcar CNR | 3.14 | 3.12 | 3.12 | 3.11 | 3.04 | 2.97 | 2.78 | 2.70 |
| DAS+CF lateral FWHM (mm) | 0.344 | 0.405 | 0.515 | 0.587 | 0.689 | 0.822 | 0.920 | 0.987 |
| DAS+CF CNR | 2.00 | 2.34 | 2.75 | 2.93 | 3.07 | 3.17 | 3.15 | 3.09 |
| MV lateral FWHM (mm) | 0.134 | 0.139 | 0.151 | 0.167 | 0.195 | 0.258 | 0.324 | 0.381 |
| MV CNR | 1.95 | 1.94 | 1.90 | 1.69 | 1.61 | 1.69 | 1.71 | 1.66 |

* **Lateral FWHM always improves with a smaller f-number** (larger aperture), down to f# 0.5. In
  this noise-free simulation, elements that see the target at steep angles still add signal; they are
  only weaker.
* **DAS contrast has an optimum.**
  * The Hann-apodized DAS CNR peaks at f# 0.7 (3.60) and falls on both sides. Below 0.7, the
    low-directivity edge elements add more clutter than signal.
  * Boxcar DAS is flat from 0.5 to 1.2 (3.11–3.14), then falls.
  * The usual choice, f# 1.5, gives up 16 % of the best Hann CNR (at f# 0.7), and its PSF is
    25 % wider than at f# 1.0.
* **Comparison with Perrot.**
  * Perrot's brute-force optimum for PICMUS was f# 1.1–1.6. Their directivity rule gave 1.4 for
    W/λ ≈ 1.17.
  * Our elements are narrower in wavelengths (0.81), so the rule predicts a lower f-number (0.99).
    The measured optimum is lower too: Hann CNR is best at 0.7 and boxcar is flat up to 1.2.
  * The rule is not an exact optimiser here. With a Hann window, the effective aperture is smaller
    than the f-number aperture, so the best Hann f-number lies below the directivity value.
* **DAS+CF prefers a larger aperture limit.** Its CNR rises up to f# 2.1 (3.17) and is lowest at
  0.5 (2.00). A likely reason, not tested here: with a wide aperture the edge elements see the
  target at steep angles, where their signals are weak and less coherent. This lowers the coherence
  factor in the speckle as well, so the CF contrast gain is partly lost.
* **MV is best at a small f-number in both FWHM and CNR.** More elements give MV more degrees of
  freedom to suppress interference. The MV CNR values are low overall for the reason given above.

## 3. What this means for the default parameters

* **c = 1540 m/s** matches the simulations. For phantom or in-vivo data the speed should be estimated
  (Perrot's phase metric, or a sweep like this one). Our PICMUS check is still open, see
  [validation.md](validation.md#4-open-items).
* **f# 1.5** stays the default for comparability with the earlier results and with Perrot's
  range. It is not the CNR optimum for Hann DAS on this probe; f# ≈ 0.7–1.0 would be. Each method has
  its own best value (CF about 2, MV as small as possible). A comparison at one shared f-number
  therefore slightly favours some methods. Prakash et al. also use one shared setting.
