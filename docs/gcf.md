# Generalized coherence factor (GCF)

P.-C. Li and M.-L. Li, "Adaptive imaging using the generalized coherence factor," *IEEE TUFFC*
50(2), 128–141 (2003), doi:10.1109/TUFFC.2003.1182117. The conference version (IUS 2002,
pp. 1627–1630) gives the simulation and phantom numbers quoted below.

## Definition

After the receive delays, take the N active channel samples v_n = w_n s_n of one pixel and their
DFT across the aperture, P(k) = Σ_n v_n e^{−2πikn/N}. The GCF is the share of the aperture energy
at low spatial frequencies:

    GCF = Σ_{|k| ≤ M0} |P(k)|² / Σ_k |P(k)|² = Σ_{|k| ≤ M0} |P(k)|² / (N Σ_n v_n²)     (Parseval)

The pixel value is GCF × DAS.

* **M0 = 0:** only the DC term, which is the coherence factor (CF).
* **Choosing M0:** a perfectly focused point target puts its energy at k = 0. Speckle, the sum of
  many scatterers inside the resolution cell, varies slowly across the aperture and spreads into
  the first few k. CF counts that as incoherent and darkens speckle. GCF with M0 ≥ 1 keeps it.
  Li & Li note that M0 = 0 suits point targets only. A larger M0 is needed for diffuse
  scatterers, but too large an M0 removes the benefit.
* **Implementation choices:**
  * M0 = 1, as in their simulations.
  * The DFT terms k = 0..M0 are evaluated directly. That is O(N·M0) per pixel, with no FFT
    needed for one or two terms.
  * The channels are real RF, so P(−k) = conj P(k) and each k ≥ 1 counts twice. The paper does
    not tie the GCF to RF or baseband data.

## Checks

* **Unit tests:**
  * |CF·DAS| ≤ |GCF·DAS| ≤ |DAS| on random channels.
  * A DC offset plus exactly one cosine cycle across the aperture gives GCF = 1, while CF < 0.8.
* **Independent NumPy implementation** (`scripts/validate/methods_check.py`, `numpy.fft.fft` over
  the aperture): lateral FWHM 0.840 mm in both. The largest image difference near the wires is
  −65 dB.

## Results (Field II, 11 plane waves, f# 1.5)

| | DAS | DAS+CF | DAS+GCF (M0 = 1) |
|---|---|---|---|
| Lateral FWHM (mm) | 0.861 | 0.693 | 0.840 |
| SBR | 105.6 | 857.5 | 640.2 |
| Cyst CNR | 3.04 | 3.05 | **3.59** |
| Cyst gCNR | 0.96 | 0.96 | **0.98** |
| Cyst contrast (dB) | −27.3 | −34.3 | −36.7 |
| Channel SNR at which gCNR < 0.5 | −8.9 dB | −10.8 dB | −10.8 dB |
| Noise floor around points, clean (dB) | −70.3 | −97.1 | −94.5 |

* **Contrast:** the CNR is +18 % over DAS. Li & Li report +16 % to +41 % for M0 = 1–2 in
  simulation and phantom, with and without phase aberration. Our data has no aberration.
* **Why CF does not raise the CNR here (likely):** CF deepens the cyst (−34.3 dB), but it also
  darkens the speckle unevenly, and the wider speckle spread keeps the CNR at the DAS value. GCF darkens the cyst even more
  (−36.7 dB) while it keeps the speckle closer to DAS.
* **Resolution:** GCF keeps the DAS main lobe (0.84 mm). The |k| = 1 terms are exactly the
  aperture patterns of a target slightly off-axis, so the main lobe is not narrowed. CF narrows it
  (0.69 mm). The choice of M0 trades resolution for speckle preservation.
* **Noise:** GCF behaves like CF (gCNR collapses at −10.8 dB channel SNR). At −20 and −30 dB
  channel SNR, its noise floor around the points is about 3 dB above CF's and 6–7 dB above
  SNRD's. A likely reason: noise has a flat aperture spectrum, so GCF passes 3/N of it (|k| ≤ 1)
  where CF passes 1/N.
* **Cost:** the README table measures 0.43 s against 0.28 s for DAS. The two extra DFT terms per
  pixel are computed with cos/sin, without a lookup table.
