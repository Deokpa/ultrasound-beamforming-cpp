# Adaptive beamformers: MV and EIGMV

`src/combiners.cpp` (`mv`, `eigmv`), `src/linalg.cpp` (Cholesky, symmetric eigen-decomposition).

## Minimum variance (Capon), Prakash et al. eq. 9

DAS uses fixed weights. MV chooses, for every pixel, the weights that minimise the output power
while keeping unit gain in the focus direction:

    min_w  w^T R w   subject to  w^T a = 1   →   w = R⁻¹ a / (aᵀ R⁻¹ a),  a = 1 (channels already delayed)

* **Channels:** the M elements inside the f-number aperture, *not* apodized (MV sets its own taper).
* **Spatial smoothing (subarray averaging):** a single snapshot gives a rank-one R, so the aperture
  is split into K = M − L + 1 overlapping subarrays of length L = M/2 and
  R = (1/K) Σ x_l x_lᵀ (Synnevåg et al. 2007). This also decorrelates coherent echoes, which
  otherwise cancel the desired signal.
* **Diagonal loading:** R + ε I with ε = 0.01 · tr(R) / L, for robustness to delay errors.
* **No temporal averaging:** the combiner interface sees one depth sample per pixel. This is the
  main reason MV darkens speckle here (below).
* Output: wᵀ · mean_l(x_l).

## Eigenspace MV (EIGMV), eq. 10

R = E Λ Eᵀ. Keep the eigenvectors with λ ≥ γ λ_max (γ = 0.5) as the signal subspace E_s and
project the MV weights onto it: w_s = E_s E_sᵀ w (Asl & Mahloojifar 2010). Noise-subspace
components, which raise the background in MV, are removed.

The eigen-decomposition (Householder tridiagonalisation + implicit QR with Wilkinson shifts) is
written from scratch in `src/linalg.cpp` so that the library has no linear-algebra dependency;
`tests/test_linalg.cpp` checks reconstruction, orthonormality and a rank-one case.

## Results (Field II, same data as the README table)

| Method | Lateral FWHM [mm] | SBR | CNR | gCNR | Time [s] |
|---|---|---|---|---|---|
| DAS | 0.861 | 105.6 | 3.04 | 0.96 | 0.58 |
| MV | **0.222** | 40.0 | 1.61 | 0.76 | 1.96 |
| EIGMV | **0.223** | 126.2 | 2.85 | 0.94 | 31.4 |

* MV narrows the main lobe 3.9× (0.86 → 0.22 mm), far more than any non-adaptive combiner.
* MV alone raises the background (SBR 106 → 40) and loses cyst contrast (gCNR 0.96 → 0.76):
  with a single snapshot the covariance estimate is noisy and the weights fluctuate from pixel
  to pixel, which fragments the speckle.
* EIGMV keeps the resolution and restores the background and the contrast (SBR 126, gCNR 0.94).
* Cost: MV is ~3× DAS (one L × L Cholesky per pixel, L ≤ 64). EIGMV is ~50× DAS because of the
  per-pixel eigen-decomposition (O(L³)); this is the case for GPU or for a cheaper subspace
  estimate (power iteration on the few dominant eigenvectors).

Unit test `MinimumVariance.ResolvesTwoPointsThatDasMerges`: two points 0.5 mm apart at 20 mm
(below the DAS resolution) show no dip with DAS (+0.4 dB), a −6.7 dB dip with MV and −5.3 dB
with EIGMV.

## References

- J.-F. Synnevåg, A. Austeng, S. Holm, "Adaptive beamforming applied to medical ultrasound imaging,"
  *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 54(8), 1606–1613 (2007), doi:10.1109/TUFFC.2007.431.
- B. M. Asl, A. Mahloojifar, "Eigenspace-based minimum variance beamforming applied to medical
  ultrasound imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 57(11), 2381–2390 (2010),
  doi:10.1109/TUFFC.2010.1706.
