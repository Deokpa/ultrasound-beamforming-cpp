# Adaptive beamformers: MV, EIGMV and GSC

`src/combiners.cpp` (`mv`, `mv_iq`, `mv_iq_ta`, `eigmv`, `gsc`), `src/linalg.cpp` (Cholesky, symmetric eigen-decomposition).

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

## Generalized sidelobe canceller (GSC), eq. 12

The GSC (Griffiths & Jim 1982) solves the same constrained problem as MV in two paths:

    w = w_q − B w_a,   w_q = a / L,   w_a = (Bᵀ R B)⁻¹ Bᵀ R w_q

* **Fixed path.** w_q is the quiescent beamformer: plain DAS of the subarray. It already
  satisfies the constraint wᵀ a = 1.
* **Blocking matrix.** The columns of B are orthogonal to a (Bᵀ a = 0), so the focus signal
  cannot reach the adaptive path. Here B holds first differences, e_i − e_(i+1): neighbouring
  delayed channels subtracted, which cancels anything that arrives in phase from the focus.
* **Adaptive path.** w_a is the unconstrained Wiener filter that predicts the DAS output from
  the blocked channels. Subtracting the prediction removes interference and sidelobe energy.
  No constraint is needed there, so an FPGA or a streaming implementation can adapt it with LMS
  instead of solving a constrained system.

The same R (subarray averaging and diagonal loading) is used as for MV. With any full-rank B whose
columns span the null space of aᵀ, the result is exactly the MV weight vector. The code therefore
checks two implementations of one answer:

* **C++ GSC vs C++ MV:** on random channels with 8–64 elements, the outputs agree to 1e-5 relative
  (float output; test `GeneralizedSidelobeCanceller.EqualsMinimumVariancePerPixel`).
* **Images:** on the Field II points the two images agree to −253 dB. On the cysts they are bit
  for bit the same. FWHM, SBR, CNR and gCNR are identical to MV's.
* **Independent NumPy check** (`scripts/validate/methods_check.py`, method `gsc`): it uses an
  orthonormal null-space basis from `scipy.linalg.null_space` instead of the difference matrix.
  On random data it agrees with the NumPy MV to 7e-14 relative, so the result does not depend on
  the choice of B. Against the C++ image the agreement is the same as for MV.
* **Cost:** 1.09–1.19× MV in the same run (Field II cysts 1.58 vs 1.45 s, points 2.26 vs 1.90
  s). Forming Bᵀ R B and Bᵀ R w_q costs O(L²) on top of a Cholesky of size L − 1.

**What this means for the comparison with Prakash et al.** Their Table 2 lists GSC among the
noise-tolerant methods and MV among the poor ones. For the same covariance and loading the two
cannot differ, so the difference in their study must come from settings: GSC adapted
iteratively, other loading or averaging, or a different subarray length. Their paper does not give
these settings. Here GSC has exactly MV's noise behaviour (gCNR below 0.5 at −0.3 dB channel SNR).

## MV on the analytic signal (`mv_iq`)

Capon's beamformer is a narrowband method with complex weights; Holfort et al. (2009) apply it per
frequency subband for that reason. `mv` above uses one real RF sample per channel, so its
covariance depends on the instantaneous phase of each echo at that depth. For a single target this
does not matter. For two overlapping echoes that are not in phase, the weights change sign from
pixel to pixel and the image breaks up: two targets λ/8 apart in depth and 34 µm apart laterally
give 8 maxima above −6 dB, the brightest one off both targets
([validation.md §3.1](validation.md#31-two-point-resolution-sparrow-study)).

`mv_iq` uses the delayed analytic signal x (Hilbert transform per raw channel, as for PCF and JCF):

    R = (1/K) Σ x_l x_lᴴ + ε I,   w = R⁻¹ a / (aᴴ R⁻¹ a),   output |wᴴ mean_l(x_l)|  (an envelope)

* Same subarrays (L = M/2) and loading (0.01·tr(R)/L) as `mv`.
* The Hermitian system (A + iB)(u + iv) = a is solved as the real symmetric positive definite
  system [A −B; B A][u; v] = [a; 0] with the existing Cholesky solver, so the library still needs
  no complex linear algebra.
* Unit tests: coherent channels return their amplitude at any phase; random channels match a
  direct `std::complex` solver, and a common phase rotation does not change the output; the 90°
  pair at 0.2 mm has 2 maxima with `mv_iq` and more than 2 with `mv`.
* NumPy (`methods_check.py`, `mv_iq`): lateral FWHM 0.116 vs 0.115 mm, largest difference −24.6 dB
  (real-valued MV: −20.4 dB; both are limited by ill-conditioned pixels away from the wires).

Results: lateral FWHM 0.115 mm on the Field II wires (MV 0.222), two-point separation 0.238 mm in
phase (MV 0.327, DAS 0.748) and 0.135 mm at 90°. Speckle is as poor as with MV (gCNR 0.73),
because there is still no temporal averaging, and it costs ~30× DAS (a 2L × 2L Cholesky per pixel
plus the Hilbert transform).

## Temporal averaging (`mv_iq_ta`)

Without averaging, MV estimates R from one depth sample per pixel. On speckle that estimate is
noisy, the weights change from pixel to pixel, and the cyst background becomes grainy (gCNR 0.73
for MV (I/Q)). Synnevåg et al. (2009) also average R over 2K+1 time samples around the pixel; the
same estimate is written out as eq. 13 of Mozaffarzadeh et al. (arXiv:1709.07965):

    R = 1 / ((2K+1)(M−L+1)) Σ_{n=−K..K} Σ_l x_l(k+n) x_l(k+n)ᴴ

* K = 8 image rows, so 17 rows. On the README grid (λ/16 per row) that is about one wavelength, close
  to the pulse length (axial FWHM 0.24 mm). The output still uses x̄ of the pixel's own row.
* The channels are those active at the pixel's depth, read at every row of the window.
* **Implementation.** The combiner declares an axial kernel (`axial_halfwidth() = 8`), like SLSC, so
  the tiled engine hands it the halo rows. Along a column, R is a running sum: the row that enters
  the window is added and the row that leaves is subtracted. A fresh sum is taken only when the
  aperture changes. This took the Field II point frame from 44 s to 12 s with the same image
  (unit test `RunningWindowMatchesARecomputedWindow`).
* **NumPy** (`methods_check.py`, `mv_iq_ta`): FWHM 0.143 vs 0.143 mm, largest difference −30 dB.

| Field II | Lateral FWHM | Axial FWHM | CNR | gCNR |
|---|---|---|---|---|
| DAS | 0.861 | 0.236 | 3.04 | 0.96 |
| MV (I/Q) | 0.115 | 0.252 | 1.50 | 0.73 |
| MV (I/Q, TA) | 0.143 | 0.240 | 2.74 | **0.94** |
| EIGMV | 0.223 | 0.141 | 2.85 | 0.94 |

* Temporal averaging restores the speckle almost to DAS (gCNR 0.94 vs 0.96) while the main lobe
  stays 6× narrower than DAS. This is the trade-off the papers describe.
* It reaches EIGMV's gCNR with a 1.6× narrower main lobe, and needs no eigen-decomposition.
* Cost: two-point separation gets worse (0.306 mm in phase against 0.238 mm without averaging) and
  so does robustness to noise (0.48 mm at −30 dB channel SNR).
  A likely reason, not tested separately: over a 17-row window the echoes of two close targets
  overlap more in the covariance than at a single depth
  ([validation.md §3.1](validation.md#31-two-point-resolution-sparrow-study)).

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

- L. J. Griffiths, C. W. Jim, "An alternative approach to linearly constrained adaptive beamforming,"
  *IEEE Trans. Antennas Propag.* 30(1), 27–34 (1982), doi:10.1109/TAP.1982.1142739.

- J.-F. Synnevåg, A. Austeng, S. Holm, "Adaptive beamforming applied to medical ultrasound imaging,"
  *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 54(8), 1606–1613 (2007), doi:10.1109/TUFFC.2007.431.
- I. K. Holfort, F. Gran, J. A. Jensen, "Broadband minimum variance beamforming for ultrasound
  imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 56(2), 314–325 (2009),
  doi:10.1109/TUFFC.2009.1040.
- J.-F. Synnevåg, A. Austeng, S. Holm, "Benefits of minimum-variance beamforming in medical ultrasound
  imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 56(9), 1868–1879 (2009),
  doi:10.1109/TUFFC.2009.1263.
- M. Mozaffarzadeh, A. Mahloojifar, M. Orooji, K. Kratkiewicz, S. Adabi, M. Nasiriavanaki,
  "Linear-array photoacoustic imaging using minimum variance-based delay multiply and sum adaptive
  beamforming algorithm," *J. Biomed. Opt.* 23(2), 026002 (2018), doi:10.1117/1.JBO.23.2.026002
  (arXiv:1709.07965), eq. 13 (temporal and spatial averaging written out).
- B. M. Asl, A. Mahloojifar, "Eigenspace-based minimum variance beamforming applied to medical
  ultrasound imaging," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 57(11), 2381–2390 (2010),
  doi:10.1109/TUFFC.2010.1706.
