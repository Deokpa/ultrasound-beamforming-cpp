# Stolt's f-k migration (Fourier-domain plane-wave reconstruction)

D. Garcia, L. Le Tarnec, S. Muth, E. Montagnon, J. Porée, G. Cloutier, "Stolt's f-k migration for
plane wave ultrasound imaging," *IEEE TUFFC* 60(9), 1853–1867 (2013),
doi:10.1109/TUFFC.2013.2771.

DAS computes a delay for every pixel and element. f-k migration reconstructs the whole image with
FFTs and one interpolation in the frequency domain, which is how seismic migration works (R. H.
Stolt, "Migration by Fourier transform," *Geophysics* 43(1), 23–48, 1978, doi:10.1190/1.1440826). It needs a different echo model, so it is a useful cross-check of DAS. It is also the
standard Fourier-domain method for plane-wave imaging in NDT. Code: `include/usbf/fkmig.hpp`,
`src/fkmig.cpp`. Run with `usbf run --methods fkmig`.

## 1. The exploding-reflector approximation

After a plane wave at angle θ, the echo of a point (x0, z0) reaches element x at

    t(x) = (x0 sin θ + z0 cos θ + sqrt(z0² + (x − x0)²)) / c.

After the steering compensation t̃ = t − x sin θ / c, this curve is approximated by the hyperbola
of an exploding reflector (ERM): t̃ ≈ sqrt(z'² + (x − xa)²) / v. Matching the value, slope and
curvature of the two curves at x = x0 gives three equations. Their solution is:

* ERM velocity v = c / sqrt(1 + cos θ + sin² θ). At 0° this is c/√2.
* ERM depth z' = β z0, with β = (1 + cos θ)^{3/2} / (1 + cos θ + sin² θ).
* Apex shift xa − x0 = γ z0, with γ = sin θ / (2 − cos θ).

These are the expressions used by Garcia et al. We re-derived them for this implementation:
1 + cos θ + sin² θ = (1 + cos θ)(2 − cos θ).

## 2. Algorithm (per transmit, then coherent compounding)

1. Take the FFT along t of each channel, zero-padded to 2× the record length.
2. Multiply by exp(2πi f (x sin θ / c − τ)). This applies the steering compensation and the time
   origin τ = t0 − (L/2)|sin θ| / c: the transmit delays start at the first-firing element.
3. Take the FFT along x, zero-padded to 2× the element count to avoid lateral wrap-around.
4. Apply the Stolt mapping. For each kx, the output at kz' = 2f / (β c) takes the input spectrum
   at f_kz = v sqrt(kx² + kz'²), interpolated linearly in f. It is multiplied by the Jacobian
   f / f_kz and doubled, so the inverse FFT gives the analytic signal.
5. Take the inverse FFT along f → z, with z = c t / 2.
6. Apply the lateral shift back by −γ z as a phase ramp exp(2πi kx γ z) in (kx, z).
7. Take the inverse FFT along x, with the spectrum zero-padded 4× (lateral upsampling to
   pitch/4). Sum over transmits. Interpolate bilinearly onto the image grid.

Steps 1–3 and 5–7 are FFTs, parallelised with OpenMP over channels, kx and depth rows.

## 3. Checks

* **Independent NumPy implementation** (`scripts/validate/fkmig_check.py`). It is written from
  the equations above. It uses `numpy.fft` and `numpy.interp`, and an exact inverse DFT at the
  image columns instead of zero-padding and linear interpolation. Results on the Field II wires:
  * Lateral FWHM: C++ 0.518 mm, NumPy 0.515 mm.
  * Largest image difference near the wires: −39.6 dB (median −40.9 dB).
  * The envelope here is the Hilbert transform of the real part, as in `usbf run`. Taking the
    modulus of the analytic f-k image instead changes the envelope by up to −31 dB.
* **Positions:** the wire peaks are at most 36 µm from the true positions and at most 18 µm from
  the DAS peaks. The grid step is λ/3 ≈ 99 µm.
* **Unit tests** (`tests/test_fkmig.cpp`):
  * Positions within λ/4 laterally and λ/8 axially.
  * Steered single transmits at the right depth.
  * A narrower PSF than DAS at f# 1.5.
  * Photoacoustic data is rejected.

## 4. Results (Field II, 11 plane waves −10°…10°, same run)

| | f-k migration | DAS f# 1.5, Hann (default) | DAS full aperture, boxcar |
|---|---|---|---|
| Lateral FWHM (mm) | 0.518 | 0.861 | **0.369** |
| Axial FWHM (mm) | 0.240 | 0.236 | 0.247 |
| SBR (points) | 56.7 | 105.6 | **114.2** |
| CNR (cysts) | 2.58 | 3.04 | **3.20** |
| gCNR (cysts) | 0.943 | 0.962 | **0.970** |
| Time, points frame, 4 threads (s) | 0.71 | 0.29 | 0.70 |

* **Resolution sits between the two DAS settings.** f-k uses the full aperture without
  apodization, so it is sharper than DAS at f# 1.5. It is 40 % wider than DAS over the same full
  aperture. By the ablation sweep ([ablation.md](ablation.md)), it corresponds to Hann DAS at
  f# ≈ 0.65 or boxcar DAS at f# ≈ 1.2.
* **The reason is the ERM approximation.** At 0°, the exact travel time is (z + sqrt(z² + u²))/c
  and the ERM curve is sqrt(4z² + 2u²)/c. At z = 20 mm, they differ by about 0.2 periods at a
  receive angle of 27° (u = z/2, f# 1) and 2.4 periods at 45° (u = z). Echoes from wide angles
  therefore add incoherently, and the useful aperture is about f# 1.
* **Steered single transmits are misplaced laterally.** In the built-in simulator they land
  0.07–0.16 mm (about λ/3) to the side, in opposite directions for ±10°. The fit is exact only at
  x = x0. The shift cancels in the symmetric compound: the compounded peaks match DAS within 18 µm.
* **Contrast is lower than DAS** (CNR 2.58 vs 3.04, SBR roughly halved). The image has no receive
  apodization, and the part of the aperture that adds incoherently raises the side lobes.
* **Comparison with Garcia et al.:** their abstract reports "comparable or better" CNR and lateral
  resolution than DAS. We find better resolution than DAS at f# 1.5 but lower CNR, and worse
  results than full-aperture DAS. The conditions differ. Their DAS settings (f-number,
  apodization) and their data are not reproduced here. Our Field II elements have a finite width
  (directivity), which f-k migration does not model. We have not reproduced their figures, so this
  stays an open difference.
* **Speed:** with a textbook radix-2 FFT, f-k takes 0.71 s against 0.29 s for the AVX2 DAS (v3)
  on the same grid. It is as fast as full-aperture DAS (0.70 s). The f-k cost does not grow with
  the number of pixels or the aperture: it is a fixed number of FFTs per transmit. DAS cost scales
  with pixels × aperture elements. With `time_pad 1` (no 2× zero-padding in t), f-k takes 0.44 s
  at almost the same FWHM (0.525 mm). The default keeps the padding for a finer Stolt
  interpolation.
