# Universal back-projection (photoacoustic mode)

Universal back-projection (UBP; Xu & Wang 2005, Prakash et al. 2024 eq. 6) is the standard
analytic reconstruction for photoacoustic (PA) tomography. It is implemented here as
`ubp_reconstruct()` (`include/usbf/ubp.hpp`, `src/ubp.cpp`) and as the methods `ubp` and `bp` of
`usbf run`, `usbf sparrow --mode pa` and `usbf pa-twopoint`.

## What it does

For a detection surface S0 and a source at r, the initial pressure is

  p0(r) = ∫ b(r0, t = |r − r0| / c) dΩ0 / Ω0,   b(r0, t) = 2 p(r0, t) − 2 t ∂p(r0, t)/∂t,

with dΩ0 = cos θ0 dS0 / |r − r0|², the solid angle that the detector element dS0 subtends at r.

DAS back-projects the measured pressure p with an apodization window. UBP differs in two ways:

* **The filter b = p − t ∂p/∂t.** At a few MHz, t ∂p/∂t is hundreds of times larger than p, so b
  is essentially −t ∂p/∂t. This is a time derivative, i.e. a ramp filter that boosts the high
  frequencies, weighted by the arrival time (the 1/r spreading of the spherical wave).
* **Solid-angle weights instead of a window.** For elements on z = 0 with their normal along z,
  cos θ0 / R² = z / R³. The sum is normalized by the solid angle that the elements used actually
  subtend. With a linear array the surface does not enclose the source (Ω0 < 2π), which is the
  usual limited-view form of UBP.

By default every element is used, as in the paper (`UbpParams::f_number = 0`). `bp` is the same
back-projection without the filter (`UbpParams::derivative = false`). It separates the effect of
the filter from that of the weights and the aperture.

Implementation: the filter uses central differences in time, with t measured from the laser shot
(t0 + i/fs). The pixel loop uses the same linear interpolation as the delay engine. It is a plain
loop over every element, without the delay tables and tiles of the DAS kernels: 0.29 s for the
383 × 2223 grid against 0.08 s for DAS (f# 1.5), on 4 cores.

## Independent check

`scripts/validate/ubp_check.py` re-implements UBP from the paper's equations in NumPy:
`numpy.gradient` for ∂p/∂t, `numpy.interp` for the delays, float64. It compares the normalized
envelopes within ±1 mm × ±0.5 mm of every target.

| Data | Method | Largest difference C++ vs NumPy | Lateral FWHM, C++ / NumPy |
|---|---|---|---|
| Built-in PA simulator, 11 points | `ubp` | −73.4 dB | 0.310 / 0.310 mm |
| Built-in PA simulator, 11 points | `bp` | −64.9 dB | 0.347 / 0.347 mm |
| k-Wave PA absorber at x = 0, 27.5 mm | `ubp` | −110.3 dB | 0.340 / 0.340 mm |
| k-Wave PA absorber at x = 0, 27.5 mm | `bp` | −82.0 dB | 0.390 / 0.390 mm |

The peaks are within 36 µm (built-in) and 14 µm (k-Wave) of the true positions. The larger
differences on the built-in data come from the Hilbert transform: the NumPy check takes it over a
±2 mm window, the C++ envelope over the whole column, and neighbouring targets are closer there.

## Results

The two-point test of [validation.md §3.1](validation.md#photoacoustic-sources-k-wave) was run at
27.5 mm on two data sets:

* **k-Wave:** pairs of k-Wave PA absorbers formed by mirroring, from
  [results/kwave_pa_ubp.csv](results/kwave_pa_ubp.csv) and
  [results/kwave_pa_ubp_pairs.csv](results/kwave_pa_ubp_pairs.csv).
* **Built-in PA simulator:** found by bisection, from
  [results/sparrow_pa_ubp.csv](results/sparrow_pa_ubp.csv).

| Method | Aperture | k-Wave: FWHM | k-Wave: 19 % dip | Built-in: FWHM | Built-in: 19 % dip |
|---|---|---|---|---|---|
| DAS (Hann) | f# 1.5 | 1.026 mm | 1.122 mm | 0.931 mm | 1.023 mm |
| DAS (Hann) | all elements | 0.356 | 0.410 | 0.315 | 0.363 |
| BP (solid angle, no filter) | all elements | 0.388 | 0.436 | 0.344 | 0.390 |
| **UBP** | all elements | **0.339** | **0.385** | **0.310** | **0.359** |
| MV (I/Q), for reference ([validation.md](validation.md#photoacoustic-sources-k-wave)) | f# 1.5 | – | 0.248 | – | 0.241 |

On the k-Wave absorber at x = 0 (`usbf run`), the signal-to-background ratio (SBR) is 50.4 for
DAS at f# 1.5, 41.7 for BP and 41.0 for UBP. On the built-in 11-point phantom it is 130, 84 and 64.

* **Most of UBP's resolution comes from the aperture.** UBP separates two absorbers at 0.39 mm,
  against 1.12 mm for DAS at f# 1.5. DAS with every element is almost as good (0.41 mm).
* **The filter adds 8–12 %.** BP → UBP goes from 0.436 to 0.385 mm on k-Wave, and from 0.390 to
  0.359 mm on the built-in data. The gain is larger on k-Wave, whose absorber emits the broadband
  N-shaped wave that the ramp filter is designed for. The built-in simulator's Gaussian pulse is
  narrowband.
* **The solid-angle weights alone narrow the effective aperture.** z/R³ favours the elements
  above the pixel, so BP (0.436 mm) is slightly worse than uniform-weight full-aperture DAS
  (0.410 mm). The filter more than makes up for this.
* **The price is background.** With the full aperture and the high-pass filter, the SBR drops
  from 50 (DAS, f# 1.5) to 41 on k-Wave, and from 130 to 64 on the built-in phantom. These are
  the limited-view arcs typical of UBP with a linear array.
* **Ranking.** UBP is the best non-adaptive method in this two-point test. MV on the analytic
  signal still separates the absorbers at about 0.25 mm. Time reversal (TR, Prakash eq. 13)
  needs k-Wave to propagate the data backwards and has not been run.

## References

* M. Xu, L. V. Wang, "Universal back-projection algorithm for photoacoustic computed tomography,"
  *Phys. Rev. E* 71, 016706 (2005), [doi:10.1103/PhysRevE.71.016706](https://doi.org/10.1103/PhysRevE.71.016706).
