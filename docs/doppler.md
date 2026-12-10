# Colour-flow and power Doppler

`include/usbf/doppler.hpp`, `src/doppler.cpp`, CLI `usbf doppler`.

```
N plane-wave frames at PRF ──DAS──▶ analytic signal per frame (Hilbert along z)
  ──clutter filter──▶ polynomial regression along slow time (order K)
  ──autocorrelation──▶ R0 = Σ|x|², R1 = Σ x[n+1] x*[n]  (summed over an axial kernel)
  ──▶ velocity  v = c · PRF · arg(R1) / (4π f),   power = R0
```

| Stage | Implementation | Notes |
|---|---|---|
| Ensemble | `simulate_ensemble()`, `flow_phantom()`, `Vessel` | Blood scatterers move by v/PRF per frame; tissue is static and `clutter_db` stronger. Inclined vessel, laminar (parabolic) profile. |
| Clutter filter | `wall_filter(frames, K)` | Projects out orthonormal polynomials of degree 0…K along slow time (Bjærum et al. 2002). K = 0 is mean removal. |
| Kasai | `VelocityEstimator::Kasai` | Lag-one slow-time autocorrelation with the nominal f0 (Kasai et al. 1985). |
| Loupas | `VelocityEstimator::Loupas` | 2-D autocorrelation: the axial lag-one phase gives the local mean RF frequency, used in place of f0 (Loupas et al. 1995). |
| Display | `write_color_flow_ppm()` | Red = towards the probe, blue = away, power gate (default −25 dB). |

Sign convention: positive velocity = towards the probe. Nyquist velocity v_N = c·PRF / (4 f0)
= 0.37 m/s at 5 kHz and 5.2 MHz; faster flow wraps (tested).

## Why Loupas and not plain Kasai

With the nominal f0 Kasai reads |v| about 5–6 % low. The beamformed RF has a mean frequency of
about 4.98 MHz, not 5.21 MHz: the band is wide (70 %), and receive elements off the axis see a
path change of only cos φ · dz. Estimating the mean frequency per pixel from the axial
autocorrelation removes this bias. The test `FlowVelocity` checks both on uniformly moving
speckle (−0.25 … +0.25 m/s): Loupas within 3 % + 2 mm/s, Kasai low but within 10 %.

## Vessel demo

```bash
./build/usbf doppler --out results/doppler   # 128 elements, 0° plane wave, 16 frames at 5 kHz
```

Vessel at 30°, radius 2 mm, peak speed 0.5 m/s (peak axial 0.25 m/s, away), static tissue 40 dB
stronger than blood. Error of the axial velocity inside 0.8 × radius:

| Estimator | Bias [m/s] | RMS error [m/s] | RMS error [% of peak] |
|---|---|---|---|
| Kasai, no clutter filter | +0.194 | 0.199 | 79.8 |
| Kasai, regression order 2 | +0.013 | 0.023 | 9.3 |
| Loupas, regression order 2 | −0.001 | 0.016 | 6.5 |

Clutter filter order (Loupas RMS error): K = 1 → 6.3 %, K = 2 → 6.5 %, K = 3 → 6.9 %. Static
clutter needs only the low orders; higher orders start to cut slow blood near the wall. Mean
blood-to-tissue power goes from −18.4 dB to +27.7 dB with K = 2.

Time on 4 cores for the 16-frame ensemble (136 × 434 px): beamforming + analytic signal 283 ms,
clutter filter 5.5 ms, three estimators 14.5 ms. Beamforming dominates, as in B-mode, so the
delay-engine optimisations on the roadmap speed up Doppler directly.

![Doppler](results/doppler_vessel.png)

Near the far wall the estimate is pulled towards the slower side and the gate spills beyond the
vessel: the axial kernel (9 px ≈ 0.33 mm) and the PSF mix wall and lumen. That is the usual
trade-off between kernel length (variance) and spatial resolution.

## References

- C. Kasai, K. Namekawa, A. Koyano, R. Omoto, *IEEE Trans. Sonics Ultrason.* 32(3), 458–464 (1985),
  doi:10.1109/T-SU.1985.31615.
- T. Loupas, J. T. Powers, R. W. Gill, *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 42(4),
  672–688 (1995), doi:10.1109/58.393110.
- S. Bjærum, H. Torp, K. Kristoffersen, *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 49(2),
  204–216 (2002), doi:10.1109/58.985705.
