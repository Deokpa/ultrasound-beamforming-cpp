# B-mode display chain

`include/usbf/bmode.hpp`, `src/bmode.cpp`, CLI `usbf bmode`.

```
beamformed RF ──TGC──▶ envelope (Hilbert) ──20·log10──▶ + gain, clip to [−DR, 0] dB
              ──map──▶ 0…255 gray ──scan conversion──▶ display raster (PGM)
```

| Stage | Implementation | Notes |
|---|---|---|
| TGC | `Tgc{alpha_db_cm_mhz, curve}`, `apply_tgc()` | Gain(z) = α·f0·path + user curve. Path = 2z (pulse-echo) or z (photoacoustic). The curve is a list of (depth, dB) points, linearly interpolated and held at the ends, like the slider bank of a scanner. Applied to RF before detection, as on a scanner front end. |
| Envelope | `envelope()` (signal.hpp) | FFT Hilbert transform along depth. |
| Log compression | `log_compress(env, BModeParams)` | Normalised to the image maximum (or to 1.0), gain added, clipped to the dynamic range. |
| Gray mapping | `to_gray8()` | −DR dB → 0, 0 dB → 255. |
| Scan conversion | `ScanConverter` interface, `LinearScanConverter` | A linear array only needs resampling to square pixels (bilinear). A phased or convex array would implement the polar→Cartesian map behind the same interface. |
| Output | `write_pgm()` | Binary PGM (P5), no image library needed. |

## Attenuation and TGC check

The simulator takes `--atten α` [dB/(cm·MHz)] and scales every echo by 10^(−α·f0·path/20), where
the path is the round-trip time of flight times c (a narrow-band model at f0, no pulse
down-shift). TGC with the same α undoes it.

Cyst phantom, 3 plane waves, DAS, mean speckle level per 5 mm depth band (dB re image maximum):

```bash
./build/usbf simulate --phantom cyst --angles -4:4:4 --atten 0.5 --out data/cyst_att.h5
./build/usbf bmode --in data/cyst_att.h5 --out bmode.pgm --tgc-alpha 0.5
```

| Depth [mm] | No attenuation | 0.5 dB/cm/MHz, no TGC | 0.5 dB/cm/MHz + TGC |
|---|---|---|---|
| 10–15 | −39.8 | −31.9 | −39.7 |
| 15–20 | −36.8 | −31.5 | −36.7 |
| 20–25 | −32.8 | −30.1 | −32.7 |
| 25–30 | −33.5 | −33.4 | −33.4 |
| 30–35 | −33.4 | −35.9 | −33.3 |

With TGC the depth profile matches the attenuation-free one within 0.1 dB. The remaining rise
with depth in the attenuation-free column is the dynamic f-number aperture: the number of active
elements grows with depth and the simulator has no 1/r spreading. A user curve (`--tgc 10:0,30:-4`)
can flatten it, which is the job of the TGC sliders on a scanner.

![TGC](results/bmode_tgc.png)

The unit test `Tgc.CompensatesSimulatedAttenuation` checks the same thing on two point targets
(10 and 35 mm): the extra loss is the expected 13 dB ± 1.5 dB, and after TGC it is 0 ± 1 dB.

## CLI

```
usbf bmode --in data.h5 --out img.pgm [--method das] [--fnum 1.5]
           [--tgc-alpha 0.5] [--tgc 10:0,30:6]   # depth_mm:gain_dB pairs
           [--dr 60] [--gain 0] [--pixel 0.1]     # pixel size in mm
```
