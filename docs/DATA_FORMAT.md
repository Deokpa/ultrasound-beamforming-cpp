# Data format (HDF5)

`usbf` reads one HDF5 file per acquisition. The MATLAB scripts in `matlab/` and `usbf simulate`
write the same layout. Dimensions are given in C (row-major) order; MATLAB writes them reversed,
so MATLAB's `[n_samp n_elem n_tx]` array appears here as `[n_tx][n_elem][n_samp]`.

| Dataset | Type | Shape | Meaning |
|---|---|---|---|
| `/rf` | float32 | `[n_tx][n_elem][n_samp]` | RF channel data (one transmit may be stored as `[n_elem][n_samp]`) |
| `/mode` | float64 | `[1]` | 0 = plane-wave pulse-echo, 1 = photoacoustic (receive only) |
| `/fs` | float64 | `[1]` | sampling frequency [Hz] |
| `/c` | float64 | `[1]` | speed of sound used by the simulation [m/s] |
| `/f0` | float64 | `[1]` | centre frequency [Hz] |
| `/pitch` | float64 | `[1]` | element pitch [m] |
| `/elem_x` | float64 | `[n_elem]` | element centres [m], x = 0 at the array centre |
| `/angles` | float64 | `[n_tx]` | steering angle per transmit [rad] (plane-wave mode) |
| `/t0` | float64 | `[n_tx]` | time of the first sample of each transmit [s] |
| `/phantom/point_x`, `/phantom/point_z` | float64 | `[n_points]` | point targets for FWHM / SBR (optional) |
| `/phantom/cyst_x`, `/phantom/cyst_z`, `/phantom/cyst_r` | float64 | `[n_cysts]` | cysts for CNR / gCNR (optional) |

## Time convention

`t = 0` is the moment the first element fires. A plane wave steered by `θ` fires element `i` at
`(x_i sin θ + L/2 |sin θ|) / c`, so the wavefront reaches `(x, z)` at
`(x sin θ + z cos θ + L/2 |sin θ|) / c` (Perrot et al. 2021). Sample `k` of transmit `j` is at
`t0[j] + k / fs`; the Field II script subtracts the two-way pulse delay from `t0`, so that the
pulse peak sits exactly at the time of flight.

## Results (`usbf run`)

`images.h5` holds `/x`, `/z` [m] and one group per method with `env` (normalised envelope,
`[nx][nz]`) and `time_s`. `metrics.json` holds per-target and summary metrics.
