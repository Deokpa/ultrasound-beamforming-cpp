# Time reversal (TR, photoacoustic mode)

Prakash et al. (2024, eq. 13) include time reversal among their ten reconstructions. The recorded
signals are sent back into the medium from the element positions, reversed in time. By time
reversibility of the lossless wave equation the field refocuses on the sources, and the field at
the end of the playback is the image (Xu & Wang 2004, doi:10.1103/PhysRevLett.92.033902).

TR needs a full-wave solver, so it is not part of the C++ library: the images are made with
k-Wave and measured in Python with the same definitions as the C++ commands. With TR, all ten
reconstructions of Prakash et al. are covered.

## Pipeline

1. `matlab/kwave_pa_tr.m` reads the single-absorber files of `matlab/kwave_pa_twopoint.m`
   (27.5 mm depth, x = 0 … 600 µm) and rebuilds the same grid (50 µm), medium and array.
   * Each element plays its reversed signal as a distributed source
     (`kWaveArray.getDistributedSourceSignal`).
   * The receive impulse's centre is removed from the time axis, so the field refocuses at the
     last step. `p_final` is cropped to 24–31 mm × ±6 mm.
   * TR is linear in the data, so channel noise is reconstructed separately: three images of
     unit-variance white noise. An image at channel SNR s is
     `image + sqrt(P / 10^(s/10)) * noise_image`, with P the mean square of the channel data,
     the definition of `add_awgn`.
2. `scripts/validate/tr_eval.py` measures the images.
   * Two-point test: the pair image is the image plus its mirror about x = 0, as in
     `usbf pa-twopoint`. Then the lateral profile (envelope maximum over ±λ in depth),
     `pair_dip`, the 19 % crossing, `count_peaks`, and the single absorber's FWHM and `lobe_dip`.
   * Noise: point gCNR (0.5 mm disc vs 1.5–2.5 mm annulus, 256 log bins), SBR and FWHM, as in
     `usbf noise`, on the pixels of its grid.
   * The k-Wave field is band-limited on its 50 µm grid. It is Fourier-upsampled (×8 laterally,
     ×4 axially) before the envelope.

## Check of the evaluation pipeline

`tr_eval.py --check` runs the whole pipeline on back-projection without the filter (`bp`),
computed in NumPy on the same 50 µm grid as the k-Wave output. The C++ `bp` values come from
`usbf pa-twopoint` and `usbf noise` on fine grids.

| | Pipeline (NumPy BP, 50 µm grid) | C++ `bp` |
|---|---|---|
| Lateral FWHM | 0.388 mm | 0.388 mm |
| 19 % dip separation | 0.436 mm | 0.436 mm |
| Sparrow separation | 0.301 mm | 0.301 mm |
| SBR (clean) | 41.6 | 41.6 |
| Point gCNR (clean) | 0.911 | 0.898 |
| SNR at point gCNR < 0.5 | −22.9 dB | −23.6 dB |

* Resolution and SBR agree to the printed digit, so the port of the metrics and the 50 µm
  sampling with Fourier upsampling are sound.
* gCNR agrees within 0.015, and its breakdown within 0.7 dB. Two things differ: the noise
  realisations (NumPy's generator, not `std::mt19937_64`) and the log-histogram range, which is
  set by the faintest pixel.

## Where the images come from

`scripts/kwave_pa_tr.py` is a k-wave-python port of the MATLAB script, run with its NumPy solver
on four CPU cores. Each TR image takes about 8 minutes, and the 16 images take about 35 minutes,
with no MATLAB or GPU.

* The port was checked first. Its forward simulation of the x = 0 absorber matches the MATLAB
  file's channel data to −76 dB of the peak (`--check-forward`).
* The image of every absorber peaks at its true position on the 50 µm grid.

## Results

k-Wave PA absorbers at 27.5 mm, L7-4-like array, noise-free unless stated. The values come from
[results/kwave_pa_tr_twopoint.csv](results/kwave_pa_tr_twopoint.csv),
[results/kwave_pa_tr_pairs.csv](results/kwave_pa_tr_pairs.csv) and
[results/kwave_pa_tr_noise.csv](results/kwave_pa_tr_noise.csv). The other methods are the
C++ values from validation.md §3.1 and noise.md.

| | TR | BP (no filter) | UBP | DAS, all elements | DAS f# 1.5 |
|---|---|---|---|---|---|
| Lateral FWHM | 0.373 mm | 0.388 mm | 0.339 mm | 0.356 mm | 1.026 mm |
| 19 % dip separation | 0.427 mm | 0.436 mm | 0.385 mm | 0.410 mm | 1.122 mm |
| SBR (clean) | 36 | 42 | 41 | – | 51 |
| SNR at point gCNR < 0.5 | −24.4 dB | −23.6 dB | −11.8 dB | – | −27.4 dB |

* **TR behaves like full-aperture back-projection.** In a homogeneous, lossless medium TR is the
  adjoint of the forward operator. It weights each element by the field it radiates, not by a
  solid angle, but it uses the same delays and the same aperture. Its resolution and noise
  tolerance are within 0.015 mm and 1 dB of BP (the pipeline's own BP gives −22.9 dB, so TR is
  about 1.5 dB better on equal terms).
* **Against Prakash et al.** They rate TR among the least noise-tolerant (with DAS, MV, EIGMV).
  Here TR fails 3 dB before DAS, but 8.5 dB after MV and 12.6 dB after UBP, so it is poor next
  to the coherence methods (SLSC −36.5 dB) but not the worst. That matches their grouping only
  loosely. Its SBR (36) is among the lowest, with MV, DMAS and DAS.
* The pair images show two maxima from 0.4 mm on, with no break-up.
