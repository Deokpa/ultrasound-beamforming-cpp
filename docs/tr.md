# Time reversal (TR, photoacoustic mode)

Prakash et al. (2024, eq. 13) include time reversal among their ten reconstructions. The recorded
signals are sent back into the medium from the element positions, reversed in time. By time
reversibility of the lossless wave equation the field refocuses on the sources, and the field at
the end of the playback is the image (Xu & Wang 2004, doi:10.1103/PhysRevLett.92.033902).

TR needs a full-wave solver, so it is not part of the C++ library: the images are made with
k-Wave and measured in Python with the same definitions as the C++ commands.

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

## Results

Pending: the k-Wave TR runs need the desktop GPU. The table rows (19 % dip, SBR, noise
breakdown) will be added to [validation.md](validation.md#prakash-table-2-in-their-own-modality-k-wave-pa-summary)
when they are in.
