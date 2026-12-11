# Short-lag spatial coherence (SLSC)

`src/combiners.cpp` (`slsc`), Prakash et al. eq. 11; Lediju et al. 2011.

DAS images echo *amplitude*. SLSC images how *similar* neighbouring channels are after the delays,
summed over the short lags:

    R(m) = 1/(N−m) Σ_i  Σ_k s_i(k) s_{i+m}(k) / sqrt( Σ_k s_i(k)²  Σ_k s_{i+m}(k)² )
    SLSC = Σ_{m=1..M} R(m),   M = round(Q·N), Q = 0.2

* N active channels of the f-number aperture, not apodized; k runs over an axial kernel of
  2h + 1 = 17 depths (≈ 1 λ at the default λ/16 axial pixel).
* Speckle from diffuse scatterers has a coherence that falls linearly with lag (van Cittert–
  Zernike), so short lags stay well above 0. Anechoic regions and electronic noise are spatially
  incoherent and give ≈ 0, whatever their amplitude.
* Output is a coherence value, not RF: `detect()` skips the Hilbert envelope
  (`Combiner::output_is_amplitude()`).

## Implementation

The axial kernel needs channel data at neighbouring depths, which the per-pixel combiner
interface does not have. The v2 delay engine already builds a tile of consecutive depths per
column; it now adds `axial_halfwidth()` halo rows above and below each tile and calls
`Combiner::combine_rows()` on the tile. SLSC uses prefix sums along depth of s_i² and
s_i·s_{i+m}, so every kernel sum is O(1) and a pixel costs O(N·M). A test checks that the image
does not depend on the tile size (1, 7, 64, whole column).

## Results

| Data | Method | Lateral FWHM [mm] | CNR | gCNR |
|---|---|---|---|---|
| Field II points / cysts | DAS | 0.861 | 3.04 | 0.96 |
| | SLSC | 1.950 | **10.11** | **1.00** |
| Synthetic cyst, 3 plane waves, no noise | DAS | – | 2.04 | 0.86 |
| | SLSC | – | 1.63 | 0.76 |
| Synthetic cyst, 3 plane waves, 0 dB channel SNR | DAS | – | 0.85 | 0.50 |
| | SLSC | – | **1.55** | **0.75** |

* On Field II cysts SLSC gives black cysts and a smooth background (CNR 3.3× DAS).
* With strong channel noise DAS fills the cyst, SLSC does not: noise is incoherent across
  elements. This is the regime (clutter, noise, deep or difficult patients) SLSC was made for.
* The built-in simulator's noise-free cyst is the one case where SLSC is worse; its sparse point
  scatterers (5 / mm²) give less developed speckle than Field II.
* A noise-free point target is 2.3× wider in SLSC (1.95 vs 0.86 mm): all echoes of a single
  scatterer are coherent, sidelobes included, so SLSC is a contrast tool, not a resolution tool.
* Cost: 1.1 s for the Field II point frame vs 0.45 s for DAS (M lags × N channels per pixel).

## Reference

M. A. Lediju, G. E. Trahey, B. C. Byram, J. J. Dahl, "Short-lag spatial coherence of backscattered
echoes: imaging characteristics," *IEEE Trans. Ultrason. Ferroelectr. Freq. Control* 58(7),
1377–1388 (2011), doi:10.1109/TUFFC.2011.1957.
