# SNR-dependent coherence factor (DAS+SNRD)

`make_combiner("das_snrd")`, `src/combiners.cpp` (class `DasSnrd`).

## Why

The coherence factor (CF) multiplies DAS by the ratio of coherent to incoherent channel energy.
It removes incoherent noise and side lobes well, but it also scales down speckle, where the
channels are only partially coherent, so tissue gets darker and grainier. The SNR-dependent CF
(Wang & Li 2014) keeps CF's behaviour where the channel SNR is low and relaxes it where the SNR
is high.

## Definition

For the N active, apodized channels v_i of one pixel:

```
CF    = |Σ v_i|² / (N Σ v_i²)
Ps/Pn = CF / (1 − CF)                         DC of the aperture spectrum vs. everything else
η     = (N − 1)/(2N) · [1 − tanh(α (Ps/Pn − β))] + 1/N        η ∈ [1/N, 1]
W     = CF / (CF + η (1 − CF))
out   = W · Σ v_i
```

* Low SNR: η → 1 and W → CF (same noise suppression as CF).
* High SNR: η → 1/N and W → CF / (CF + (1 − CF)/N), which stays close to 1.
* Fully coherent channels (CF = 1): W = 1, the output equals DAS.

Ps/Pn is the ratio of the aperture spectrum's zero-frequency energy (|Σ v|²/N) to the energy of
all other spatial frequencies (Σ v² − |Σ v|²/N), by Parseval. α = π and β = 0.5 are taken from
Zimbico et al. 2018, who used this factor for plane-wave ultrasound. The papers that restate it
write the tanh argument in two ways, α(Ps/Pn − β) and αPs/Pn − β, with different constants. This
code uses the first form; both are a sigmoid that moves the switch-over point.

## Results (Field II, same data as the main table)

| Method | Lateral FWHM [mm] | SBR | CNR | gCNR | Cyst contrast [dB] |
|---|---|---|---|---|---|
| DAS | 0.86 | 106 | 3.04 | 0.96 | −27.3 |
| DAS+CF | 0.69 | 858 | 3.05 | 0.96 | −34.3 |
| DAS+SNRD | 0.71 | 769 | 2.62 | 0.94 | −32.7 |

Under channel noise ([noise.md](noise.md)):

| Channel SNR | 0 dB | −10 dB | −20 dB |
|---|---|---|---|
| gCNR, CF / SNRD | 0.87 / 0.86 | 0.53 / 0.54 | 0.13 / 0.14 |
| Noise floor around points [dB re peak], CF / SNRD | −73.1 / −75.8 | −60.7 / −63.6 | −49.8 / −53.4 |

What this shows, without overselling it:

* SNRD sits between DAS and CF in main-lobe width and cyst darkening, as designed.
* On this clean simulated data it does not beat CF on contrast metrics (gCNR 0.94 vs 0.96,
  CNR 2.62 vs 3.05). The intended benefit (less
  speckle darkening) shows here only as a cyst contrast between DAS and CF; speckle brightness
  itself was not measured separately.
* In noise the floor around point targets is 3–4 dB lower than with CF. This is mostly because
  the target itself keeps its amplitude: noise lowers CF at the peak, while SNRD's weight stays
  near 1 at a strong target. The floor is measured relative to the peak.
* gCNR breakdown is −11.1 dB vs −10.8 dB for CF: the same within the spread of 3 noise
  realisations.

## Tests

* `Snrd.EqualsDasForFullyCoherentChannels`
* `Snrd.LiesBetweenCfAndDas`: |CF·DAS| ≤ |SNRD| ≤ |DAS| on 200 random pixels.
* `Snrd.BehavesLikeCfInNoiseAndLikeDasOnSignal`: on pure noise it stays within 10 % of CF; at a
  channel SNR of 10 dB it keeps more than 95 % of DAS while CF loses about 10 %.
* `AllMethods.*` (point localisation, finite output) also covers `das_snrd`.

## References

* Y.-H. Wang, P.-C. Li, "SNR-dependent coherence-based adaptive imaging for high-frame-rate
  ultrasonic and photoacoustic imaging," *IEEE TUFFC* 61(8), 1419–1432 (2014),
  doi:10.1109/TUFFC.2014.3051.
* A. J. Zimbico et al., "Eigenspace generalized sidelobe canceller combined with SNR dependent
  coherence factor for plane wave imaging," *BioMedical Engineering OnLine* 17 (2018),
  doi:10.1186/s12938-018-0541-1.
* Prakash, Manwar, Avanaki, *J. Biophotonics* 17(3), e202300117 (2024), doi:10.1002/jbio.202300117
  (SNRD as one of the weighting factors compared for photoacoustics).
