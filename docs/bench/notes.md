## Observations

* **v0** (scalar, per-sample time of flight): one `hypot`, one `sin` and one `cos` for each of the
  1408 delayed samples of every pixel. All combiners cost the same (296-312 ms in the v0 run), so
  the delay engine was the bottleneck, not the combiners.
* **v1** (delay tables): the time of flight splits into a transmit term (tx, x, z) and a receive
  term (e, x, z). The transmit term is tabulated per image column (11 x 1024 values, the steering
  sines and cosines once per frame), the receive term is computed once per (pixel, element)
  instead of once per (pixel, element, transmit), and the element loop only visits the f-number
  aperture (binary search). Output equals v0 to < 1e-5 of the image maximum for every method,
  mode and apodization (`MatchesReference` tests).
  Same run, same machine: **3.0x on 4 threads (333 -> 110 ms), 3.8x on 1 thread (1248 -> 331 ms)**.
* Thread scaling dropped from 3.7x (v0) to 3.0x (v1): with the arithmetic gone, the remaining
  cost is the gather of RF samples, `channel(tx, e)` jumps by n_elem x n_samp floats (~2 MB)
  between transmits, so the kernel is now memory bound. That is the target of v2 (layout and
  tiling).
* With the delay engine 3x cheaper the combiners become visible: pDAS with p = 3 (`cbrt` per
  channel) is ~30 % slower than DAS; CF, SCF, DMAS and F-DMAS stay within noise of DAS.
* The v0 column of `v0.json` (312 ms) was measured on another day; the same VM type now gives
  333 ms for the identical kernel. That is why each run times the v0 kernel itself.
