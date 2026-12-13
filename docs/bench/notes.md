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
  between transmits, so the kernel is now memory bound. That is the target of v2.
* **v2** (loop reordering over depth tiles): same arithmetic as v1, so the output is identical,
  but each work item is a tile of 64 consecutive depths in one column, walked element ->
  transmit -> depth. For a fixed (element, transmit) the sample indices of consecutive depths
  increase monotonically, so every RF channel is read as a short forward stream instead of one
  sample per 2 MB jump; the tile's channel vectors (64 x 128 floats = 32 KB) stay in L1/L2 until
  the combiner runs. Same run: **5.7x vs v0 and 1.9x vs v1 on 4 threads (366 -> 121 -> 64.7 ms),
  5.1x vs v0 on 1 thread (1414 -> 277 ms)**. Thread scaling in this run: v1 3.4x
  (406.7 / 120.8), v2 4.3x (277.3 / 64.7) on 4 cores, and v2 gains more over v1 with 4 threads
  (1.87x) than with 1 (1.47x): the per-pixel loop was limited by shared memory traffic, which the
  tiled loop no longer is.
* Tile size (4 threads, best of 5): 1 -> 141 ms, 4 -> 81, 16 -> 65, 32 -> 68, 64 -> 65,
  128 -> 66, 256 -> 61, 1024 -> 67 ms. Anything from 16 depths up is on the plateau; tile 1 is the
  v1 access pattern plus per-item overhead. Default 64.
* **v3** (SIMD + cheaper per-pixel work): timing the kernel with 1 and 11 transmits (1 thread)
  splits the cost into a per-transmit part (the RF gather) and a fixed per-pixel part.
  v2: 17.4 ms per transmit + 92 ms fixed. The fixed part was mostly one `cos()` per
  (pixel, element) for the Hann window and `std::hypot` for the receive distance. v3:
  - AVX2 inner loop (`src/gather_avx2.cpp`, built only for that file and chosen at run time):
    8 depths per iteration, sample index in double, two 8-lane `vgatherdps` for ch[i0] and
    ch[i0 + 1], float interpolation, masked invalid lanes. Same float operations in the same
    order as the scalar loop: bit-identical (`Simd.AvxGatherIsBitIdenticalToScalar`).
  - Apodization ROM: 4097-point table with linear interpolation (error ~1e-7) instead of cos().
  - `sqrt(dx² + dz²)` instead of `std::hypot` (no overflow risk at millimetre scale).
  Result: 13.1 ms per transmit + 39 ms fixed. Same run: **8.3x vs v0 and 1.46x vs v2 on 4
  threads (399 -> 70.2 -> 48.1 ms), 8.9x vs v0 and 1.55x vs v2 on 1 thread (1654 -> 287 -> 185 ms)**.
  The gather speed-up alone is only 1.3x: AVX2 gathers load one element per lane, so the
  bandwidth of scattered loads, not arithmetic, still sets the pace.
* Adaptive combiners on the standard frame: MV 251 ms (3.9x DAS), EIGMV 2.1 s (33x DAS); for
  these the per-pixel linear algebra, not the delay engine, is the cost.
* With the delay engine 3x cheaper (v1) the combiners become visible: pDAS with p = 3 (`cbrt` per
  channel) is ~30 % slower than DAS; CF, SCF, DMAS and F-DMAS stay within noise of DAS.
* The v0 column of `v0.json` (312 ms) was measured on another day; the same VM type now gives
  333 ms for the identical kernel. That is why each run times the v0 kernel itself.
* **v4** (OpenMP study, no kernel change): strong scaling 1–4 threads and six loop schedules,
  in [bench/scaling.md](bench/scaling.md). On this 4-core VM every workload scales 3.9–4.2x
  at 4 threads; the static schedule is 18–23 % slower than dynamic because work items differ in
  cost (aperture grows with depth and is clipped at the array edges).
