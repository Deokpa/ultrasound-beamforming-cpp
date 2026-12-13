# v4: OpenMP scaling and loop schedule

Optimisation step v4 is a measurement, not a new kernel. It answers two questions about the v3
kernel and the combiners built on it. How close to linear do they scale with threads? Does the
OpenMP loop schedule matter?

```bash
./build/usbf_bench --benchmark_filter='scaling|schedule' \
    --benchmark_out=docs/bench/v4_scaling.json --benchmark_out_format=json
python3 scripts/scaling_report.py docs/bench/v4_scaling.json
```

Workload: the standard frame (128 × 1024 pixels, 11 plane waves, 128 elements). Each time is
the minimum of 5 repetitions. The thread counts are interleaved inside one run, so slow drift of
the VM affects them all alike. Machine: 4-vCPU cloud VM (Intel Xeon @ 2.3 GHz, 1 thread per
core as reported by the guest).

## Parallel structure

* **v1:** one work item per image column.
* **v2–v3:** one work item per (column, 64-depth tile), which gives 2048 items for the standard
  frame.
  * Every item has its own scratch buffers and writes a disjoint part of the image.
  * There is no reduction, lock or atomic, so all schedules give bit-identical images
    (`Parallel.LoopScheduleDoesNotChangeTheImage`).
* **Schedule:** chosen through `BeamformParams::schedule` and `chunk`. The loops use
  `schedule(runtime)`, and a scope guard sets and restores the OpenMP run-time schedule.

## Strong scaling

![Strong scaling](scaling.png)

| Workload | 1 thread | 4 threads | Speed-up | Efficiency |
|---|---|---|---|---|
| DAS, v0 kernel | 1297 ms | 310 ms | 4.19× | 105 % |
| DAS, v3 kernel | 149 ms | 38.3 ms | 3.90× | 98 % |
| MV (v3 delay engine) | 780 ms | 188 ms | 4.14× | 104 % |
| SLSC (v3 delay engine) | 386 ms | 96.0 ms | 4.01× | 100 % |

All the numbers, with 2 and 3 threads and the Karp–Flatt serial fraction:
[scaling_tables.md](scaling_tables.md).

How to read it:

* **Every workload scales essentially linearly up to the 4 cores available.** The Karp–Flatt
  serial fraction at 4 threads is between −0.015 and +0.008, which is zero within measurement
  error. Per frame, the only serial work is setup (sin/cos per transmit, buffer allocation) and
  `postprocess`.
* **Efficiencies above 100 % are noise, not super-linear speed-up.** The 1-thread time of the
  same kernel varies by ±10 % between runs on this shared VM (v3 DAS: 145–167 ms over four
  runs). One run gave only 1.6× at 2 threads. On repeated runs it gave 1.76–2.2×, and pinning
  threads (`OMP_PROC_BIND=close|spread`, `OMP_PLACES=cores`) made no difference beyond that
  spread.
* **v3 DAS is the workload closest to a memory limit.** It has the least arithmetic per byte of
  RF read, and it still reaches 98 % at 4 threads. With 4 cores, the tiled loop's streaming
  reads (v2) do not saturate memory bandwidth. Earlier, the per-pixel loop of v1 reached only
  3.0–3.4× on the same machine (see [../benchmarks.md](../benchmarks.md)).
* Whether this holds on 16–64 cores is not measured here: this VM has 4. The first thing to
  check there would be DRAM bandwidth for v3 DAS. MV is compute-bound (O(L³) per pixel), so it
  should keep scaling.

## Loop schedule (4 threads)

| Schedule | DAS [ms] | MV [ms] |
|---|---|---|
| static (one contiguous block per thread) | 47.3 (1.18) | 234.2 (1.23) |
| static, 1 (round robin) | 41.9 (1.04) | 229.6 (1.21) |
| dynamic, 1 | 38.3 (0.95) | 191.1 (1.01) |
| **dynamic, 4 (default)** | 40.3 (1.00) | 189.9 (1.00) |
| dynamic, 64 | 39.4 (0.98) | 187.1 (0.99) |
| guided | 37.3 (0.93) | 186.2 (0.98) |

In brackets: time relative to the default.

* **Static scheduling is 18–23 % slower** because the work items do not cost the same:
  * The receive aperture grows with depth (f-number 1.5), so deep tiles process more elements.
  * Near the array edges the aperture is clipped, so edge columns are cheaper.
  * For MV the subarray covariance and its Cholesky solve grow with the aperture, so the
    imbalance is larger (1.21–1.23 even with round-robin static).
* **Dynamic and guided are equal within noise** (±5 %). There are 2048 items, so the
  scheduling overhead of chunk 1 is negligible. dynamic,4 stays the default.

## Interview points

* Strong vs weak scaling, parallel efficiency and the Karp–Flatt metric, and why a measured
  efficiency above 100 % on a shared VM is a warning about noise, not a result.
* Load imbalance from data-dependent work (aperture growth, edge clipping), and why dynamic
  scheduling fixes it.
* An embarrassingly parallel design: independent work items with private scratch and disjoint
  output give determinism for free (bit-identical across schedules and thread counts).
