# v5: CUDA DAS (optional build)

The fifth optimisation step moves DAS to the GPU. It is an optional part of the library:
`-DUSBF_WITH_CUDA=ON` builds it, and everything else builds and runs without CUDA.

## Design

* **One thread per pixel, delays on the fly.** Each thread computes its own transmit and receive
  distances (Perrot et al. 2021, eq. 6), so there is no delay table. Device memory is the RF, the
  geometry and the image. On a GPU the arithmetic is cheap and the memory traffic is the limit, so a
  table that the CPU kernels (v1–v3) need would only add reads.
* **Coalesced reads.** `threadIdx.x` runs along depth and `blockIdx.y` along x. Neighbouring
  threads read neighbouring samples of the same channel for every element and transmit.
* **FP16 storage option.** The RF can be kept in `__half`: half the memory and half the traffic.
  The sum stays in FP32, so only the stored samples are rounded (11 significant bits).
* **One pixel function for the GPU and the host.** `src/gpu/das_pixel.hpp` is compiled by nvcc
  for the kernel and by the C++ compiler for `beamform_das_gpu_emulated()`. CI has no GPU, but every
  run still checks the kernel's arithmetic against the CPU DAS.
* **Plain C++17 at the boundary.** The `.cu` file includes no usbf header (the library is C++20).
  CUDA 11.x, which supports C++17 at most, can still build it, for example on a desktop with
  CUDA 11.8.

Files: `include/usbf/gpu.hpp` (API), `src/gpu/das_pixel.hpp` (shared pixel function),
`src/gpu/das_cuda.cu` (kernel and launch), `src/gpu/gpu_host.cpp` (inputs, emulation, stubs).

## Use

```
cmake -S . -B build -DUSBF_WITH_CUDA=ON [-DUSBF_CUDA_ARCHITECTURES="89"]
cmake --build build
./build/usbf gpu --in data/fieldii_points.h5 --out gpu.csv --reps 20
```

`usbf gpu` beamforms the `run` grid with the CPU DAS (v3 kernel, same process) and the GPU DAS in
FP32 and FP16. It reports the kernel time (median and minimum after 3 warm-up launches), the upload
time, the device memory, the speed-up and the largest difference from the CPU image. Without a CUDA
build or device it runs the host emulation and reports the error only.

The default architectures are 75, 86, 87 and 89 (Turing, Ampere, Jetson Orin, Ada).

## Accuracy (measured)

Field II point data, `run` grid (383 × 2223 pixels, 11 transmits, 128 elements), host emulation
of the kernel against the CPU DAS:

| RF storage | Largest difference from the CPU image |
|---|---|
| FP32 | −87.6 dB |
| FP16 | −86.0 dB |

The FP32 difference comes from single-precision delays (the CPU uses double). FP16 storage adds
almost nothing, because the 128 × 11 sum averages the rounding of each stored sample. DAS is
therefore not sensitive to precision. The adaptive methods (MV, SLSC) are, and they are the subject
of a separate precision study outside this repository.

Tests (`tests/test_gpu.cpp`):

* Emulation vs CPU DAS below −70 dB for Hann f# 1.5, boxcar f# 1, Tukey with the full aperture,
  and photoacoustic mode.
* FP16 storage below −55 dB, and measurably above FP32, so the rounding is really applied.
* `round_to_half()` against IEEE binary16 edge cases: ties to even, the largest finite value,
  overflow to infinity and subnormals.
* On a machine with a CUDA device: the device image matches the emulation below −80 dB in FP32 and
  FP16. The test skips without a device.

## Speed (measured)

Desktop: RTX 4060 (sm_89, driver 610.88), CUDA 11.8, Intel i5-12400F (6 cores, 12 threads),
MSVC 14.38 Release with AVX2 and OpenMP (LLVM runtime). `usbf gpu --reps 20`, kernel time is the
median of 20 launches; the CPU column is the v3 DAS (AVX2 gather, all threads) in the same process.
Data: [results/gpu_rtx4060_points.csv](results/gpu_rtx4060_points.csv),
[results/gpu_rtx4060_cyst.csv](results/gpu_rtx4060_cyst.csv).

| Data (grid, 11 transmits, 128 elements) | RF storage | GPU kernel [ms] | Upload [ms] | CPU v3, same run [ms] | Speed-up (kernel) | Largest difference |
|---|---|---|---|---|---|---|
| Field II points (383 × 2223) | FP32 | 4.80 | 2.5 | 115.3 | 24.0× | −87.5 dB |
| Field II points (383 × 2223) | FP16 | 4.90 | 3.7 | 115.3 | 23.5× | −86.0 dB |
| Field II cyst (383 × 1806) | FP32 | 3.10 | 2.9 | 80.5 | 26.0× | −83.4 dB |
| Field II cyst (383 × 1806) | FP16 | 3.41 | 3.5 | 80.5 | 23.6× | −82.3 dB |

* **About 24–26× over a 6-core AVX2 CPU, for the kernel alone.** Uploading the RF takes about as
  long as the kernel (2.5–3.7 ms over PCIe). If every frame's data has to be uploaded, the
  end-to-end gain is about half the kernel speed-up, unless the upload of the next frame overlaps
  the current kernel (CUDA streams, not implemented).
* **FP16 storage does not make this kernel faster.** It halves the device memory (20 → 14 MB for
  the points data), but the kernel time is the same within 0.1–0.3 ms. The RF (about 12 MB in FP32,
  from the memory difference) fits in the RTX 4060's 24 MB L2 cache, so DRAM traffic is probably
  not the limit here and the per-pixel delay arithmetic is (not yet profiled). FP16 is expected to matter for larger data or on a Jetson with less cache and
  shared DRAM.
* **The GPU image matches the CPU image to −82 dB or better**, as the host emulation predicted
  (§ Accuracy).
* **A fair CPU baseline matters.** The first desktop run was built before the MSVC fixes: the
  AVX2 check tested only the GCC flag, so MSVC left out the v3 gather kernel, and the CPU took 228
  and 151 ms instead of 115 and 81 ms. The speed-up then read 46–50×, twice the real one. The
  build now uses `/arch:AVX2` and `-openmp:llvm` with MSVC. On the same MSVC build `usbf run`
  gives the same DAS metrics as Linux (lateral FWHM 0.861 mm).

Earlier measurement of the same kernel in a separate benchmark program: RTX 4060, 128 × 1024 pixels,
11 transmits, 0.80 ms (FP32) and 0.72 ms (FP16). Scaled by the pixel count (6.5×), that is
5.2 ms, consistent with the 4.8 ms above.

## B-mode demo (probe sweep)

`usbf demo` makes the animation for the README. A 78 mm long speckle phantom (5 scatterers/mm²)
with five anechoic cysts, one inclusion 12 dB brighter than the speckle and six point targets slides
under the 128-element array by 0.5 mm per frame (60 frames by default). Each frame is simulated
with 11 plane waves (−10° to 10°), beamformed by the CUDA DAS and, in the same process, by the CPU
DAS (v3), then turned into a B-mode image on the CPU (envelope, log compression with a fixed
reference taken from frame 0, 55 dB, scan conversion to 0.1 mm pixels).

```sh
build-gpu/usbf demo --out results/demo              # frames/frame_NNN.pgm + demo.csv
python3 scripts/make_demo_gif.py results/demo docs/results/demo.gif
```

`demo.csv` has one row per frame: simulation time (CPU, several frames in parallel; not part of the
imaging pipeline), CPU DAS time, GPU upload and kernel time (CUDA events, median of 5 launches
after 3 warm-up launches), the CPU post-processing time and the largest GPU−CPU difference. The GIF
prints each frame's own numbers under the image; its playback speed is a display choice, not the
measured frame rate. Without a GPU the command runs the host emulation of the kernel and leaves the
GPU columns empty (CI runs it that way on 2 frames).

### Measured on the desktop (RTX 4060, i5-12400F)

Data: [results/demo_rtx4060.csv](results/demo_rtx4060.csv) (FP32, with the CPU comparison) and
[results/demo_rtx4060_fp16.csv](results/demo_rtx4060_fp16.csv) (FP16, `--no-cpu`). 60 frames,
384 × 1894 pixels, 11 transmits, 128 elements. Median over frames (range in brackets):

| Step | FP32 [ms] | FP16 [ms] |
|---|---|---|
| CUDA DAS kernel | 3.82 (3.80–26.3) | 3.44 (3.39–37.1) |
| Upload of the frame's RF | 4.07 (3.60–22.7) | 5.26 (4.63–59.9) |
| Envelope + log + scan conversion (CPU) | 19.5 (17.6–24.9) | 22.3 (18.5–36.9) |
| CPU DAS (v3, AVX2), same frame | 90.8 (84.8–146) | not run |
| Largest GPU − CPU difference | −81.1 dB (−89.4 to −80.4) | not run |

* **About 27 ms per frame from channel data to display image** (upload + kernel + CPU
  post-processing; the copy of the image back to the host is not timed), about 36 frames/s. The
  kernel is 24× faster than the CPU DAS, 11× counting the upload.
* **The CPU post-processing is now the largest step** (about 70 % of the frame). An envelope
  (Hilbert transform) and log compression on the GPU would be the next step, not done here.
* **FP16 storage:** the kernel is 10 % faster on this larger grid, but the upload is 1.2 ms slower
  (conversion to half precision on the device), so FP32 is as fast end to end. On the smaller Field
  II grids above the kernel times were equal.
* The slow outliers are the first frames (CUDA context and cache warm-up).
* The simulation (about 10 s per frame on one thread, 12 frames at a time) is how the demo makes
  its channel data and is not part of the imaging pipeline.
