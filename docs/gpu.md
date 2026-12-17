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

## Speed

There is no GPU in CI or in the cloud VM that measures the other tables. The GPU numbers in this
table come from `usbf gpu` on a desktop and are added when they are measured.

| Device | RF storage | Kernel [ms] | CPU v3, same run [ms] | Speed-up |
|---|---|---|---|---|
| (pending: RTX 4060 desktop) | FP32 / FP16 | – | – | – |

Earlier measurement of the same kernel in a separate benchmark program: RTX 4060, 128 × 1024 pixels,
11 transmits, 0.80 ms (FP32) and 0.72 ms (FP16). The grid and the program differ from this table's,
so this is only an indication.
