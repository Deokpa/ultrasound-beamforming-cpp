// GPU plane-wave DAS (CUDA, optional) and a host emulation of the same kernel.
//
// The CUDA kernel runs one thread per pixel and computes the delays on the fly in single precision:
// no delay table, so device memory is just the RF, the geometry and the image. The RF can be kept in
// FP32 or FP16 (half the memory and traffic); accumulation is always FP32.
//
// Build with -DUSBF_WITH_CUDA=ON (needs nvcc). Without it gpu_available() is false and
// beamform_das_gpu() throws; beamform_das_gpu_emulated() is always there, so the kernel's arithmetic
// is tested against the CPU DAS on every CI run, with or without a GPU.
#pragma once

#include "usbf/beamform.hpp"
#include "usbf/types.hpp"

#include <string>
#include <vector>

namespace usbf {

enum class GpuStorage { FP32, FP16 };

struct GpuRun {
    std::string device;              // e.g. "NVIDIA GeForce RTX 4060 (sm_89)"
    double upload_ms = 0.0;          // one-time copy of RF + geometry (and FP16 conversion)
    std::vector<double> kernel_ms;   // one entry per timed repetition (after 3 warm-up launches)
    double device_mb = 0.0;          // device memory held by the beamformer (cudaMemGetInfo delta)
    Image rf;                        // beamformed RF, same layout as beamform()
};

// True when the library was built with CUDA and a device is present.
bool gpu_available();
// Device name, or the reason there is none.
std::string gpu_device_name();

// DAS on the GPU. Same definition as beamform(acq, grid, *make_combiner("das"), p): f-number aperture,
// apodization, linear interpolation, transmits summed before apodization. Only p.f_number, p.apod and
// p.c are used. Throws std::runtime_error without CUDA or a device.
GpuRun beamform_das_gpu(const Acquisition& acq, const Grid& grid, const BeamformParams& p = {},
                        GpuStorage storage = GpuStorage::FP32, int reps = 10);

// The kernel's pixel function run on the host (OpenMP), with the RF rounded to FP16 when asked.
Image beamform_das_gpu_emulated(const Acquisition& acq, const Grid& grid, const BeamformParams& p = {},
                                GpuStorage storage = GpuStorage::FP32);

// Rounds a float to the nearest FP16 value (round to nearest even, saturating to +-inf like
// __float2half). Used by the emulation; exposed for tests.
float round_to_half(float v);

} // namespace usbf
