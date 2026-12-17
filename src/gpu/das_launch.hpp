// Interface between the C++20 library and the CUDA translation unit. Plain C++17 and no usbf headers,
// so the .cu file also builds with older nvcc (CUDA 11.x supports C++17 at most).
#pragma once

#include <string>
#include <vector>

#include "das_pixel.hpp"

namespace usbf::gpu {

struct DasInputs {
    DasConfig cfg;
    const std::vector<float>* rf = nullptr;  // (tx * n_elem + e) * n_samp + s
    std::vector<float> elem_x, sin_th, cos_th, t0, grid_x, grid_z;
};

struct DasOutput {
    std::string device;
    double upload_ms = 0.0, device_mb = 0.0;
    std::vector<double> kernel_ms;
    std::vector<float> image;  // ix * nz + iz
};

bool device_present();
std::string device_name();
DasOutput run_das(const DasInputs& in, bool fp16, int reps);

} // namespace usbf::gpu
