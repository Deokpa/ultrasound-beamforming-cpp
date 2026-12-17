// One pixel of plane-wave DAS in single precision, shared by the CUDA kernel and its host emulation.
// Same definition as the CPU "das" path (beamform.cpp): time of flight of Perrot et al. 2021 eq. 6,
// f-number aperture with a pitch floor, apodization, linear interpolation, transmits summed per
// element before apodization. Differences from the CPU path: float instead of double for the delays.
#pragma once

#if defined(__CUDACC__)
#define USBF_HD __host__ __device__ __forceinline__
#else
#define USBF_HD inline
#endif

#include <cmath>

namespace usbf::gpu {

enum class Apod : int { Boxcar = 0, Hann = 1, Tukey50 = 2 };

struct DasConfig {
    int n_tx = 0, n_elem = 0, n_samp = 0;
    int nx = 0, nz = 0;
    float fs = 0, c = 0, pitch = 0, half_len = 0;  // half_len = half the aperture length
    float f_number = 1.5f;                          // <= 0: full aperture
    Apod apod = Apod::Hann;
    int photoacoustic = 0;                          // 1: receive path only
};

// Loads one stored RF sample as float. Specialised for __half in the .cu file.
template <typename T>
USBF_HD float load(const T* p, int i) { return static_cast<float>(p[i]); }

USBF_HD float apod_weight(Apod a, float u) {
    const float pi = 3.14159265358979f;
    if (a == Apod::Hann) {
        const float v = cosf(0.5f * pi * u);
        return v * v;
    }
    if (a == Apod::Tukey50) {
        const float au = fabsf(u);
        return au <= 0.5f ? 1.0f : 0.5f * (1.0f + cosf(pi * (au - 0.5f)));
    }
    return 1.0f;
}

// rf[(tx * n_elem + e) * n_samp + s]; sin_th, cos_th, t0 per transmit.
template <typename T>
USBF_HD float das_pixel(const DasConfig& cfg, const T* rf, const float* elem_x, const float* sin_th,
                        const float* cos_th, const float* t0, float x, float z) {
    const float half_a = cfg.f_number > 0.0f ? fmaxf(z / (2.0f * cfg.f_number), cfg.pitch) : 1e9f;
    const float max_idx = static_cast<float>(cfg.n_samp - 1);
    float acc = 0.0f;
    for (int e = 0; e < cfg.n_elem; ++e) {
        const float dxe = elem_x[e] - x;
        const float u = dxe / half_a;
        if (fabsf(u) > 1.0f) continue;
        const float w = apod_weight(cfg.apod, u);
        if (w <= 0.0f) continue;
        const float d_rx = sqrtf(dxe * dxe + z * z);
        float s = 0.0f;
        for (int tx = 0; tx < cfg.n_tx; ++tx) {
            const float d_tx = cfg.photoacoustic ? 0.0f
                                                 : x * sin_th[tx] + z * cos_th[tx] + cfg.half_len * fabsf(sin_th[tx]);
            const float idx = ((d_tx + d_rx) / cfg.c - t0[tx]) * cfg.fs;
            if (idx < 0.0f || idx >= max_idx) continue;
            const int i0 = static_cast<int>(idx);
            const float frac = idx - static_cast<float>(i0);
            const T* ch = rf + (static_cast<long long>(tx) * cfg.n_elem + e) * cfg.n_samp;
            const float a = load(ch, i0), b = load(ch, i0 + 1);
            s += a + frac * (b - a);
        }
        acc += w * s;
    }
    return acc;
}

} // namespace usbf::gpu
