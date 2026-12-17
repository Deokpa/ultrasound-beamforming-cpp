// CUDA plane-wave DAS: one thread per pixel, delays computed on the fly (no delay table).
// threadIdx.x runs along depth, so neighbouring threads read neighbouring samples of the same channel.
// FP16 storage keeps the RF in __half (half the memory and traffic); accumulation stays in float.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "das_launch.hpp"

namespace usbf::gpu {

template <>
__host__ __device__ __forceinline__ float load<__half>(const __half* p, int i) { return __half2float(p[i]); }

namespace {

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

template <typename T>
__global__ void das_kernel(DasConfig cfg, const T* __restrict__ rf, const float* __restrict__ elem_x,
                           const float* __restrict__ sin_th, const float* __restrict__ cos_th,
                           const float* __restrict__ t0, const float* __restrict__ gx,
                           const float* __restrict__ gz, float* __restrict__ out) {
    const int iz = blockIdx.x * blockDim.x + threadIdx.x;
    const int ix = blockIdx.y;
    if (iz >= cfg.nz || ix >= cfg.nx) return;
    out[static_cast<long long>(ix) * cfg.nz + iz] = das_pixel(cfg, rf, elem_x, sin_th, cos_th, t0, gx[ix], gz[iz]);
}

__global__ void to_half_kernel(const float* in, __half* out, long long n) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

template <typename T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    check(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return d;
}

} // namespace

bool device_present() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string device_name() {
    int n = 0;
    const cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess) return std::string("no CUDA device (") + cudaGetErrorString(err) + ")";
    if (n == 0) return "no CUDA device";
    int dev = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    return std::string(prop.name) + " (sm_" + std::to_string(prop.major) + std::to_string(prop.minor) + ")";
}

DasOutput run_das(const DasInputs& in, bool fp16, int reps) {
    const DasConfig& cfg = in.cfg;
    DasOutput res;
    res.device = device_name();
    check(cudaFree(nullptr), "context init");
    size_t free_before = 0, total = 0;
    check(cudaMemGetInfo(&free_before, &total), "cudaMemGetInfo");

    cudaEvent_t start, stop;
    check(cudaEventCreate(&start), "cudaEventCreate");
    check(cudaEventCreate(&stop), "cudaEventCreate");

    // Upload. For FP16 the float RF passes through a temporary device buffer that is freed before
    // the memory measurement, so device_mb is what the beamformer keeps resident.
    check(cudaEventRecord(start), "cudaEventRecord");
    float* d_rf32 = upload(*in.rf);
    __half* d_rf16 = nullptr;
    const long long n_rf = static_cast<long long>(in.rf->size());
    if (fp16) {
        check(cudaMalloc(&d_rf16, n_rf * sizeof(__half)), "cudaMalloc half");
        to_half_kernel<<<static_cast<unsigned>((n_rf + 255) / 256), 256>>>(d_rf32, d_rf16, n_rf);
        check(cudaGetLastError(), "to_half_kernel");
        check(cudaDeviceSynchronize(), "to_half sync");
        check(cudaFree(d_rf32), "cudaFree");
        d_rf32 = nullptr;
    }
    float* d_ex = upload(in.elem_x);
    float* d_sin = upload(in.sin_th);
    float* d_cos = upload(in.cos_th);
    float* d_t0 = upload(in.t0);
    float* d_gx = upload(in.grid_x);
    float* d_gz = upload(in.grid_z);
    float* d_out = nullptr;
    const size_t n_px = static_cast<size_t>(cfg.nx) * cfg.nz;
    check(cudaMalloc(&d_out, n_px * sizeof(float)), "cudaMalloc out");
    check(cudaEventRecord(stop), "cudaEventRecord");
    check(cudaEventSynchronize(stop), "cudaEventSynchronize");
    float ms = 0;
    check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
    res.upload_ms = ms;
    size_t free_after = 0;
    check(cudaMemGetInfo(&free_after, &total), "cudaMemGetInfo");
    res.device_mb = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);

    const dim3 block(128);
    const dim3 grid((cfg.nz + block.x - 1) / block.x, cfg.nx);
    auto launch = [&]() {
        if (fp16)
            das_kernel<__half><<<grid, block>>>(cfg, d_rf16, d_ex, d_sin, d_cos, d_t0, d_gx, d_gz, d_out);
        else
            das_kernel<float><<<grid, block>>>(cfg, d_rf32, d_ex, d_sin, d_cos, d_t0, d_gx, d_gz, d_out);
    };
    for (int i = 0; i < 3; ++i) launch();  // warm-up
    check(cudaGetLastError(), "das_kernel launch");
    check(cudaDeviceSynchronize(), "warm-up sync");
    for (int r = 0; r < reps; ++r) {
        check(cudaEventRecord(start), "cudaEventRecord");
        launch();
        check(cudaEventRecord(stop), "cudaEventRecord");
        check(cudaEventSynchronize(stop), "cudaEventSynchronize");
        check(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
        res.kernel_ms.push_back(ms);
    }
    check(cudaGetLastError(), "das_kernel");
    res.image.resize(n_px);
    check(cudaMemcpy(res.image.data(), d_out, n_px * sizeof(float), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");

    for (void* p : {static_cast<void*>(d_rf32), static_cast<void*>(d_rf16), static_cast<void*>(d_ex),
                    static_cast<void*>(d_sin), static_cast<void*>(d_cos), static_cast<void*>(d_t0),
                    static_cast<void*>(d_gx), static_cast<void*>(d_gz), static_cast<void*>(d_out)})
        if (p) cudaFree(p);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return res;
}

} // namespace usbf::gpu
