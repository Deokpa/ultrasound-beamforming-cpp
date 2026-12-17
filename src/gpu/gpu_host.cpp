// Host side of the GPU DAS: builds the single-precision inputs, runs the CUDA kernel when the library
// was built with it, and runs the same pixel function on the CPU for the emulation.
#include "usbf/gpu.hpp"

#include "das_launch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace usbf {

namespace {

gpu::DasInputs make_inputs(const Acquisition& acq, const Grid& grid, const BeamformParams& p,
                           const std::vector<float>& rf) {
    acq.validate();
    if (acq.iq_interleaved) throw std::invalid_argument("GPU DAS expects real RF, not interleaved I/Q");
    gpu::DasInputs in;
    gpu::DasConfig& cfg = in.cfg;
    cfg.n_tx = static_cast<int>(acq.n_tx);
    cfg.n_elem = static_cast<int>(acq.n_elem);
    cfg.n_samp = static_cast<int>(acq.n_samp);
    cfg.nx = static_cast<int>(grid.nx());
    cfg.nz = static_cast<int>(grid.nz());
    cfg.fs = static_cast<float>(acq.fs);
    cfg.c = static_cast<float>(p.c > 0 ? p.c : acq.c);
    const std::size_t ne = acq.n_elem;
    cfg.pitch = static_cast<float>(acq.pitch > 0 ? acq.pitch : (ne > 1 ? acq.elem_x[1] - acq.elem_x[0] : 1e-3));
    cfg.half_len = static_cast<float>(0.5 * acq.aperture_length());
    cfg.f_number = static_cast<float>(p.f_number);
    cfg.apod = p.apod == Apodization::Hann     ? gpu::Apod::Hann
               : p.apod == Apodization::Tukey50 ? gpu::Apod::Tukey50
                                                : gpu::Apod::Boxcar;
    cfg.photoacoustic = acq.mode == Mode::Photoacoustic ? 1 : 0;
    in.rf = &rf;
    for (double v : acq.elem_x) in.elem_x.push_back(static_cast<float>(v));
    for (std::size_t tx = 0; tx < acq.n_tx; ++tx) {
        in.sin_th.push_back(static_cast<float>(std::sin(acq.angles[tx])));
        in.cos_th.push_back(static_cast<float>(std::cos(acq.angles[tx])));
        in.t0.push_back(static_cast<float>(acq.t0[tx]));
    }
    for (double v : grid.x) in.grid_x.push_back(static_cast<float>(v));
    for (double v : grid.z) in.grid_z.push_back(static_cast<float>(v));
    return in;
}

} // namespace

float round_to_half(float v) {
    // FP16: 1 sign, 5 exponent (bias 15), 10 mantissa bits. Done on the float's bits so that the
    // rounding (to nearest, ties to even) matches __float2half.
    if (std::isnan(v)) return v;
    const float a = std::fabs(v);
    if (a >= 65520.0f) return std::copysign(std::numeric_limits<float>::infinity(), v);  // rounds past 65504
    if (a < std::ldexp(1.0f, -25)) return std::copysign(0.0f, v);  // below half the smallest subnormal
    int exp = 0;
    std::frexp(a, &exp);                     // a = m * 2^exp, m in [0.5, 1)
    const int e = std::max(exp - 1, -14);    // FP16 exponent of a (subnormals share -14)
    const float ulp = std::ldexp(1.0f, e - 10);
    const float q = a / ulp;                 // exact: ulp is a power of two
    float r = std::nearbyint(q);             // default rounding mode: to nearest, ties to even
    return std::copysign(r * ulp, v);
}

Image beamform_das_gpu_emulated(const Acquisition& acq, const Grid& grid, const BeamformParams& p,
                                GpuStorage storage) {
    std::vector<float> rf16;
    const std::vector<float>* rf = &acq.rf;
    if (storage == GpuStorage::FP16) {
        rf16.resize(acq.rf.size());
        for (std::size_t i = 0; i < rf16.size(); ++i) rf16[i] = round_to_half(acq.rf[i]);
        rf = &rf16;
    }
    const gpu::DasInputs in = make_inputs(acq, grid, p, *rf);
    Image out(grid.nx(), grid.nz());
    const auto nx = static_cast<long long>(grid.nx());
#pragma omp parallel for schedule(dynamic, 4)
    for (long long ix = 0; ix < nx; ++ix)
        for (std::size_t iz = 0; iz < grid.nz(); ++iz)
            out.at(static_cast<std::size_t>(ix), iz) =
                gpu::das_pixel(in.cfg, rf->data(), in.elem_x.data(), in.sin_th.data(), in.cos_th.data(), in.t0.data(),
                               in.grid_x[static_cast<std::size_t>(ix)], in.grid_z[iz]);
    return out;
}

#ifdef USBF_HAS_CUDA

bool gpu_available() { return gpu::device_present(); }
std::string gpu_device_name() { return gpu::device_name(); }

GpuRun beamform_das_gpu(const Acquisition& acq, const Grid& grid, const BeamformParams& p, GpuStorage storage,
                        int reps) {
    if (!gpu::device_present()) throw std::runtime_error("no CUDA device: " + gpu::device_name());
    const gpu::DasInputs in = make_inputs(acq, grid, p, acq.rf);
    gpu::DasOutput o = gpu::run_das(in, storage == GpuStorage::FP16, reps);
    GpuRun r;
    r.device = o.device;
    r.upload_ms = o.upload_ms;
    r.device_mb = o.device_mb;
    r.kernel_ms = std::move(o.kernel_ms);
    r.rf = Image(grid.nx(), grid.nz());
    r.rf.data = std::move(o.image);
    return r;
}

#else

bool gpu_available() { return false; }
std::string gpu_device_name() { return "built without CUDA (configure with -DUSBF_WITH_CUDA=ON)"; }

GpuRun beamform_das_gpu(const Acquisition&, const Grid&, const BeamformParams&, GpuStorage, int) {
    throw std::runtime_error("usbf was " + gpu_device_name());
}

#endif

} // namespace usbf
