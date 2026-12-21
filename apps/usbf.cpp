// usbf: command-line front end.
//
//   usbf simulate --phantom points|cyst|point --out data.h5 [--x 0 --z 27.5e-3] [--mode pw|pa] [--angles -10:2:10] [--snr 20]
//                 [--aberration 25e-9] [--aberr-corr 3e-3] [--aberr-seed 1]   near-field delay screen
//   usbf run --in data.h5 --out results/<name> [--methods das,das_cf,...,fkmig,fkmig_apod,ubp,bp] [--fnum 1.5] [--apod hann] [--dr 60]
//   usbf noise --in data.h5 --out noise.csv [--snr inf,30,20,10,0,-10] [--seeds 3] [--methods ...]
//                                                      AWGN robustness sweep, one CSV row per run
//   usbf sparrow --out sparrow.csv [--z 27.5e-3] [--methods all] [--tol 1e-6] [--dphase 0] [--snr inf] [--seed 1] [--mode pw|pa]
//                                                      two-point (Sparrow) resolution of every method
//   usbf pa-twopoint --dir data/kwave_pa [--out pa_twopoint.csv] [--pairs pa_pairs.csv] [--methods all]
//                                                      two-point test on k-Wave photoacoustic absorbers
//   usbf ablation --points p.h5 --cyst c.h5 --out ablation.csv [--methods das] [--apods hann,boxcar]
//                 [--fnums 0.5:0.1:3.0] [--cs 1460:10:1620] [--width 0.25e-3]
//                                                      f-number / speed-of-sound sweep (Perrot 2021)
//   usbf gpu --in data.h5 [--out gpu.csv] [--reps 20]  CUDA DAS (FP32/FP16) vs the CPU DAS: time, error
//   usbf demo --out dir [--frames 60] [--step 0.5e-3] [--angles -10:2:10] [--density 5] [--fp16] [--no-cpu]
//                                                      probe sweep over a long phantom: one B-mode PGM per
//                                                      frame + per-frame CPU / GPU timing (demo.csv)
//   usbf fixedpoint --in data.h5 [--out table.md]      bit-width sweep of the fixed-point DAS
//   usbf export-vectors --out dir                      FPGA test vectors for a small synthetic case
//   usbf bmode --in data.h5 --out img.pgm [--method das] [--tgc-alpha 0.5] [--tgc 10:0,30:6]
//              [--dr 60] [--gain 0] [--pixel 0.1]      TGC -> envelope -> log -> 8-bit -> scan conversion
//   usbf doppler --out dir [--vpeak 0.5] [--angle 30] [--prf 5000] [--frames 16] [--clutter 40]
//              [--wall 2]                             simulated vessel -> colour flow + accuracy table
//
// `run` beamforms every method on the same grid, computes the envelope and the metrics and writes
// <out>/images.h5 and <out>/metrics.json.
#include "usbf/beamform.hpp"
#include "usbf/fkmig.hpp"
#include "usbf/gpu.hpp"
#include "usbf/bmode.hpp"
#include "usbf/doppler.hpp"
#include "usbf/fixed_point.hpp"
#include "usbf/io.hpp"
#include "usbf/metrics.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"
#include "usbf/ubp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numbers>
#include <sstream>
#include <thread>
#include <string>
#include <vector>

using namespace usbf;

namespace {

using Args = std::map<std::string, std::string>;

Args parse(int argc, char** argv, int first) {
    Args a;
    for (int i = first; i < argc; ++i) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0) throw std::invalid_argument("unexpected argument: " + k);
        k = k.substr(2);
        a[k] = (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) ? argv[++i] : "1";
    }
    return a;
}

std::string get(const Args& a, const std::string& k, const std::string& def) {
    const auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string item; std::getline(ss, item, sep);)
        if (!item.empty()) out.push_back(item);
    return out;
}

// "a:step:b" or "a,b,c" -> list of numbers.
std::vector<double> parse_range(const std::string& s) {
    const auto parts = split(s, ':');
    if (parts.size() == 3) {
        std::vector<double> v;
        const double a = std::stod(parts[0]), st = std::stod(parts[1]), b = std::stod(parts[2]);
        for (double x = a; x <= b + 1e-9; x += st) v.push_back(x);
        return v;
    }
    std::vector<double> v;
    for (const auto& p : split(s, ',')) v.push_back(std::stod(p));
    return v;
}

int cmd_simulate(const Args& a) {
    SimParams p;
    p.mode = get(a, "mode", "pw") == "pa" ? Mode::Photoacoustic : Mode::PlaneWave;
    p.angles_deg = parse_range(get(a, "angles", "-10:2:10"));
    if (a.count("snr")) p.snr_db = std::stod(a.at("snr"));
    p.attenuation_db_cm_mhz = std::stod(get(a, "atten", "0"));
    p.seed = std::stoull(get(a, "seed", "1"));
    p.aberration_rms_s = std::stod(get(a, "aberration", "0"));       // RMS delay of the phase screen [s]
    p.aberration_corr_m = std::stod(get(a, "aberr-corr", "3e-3"));   // its correlation length [m]
    p.aberration_seed = std::stoull(get(a, "aberr-seed", "1"));
    const std::string phantom = get(a, "phantom", "points");

    std::vector<Scatterer> sc;
    std::vector<double> px, pz, cx, cz, cr;
    if (phantom == "points") {
        for (double z = 10e-3; z <= 40e-3 + 1e-9; z += 5e-3) { px.push_back(0.0); pz.push_back(z); }
        for (double x : {-10e-3, -5e-3, 5e-3, 10e-3}) { px.push_back(x); pz.push_back(25e-3); }
        sc = point_phantom(px, pz);
        p.max_depth = 45e-3;
    } else if (phantom == "point") { // one target at (--x, --z), e.g. to test pa-twopoint
        px = {std::stod(get(a, "x", "0"))};
        pz = {std::stod(get(a, "z", "27.5e-3"))};
        sc = point_phantom(px, pz);
        p.max_depth = pz[0] + 5e-3;
    } else if (phantom == "cyst") {
        cx = {0.0, 0.0};
        cz = {15e-3, 30e-3};
        cr = {3e-3, 3e-3};
        sc = cyst_phantom(-12e-3, 12e-3, 8e-3, 38e-3, std::stod(get(a, "density", "5")), cx, cz, cr, p.seed);
        p.max_depth = 40e-3;
    } else {
        throw std::invalid_argument("unknown phantom: " + phantom);
    }
    std::cout << "simulating " << sc.size() << " scatterers, " << p.angles_deg.size() << " transmit(s)\n";
    Acquisition acq = simulate(sc, p);
    acq.point_x = px; acq.point_z = pz;
    acq.cyst_x = cx; acq.cyst_z = cz; acq.cyst_r = cr;
    io::write_acquisition(get(a, "out", "data.h5"), acq);
    return 0;
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream o;
    o.precision(6);
    o << v;
    return o.str();
}

// Grid of `run` and `gpu`: full aperture, lambda/3 laterally and lambda/16 axially: the two-way RF has
// an axial period of lambda/2 and the DMAS output (2 f0) of lambda/4, so both must be sampled well above
// Nyquist.
Grid run_grid(const Acquisition& acq, const Args& a) {
    const double lambda = acq.wavelength();
    double z_max = 0.0;
    for (double z : acq.point_z) z_max = std::max(z_max, z + 5e-3);
    for (std::size_t i = 0; i < acq.cyst_z.size(); ++i) z_max = std::max(z_max, acq.cyst_z[i] + 2.5 * acq.cyst_r[i]);
    if (z_max == 0.0) z_max = 40e-3;
    const double half = 0.5 * acq.aperture_length();
    return Grid::uniform(-half, half, std::stod(get(a, "dx", std::to_string(lambda / 3))),
                         std::stod(get(a, "zmin", "5e-3")), std::stod(get(a, "zmax", std::to_string(z_max))),
                         std::stod(get(a, "dz", std::to_string(lambda / 16))));
}

// Methods that replace the delay engine instead of combining its channels:
//   fkmig, fkmig_apod  Stolt's f-k migration (plane waves), without / with the Hann receive-angle window
//   ubp                universal back-projection (Xu & Wang 2005; photoacoustic), every element
//   bp                 the same back-projection without the t dp/dt filter (solid-angle weighted DAS)
bool replaces_delay_engine(const std::string& m) { return m == "fkmig" || m == "fkmig_apod" || m == "ubp" || m == "bp"; }

// Beamformed RF of one method: a channel combiner through the delay engine, or one of the above.
Image method_rf(const std::string& m, const Acquisition& acq, const Grid& g, const BeamformParams& bp) {
    if (m == "fkmig" || m == "fkmig_apod") {
        FkParams fp;
        fp.c = bp.c;
        if (m == "fkmig_apod") fp.f_number = bp.f_number;
        return fk_migrate(acq, g, fp);
    }
    if (m == "ubp" || m == "bp") {
        UbpParams up;
        up.c = bp.c;
        up.derivative = m == "ubp";
        return ubp_reconstruct(acq, g, up);
    }
    return beamform(acq, g, *make_combiner(m), bp);
}

// Envelope image of one method (Hilbert envelope, or the combiner's own detection).
Image method_envelope(const std::string& m, const Acquisition& acq, const Grid& g, const BeamformParams& bp) {
    if (replaces_delay_engine(m)) return envelope(method_rf(m, acq, g, bp));
    const auto comb = make_combiner(m);
    return detect(beamform(acq, g, *comb, bp), *comb);
}

int cmd_run(const Args& a) {
    const Acquisition acq = io::read_acquisition(get(a, "in", "data.h5"));
    const std::filesystem::path out = get(a, "out", "results/run");
    std::filesystem::create_directories(out);

    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    if (a.count("apod")) bp.apod = a.at("apod") == "boxcar" ? Apodization::Boxcar : a.at("apod") == "tukey" ? Apodization::Tukey50 : Apodization::Hann;
    if (a.count("c")) bp.c = std::stod(a.at("c"));
    const double dr = std::stod(get(a, "dr", "60"));
    const Grid grid = run_grid(acq, a);

    std::vector<std::string> methods = split(get(a, "methods", "das,das_cf,das_scf,pdas,fdmas"), ',');
    if (methods.size() == 1 && methods[0] == "all") methods = available_methods();

    io::ResultWriter writer((out / "images.h5").string(), grid);
    std::ofstream js(out / "metrics.json");
    js << "{\n  \"grid\": {\"nx\": " << grid.nx() << ", \"nz\": " << grid.nz() << "},\n  \"methods\": {";

    std::cout << "grid " << grid.nx() << " x " << grid.nz() << ", " << acq.n_tx << " tx, " << acq.n_elem
              << " elements\n";
    for (std::size_t m = 0; m < methods.size(); ++m) {
        // f-k migration and UBP replace the delay engine (method_rf); their envelope is the
        // Hilbert envelope of the RF.
        const bool own = replaces_delay_engine(methods[m]);
        const auto comb = make_combiner(own ? "das" : methods[m]);
        const auto t0 = std::chrono::steady_clock::now();
        const Image rf = method_rf(methods[m], acq, grid, bp);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        Image env = own ? envelope(rf) : detect(rf, *comb);
        const float mx = *std::max_element(env.data.begin(), env.data.end());
        for (auto& v : env.data) v /= (mx > 0 ? mx : 1.0f);
        writer.add(methods[m], env, secs);
        const Image db = log_compress(env, dr);

        js << (m ? "," : "") << "\n    \"" << methods[m] << "\": {\"time_s\": " << json_num(secs) << ", \"points\": [";
        double lat_sum = 0, ax_sum = 0, sbr_sum = 0;
        int n_ok = 0;
        for (std::size_t i = 0; i < acq.point_x.size(); ++i) {
            const auto r = measure_psf(env, grid, acq.point_x[i], acq.point_z[i], 1e-3);
            const double s = sbr(sample_disc(env, grid, r.peak_x, r.peak_z, 0.5e-3),
                                 sample_annulus(env, grid, r.peak_x, r.peak_z, 1.5e-3, 2.5e-3));
            js << (i ? ", " : "") << "{\"x_mm\": " << json_num(acq.point_x[i] * 1e3)
               << ", \"z_mm\": " << json_num(acq.point_z[i] * 1e3)
               << ", \"fwhm_lat_mm\": " << json_num(r.valid ? r.fwhm_lateral * 1e3 : NAN)
               << ", \"fwhm_ax_mm\": " << json_num(r.valid ? r.fwhm_axial * 1e3 : NAN)
               << ", \"sbr\": " << json_num(s) << "}";
            if (r.valid) { lat_sum += r.fwhm_lateral; ax_sum += r.fwhm_axial; sbr_sum += s; ++n_ok; }
        }
        js << "], \"cysts\": [";
        double cnr_sum = 0, gcnr_sum = 0;
        for (std::size_t i = 0; i < acq.cyst_x.size(); ++i) {
            const double cxv = acq.cyst_x[i], czv = acq.cyst_z[i], rr = acq.cyst_r[i];
            const auto in_db = sample_disc(db, grid, cxv, czv, 0.8 * rr);
            const auto out_db = sample_annulus(db, grid, cxv, czv, 1.2 * rr, 1.8 * rr);
            const auto in_env = sample_disc(env, grid, cxv, czv, 0.8 * rr);
            const auto out_env = sample_annulus(env, grid, cxv, czv, 1.2 * rr, 1.8 * rr);
            const double c1 = cnr(in_db, out_db), g1 = gcnr(in_env, out_env);
            cnr_sum += c1;
            gcnr_sum += g1;
            js << (i ? ", " : "") << "{\"x_mm\": " << json_num(cxv * 1e3) << ", \"z_mm\": " << json_num(czv * 1e3)
               << ", \"cnr\": " << json_num(c1) << ", \"gcnr\": " << json_num(g1)
               << ", \"contrast_db\": " << json_num(mean(in_db) - mean(out_db)) << "}";
        }
        js << "], \"summary\": {";
        const double nan = NAN;
        js << "\"fwhm_lat_mm\": " << json_num(n_ok ? lat_sum / n_ok * 1e3 : nan)
           << ", \"fwhm_ax_mm\": " << json_num(n_ok ? ax_sum / n_ok * 1e3 : nan)
           << ", \"sbr\": " << json_num(n_ok ? sbr_sum / n_ok : nan)
           << ", \"cnr\": " << json_num(acq.cyst_x.empty() ? nan : cnr_sum / static_cast<double>(acq.cyst_x.size()))
           << ", \"gcnr\": " << json_num(acq.cyst_x.empty() ? nan : gcnr_sum / static_cast<double>(acq.cyst_x.size()))
           << "}}";
        std::cout << "  " << methods[m] << ": " << secs << " s\n";
    }
    js << "\n  }\n}\n";
    return 0;
}

Grid default_grid(const Acquisition& acq) {
    double z_max = 0.0;
    for (double z : acq.point_z) z_max = std::max(z_max, z + 5e-3);
    if (z_max == 0.0) z_max = 40e-3;
    const double half = 0.5 * acq.aperture_length();
    return Grid::uniform(-half, half, acq.wavelength() / 3, 5e-3, z_max, acq.wavelength() / 16);
}

double mean_fwhm_mm(const Image& env, const Grid& grid, const Acquisition& acq) {
    double sum = 0.0;
    int n = 0;
    for (std::size_t i = 0; i < acq.point_x.size(); ++i) {
        const auto r = measure_psf(env, grid, acq.point_x[i], acq.point_z[i], 1e-3);
        if (r.valid) { sum += r.fwhm_lateral; ++n; }
    }
    return n ? sum / n * 1e3 : NAN;
}

// Noise-robustness sweep: the same acquisition with AWGN at several channel SNRs (and several noise
// realisations), every method on the same grid. One CSV row per (method, SNR, seed).
// SNR is relative to the mean power of all channel samples (see add_awgn), so it is a property of the
// raw data, not of the image: beamforming gain differs between methods and that is what is measured.
// GPU DAS against the CPU DAS (default v3 kernel) on the `run` grid: timing and the largest image
// difference. Without a CUDA build or device it runs the kernel's host emulation, for the error only.
int cmd_gpu(const Args& a) {
    const Acquisition acq = io::read_acquisition(get(a, "in", "data.h5"));
    const Grid grid = run_grid(acq, a);
    const int reps = std::stoi(get(a, "reps", "20"));
    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    const auto das = make_combiner("das");
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    // CPU reference and its time, same process and grid.
    Image cpu;
    std::vector<double> cpu_ms;
    for (int r = 0; r < std::max(3, reps / 4); ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        cpu = beamform(acq, grid, *das, bp);
        cpu_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    const double cpu_med = median(cpu_ms);
    auto err_db = [&](const Image& img) {
        float mx = 0.0f, diff = 0.0f;
        for (std::size_t i = 0; i < cpu.data.size(); ++i) {
            mx = std::max(mx, std::abs(cpu.data[i]));
            diff = std::max(diff, std::abs(img.data[i] - cpu.data[i]));
        }
        return 20.0 * std::log10(std::max(diff, 1e-30f) / mx);
    };
    const bool gpu = gpu_available();
    std::cout << "grid " << grid.nx() << " x " << grid.nz() << ", " << acq.n_tx << " tx, " << acq.n_elem
              << " elements; device: " << gpu_device_name() << "\ncpu das (v3): " << cpu_med << " ms\n";
    std::ostringstream csv;
    csv << "device,storage,nx,nz,n_tx,n_elem,cpu_ms,upload_ms,kernel_ms_median,kernel_ms_min,device_mb,speedup,"
           "max_err_db\n";
    for (GpuStorage st : {GpuStorage::FP32, GpuStorage::FP16}) {
        const char* name = st == GpuStorage::FP32 ? "fp32" : "fp16";
        csv << '"' << (gpu ? gpu_device_name() : std::string("host emulation")) << "\"," << name << ',' << grid.nx()
            << ',' << grid.nz() << ',' << acq.n_tx << ',' << acq.n_elem << ',' << cpu_med << ',';
        if (gpu) {
            const GpuRun run = beamform_das_gpu(acq, grid, bp, st, reps);
            const double med = median(run.kernel_ms);
            const double mn = *std::min_element(run.kernel_ms.begin(), run.kernel_ms.end());
            const double e = err_db(run.rf);
            csv << run.upload_ms << ',' << med << ',' << mn << ',' << run.device_mb << ',' << cpu_med / med << ',' << e
                << '\n';
            std::cout << name << ": kernel " << med << " ms (min " << mn << "), upload " << run.upload_ms << " ms, "
                      << run.device_mb << " MB on the device, " << cpu_med / med << "x the CPU, max error " << e
                      << " dB\n";
        } else {
            const double e = err_db(beamform_das_gpu_emulated(acq, grid, bp, st));
            csv << ",,,,," << e << '\n';
            std::cout << name << " (host emulation): max error " << e << " dB\n";
        }
    }
    if (a.count("out")) {
        std::ofstream(a.at("out")) << csv.str();
        std::cout << "wrote " << a.at("out") << "\n";
    }
    return 0;
}

// A probe sweep for the README animation. A long speckle phantom with anechoic cysts, one bright
// inclusion and point targets slides under the array by --step per frame. Every frame is simulated
// (CPU, threads over frames, not timed as part of the pipeline), then beamformed by the GPU DAS when
// there is a device (else its host emulation) and, unless --no-cpu, by the CPU DAS (v3) for the
// timing comparison. Envelope, log compression and scan conversion run on the CPU and are timed.
int cmd_demo(const Args& a) {
    const std::filesystem::path out = get(a, "out", "results/demo");
    std::filesystem::create_directories(out / "frames");
    const int n_frames = std::stoi(get(a, "frames", "60"));
    const double step = std::stod(get(a, "step", "0.5e-3"));
    const double density = std::stod(get(a, "density", "5"));
    const bool fp16 = a.count("fp16") > 0;
    const bool with_cpu = a.count("no-cpu") == 0;
    const double dr = std::stod(get(a, "dr", "55"));

    SimParams sp;
    sp.angles_deg = parse_range(get(a, "angles", "-10:2:10"));
    sp.max_depth = 42e-3;
    sp.seed = std::stoull(get(a, "seed", "7"));
    const double half = 0.5 * static_cast<double>(sp.n_elem - 1) * sp.pitch;
    const double sweep = step * (n_frames - 1);
    const double x_lo = -half - 0.5 * sweep - 5e-3, x_hi = half + 0.5 * sweep + 5e-3;

    // Phantom in its own frame; the probe centre moves from -sweep/2 to +sweep/2.
    const std::vector<double> cx{-22e-3, -9e-3, 4e-3, 17e-3, 27e-3}, cz{16e-3, 30e-3, 18e-3, 31e-3, 13e-3},
        cr{3e-3, 4e-3, 2e-3, 3e-3, 1.5e-3};
    std::vector<Scatterer> phantom = cyst_phantom(x_lo, x_hi, 6e-3, 40e-3, density, cx, cz, cr, sp.seed);
    const double inc_x = -1e-3, inc_z = 33e-3, inc_r = 2.5e-3;  // hyperechoic inclusion, +12 dB
    for (auto& s : phantom)
        if (std::hypot(s.x - inc_x, s.z - inc_z) < inc_r) s.amp *= 4.0;
    for (auto [x, z] : std::vector<std::pair<double, double>>{
             {-28e-3, 26e-3}, {-15e-3, 10e-3}, {-3e-3, 12e-3}, {10e-3, 9e-3}, {11e-3, 37e-3}, {22e-3, 22e-3}})
        phantom.push_back({x, z, 40.0});

    auto frame_scatterers = [&](int f) {
        const double probe = -0.5 * sweep + step * f;
        std::vector<Scatterer> v;
        for (const auto& s : phantom)
            if (std::abs(s.x - probe) < half + 4e-3) v.push_back({s.x - probe, s.z, s.amp});
        return v;
    };

    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    const auto das = make_combiner("das");
    const bool gpu = gpu_available();
    const GpuStorage st = fp16 ? GpuStorage::FP16 : GpuStorage::FP32;
    const LinearScanConverter sc(std::stod(get(a, "pixel", "0.1")) * 1e-3);
    using clk = std::chrono::steady_clock;
    auto ms_since = [](clk::time_point t0) {
        return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    };

    std::ofstream csv(out / "demo.csv");
    csv << "frame,probe_x_mm,n_scatterers,sim_ms,cpu_das_ms,gpu_upload_ms,gpu_kernel_ms,post_ms,max_err_db,device,"
           "storage,nx,nz,n_tx,n_elem\n";
    std::cout << "demo: " << n_frames << " frames, " << sp.angles_deg.size() << " transmits, device: "
              << (gpu ? gpu_device_name() : std::string("none (host emulation, no GPU timing)")) << "\n";

    const unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
    float reference = 0.0f;  // envelope of frame 0's brightest pixel: fixed display reference, no flicker
    for (int f0 = 0; f0 < n_frames; f0 += static_cast<int>(n_threads)) {
        const int nb = std::min(static_cast<int>(n_threads), n_frames - f0);
        std::vector<Acquisition> batch(nb);
        std::vector<double> sim_ms(nb);
        std::vector<std::size_t> n_sc(nb);
        {
            std::vector<std::thread> pool;
            for (int i = 0; i < nb; ++i)
                pool.emplace_back([&, i] {
                    const auto t0 = clk::now();
                    const auto s = frame_scatterers(f0 + i);
                    n_sc[i] = s.size();
                    batch[i] = simulate(s, sp);
                    sim_ms[i] = ms_since(t0);
                });
            for (auto& t : pool) t.join();
        }
        for (int i = 0; i < nb; ++i) {
            const int f = f0 + i;
            const Acquisition& acq = batch[i];
            const Grid grid = Grid::uniform(-half, half, acq.wavelength() / 3, 5e-3, 40e-3, acq.wavelength() / 16);
            double cpu_ms = NAN, up_ms = NAN, k_ms = NAN, err = NAN;
            Image cpu;
            if (with_cpu) {
                const auto t0 = clk::now();
                cpu = beamform(acq, grid, *das, bp);
                cpu_ms = ms_since(t0);
            }
            Image rf;
            if (gpu) {
                GpuRun run = beamform_das_gpu(acq, grid, bp, st, 5);
                std::vector<double> k = run.kernel_ms;
                std::sort(k.begin(), k.end());
                k_ms = k[k.size() / 2];
                up_ms = run.upload_ms;
                rf = std::move(run.rf);
            } else {
                rf = beamform_das_gpu_emulated(acq, grid, bp, st);
            }
            if (with_cpu) {
                float mx = 0.0f, diff = 0.0f;
                for (std::size_t j = 0; j < cpu.data.size(); ++j) {
                    mx = std::max(mx, std::abs(cpu.data[j]));
                    diff = std::max(diff, std::abs(rf.data[j] - cpu.data[j]));
                }
                err = 20.0 * std::log10(std::max(diff, 1e-30f) / mx);
            }
            const auto t0 = clk::now();
            Image env = envelope(rf);
            if (f == 0) reference = *std::max_element(env.data.begin(), env.data.end());
            for (auto& v : env.data) v /= reference;
            BModeParams bm;
            bm.dynamic_range_db = dr;
            bm.normalize = false;
            const DisplayImage disp = sc.convert(to_gray8(log_compress(env, bm), dr), grid);
            const double post_ms = ms_since(t0);
            char name[32];
            std::snprintf(name, sizeof name, "frame_%03d.pgm", f);
            write_pgm((out / "frames" / name).string(), disp);

            const double probe_mm = (-0.5 * sweep + step * f) * 1e3;
            csv << f << ',' << probe_mm << ',' << n_sc[i] << ',' << sim_ms[i] << ',' << cpu_ms << ',' << up_ms << ','
                << k_ms << ',' << post_ms << ',' << err << ",\"" << (gpu ? gpu_device_name() : std::string("emulation"))
                << "\"," << (fp16 ? "fp16" : "fp32") << ',' << grid.nx() << ',' << grid.nz() << ',' << acq.n_tx << ','
                << acq.n_elem << '\n';
            std::printf("frame %3d  probe %+6.1f mm  cpu %7.1f ms  gpu upload %6.2f + kernel %6.2f ms  post %6.1f ms"
                        "  err %6.1f dB\n",
                        f, probe_mm, cpu_ms, up_ms, k_ms, post_ms, err);
        }
    }
    std::cout << "wrote " << (out / "frames").string() << " and " << (out / "demo.csv").string() << "\n";
    return 0;
}

int cmd_noise(const Args& a) {
    const Acquisition clean = io::read_acquisition(get(a, "in", "data.h5"));
    const std::filesystem::path out = get(a, "out", "results/noise.csv");
    if (out.has_parent_path()) std::filesystem::create_directories(out.parent_path());
    const std::vector<double> snrs = parse_range(get(a, "snr", "inf,30,20,10,0,-10"));
    const int n_seeds = std::stoi(get(a, "seeds", "3"));
    std::vector<std::string> methods =
        split(get(a, "methods", "das,das_cf,das_scf,das_snrd,pdas,pdas3,dmas,fdmas,mv,slsc"), ',');
    if (methods.size() == 1 && methods[0] == "all") methods = available_methods();

    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    const double dr = std::stod(get(a, "dr", "60"));
    const double lambda = clean.wavelength();
    double z_max = 0.0;
    for (double z : clean.point_z) z_max = std::max(z_max, z + 5e-3);
    for (std::size_t i = 0; i < clean.cyst_z.size(); ++i)
        z_max = std::max(z_max, clean.cyst_z[i] + 2.5 * clean.cyst_r[i]);
    if (z_max == 0.0) z_max = 40e-3;
    const double half = 0.5 * clean.aperture_length();
    const Grid grid = Grid::uniform(-half, half, lambda / 3, 5e-3, z_max, lambda / 16);

    // Background mask for the noise floor: pixels more than 3 mm from every point target.
    std::vector<std::size_t> bg;
    if (!clean.point_x.empty()) {
        for (std::size_t ix = 0; ix < grid.nx(); ++ix)
            for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                bool far = true;
                for (std::size_t i = 0; i < clean.point_x.size() && far; ++i)
                    far = std::hypot(grid.x[ix] - clean.point_x[i], grid.z[iz] - clean.point_z[i]) > 3e-3;
                if (far) bg.push_back(ix * grid.nz() + iz);
            }
    }

    std::ofstream csv(out);
    csv << "method,snr_db,seed,points_found,fwhm_lat_mm,fwhm_ax_mm,sbr,floor_db,cnr,gcnr,contrast_db,point_gcnr\n";
    std::cout << "grid " << grid.nx() << " x " << grid.nz() << ", " << methods.size() << " methods, "
              << snrs.size() << " SNRs x " << n_seeds << " seeds\n";
    for (double snr : snrs) {
        const int seeds = std::isfinite(snr) ? n_seeds : 1;
        for (int seed = 0; seed < seeds; ++seed) {
            Acquisition acq = clean;
            if (std::isfinite(snr)) add_awgn(acq, snr, 1000 + static_cast<std::uint64_t>(seed));
            for (const auto& m : methods) {
                Image env = method_envelope(m, acq, grid, bp);
                const float mx = *std::max_element(env.data.begin(), env.data.end());
                for (auto& v : env.data) v /= (mx > 0 ? mx : 1.0f);
                const Image db = log_compress(env, dr);

                double lat = 0, ax = 0, sb = 0, pg = 0;
                int found = 0;
                for (std::size_t i = 0; i < acq.point_x.size(); ++i) {
                    // Detectability of the point, independent of how the method maps amplitude:
                    // gCNR between a 0.5 mm disc at the true position and the 1.5-2.5 mm annulus.
                    pg += gcnr(sample_disc(env, grid, acq.point_x[i], acq.point_z[i], 0.5e-3),
                               sample_annulus(env, grid, acq.point_x[i], acq.point_z[i], 1.5e-3, 2.5e-3));
                    const auto r = measure_psf(env, grid, acq.point_x[i], acq.point_z[i], 1e-3);
                    // A point counts as found only if its peak stands 6 dB above the local background.
                    const auto bgv = sample_annulus(env, grid, r.peak_x, r.peak_z, 1.5e-3, 2.5e-3);
                    const auto sig = sample_disc(env, grid, r.peak_x, r.peak_z, 0.5e-3);
                    if (!r.valid || mean(bgv) * 2.0 > *std::max_element(sig.begin(), sig.end())) continue;
                    lat += r.fwhm_lateral; ax += r.fwhm_axial; sb += sbr(sig, bgv); ++found;
                }
                double floor_db = NAN;
                if (!bg.empty()) {
                    double s = 0;
                    for (auto k : bg) s += env.data[k];
                    floor_db = 20.0 * std::log10(std::max(s / static_cast<double>(bg.size()), 1e-12));
                }
                double c_sum = 0, g_sum = 0, k_sum = 0;
                for (std::size_t i = 0; i < acq.cyst_x.size(); ++i) {
                    const double cx = acq.cyst_x[i], cz = acq.cyst_z[i], rr = acq.cyst_r[i];
                    const auto in_db = sample_disc(db, grid, cx, cz, 0.8 * rr);
                    const auto out_db = sample_annulus(db, grid, cx, cz, 1.2 * rr, 1.8 * rr);
                    c_sum += cnr(in_db, out_db);
                    k_sum += mean(in_db) - mean(out_db);
                    g_sum += gcnr(sample_disc(env, grid, cx, cz, 0.8 * rr),
                                  sample_annulus(env, grid, cx, cz, 1.2 * rr, 1.8 * rr));
                }
                const double nc = static_cast<double>(acq.cyst_x.size());
                csv << m << ',' << (std::isfinite(snr) ? json_num(snr) : "inf") << ',' << seed << ',' << found
                    << ',' << (found ? json_num(lat / found * 1e3) : "") << ','
                    << (found ? json_num(ax / found * 1e3) : "") << ',' << (found ? json_num(sb / found) : "") << ','
                    << (bg.empty() ? "" : json_num(floor_db)) << ',' << (nc > 0 ? json_num(c_sum / nc) : "") << ','
                    << (nc > 0 ? json_num(g_sum / nc) : "") << ',' << (nc > 0 ? json_num(k_sum / nc) : "") << ','
                    << (acq.point_x.empty() ? "" : json_num(pg / static_cast<double>(acq.point_x.size()))) << '\n';
            }
            std::cout << "  SNR " << snr << " dB, seed " << seed << " done\n" << std::flush;
        }
    }
    return 0;
}

// Two-point (Sparrow) resolution, Prakash et al. 2024 Section 2.6: two equal point targets at depth
// z, separated laterally by s. For each method the smallest s at which a dip appears between them
// (Sparrow, dip > 0.1 %) is found by a coarse scan and bisection to `tol`; the separation giving a
// dip of `rayleigh` (default 19 %, the dip of two incoherent sinc^2 PSFs at Rayleigh's separation)
// is reported too, with the single-point FWHM of the same method. Sparrow is left empty when one
// target alone already has a dip inside its -6 dB lobe (lobe_dip >= 0.1 %). Noise-free, built-in
// simulator. Results and discussion: docs/validation.md.
int cmd_sparrow(const Args& a) {
    const double z0 = std::stod(get(a, "z", "27.5e-3"));
    const double tol = std::stod(get(a, "tol", "1e-6"));
    const double s_max = std::stod(get(a, "smax", "3e-3"));
    const double coarse = std::stod(get(a, "step", "50e-6"));
    const double ray = std::stod(get(a, "rayleigh", "0.19"));
    // Relative phase of the second target, set by an axial offset of dphase/360 * lambda/2 (lambda
    // in PA mode, one-way): 0 = in phase, the hardest case; 180 = antiphase, a null between them.
    // Channel noise at
    // a fixed seed so that every separation sees the same noise realisation.
    const double dphase = std::stod(get(a, "dphase", "0"));
    const double snr = std::stod(get(a, "snr", "inf"));
    const auto seed = static_cast<std::uint64_t>(std::stoull(get(a, "seed", "1")));
    std::vector<std::string> methods = split(get(a, "methods", "all"), ',');
    if (methods.size() == 1 && methods[0] == "all") methods = available_methods();

    SimParams sp;
    // --mode pa: photoacoustic sources (one-way, receive only) instead of plane-wave pulse-echo.
    sp.mode = get(a, "mode", "pw") == "pa" ? Mode::Photoacoustic : Mode::PlaneWave;
    sp.angles_deg = parse_range(get(a, "angles", "-10:2:10"));
    sp.max_depth = z0 + 5e-3;
    const double lambda = sp.c / sp.f0;
    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));

    // Lateral profile through the targets: envelope maximum over +-lambda in depth per column. The
    // image is beamformed over +-2 mm so that axial filters (F-DMAS) and kernels (SLSC) see their
    // full context.
    // `peaks` (optional) receives the number of local maxima above -6 dB within lambda/2 of the pair
    // laterally and +-lambda in depth (count_peaks): 2 for a clean pair, more for a broken-up image.
    auto profile = [&](const std::vector<double>& xs, const std::string& comb, std::vector<double>& xg,
                       std::size_t* peaks = nullptr) {
        const double half = 0.5 * (xs.size() > 1 ? xs[1] - xs[0] : 0.0) + 1.5e-3;
        const Grid g = Grid::uniform(-half, half, lambda / 40, z0 - 2e-3, z0 + 2e-3, lambda / 16);
        std::vector<double> zs(xs.size(), z0);
        // Axial offset for the requested phase: lambda/2 per 360 degrees two-way, lambda one-way (PA).
        if (zs.size() > 1) zs[1] += dphase / 360.0 * lambda / (sp.mode == Mode::Photoacoustic ? 1.0 : 2.0);
        Acquisition acq = simulate(point_phantom(xs, zs), sp);
        if (std::isfinite(snr)) add_awgn(acq, snr, seed);
        const Image env = method_envelope(comb, acq, g, bp);
        if (peaks) {
            const double xr = xs.back() + lambda / 2, zc = 0.5 * (zs.front() + zs.back());
            *peaks = count_peaks(env, g, -xr, xr, zc - lambda, zc + lambda, 0.5);
        }
        std::vector<double> p(g.nx());
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            for (std::size_t iz = 0; iz < g.nz(); ++iz)
                if (std::abs(g.z[iz] - z0) <= lambda) p[ix] = std::max(p[ix], static_cast<double>(env.at(ix, iz)));
        xg = g.x;
        return p;
    };
    auto dip = [&](double s, const std::string& comb) {
        std::vector<double> xg;
        const auto p = profile({-s / 2, s / 2}, comb, xg);
        return pair_dip(p, xg, s);
    };
    // Smallest separation with dip > level: scan up, then bisect.
    auto threshold = [&](const std::string& comb, double level) -> double {
        double lo = 0.0, hi = NAN;
        for (double s = coarse; s <= s_max + 1e-12; s += coarse) {
            if (dip(s, comb) > level) { hi = s; break; }
            lo = s;
        }
        if (!std::isfinite(hi)) return std::numeric_limits<double>::quiet_NaN();
        while (hi - lo > tol) {
            const double mid = 0.5 * (lo + hi);
            (dip(mid, comb) > level ? hi : lo) = mid;
        }
        return hi;
    };

    std::ofstream csv(get(a, "out", "sparrow.csv"));
    csv << "method,z_mm,dphase_deg,snr_db,fwhm_lat_mm,sparrow_mm,dip19_mm,sparrow_over_fwhm,single_target_lobe_dip,peaks_at_dip19\n";
    std::cout << "depth " << z0 * 1e3 << " mm, " << sp.angles_deg.size() << " plane waves, f-number " << bp.f_number
              << ", phase " << dphase << " deg, SNR " << snr << " dB, bisection to " << tol * 1e6 << " um\n";
    for (const auto& m : methods) {
        std::vector<double> xg;
        const auto p1 = profile({0.0}, m, xg);
        const auto pk = static_cast<std::size_t>(std::max_element(p1.begin(), p1.end()) - p1.begin());
        const double fw = profile_width(p1, pk, xg[1] - xg[0], 0.5);
        // Sparrow's criterion (dip -> 0) assumes a single-peaked main lobe. Measure the deepest
        // dip of one target alone inside its -6 dB lobe: if it is not ~0, the two-point test
        // cannot tell two targets from the method's own ripple and only the 19 % criterion is kept.
        const double self_dip = lobe_dip(p1, pk);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double sparrow = self_dip < 1e-3 ? threshold(m, 1e-3) : nan;
        const double rayleigh = threshold(m, ray);
        std::size_t peaks = 0;
        if (std::isfinite(rayleigh)) profile({-rayleigh / 2, rayleigh / 2}, m, xg, &peaks);
        csv << m << ',' << json_num(z0 * 1e3) << ',' << json_num(dphase) << ',' << (std::isfinite(snr) ? json_num(snr) : "inf")
            << ',' << json_num(fw * 1e3) << ',' << json_num(sparrow * 1e3) << ',' << json_num(rayleigh * 1e3)
            << ',' << json_num(sparrow / fw) << ',' << json_num(self_dip) << ',' << peaks << '\n';
        std::cout << "  " << m << ": FWHM " << fw * 1e3 << " mm, Sparrow " << sparrow * 1e3 << " mm, "
                  << ray * 100 << " % dip " << rayleigh * 1e3 << " mm (" << peaks << " maxima)\n" << std::flush;
    }
    return 0;
}

// Two-point test on external photoacoustic data (matlab/kwave_pa_twopoint.m): one HDF5 file per
// single absorber at x = +d (d >= 0) and the same depth. Propagation is linear and the array is
// symmetric about x = 0, so the pair (-d, +d) is the file plus itself with the elements reversed.
// For each method: FWHM of the absorber at x = 0, the dip between the two targets of each pair
// (pair_dip on the envelope maximum over +-lambda in depth), and the separations where the dip
// first exceeds 0.1 % (Sparrow) and 19 %, by linear interpolation between the simulated
// separations. Rows of every pair go to --pairs, the summary to --out.
int cmd_pa_twopoint(const Args& a) {
    namespace fs = std::filesystem;
    const fs::path dir = get(a, "dir", "data/kwave_pa");
    std::vector<std::string> methods = split(get(a, "methods", "all"), ',');
    if (methods.size() == 1 && methods[0] == "all") methods = available_methods();
    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    const double ray = std::stod(get(a, "rayleigh", "0.19"));

    std::vector<std::pair<double, Acquisition>> files;
    for (const auto& f : fs::directory_iterator(dir))
        if (f.path().extension() == ".h5") {
            Acquisition acq = io::read_acquisition(f.path().string());
            if (acq.mode != Mode::Photoacoustic || acq.point_x.size() != 1)
                throw std::runtime_error(f.path().string() + ": expected one photoacoustic absorber");
            files.emplace_back(acq.point_x[0], std::move(acq));
        }
    std::sort(files.begin(), files.end(), [](const auto& l, const auto& r) { return l.first < r.first; });
    if (files.empty() || std::abs(files.front().first) > 1e-9)
        throw std::runtime_error("pa-twopoint: need a file with the absorber at x = 0");
    const double z0 = files.front().second.point_z[0];
    const double lambda = files.front().second.wavelength();

    auto mirrored_pair = [](const Acquisition& one) {
        Acquisition p = one;
        const std::size_t ne = one.n_elem;
        for (std::size_t e = 0; e < ne; ++e) {
            const float* src = one.channel(0, ne - 1 - e);
            float* dst = p.channel(0, e);
            for (std::size_t k = 0; k < one.n_samp; ++k) dst[k] += src[k];
        }
        p.point_x = {-one.point_x[0], one.point_x[0]};
        p.point_z = {one.point_z[0], one.point_z[0]};
        return p;
    };
    // Lateral profile through z0 (envelope maximum over +-lambda in depth per column).
    auto profile = [&](const Acquisition& acq, const std::string& comb, double half, std::vector<double>& xg,
                       std::size_t* peaks) {
        const Grid g = Grid::uniform(-half, half, lambda / 40, z0 - 2e-3, z0 + 2e-3, lambda / 16);
        const Image env = method_envelope(comb, acq, g, bp);
        if (peaks) *peaks = count_peaks(env, g, -(half - 1.5e-3) - lambda / 2, half - 1.5e-3 + lambda / 2, z0 - lambda, z0 + lambda, 0.5);
        std::vector<double> p(g.nx(), 0.0);
        for (std::size_t ix = 0; ix < g.nx(); ++ix)
            for (std::size_t iz = 0; iz < g.nz(); ++iz)
                if (std::abs(g.z[iz] - z0) <= lambda) p[ix] = std::max(p[ix], static_cast<double>(env.at(ix, iz)));
        xg = g.x;
        return p;
    };
    // First separation where the dip exceeds `level`, interpolated linearly between pairs.
    auto crossing = [](const std::vector<double>& s, const std::vector<double>& d, double level) {
        for (std::size_t i = 0; i < s.size(); ++i)
            if (d[i] > level) {
                if (i == 0) return s[0];
                return s[i - 1] + (level - d[i - 1]) / (d[i] - d[i - 1]) * (s[i] - s[i - 1]);
            }
        return std::numeric_limits<double>::quiet_NaN();
    };

    std::ofstream pairs(get(a, "pairs", "pa_pairs.csv"));
    pairs << "method,separation_mm,dip,peaks\n";
    std::ofstream out(get(a, "out", "pa_twopoint.csv"));
    out << "method,z_mm,fwhm_lat_mm,sparrow_mm,dip19_mm,dip19_over_fwhm,single_target_lobe_dip\n";
    std::cout << files.size() << " absorber positions, depth " << z0 * 1e3 << " mm, f-number " << bp.f_number << "\n";
    for (const auto& m : methods) {
        std::vector<double> xg;
        const auto p1 = profile(files.front().second, m, 1.5e-3, xg, nullptr);
        const auto pk = static_cast<std::size_t>(std::max_element(p1.begin(), p1.end()) - p1.begin());
        const double fw = profile_width(p1, pk, xg[1] - xg[0], 0.5);
        const double self_dip = lobe_dip(p1, pk);
        std::vector<double> sep, dips;
        for (std::size_t i = 1; i < files.size(); ++i) {
            const double s = 2.0 * files[i].first;
            std::size_t peaks = 0;
            const auto p = profile(mirrored_pair(files[i].second), m, 1.5e-3 + s / 2, xg, &peaks);
            const double d = pair_dip(p, xg, s);
            sep.push_back(s);
            dips.push_back(d);
            pairs << m << ',' << json_num(s * 1e3) << ',' << json_num(d) << ',' << peaks << '\n';
        }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double sparrow = self_dip < 1e-3 ? crossing(sep, dips, 1e-3) : nan;
        const double d19 = crossing(sep, dips, ray);
        out << m << ',' << json_num(z0 * 1e3) << ',' << json_num(fw * 1e3) << ',' << json_num(sparrow * 1e3) << ','
            << json_num(d19 * 1e3) << ',' << json_num(d19 / fw) << ',' << json_num(self_dip) << '\n';
        std::cout << "  " << m << ": FWHM " << fw * 1e3 << " mm, Sparrow " << sparrow * 1e3 << " mm, "
                  << ray * 100 << " % dip " << d19 * 1e3 << " mm\n" << std::flush;
    }
    return 0;
}

// f-number and speed-of-sound ablation (Perrot et al. 2021, "So you think you can DAS?", Sections 2D,
// 2E and 4A): the same Field II data beamformed with a range of receive f-numbers and beamforming
// speeds of sound. Lateral/axial FWHM from the point phantom, CNR/gCNR from the cyst phantom. The
// directivity-based f-number (directivity_f_number) is computed from the element width and the
// -6 dB band of the data and printed next to the sweep.
int cmd_ablation(const Args& a) {
    const Acquisition pts = io::read_acquisition(get(a, "points", "data/fieldii_points.h5"));
    const Acquisition cys = io::read_acquisition(get(a, "cyst", "data/fieldii_cyst.h5"));
    const std::filesystem::path out = get(a, "out", "ablation.csv");
    if (out.has_parent_path()) std::filesystem::create_directories(out.parent_path());
    const std::vector<double> fnums = parse_range(get(a, "fnums", "0.5:0.1:3.0"));
    const std::vector<double> speeds = parse_range(get(a, "cs", "1460:10:1620"));
    const std::vector<std::string> methods = split(get(a, "methods", "das"), ',');
    const std::vector<std::string> apods = split(get(a, "apods", "hann,boxcar"), ',');
    const double width = std::stod(get(a, "width", "0.25e-3"));  // Field II element width (matlab/)
    const double dr = std::stod(get(a, "dr", "60"));
    const double c0 = pts.c;

    // -6 dB band of the mean channel power spectrum of the 0-degree transmit (DFT on a 25 kHz grid).
    const std::size_t tx0 = pts.n_tx / 2;
    std::vector<double> freqs, power;
    for (double f = 0.0; f <= 0.5 * pts.fs; f += 25e3) {
        double pw = 0.0;
        const double w = 2.0 * std::numbers::pi * f / pts.fs;
        for (std::size_t e = 0; e < pts.n_elem; ++e) {
            const float* ch = pts.channel(tx0, e);
            double re = 0.0, im = 0.0;
            for (std::size_t n = 0; n < pts.n_samp; ++n) {
                re += ch[n] * std::cos(w * static_cast<double>(n));
                im -= ch[n] * std::sin(w * static_cast<double>(n));
            }
            pw += re * re + im * im;
        }
        freqs.push_back(f);
        power.push_back(pw);
    }
    const auto ipk = static_cast<std::size_t>(std::max_element(power.begin(), power.end()) - power.begin());
    std::size_t ilo = ipk, ihi = ipk;
    while (ilo > 0 && power[ilo - 1] >= 0.25 * power[ipk]) --ilo;
    while (ihi + 1 < power.size() && power[ihi + 1] >= 0.25 * power[ipk]) ++ihi;
    const double f_lo = freqs[ilo], f_hi = freqs[ihi];
    const double f_dir = directivity_f_number(width, c0 / f_hi);
    std::cout << "-6 dB band " << f_lo * 1e-6 << "-" << f_hi * 1e-6 << " MHz (peak " << freqs[ipk] * 1e-6
              << " MHz); element width " << width * 1e3 << " mm = " << width * f_hi / c0
              << " lambda_min; directivity f-number (Perrot eq. 12-14, -3 dB) " << f_dir << "\n";

    auto make_grid = [](const Acquisition& acq, double stretch) {
        double z_max = 0.0;
        for (double z : acq.point_z) z_max = std::max(z_max, z + 5e-3);
        for (std::size_t i = 0; i < acq.cyst_z.size(); ++i) z_max = std::max(z_max, acq.cyst_z[i] + 2.5 * acq.cyst_r[i]);
        const double half = 0.5 * acq.aperture_length();
        return Grid::uniform(-half, half, acq.wavelength() / 3, 5e-3, z_max * stretch, acq.wavelength() / 16);
    };
    const double c_max = *std::max_element(speeds.begin(), speeds.end());
    const Grid gp = make_grid(pts, std::max(1.0, c_max / c0) + 0.02);
    const Grid gc = make_grid(cys, std::max(1.0, c_max / c0) + 0.02);

    std::ofstream csv(out);
    csv << "sweep,method,apod,f_number,c,fwhm_lat_mm,fwhm_ax_mm,n_points,cnr,gcnr,contrast_db,directivity_f_number\n";
    // With c != c0 a target at depth z appears at about z c / c0 (two-way time 2 z / c0), so the
    // search positions are scaled; the lateral position does not change.
    auto evaluate = [&](const std::string& sweep, const std::string& m, const std::string& ap, double fn, double c) {
        BeamformParams bp;
        bp.f_number = fn;
        bp.c = c;
        bp.apod = ap == "boxcar" ? Apodization::Boxcar : ap == "tukey" ? Apodization::Tukey50 : Apodization::Hann;
        const auto comb = make_combiner(m);
        const double k = c / c0;
        const Image ep = detect(beamform(pts, gp, *comb, bp), *comb);
        double lat = 0.0, ax = 0.0;
        int n = 0;
        for (std::size_t i = 0; i < pts.point_x.size(); ++i) {
            const auto r = measure_psf(ep, gp, pts.point_x[i], pts.point_z[i] * k, 1.5e-3);
            if (r.valid) { lat += r.fwhm_lateral; ax += r.fwhm_axial; ++n; }
        }
        Image ec = detect(beamform(cys, gc, *comb, bp), *comb);
        const float mx = *std::max_element(ec.data.begin(), ec.data.end());
        for (auto& v : ec.data) v /= (mx > 0 ? mx : 1.0f);
        const Image db = log_compress(ec, dr);
        double cn = 0.0, gc_sum = 0.0, con = 0.0;
        for (std::size_t i = 0; i < cys.cyst_x.size(); ++i) {
            const double cx = cys.cyst_x[i], cz = cys.cyst_z[i] * k, rr = cys.cyst_r[i];
            const auto in_db = sample_disc(db, gc, cx, cz, 0.8 * rr), out_db = sample_annulus(db, gc, cx, cz, 1.2 * rr, 1.8 * rr);
            cn += cnr(in_db, out_db);
            con += mean(in_db) - mean(out_db);
            gc_sum += gcnr(sample_disc(ec, gc, cx, cz, 0.8 * rr), sample_annulus(ec, gc, cx, cz, 1.2 * rr, 1.8 * rr));
        }
        const double nc = static_cast<double>(std::max<std::size_t>(cys.cyst_x.size(), 1));
        const double nan = std::numeric_limits<double>::quiet_NaN();
        csv << sweep << ',' << m << ',' << ap << ',' << json_num(fn) << ',' << json_num(c) << ','
            << json_num(n ? lat / n * 1e3 : nan) << ',' << json_num(n ? ax / n * 1e3 : nan) << ',' << n << ','
            << json_num(cn / nc) << ',' << json_num(gc_sum / nc) << ',' << json_num(con / nc) << ',' << json_num(f_dir)
            << '\n' << std::flush;
    };
    for (const auto& m : methods)
        for (const auto& ap : apods) {
            for (double fn : fnums) evaluate("f_number", m, ap, fn, c0);
            for (double c : speeds) evaluate("c", m, ap, std::stod(get(a, "fnum", "1.5")), c);
            std::cout << "  " << m << " / " << ap << " done\n" << std::flush;
        }
    return 0;
}

int cmd_fixedpoint(const Args& a) {
    const Acquisition acq = io::read_acquisition(get(a, "in", "data.h5"));
    const Grid grid = default_grid(acq);
    const BeamformParams bp;
    Image ref_rf = beamform(acq, grid, *make_combiner("das"), bp);
    const Image ref_env = envelope(ref_rf);
    const float ref_max = *std::max_element(ref_env.data.begin(), ref_env.data.end());
    const double ref_fwhm = mean_fwhm_mm(ref_env, grid, acq);

    std::vector<fx::FixedConfig> configs;
    for (int b : {8, 10, 12, 14, 16}) configs.push_back({b, 4, 8, 24});
    for (int f : {0, 1, 2, 3, 6}) configs.push_back({14, f, 8, 24});
    for (int w : {4, 6, 10}) configs.push_back({14, 4, w, 24});
    for (int o : {16, 20}) configs.push_back({14, 4, 8, o});
    configs.push_back({12, 6, 8, 20}); // recommended FPGA configuration (see docs/fixed_point.md)

    std::ostringstream md;
    md << "| ADC bits | delay frac bits | apod bits | out bits | SQNR [dB] | max env. error [dB re peak] | "
          "lateral FWHM [mm] (float " << json_num(ref_fwhm) << ") | saturations |\n|---|---|---|---|---|---|---|---|\n";
    for (const auto& c : configs) {
        const auto q = fx::quantize_rf(acq, c);
        const auto r = fx::beamform_das_fixed(acq, q, grid, bp, c);
        Image fx_rf(grid.nx(), grid.nz());
        for (std::size_t i = 0; i < r.out_q.size(); ++i) fx_rf.data[i] = static_cast<float>(r.out_q[i] * r.to_float);
        const Image fx_env = envelope(fx_rf);
        double max_err = 0.0;
        for (std::size_t i = 0; i < fx_env.data.size(); ++i)
            max_err = std::max(max_err, static_cast<double>(std::abs(fx_env.data[i] - ref_env.data[i])));
        char line[256];
        std::snprintf(line, sizeof line, "| %d | %d | %d | %d | %.1f | %.1f | %.3f | %zu |\n", c.rf_bits,
                      c.delay_frac_bits, c.apod_bits, c.out_bits, fx::sqnr_db(ref_rf.data, fx_rf.data),
                      20.0 * std::log10(max_err / ref_max), mean_fwhm_mm(fx_env, grid, acq), r.saturations);
        md << line;
        std::cout << line << std::flush;
    }
    if (a.count("out")) std::ofstream(a.at("out")) << md.str();
    return 0;
}

int cmd_export_vectors(const Args& a) {
    SimParams p;
    p.n_elem = 32;
    p.angles_deg = {-4.0, 0.0, 4.0};
    p.max_depth = 14e-3;
    const Acquisition acq = simulate(point_phantom({0.5e-3}, {10e-3}), p);
    const double l = acq.wavelength();
    const Grid grid = Grid::uniform(-1e-3, 2e-3, l / 2, 9.5e-3, 10.5e-3, l / 8);
    const fx::FixedConfig c;
    fx::export_test_vectors(get(a, "out", "testvectors"), acq, fx::quantize_rf(acq, c), grid, BeamformParams{}, c);
    std::cout << "exported " << grid.nx() << " x " << grid.nz() << " pixels, " << acq.n_tx << " tx, " << acq.n_elem
              << " elements to " << get(a, "out", "testvectors") << "\n";
    return 0;
}

// B-mode display chain on one beamformer. Prints the mean speckle brightness per 5 mm depth band
// before and after TGC, which is what a sonographer flattens with the TGC sliders.
int cmd_bmode(const Args& a) {
    const Acquisition acq = io::read_acquisition(get(a, "in", "data.h5"));
    double z_max = 0.0;
    for (double z : acq.point_z) z_max = std::max(z_max, z + 5e-3);
    for (std::size_t i = 0; i < acq.cyst_z.size(); ++i) z_max = std::max(z_max, acq.cyst_z[i] + 2.5 * acq.cyst_r[i]);
    if (z_max == 0.0) z_max = 40e-3;
    const double half = 0.5 * acq.aperture_length();
    const Grid grid = Grid::uniform(-half, half, acq.wavelength() / 3, std::stod(get(a, "zmin", "5e-3")), z_max,
                                    acq.wavelength() / 16);
    BeamformParams bp;
    bp.f_number = std::stod(get(a, "fnum", "1.5"));
    Image rf = beamform(acq, grid, *make_combiner(get(a, "method", "das")), bp);

    Tgc tgc;
    tgc.alpha_db_cm_mhz = std::stod(get(a, "tgc-alpha", "0"));
    for (const auto& kv : split(get(a, "tgc", ""), ',')) {
        if (kv.empty()) continue;
        const auto c = kv.find(':');
        if (c == std::string::npos) throw std::invalid_argument("--tgc expects depth_mm:gain_db pairs");
        tgc.curve.emplace_back(std::stod(kv.substr(0, c)) * 1e-3, std::stod(kv.substr(c + 1)));
    }
    std::sort(tgc.curve.begin(), tgc.curve.end());
    const bool two_way = acq.mode == Mode::PlaneWave;

    auto band_means = [&](const Image& env) {
        const Image db = log_compress(env, BModeParams{120.0, 0.0, true});
        std::vector<double> out;
        for (double z0 = grid.z.front(); z0 + 5e-3 <= grid.z.back() + 1e-9; z0 += 5e-3) {
            double s = 0;
            std::size_t n = 0;
            for (std::size_t ix = 0; ix < grid.nx(); ++ix)
                for (std::size_t iz = 0; iz < grid.nz(); ++iz)
                    if (grid.z[iz] >= z0 && grid.z[iz] < z0 + 5e-3) { s += db.at(ix, iz); ++n; }
            out.push_back(n ? s / n : NAN);
        }
        return out;
    };
    const auto before = band_means(envelope(rf));
    apply_tgc(rf, grid, tgc, acq.f0, two_way);
    const Image env = envelope(rf);
    const auto after = band_means(env);

    BModeParams bm;
    bm.dynamic_range_db = std::stod(get(a, "dr", "60"));
    bm.gain_db = std::stod(get(a, "gain", "0"));
    const auto gray = to_gray8(log_compress(env, bm), bm.dynamic_range_db);
    const LinearScanConverter sc(std::stod(get(a, "pixel", "0.1")) * 1e-3);
    const DisplayImage disp = sc.convert(gray, grid);
    const std::string out = get(a, "out", "bmode.pgm");
    write_pgm(out, disp);

    std::cout << "depth band [mm]   mean dB (no TGC)   mean dB (TGC)\n";
    for (std::size_t i = 0; i < before.size(); ++i) {
        const double z0 = (grid.z.front() + 5e-3 * static_cast<double>(i)) * 1e3;
        std::printf("  %5.1f-%5.1f      %8.1f           %8.1f\n", z0, z0 + 5.0, before[i], after[i]);
    }
    std::cout << "wrote " << out << " (" << disp.width << " x " << disp.height << " px, "
              << disp.pixel_size * 1e3 << " mm/px)\n";
    return 0;
}

// Colour-flow demo on a simulated inclined vessel with laminar flow under static tissue clutter.
// Reports bias / RMS error of the axial velocity inside the vessel for Kasai and Loupas, with and
// without the clutter filter, and writes the colour-flow image and a depth profile at x = 0.
int cmd_doppler(const Args& a) {
    const std::filesystem::path out = get(a, "out", "results/doppler");
    std::filesystem::create_directories(out);
    Vessel v;
    v.x0 = 0.0;
    v.z0 = 20e-3;
    v.angle = std::stod(get(a, "angle", "30")) * std::numbers::pi / 180.0;
    v.radius = 2e-3;
    v.v_peak = std::stod(get(a, "vpeak", "0.5"));
    const double prf = std::stod(get(a, "prf", "5000"));
    const auto n_frames = static_cast<std::size_t>(std::stoul(get(a, "frames", "16")));
    const int wall = std::stoi(get(a, "wall", "2"));
    SimParams sp;
    sp.angles_deg = {0.0};
    sp.max_depth = 30e-3;
    if (a.count("snr")) sp.snr_db = std::stod(a.at("snr"));
    const auto ph = flow_phantom(v, -14e-3, 14e-3, 10e-3, 30e-3, std::stod(get(a, "density", "5")),
                                 std::stod(get(a, "clutter", "40")), std::stoull(get(a, "seed", "1")));
    std::cout << "simulating " << n_frames << " frames: " << ph.tissue.size() << " tissue + " << ph.blood.size()
              << " blood scatterers\n";
    const auto t0 = std::chrono::steady_clock::now();
    const auto acqs = simulate_ensemble(ph.tissue, ph.blood, n_frames, prf, sp);
    const double lam = acqs[0].wavelength();
    const Grid grid = Grid::uniform(-10e-3, 10e-3, lam / 2, 12e-3, 28e-3, lam / 8);
    const auto das = make_combiner("das");
    std::vector<IqImage> raw;
    Image env_sum(grid.nx(), grid.nz());
    const auto t1 = std::chrono::steady_clock::now();
    for (const auto& acq : acqs) {
        const Image rf = beamform(acq, grid, *das);
        raw.push_back(analytic(rf));
    }
    for (std::size_t i = 0; i < env_sum.data.size(); ++i) env_sum.data[i] = std::abs(raw[0].data[i]);
    const auto t2 = std::chrono::steady_clock::now();

    DopplerParams dp;
    dp.prf = prf;
    dp.f0 = acqs[0].f0;
    dp.c = acqs[0].c;
    dp.dz = grid.dz();
    dp.power_threshold_db = std::stod(get(a, "gate", "-25"));

    auto filtered = raw;
    wall_filter(filtered, wall);
    const auto t3 = std::chrono::steady_clock::now();
    struct Row { std::string name; const std::vector<IqImage>* f; VelocityEstimator e; };
    const std::vector<Row> rows = {{"Kasai, no wall filter", &raw, VelocityEstimator::Kasai},
                                   {"Kasai, wall filter", &filtered, VelocityEstimator::Kasai},
                                   {"Loupas, wall filter", &filtered, VelocityEstimator::Loupas}};
    DopplerResult best;
    std::cout << "v_peak " << v.v_peak << " m/s at " << get(a, "angle", "30") << " deg -> peak axial "
              << std::abs(v.axial_velocity(v.x0, v.z0)) << " m/s; Nyquist "
              << dp.c * prf / (4 * dp.f0) << " m/s; wall filter order " << wall << "\n";
    std::cout << "estimator                  bias [m/s]   RMS err [m/s]   RMS err [% of peak]\n";
    for (const auto& row : rows) {
        dp.estimator = row.e;
        dp.power_threshold_db = -200.0; // score every vessel pixel, not only gated ones
        const auto d = color_flow(*row.f, dp);
        double s = 0, s2 = 0;
        std::size_t n = 0;
        for (std::size_t ix = 0; ix < grid.nx(); ++ix)
            for (std::size_t iz = 0; iz < grid.nz(); ++iz)
                if (v.distance(grid.x[ix], grid.z[iz]) < 0.8 * v.radius) {
                    const double e = d.velocity.at(ix, iz) - v.axial_velocity(grid.x[ix], grid.z[iz]);
                    s += e;
                    s2 += e * e;
                    ++n;
                }
        const double peak = std::abs(v.axial_velocity(v.x0, v.z0));
        std::printf("  %-24s %+9.4f     %9.4f       %6.1f\n", row.name.c_str(), s / n, std::sqrt(s2 / n),
                    100.0 * std::sqrt(s2 / n) / peak);
    }
    dp.estimator = VelocityEstimator::Loupas;
    dp.power_threshold_db = std::stod(get(a, "gate", "-25"));
    best = color_flow(filtered, dp);
    const auto t4 = std::chrono::steady_clock::now();

    // Clutter rejection: mean power in tissue vs vessel, before and after the wall filter.
    auto power_split = [&](const std::vector<IqImage>& f) {
        double pt = 0, pv = 0;
        std::size_t nt = 0, nv = 0;
        for (std::size_t ix = 0; ix < grid.nx(); ++ix)
            for (std::size_t iz = 0; iz < grid.nz(); ++iz) {
                double p = 0;
                for (const auto& fr : f) p += std::norm(fr.data[ix * grid.nz() + iz]);
                const double dd = v.distance(grid.x[ix], grid.z[iz]);
                if (dd < 0.8 * v.radius) { pv += p; ++nv; }
                else if (dd > 1.5 * v.radius) { pt += p; ++nt; }
            }
        return 10.0 * std::log10((pv / nv) / (pt / nt));
    };
    std::printf("blood-to-tissue power: %.1f dB before, %.1f dB after the wall filter\n", power_split(raw),
                power_split(filtered));
    const auto ms = [](auto x, auto y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
    std::printf("time: simulate %.0f ms, beamform+analytic %.0f ms (%zu frames), wall filter %.1f ms, "
                "estimators %.1f ms\n", ms(t0, t1), ms(t1, t2), n_frames, ms(t2, t3), ms(t3, t4));

    BModeParams bm;
    bm.dynamic_range_db = 60;
    write_color_flow_ppm((out / "color_flow.ppm").string(), log_compress(env_sum, bm), 60.0, best);
    std::ofstream csv(out / "profile_x0.csv");
    csv << "z_mm,v_true,v_loupas,power_db\n";
    const std::size_t ix0 = grid.nx() / 2;
    for (std::size_t iz = 0; iz < grid.nz(); ++iz)
        csv << grid.z[iz] * 1e3 << "," << v.axial_velocity(grid.x[ix0], grid.z[iz]) << ","
            << best.velocity.at(ix0, iz) << "," << best.power_db.at(ix0, iz) << "\n";
    std::cout << "wrote " << (out / "color_flow.ppm").string() << ", " << (out / "profile_x0.csv").string() << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: usbf simulate|run|gpu|demo|bmode|doppler|noise|sparrow|pa-twopoint|ablation|fixedpoint|export-vectors [--options]\n";
        return 2;
    }
    try {
        const std::string cmd = argv[1];
        const Args a = parse(argc, argv, 2);
        if (cmd == "simulate") return cmd_simulate(a);
        if (cmd == "run") return cmd_run(a);
        if (cmd == "gpu") return cmd_gpu(a);
        if (cmd == "demo") return cmd_demo(a);
        if (cmd == "bmode") return cmd_bmode(a);
        if (cmd == "doppler") return cmd_doppler(a);
        if (cmd == "fixedpoint") return cmd_fixedpoint(a);
        if (cmd == "noise") return cmd_noise(a);
        if (cmd == "sparrow") return cmd_sparrow(a);
        if (cmd == "pa-twopoint") return cmd_pa_twopoint(a);
        if (cmd == "ablation") return cmd_ablation(a);
        if (cmd == "export-vectors") return cmd_export_vectors(a);
        std::cerr << "unknown command: " << cmd << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
