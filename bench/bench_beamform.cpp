// Google Benchmark suite: the reference workload used to track every optimization step.
//
// Workload ("standard frame"): 128-element L7-4-like probe, 11 plane waves, point phantom,
// 128 x 1024 pixel grid (full aperture laterally, 5-40 mm axially). Every combiner shares the
// same delay engine, so the numbers isolate what each method costs on top of DAS.
#include "usbf/beamform.hpp"
#include "usbf/signal.hpp"
#include "usbf/simulate.hpp"

#include <benchmark/benchmark.h>

#ifdef USBF_HAS_OPENMP
#include <omp.h>
#endif

#include <string>

using namespace usbf;

namespace {

struct Workload {
    Acquisition acq;
    Grid grid;
    Workload() {
        SimParams p;
        p.angles_deg = {-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10};
        p.max_depth = 42e-3;
        std::vector<double> xs, zs;
        for (double z = 10e-3; z <= 40e-3 + 1e-9; z += 5e-3) { xs.push_back(0.0); zs.push_back(z); }
        acq = simulate(point_phantom(xs, zs), p);
        const double half = 0.5 * acq.aperture_length();
        grid = Grid::uniform(-half, half, 2 * half / 127, 5e-3, 40e-3, 35e-3 / 1023);
    }
};

const Workload& workload() {
    static const Workload w;
    return w;
}

int max_threads() {
#ifdef USBF_HAS_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_threads(int n) {
#ifdef USBF_HAS_OPENMP
    omp_set_num_threads(n);
#else
    (void)n;
#endif
}

void bm_beamform(benchmark::State& st, const std::string& method, int threads) {
    const auto& w = workload();
    const auto comb = make_combiner(method);
    set_threads(threads);
    for (auto _ : st) {
        Image img = beamform(w.acq, w.grid, *comb);
        benchmark::DoNotOptimize(img.data.data());
    }
    set_threads(max_threads());
    const double px = static_cast<double>(w.grid.nx() * w.grid.nz());
    st.counters["Mpix/s"] = benchmark::Counter(px * 1e-6, benchmark::Counter::kIsIterationInvariantRate);
    st.counters["threads"] = threads;
    st.counters["samples/px"] = static_cast<double>(w.acq.n_tx * w.acq.n_elem);
}

void bm_envelope(benchmark::State& st) {
    const auto& w = workload();
    const Image rf = beamform(w.acq, w.grid, *make_combiner("das"));
    for (auto _ : st) {
        Image env = envelope(rf);
        benchmark::DoNotOptimize(env.data.data());
    }
}

const int registered = [] {
    const int all = max_threads();
    for (const auto& m : available_methods())
        benchmark::RegisterBenchmark(("beamform/" + m).c_str(), bm_beamform, m, all)
            ->Unit(benchmark::kMillisecond)->UseRealTime()->MinTime(2.0);
    benchmark::RegisterBenchmark("beamform_1thread/das", bm_beamform, std::string("das"), 1)
        ->Unit(benchmark::kMillisecond)->UseRealTime()->MinTime(2.0);
    benchmark::RegisterBenchmark("envelope", bm_envelope)->Unit(benchmark::kMillisecond)->UseRealTime();
    return 0;
}();

} // namespace

BENCHMARK_MAIN();
