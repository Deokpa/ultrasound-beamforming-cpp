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

#include <algorithm>
#include <string>
#include <vector>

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

void bm_beamform_sched(benchmark::State& st, const std::string& method, int threads, Kernel kernel,
                       Schedule schedule, int chunk) {
    const auto& w = workload();
    const auto comb = make_combiner(method);
    BeamformParams bp;
    bp.kernel = kernel;
    bp.schedule = schedule;
    bp.chunk = chunk;
    set_threads(threads);
    for (auto _ : st) {
        Image img = beamform(w.acq, w.grid, *comb, bp);
        benchmark::DoNotOptimize(img.data.data());
    }
    set_threads(max_threads());
    const double px = static_cast<double>(w.grid.nx() * w.grid.nz());
    st.counters["Mpix/s"] = benchmark::Counter(px * 1e-6, benchmark::Counter::kIsIterationInvariantRate);
    st.counters["threads"] = threads;
    st.counters["samples/px"] = static_cast<double>(w.acq.n_tx * w.acq.n_elem);
}

void bm_beamform(benchmark::State& st, const std::string& method, int threads, Kernel kernel) {
    bm_beamform_sched(st, method, threads, kernel, Schedule::Dynamic, 4);
}

// The v0 kernel on the same machine and run, so that every report carries its own baseline.
void bm_reference(benchmark::State& st, int threads) {
    const auto& w = workload();
    const auto comb = make_combiner("das");
    set_threads(threads);
    for (auto _ : st) {
        Image img = beamform_reference(w.acq, w.grid, *comb);
        benchmark::DoNotOptimize(img.data.data());
    }
    set_threads(max_threads());
    const double px = static_cast<double>(w.grid.nx() * w.grid.nz());
    st.counters["Mpix/s"] = benchmark::Counter(px * 1e-6, benchmark::Counter::kIsIterationInvariantRate);
    st.counters["threads"] = threads;
}

void bm_envelope(benchmark::State& st) {
    const auto& w = workload();
    const Image rf = beamform(w.acq, w.grid, *make_combiner("das"));  // default kernel
    for (auto _ : st) {
        Image env = envelope(rf);
        benchmark::DoNotOptimize(env.data.data());
    }
}

// Shared cloud VMs are noisy (other tenants): repeat and keep the minimum as well as the mean.
constexpr int kReps = 5;
double min_of(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }

void timed(benchmark::internal::Benchmark* b) {
    b->Unit(benchmark::kMillisecond)->UseRealTime()->MinTime(1.0)->Repetitions(kReps);
    b->ComputeStatistics("min", min_of)->ReportAggregatesOnly(true);
}

const int registered = [] {
    const int all = max_threads();
    for (const auto& m : available_methods())
        benchmark::RegisterBenchmark(("beamform/" + m).c_str(), bm_beamform, m, all, Kernel::V3Simd)
            ->Apply(timed);
    benchmark::RegisterBenchmark("beamform_1thread/das", bm_beamform, std::string("das"), 1, Kernel::V3Simd)
        ->Apply(timed);
    // Earlier optimisation steps, same run.
    benchmark::RegisterBenchmark("kernel_v2/das", bm_beamform, std::string("das"), all, Kernel::V2Tiled)
        ->Apply(timed);
    benchmark::RegisterBenchmark("kernel_v2_1thread/das", bm_beamform, std::string("das"), 1, Kernel::V2Tiled)
        ->Apply(timed);
    benchmark::RegisterBenchmark("kernel_v1/das", bm_beamform, std::string("das"), all, Kernel::V1Tables)
        ->Apply(timed);
    benchmark::RegisterBenchmark("kernel_v1_1thread/das", bm_beamform, std::string("das"), 1, Kernel::V1Tables)
        ->Apply(timed);
    benchmark::RegisterBenchmark("reference_v0/das", bm_reference, all)
        ->Apply(timed);
    benchmark::RegisterBenchmark("reference_v0_1thread/das", bm_reference, 1)
        ->Apply(timed);
    // v4: strong scaling 1..N threads (scripts/scaling_report.py turns these into
    // docs/bench/scaling.md). DAS v3 is bandwidth-heavy, v0 and MV are compute-heavy.
    for (int t = 1; t <= all; ++t) {
        const std::string sfx = "/threads:" + std::to_string(t);
        benchmark::RegisterBenchmark(("scaling/das_v3" + sfx).c_str(), bm_beamform, std::string("das"), t,
                                     Kernel::V3Simd)->Apply(timed);
        benchmark::RegisterBenchmark(("scaling/das_v0" + sfx).c_str(), bm_reference, t)->Apply(timed);
        for (const char* m : {"mv", "slsc"})
            benchmark::RegisterBenchmark(("scaling/" + std::string(m) + sfx).c_str(), bm_beamform, std::string(m),
                                         t, Kernel::V3Simd)->Apply(timed);
    }
    // v4: loop schedule at full thread count.
    struct Sched { const char* name; Schedule s; int chunk; };
    for (const Sched& sc : {Sched{"static", Schedule::Static, 0}, Sched{"static_1", Schedule::Static, 1},
                            Sched{"dynamic_1", Schedule::Dynamic, 1}, Sched{"dynamic_4", Schedule::Dynamic, 4},
                            Sched{"dynamic_64", Schedule::Dynamic, 64}, Sched{"guided", Schedule::Guided, 0}})
        for (const char* m : {"das", "mv"})
            benchmark::RegisterBenchmark(("schedule/" + std::string(sc.name) + "/" + m).c_str(), bm_beamform_sched,
                                         std::string(m), all, Kernel::V3Simd, sc.s, sc.chunk)->Apply(timed);
    benchmark::RegisterBenchmark("envelope", bm_envelope)->Unit(benchmark::kMillisecond)->UseRealTime();
    return 0;
}();

} // namespace

BENCHMARK_MAIN();
