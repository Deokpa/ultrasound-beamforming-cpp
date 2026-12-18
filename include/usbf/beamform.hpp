// Delay engine + pluggable channel combiners.
//
// Every method shares the same time-of-flight calculation, interpolation and receive apodization
// (DelayEngine). Only the way the delayed channel samples of one pixel are combined differs, which
// keeps the comparison fair and lets timings isolate the cost of the combining step.
#pragma once

#include "usbf/types.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace usbf {

enum class Apodization { Boxcar, Hann, Tukey50 };

// Delay-engine implementations, kept side by side so that every optimisation step can be tested
// and benchmarked against the previous ones in the same run (docs/benchmarks.md).
enum class Kernel {
    V0Reference, // per-sample time of flight (beamform_reference)
    V1Tables,    // transmit-delay tables, receive delay once per element, aperture-only loop
    V2Tiled,     // v1 + loop reordering over depth tiles: streaming reads of each RF channel
    V3Simd,      // v2 with an AVX2 inner loop (4 depths per instruction); falls back to V2 without AVX2
};

// true when the V3Simd kernel runs vectorised on this machine.
bool simd_available();

// OpenMP loop schedule of the optimised kernels (v1-v3); the v0 reference keeps dynamic,4.
// Work items are (column, depth tile) pairs, whose cost grows with depth (wider aperture) and
// shrinks near the array edges (clipped aperture). See docs/bench/scaling.md.
enum class Schedule { Static, Dynamic, Guided };

struct BeamformParams {
    double f_number = 1.5;           // receive f-number (Perrot et al. 2021); <= 0 means full aperture
    Apodization apod = Apodization::Hann;
    double c = 0.0;                  // beamforming speed of sound; 0 = use Acquisition::c
    Kernel kernel = Kernel::V3Simd;
    std::size_t tile_z = 64;         // V2: pixels per depth tile
    Schedule schedule = Schedule::Dynamic;
    int chunk = 4;                   // work items per OpenMP chunk (0 = implementation default)
};

// Delayed and transmit-compounded samples of one pixel, one entry per receive element.
struct PixelChannels {
    std::span<const float> s;  // delayed RF sample per element (summed over transmits)
    std::span<const float> w;  // receive apodization per element (0 = outside aperture)
    std::size_t n_active = 0;  // number of elements with w > 0
};

// Delayed channel data of consecutive depths in one image column (row-major [row][element]).
// Used by combiners that average over an axial kernel (e.g. SLSC).
struct ChannelTile {
    const float* s = nullptr;  // rows x n_elem delayed samples
    const float* w = nullptr;  // rows x n_elem apodization (0 = outside the aperture)
    const std::size_t* n_active = nullptr; // per row
    std::size_t n_elem = 0;
    std::size_t rows = 0;
};

// Delayed samples of one pixel *before* transmit compounding: row-major [transmit][element].
// Used by combiners that weigh the transmit/receive matrix as a whole (e.g. the joint coherence
// factor). The receive apodization does not depend on the transmit.
struct TransmitChannels {
    const float* s = nullptr;  // n_tx x n_elem delayed samples
    std::span<const float> w;  // receive apodization per element (0 = outside aperture)
    std::size_t n_tx = 0;
    std::size_t n_elem = 0;
    std::size_t n_active = 0;  // number of elements with w > 0
    std::size_t stride = 1;    // distance between consecutive entries: s[(m * n_elem + e) * stride]
    float at(std::size_t m, std::size_t e) const { return s[(m * n_elem + e) * stride]; }
};

class Combiner {
public:
    virtual ~Combiner() = default;
    virtual std::string name() const = 0;
    virtual float combine(const PixelChannels& px) const = 0;
    // Optional processing of the beamformed RF image (e.g. the band-pass of F-DMAS).
    virtual void postprocess(Image& /*rf*/, const Acquisition& /*acq*/, const Grid& /*grid*/) const {}
    // Axial kernel half-width in pixels. > 0: the beamformer calls combine_rows() with this many
    // extra rows of channel data above and below the rows to produce (clipped at the image edges).
    virtual std::size_t axial_halfwidth() const { return 0; }
    // Outputs for rows [first, first + count) of the tile. Default: combine() per row.
    virtual void combine_rows(const ChannelTile& t, std::size_t first, std::size_t count, float* out) const {
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t r = first + k;
            const std::span<const float> s(t.s + r * t.n_elem, t.n_elem), w(t.w + r * t.n_elem, t.n_elem);
            out[k] = t.n_active[r] ? combine(PixelChannels{s, w, t.n_active[r]}) : 0.0f;
        }
    }
    // true when the output is already a (non-negative) amplitude image rather than RF, e.g. a
    // coherence image: detection must not apply the Hilbert envelope.
    virtual bool output_is_amplitude() const { return false; }
    // true when combine() needs the quadrature (Hilbert-transformed) channel next to each channel,
    // e.g. to read the instantaneous phase. beamform() then runs on with_quadrature(acq), so in
    // PixelChannels element 2k is the in-phase sample of channel k and 2k+1 its quadrature.
    virtual bool needs_quadrature() const { return false; }
    // true when the combiner needs every transmit separately: beamform() then runs
    // beamform_per_transmit(), which calls combine_transmits() instead of combine().
    virtual bool needs_transmits() const { return false; }
    virtual float combine_transmits(const TransmitChannels& /*px*/) const { return 0.0f; }
};

// Copy of `acq` with 2N elements: element 2k = channel k, element 2k+1 = its Hilbert transform
// along time, at the same position. Delaying both with the same time of flight gives the delayed
// analytic signal I + jQ of every channel, so the unchanged delay engines can serve phase-based
// combiners. Costs twice the work of the plain acquisition.
Acquisition with_quadrature(const Acquisition& acq);

// Delay engine that keeps the transmits apart and calls comb.combine_transmits() per pixel with
// an n_tx x n_elem matrix (entries are defined where w > 0). beamform() and beamform_reference()
// use it for every combiner with needs_transmits(). p.kernel == V0Reference runs the scalar v0
// loop (per-sample time_of_flight); any other kernel uses transmit/receive delay tables over the
// aperture's element range, with the same interpolation.
Image beamform_per_transmit(const Acquisition& acq, const Grid& grid, const Combiner& comb,
                            const BeamformParams& p = {});

// Detection after beamforming: envelope of the RF, or the clipped amplitude for combiners whose
// output is not RF.
Image detect(const Image& beamformed, const Combiner& comb);

// Beamform `acq` on `grid` with one combiner. Returns the beamformed RF image (before envelope).
Image beamform(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p = {});

// The v0 scalar delay engine (per-sample time of flight), kept as the reference that the
// optimised beamform() is tested and benchmarked against.
Image beamform_reference(const Acquisition& acq, const Grid& grid, const Combiner& comb,
                         const BeamformParams& p = {});

// Factory: "das", "das_cf", "das_gcf", "das_jcf", "das_pcf", "das_scf", "das_snrd", "pdas", "pdas3", "dmas", "fdmas", "mv", "eigmv",
// "slsc" (see available_methods()).
std::unique_ptr<Combiner> make_combiner(const std::string& name);
std::vector<std::string> available_methods();

// Receive f-number from element directivity (Perrot et al. 2021, Ultrasonics 111:106309, eqs. 11-14):
// the acceptance half-angle a is where D(a) = cos(a) sinc(pi W/lambda sin a) falls to `threshold`
// (0.71, i.e. -3 dB), and f# = 1 / (2 tan a). Use the shortest wavelength in the band,
// lambda_min = c / (f0 + B/2). W/lambda = 1 gives f# ~ 1.2.
double directivity_f_number(double element_width, double lambda_min, double threshold = 0.71);

// Time of flight from the transmit to pixel (x, z) and back to element xe.
double time_of_flight(const Acquisition& acq, std::size_t tx, double x, double z, double xe, double c);

} // namespace usbf
