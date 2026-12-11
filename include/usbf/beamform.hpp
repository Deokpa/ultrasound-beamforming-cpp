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
};

struct BeamformParams {
    double f_number = 1.5;           // receive f-number (Perrot et al. 2021); <= 0 means full aperture
    Apodization apod = Apodization::Hann;
    double c = 0.0;                  // beamforming speed of sound; 0 = use Acquisition::c
    Kernel kernel = Kernel::V2Tiled;
    std::size_t tile_z = 64;         // V2: pixels per depth tile
};

// Delayed and transmit-compounded samples of one pixel, one entry per receive element.
struct PixelChannels {
    std::span<const float> s;  // delayed RF sample per element (summed over transmits)
    std::span<const float> w;  // receive apodization per element (0 = outside aperture)
    std::size_t n_active = 0;  // number of elements with w > 0
};

class Combiner {
public:
    virtual ~Combiner() = default;
    virtual std::string name() const = 0;
    virtual float combine(const PixelChannels& px) const = 0;
    // Optional processing of the beamformed RF image (e.g. the band-pass of F-DMAS).
    virtual void postprocess(Image& /*rf*/, const Acquisition& /*acq*/, const Grid& /*grid*/) const {}
};

// Beamform `acq` on `grid` with one combiner. Returns the beamformed RF image (before envelope).
Image beamform(const Acquisition& acq, const Grid& grid, const Combiner& comb, const BeamformParams& p = {});

// The v0 scalar delay engine (per-sample time of flight), kept as the reference that the
// optimised beamform() is tested and benchmarked against.
Image beamform_reference(const Acquisition& acq, const Grid& grid, const Combiner& comb,
                         const BeamformParams& p = {});

// Factory: "das", "das_cf", "pdas", "pdas3", "dmas", "fdmas", "das_scf".
std::unique_ptr<Combiner> make_combiner(const std::string& name);
std::vector<std::string> available_methods();

// Time of flight from the transmit to pixel (x, z) and back to element xe.
double time_of_flight(const Acquisition& acq, std::size_t tx, double x, double z, double xe, double c);

} // namespace usbf
