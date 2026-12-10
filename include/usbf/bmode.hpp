// B-mode display chain: TGC -> envelope -> log compression (gain, dynamic range) -> 8-bit gray
// levels -> scan conversion to display pixels.
//
// Typical order in a scanner (and here):
//   beamformed RF --TGC--> envelope (Hilbert) --20 log10--> + gain, clip to [-DR, 0] dB
//   --map--> 0..255 --scan conversion--> display raster
#pragma once

#include "usbf/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace usbf {

// Time-gain compensation: gain [dB] as a function of depth.
struct Tgc {
    // Automatic compensation of frequency-dependent attenuation: alpha [dB/(cm MHz)] * f0 * path.
    double alpha_db_cm_mhz = 0.0;
    // User curve (depth [m], extra gain [dB]) pairs, linearly interpolated, held at the ends.
    std::vector<std::pair<double, double>> curve;

    // Total gain [dB] at depth z. `two_way` = pulse-echo (path 2z) or photoacoustic (path z).
    double gain_db(double z, double f0, bool two_way) const;
};

// Apply the TGC to a beamformed RF (or envelope) image in place.
void apply_tgc(Image& img, const Grid& grid, const Tgc& tgc, double f0, bool two_way);

struct BModeParams {
    double dynamic_range_db = 60.0;
    double gain_db = 0.0;       // added after normalisation; positive brightens
    bool normalize = true;      // reference = image maximum (else reference = 1.0)
};

// Envelope image -> log-compressed image in dB, in [-dynamic_range_db, 0] after gain.
Image log_compress(const Image& env, const BModeParams& p);

// dB image in [-DR, 0] -> 8-bit gray levels, column-major like Image.
std::vector<std::uint8_t> to_gray8(const Image& db, double dynamic_range_db);

// A raster of display pixels (row-major: data[row * width + col]).
struct DisplayImage {
    std::size_t width = 0, height = 0;
    double pixel_size = 0.0;  // [m], square pixels
    double x0 = 0.0, z0 = 0.0; // position of pixel (0, 0) [m]
    std::vector<std::uint8_t> data;
};

// Scan conversion: from the beamforming grid to square display pixels. Linear arrays only need a
// resampling to isotropic pixels; phased/convex arrays would implement a polar-to-Cartesian map
// through the same interface.
class ScanConverter {
public:
    virtual ~ScanConverter() = default;
    virtual DisplayImage convert(const std::vector<std::uint8_t>& gray, const Grid& grid) const = 0;
};

// Bilinear resampling of a rectilinear grid to square pixels of `pixel_size`.
class LinearScanConverter final : public ScanConverter {
public:
    explicit LinearScanConverter(double pixel_size) : pixel_size_(pixel_size) {}
    DisplayImage convert(const std::vector<std::uint8_t>& gray, const Grid& grid) const override;
private:
    double pixel_size_;
};

// Binary PGM (P5) writer for quick inspection without any image library.
void write_pgm(const std::string& path, const DisplayImage& img);

} // namespace usbf
