// Image quality metrics: resolution (FWHM), contrast (CNR, gCNR) and detectability (SBR).
#pragma once

#include "usbf/types.hpp"

#include <vector>

namespace usbf {

struct Resolution {
    double peak_x = 0, peak_z = 0;     // location of the maximum near the target [m]
    double fwhm_lateral = 0;           // -6 dB width along x [m]
    double fwhm_axial = 0;             // -6 dB width along z [m]
    bool valid = false;
};

// FWHM of the point-spread function around (x0, z0); the peak is searched within +-search [m].
Resolution measure_psf(const Image& env, const Grid& grid, double x0, double z0, double search);

// Width of a 1-D profile at `level` (relative to its value at index `peak`), with linear interpolation.
double profile_width(const std::vector<double>& v, std::size_t peak, double spacing, double level);

// Two-point resolution (Prakash et al. 2024, Section 2.6). `profile` is a lateral profile sampled
// at positions `x` across two equal targets at x = -s/2 and +s/2. Returns the relative dip
// 1 - valley / min(left peak, right peak), where the peaks are the maxima over s/4 <= |x| <= s on
// each side and the valley the minimum over |x| <= s/4, so ripple away from the targets cannot
// pass for a resolved pair. A merged lobe gives 0. Sparrow's limit is the smallest s with a dip.
double pair_dip(const std::vector<double>& profile, const std::vector<double>& x, double s);

// Deepest dip inside the -6 dB main lobe around `peak` of a single-target profile: at each sample,
// 1 - v / min(max to its left, max to its right) within the lobe. 0 for a single-peaked lobe.
// Sparrow's criterion is only meaningful when this is ~0.
double lobe_dip(const std::vector<double>& profile, std::size_t peak);

// Number of local maxima (no 8-neighbour larger) above `level` times the largest pixel of the
// window x0 <= x <= x1, z0 <= z <= z1. Two equal targets imaged cleanly give 2 (or 1 when merged);
// more means that the image of the pair has broken up into several maxima, as real-valued MV does
// for targets whose echoes are not in phase (docs/validation.md, section 3.1).
std::size_t count_peaks(const Image& env, const Grid& grid, double x0, double x1, double z0, double z1, double level);

// Pixel samples inside a disc / annulus centred at (xc, zc).
std::vector<double> sample_disc(const Image& img, const Grid& grid, double xc, double zc, double r);
std::vector<double> sample_annulus(const Image& img, const Grid& grid, double xc, double zc, double r_in, double r_out);

double mean(const std::vector<double>& v);
double stddev(const std::vector<double>& v);

// Contrast-to-noise ratio |mu_i - mu_o| / sqrt(var_i + var_o).
double cnr(const std::vector<double>& inside, const std::vector<double>& outside);
// Generalized CNR (Rodriguez-Molares et al. 2020): 1 - overlap of the two histograms.
// Non-negative data (envelopes) are binned in log amplitude, see metrics.cpp.
double gcnr(const std::vector<double>& inside, const std::vector<double>& outside, int bins = 256);
// Signal-to-background ratio (Prakash et al. eq. 20): mean(signal) / std(background).
double sbr(const std::vector<double>& signal, const std::vector<double>& background);

} // namespace usbf
