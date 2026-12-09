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

// Pixel samples inside a disc / annulus centred at (xc, zc).
std::vector<double> sample_disc(const Image& img, const Grid& grid, double xc, double zc, double r);
std::vector<double> sample_annulus(const Image& img, const Grid& grid, double xc, double zc, double r_in, double r_out);

double mean(const std::vector<double>& v);
double stddev(const std::vector<double>& v);

// Contrast-to-noise ratio |mu_i - mu_o| / sqrt(var_i + var_o).
double cnr(const std::vector<double>& inside, const std::vector<double>& outside);
// Generalized CNR (Rodriguez-Molares et al. 2020): 1 - overlap of the two histograms.
double gcnr(const std::vector<double>& inside, const std::vector<double>& outside, int bins = 256);
// Signal-to-background ratio (Prakash et al. eq. 20): mean(signal) / std(background).
double sbr(const std::vector<double>& signal, const std::vector<double>& background);

} // namespace usbf
