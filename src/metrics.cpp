#include "usbf/metrics.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <numeric>

namespace usbf {

namespace {
std::size_t nearest(const std::vector<double>& axis, double v) {
    const auto it = std::lower_bound(axis.begin(), axis.end(), v);
    if (it == axis.begin()) return 0;
    if (it == axis.end()) return axis.size() - 1;
    const auto i = static_cast<std::size_t>(it - axis.begin());
    return (v - axis[i - 1] < axis[i] - v) ? i - 1 : i;
}
} // namespace

double profile_width(const std::vector<double>& v, std::size_t peak, double spacing, double level) {
    if (v.empty() || peak >= v.size()) return 0.0;
    const double thr = v[peak] * level;
    std::size_t l = peak, r = peak;
    while (l > 0 && v[l - 1] >= thr) --l;
    while (r + 1 < v.size() && v[r + 1] >= thr) ++r;
    if (l == 0 || r + 1 == v.size()) return 0.0; // the main lobe is not closed within the window
    const double left = static_cast<double>(l) - (v[l] - thr) / (v[l] - v[l - 1]);
    const double right = static_cast<double>(r) + (v[r] - thr) / (v[r] - v[r + 1]);
    return (right - left) * spacing;
}

double pair_dip(const std::vector<double>& v, const std::vector<double>& x, double s) {
    double left = 0.0, right = 0.0, valley = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < v.size() && i < x.size(); ++i) {
        const double ax = std::abs(x[i]);
        if (ax <= 0.25 * s) valley = std::min(valley, v[i]);
        else if (ax <= s) (x[i] < 0.0 ? left : right) = std::max(x[i] < 0.0 ? left : right, v[i]);
    }
    const double peak = std::min(left, right);
    if (!(peak > 0.0) || !std::isfinite(valley)) return 0.0;
    return std::max(0.0, 1.0 - valley / peak);
}

std::size_t count_peaks(const Image& env, const Grid& grid, double x0, double x1, double z0, double z1, double level) {
    std::vector<std::size_t> ix, iz;
    for (std::size_t i = 0; i < grid.nx(); ++i) if (grid.x[i] >= x0 && grid.x[i] <= x1) ix.push_back(i);
    for (std::size_t i = 0; i < grid.nz(); ++i) if (grid.z[i] >= z0 && grid.z[i] <= z1) iz.push_back(i);
    float top = 0.0f;
    for (auto i : ix) for (auto k : iz) top = std::max(top, env.at(i, k));
    if (!(top > 0.0f)) return 0;
    const auto thr = static_cast<float>(level * top);
    const auto nx = static_cast<std::ptrdiff_t>(env.nx), nz = static_cast<std::ptrdiff_t>(env.nz);
    std::size_t n = 0;
    for (auto i : ix)
        for (auto k : iz) {
            const float v = env.at(i, k);
            if (v <= thr) continue;
            bool is_max = true;
            for (std::ptrdiff_t di = -1; di <= 1 && is_max; ++di)
                for (std::ptrdiff_t dk = -1; dk <= 1; ++dk) {
                    const auto a = static_cast<std::ptrdiff_t>(i) + di, b = static_cast<std::ptrdiff_t>(k) + dk;
                    if ((di == 0 && dk == 0) || a < 0 || b < 0 || a >= nx || b >= nz) continue;
                    if (env.at(static_cast<std::size_t>(a), static_cast<std::size_t>(b)) > v) { is_max = false; break; }
                }
            n += is_max ? 1 : 0;
        }
    return n;
}

double lobe_dip(const std::vector<double>& v, std::size_t peak) {
    if (peak >= v.size() || !(v[peak] > 0.0)) return 0.0;
    std::size_t lo = peak, hi = peak;
    while (lo > 0 && v[lo - 1] >= 0.5 * v[peak]) --lo;
    while (hi + 1 < v.size() && v[hi + 1] >= 0.5 * v[peak]) ++hi;
    std::vector<double> lmax(v.begin() + static_cast<std::ptrdiff_t>(lo), v.begin() + static_cast<std::ptrdiff_t>(hi) + 1);
    std::vector<double> rmax = lmax;
    for (std::size_t i = 1; i < lmax.size(); ++i) lmax[i] = std::max(lmax[i], lmax[i - 1]);
    for (std::size_t i = rmax.size() - 1; i-- > 0;) rmax[i] = std::max(rmax[i], rmax[i + 1]);
    double dip = 0.0;
    for (std::size_t i = 0; i < lmax.size(); ++i) dip = std::max(dip, 1.0 - v[lo + i] / std::min(lmax[i], rmax[i]));
    return dip;
}

Resolution measure_psf(const Image& env, const Grid& grid, double x0, double z0, double search) {
    Resolution res;
    const std::size_t ix0 = nearest(grid.x, x0 - search), ix1 = nearest(grid.x, x0 + search);
    const std::size_t iz0 = nearest(grid.z, z0 - search), iz1 = nearest(grid.z, z0 + search);
    std::size_t bx = ix0, bz = iz0;
    float best = -1.0f;
    for (std::size_t ix = ix0; ix <= ix1; ++ix)
        for (std::size_t iz = iz0; iz <= iz1; ++iz)
            if (env.at(ix, iz) > best) { best = env.at(ix, iz); bx = ix; bz = iz; }
    if (best <= 0.0f) return res;
    res.peak_x = grid.x[bx];
    res.peak_z = grid.z[bz];

    std::vector<double> lat(env.nx), ax(env.nz);
    for (std::size_t ix = 0; ix < env.nx; ++ix) lat[ix] = env.at(ix, bz);
    for (std::size_t iz = 0; iz < env.nz; ++iz) ax[iz] = env.at(bx, iz);
    res.fwhm_lateral = profile_width(lat, bx, grid.dx(), 0.5);
    res.fwhm_axial = profile_width(ax, bz, grid.dz(), 0.5);
    res.valid = res.fwhm_lateral > 0 && res.fwhm_axial > 0;
    return res;
}

std::vector<double> sample_annulus(const Image& img, const Grid& grid, double xc, double zc, double r_in, double r_out) {
    std::vector<double> out;
    for (std::size_t ix = 0; ix < img.nx; ++ix) {
        const double dx = grid.x[ix] - xc;
        if (std::abs(dx) > r_out) continue;
        for (std::size_t iz = 0; iz < img.nz; ++iz) {
            const double r = std::hypot(dx, grid.z[iz] - zc);
            if (r >= r_in && r <= r_out) out.push_back(img.at(ix, iz));
        }
    }
    return out;
}

std::vector<double> sample_disc(const Image& img, const Grid& grid, double xc, double zc, double r) {
    return sample_annulus(img, grid, xc, zc, -1.0, r);
}

double mean(const std::vector<double>& v) {
    return v.empty() ? 0.0 : std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double stddev(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    const double m = mean(v);
    double acc = 0.0;
    for (double x : v) acc += (x - m) * (x - m);
    return std::sqrt(acc / static_cast<double>(v.size() - 1));
}

double cnr(const std::vector<double>& inside, const std::vector<double>& outside) {
    const double si = stddev(inside), so = stddev(outside);
    const double den = std::sqrt(si * si + so * so);
    return den > 0 ? std::abs(mean(inside) - mean(outside)) / den : 0.0;
}

double gcnr(const std::vector<double>& inside, const std::vector<double>& outside, int bins) {
    if (inside.empty() || outside.empty() || bins < 2) return 0.0;
    // gCNR is invariant to monotonic transforms, but a histogram with linear bins is not: for
    // non-negative amplitudes with a high dynamic range (e.g. JCF, ~100 dB) nearly every sample
    // lands in the lowest bin and the overlap is grossly overestimated. Non-negative data are
    // therefore binned in log amplitude (values below 1e-12 of the maximum share the lowest bin).
    const auto [a0, a1] = std::minmax_element(inside.begin(), inside.end());
    const auto [b0, b1] = std::minmax_element(outside.begin(), outside.end());
    const bool use_log = std::min(*a0, *b0) >= 0.0 && std::max(*a1, *b1) > 0.0;
    const double floor = use_log ? 1e-12 * std::max(*a1, *b1) : 0.0;
    auto tr = [&](double x) { return use_log ? std::log(std::max(x, floor)) : x; };
    const double lo = std::min(tr(*a0), tr(*b0)), hi = std::max(tr(*a1), tr(*b1));
    if (hi <= lo) return 0.0;
    std::vector<double> hi_h(static_cast<std::size_t>(bins)), ho_h(static_cast<std::size_t>(bins));
    auto fill = [&](const std::vector<double>& v, std::vector<double>& h) {
        for (double x : v) {
            auto b = static_cast<std::size_t>((tr(x) - lo) / (hi - lo) * bins);
            h[std::min(b, h.size() - 1)] += 1.0 / static_cast<double>(v.size());
        }
    };
    fill(inside, hi_h);
    fill(outside, ho_h);
    double overlap = 0.0;
    for (std::size_t i = 0; i < hi_h.size(); ++i) overlap += std::min(hi_h[i], ho_h[i]);
    return 1.0 - overlap;
}

double sbr(const std::vector<double>& signal, const std::vector<double>& background) {
    const double s = stddev(background);
    return s > 0 ? mean(signal) / s : 0.0;
}

} // namespace usbf
