// Channel combiners. Equation numbers refer to Table 1 / Section 2.3 of Prakash et al. 2024.
#include "usbf/beamform.hpp"
#include "usbf/linalg.hpp"
#include "usbf/signal.hpp"

#include <algorithm>
#include <numeric>
#include <vector>

#include <cmath>
#include <stdexcept>

namespace usbf {
namespace {

inline float sgn(float v) { return static_cast<float>((v > 0.0f) - (v < 0.0f)); }

// Delay-and-sum (eq. 5) with receive apodization.
class Das final : public Combiner {
public:
    std::string name() const override { return "das"; }
    float combine(const PixelChannels& px) const override {
        float acc = 0.0f;
        for (std::size_t e = 0; e < px.s.size(); ++e) acc += px.w[e] * px.s[e];
        return acc;
    }
};

// DAS weighted by the coherence factor (eq. 15).
class DasCf final : public Combiner {
public:
    std::string name() const override { return "das_cf"; }
    float combine(const PixelChannels& px) const override {
        double sum = 0.0, energy = 0.0;
        for (std::size_t e = 0; e < px.s.size(); ++e) {
            if (px.w[e] <= 0.0f) continue;
            const double v = px.w[e] * px.s[e];
            sum += v;
            energy += v * v;
        }
        const double cf = energy > 0 ? (sum * sum) / (static_cast<double>(px.n_active) * energy) : 0.0;
        return static_cast<float>(sum * cf);
    }
};

// DAS weighted by the sign coherence factor (eq. 19), sensitivity p.
class DasScf final : public Combiner {
public:
    explicit DasScf(double p) : p_(p) {}
    std::string name() const override { return "das_scf"; }
    float combine(const PixelChannels& px) const override {
        double sum = 0.0, bsum = 0.0;
        for (std::size_t e = 0; e < px.s.size(); ++e) {
            if (px.w[e] <= 0.0f) continue;
            sum += px.w[e] * px.s[e];
            bsum += px.s[e] >= 0.0f ? 1.0 : -1.0;
        }
        const double m = bsum / static_cast<double>(px.n_active);
        const double scf = std::pow(std::abs(1.0 - std::sqrt(std::max(0.0, 1.0 - m * m))), p_);
        return static_cast<float>(sum * scf);
    }
private:
    double p_;
};

// p-th root DAS (eq. 7): compress each channel by the p-th root, sum, then restore with the p-th power.
class PDas final : public Combiner {
public:
    explicit PDas(double p) : p_(p) {}
    std::string name() const override { return p_ == 2.0 ? "pdas" : "pdas" + std::to_string(static_cast<int>(p_)); }
    float combine(const PixelChannels& px) const override {
        double acc = 0.0;
        for (std::size_t e = 0; e < px.s.size(); ++e) {
            if (px.w[e] <= 0.0f) continue;
            const double v = px.w[e] * px.s[e];
            acc += sgn(static_cast<float>(v)) * std::pow(std::abs(v), 1.0 / p_);
        }
        return static_cast<float>(sgn(static_cast<float>(acc)) * std::pow(std::abs(acc), p_));
    }
private:
    double p_;
};

// Delay-multiply-and-sum (eq. 8). sum_{i<j} s^_i s^_j with s^ = sign(s) sqrt|s|, computed in O(N) as
// ((sum s^)^2 - sum s^^2) / 2. With filtered=true the beamformed RF is band-passed around 2 f0 (F-DMAS,
// Matrone et al. 2015), which removes the DC/baseband term created by the multiplication.
class Dmas final : public Combiner {
public:
    explicit Dmas(bool filtered) : filtered_(filtered) {}
    std::string name() const override { return filtered_ ? "fdmas" : "dmas"; }
    float combine(const PixelChannels& px) const override {
        double sum = 0.0, sq = 0.0;
        for (std::size_t e = 0; e < px.s.size(); ++e) {
            if (px.w[e] <= 0.0f) continue;
            const double v = px.w[e] * px.s[e];
            const double r = sgn(static_cast<float>(v)) * std::sqrt(std::abs(v));
            sum += r;
            sq += r * r;
        }
        return static_cast<float>(0.5 * (sum * sum - sq));
    }
    void postprocess(Image& rf, const Acquisition& acq, const Grid& grid) const override {
        if (!filtered_) return;
        // Axial spatial frequency of the RF: 2 f0 / c two-way, f0 / c one-way (photoacoustic).
        const double k_rf = (acq.mode == Mode::Photoacoustic ? 1.0 : 2.0) * acq.f0 / acq.c;
        axial_bandpass(rf, grid.dz(), 2.0 * k_rf, k_rf);
    }
private:
    bool filtered_;
};

// Minimum variance (Capon) beamformer with spatial smoothing and diagonal loading (eq. 9;
// J.-F. Synnevag, A. Austeng, S. Holm, IEEE TUFFC 54(8) 1606-1613, 2007, doi:10.1109/TUFFC.2007.431),
// optionally projected onto the signal subspace (EIGMV, eq. 10; B. M. Asl, A. Mahloojifar,
// IEEE TUFFC 57(11) 2381-2390, 2010, doi:10.1109/TUFFC.2010.1706).
//
// The M active channels x (f-number aperture, not apodized: MV chooses its own weights) are split
// into K = M - L + 1 overlapping subarrays of length L. With R = (1/K) sum_l x_l x_l^T + eps I,
// eps = delta * tr(R) / L, the weights w = R^-1 a / (a^T R^-1 a), a = 1 (signals already
// delayed), minimise the output power with unit gain on the focus. Output = w^T mean_l(x_l).
// EIGMV keeps the eigenvectors of R with lambda >= gamma * lambda_max and uses w_s = E_s E_s^T w.
// No temporal (axial) averaging: the combiner sees one depth sample per pixel.
class MinimumVariance final : public Combiner {
public:
    MinimumVariance(bool eigenspace, double subarray_fraction, double loading, double gamma)
        : eig_(eigenspace), frac_(subarray_fraction), delta_(loading), gamma_(gamma) {}
    std::string name() const override { return eig_ ? "eigmv" : "mv"; }
    float combine(const PixelChannels& px) const override {
        thread_local std::vector<double> x, r, y, xbar, lam, ws;
        x.clear();
        for (std::size_t e = 0; e < px.s.size(); ++e)
            if (px.w[e] > 0.0f) x.push_back(px.s[e]);
        const std::size_t m = x.size();
        if (m < 4) {
            double acc = 0.0;
            for (double v : x) acc += v;
            return static_cast<float>(acc / std::max<std::size_t>(m, 1));
        }
        const std::size_t l = std::clamp<std::size_t>(static_cast<std::size_t>(std::lround(frac_ * m)), 2, m);
        const std::size_t k = m - l + 1;
        r.assign(l * l, 0.0);
        xbar.assign(l, 0.0);
        for (std::size_t s0 = 0; s0 < k; ++s0) {
            const double* xs = x.data() + s0;
            for (std::size_t i = 0; i < l; ++i) {
                xbar[i] += xs[i];
                for (std::size_t j = 0; j <= i; ++j) r[i * l + j] += xs[i] * xs[j];
            }
        }
        double tr = 0.0;
        for (std::size_t i = 0; i < l; ++i) {
            xbar[i] /= static_cast<double>(k);
            for (std::size_t j = 0; j <= i; ++j) r[j * l + i] = (r[i * l + j] /= static_cast<double>(k));
            tr += r[i * l + i];
        }
        if (!(tr > 0.0)) return 0.0f;
        const double eps = delta_ * tr / static_cast<double>(l);
        for (std::size_t i = 0; i < l; ++i) r[i * l + i] += eps;

        // w = R^-1 1 / (1^T R^-1 1)
        std::vector<double>& rc = ws; // Cholesky destroys its input: keep r for EIGMV
        rc = r;
        y.assign(l, 1.0);
        if (!la::cholesky_solve(rc, l, y)) return static_cast<float>(std::accumulate(xbar.begin(), xbar.end(), 0.0) / l);
        const double den = std::accumulate(y.begin(), y.end(), 0.0);
        for (double& v : y) v /= den;

        if (eig_) {
            la::symmetric_eigen(r, l, lam); // r <- eigenvectors (columns), lam descending
            std::vector<double>& proj = rc;
            proj.assign(l, 0.0);
            for (std::size_t c = 0; c < l && lam[c] >= gamma_ * lam[0]; ++c) {
                double dot = 0.0;
                for (std::size_t i = 0; i < l; ++i) dot += r[i * l + c] * y[i];
                for (std::size_t i = 0; i < l; ++i) proj[i] += dot * r[i * l + c];
            }
            y.swap(proj);
        }
        double out = 0.0;
        for (std::size_t i = 0; i < l; ++i) out += y[i] * xbar[i];
        return static_cast<float>(out);
    }
private:
    bool eig_;
    double frac_, delta_, gamma_;
};

} // namespace

std::unique_ptr<Combiner> make_combiner(const std::string& name) {
    if (name == "das") return std::make_unique<Das>();
    if (name == "das_cf") return std::make_unique<DasCf>();
    if (name == "das_scf") return std::make_unique<DasScf>(1.0);
    if (name == "pdas") return std::make_unique<PDas>(2.0);
    if (name == "pdas3") return std::make_unique<PDas>(3.0);
    if (name == "dmas") return std::make_unique<Dmas>(false);
    if (name == "fdmas") return std::make_unique<Dmas>(true);
    if (name == "mv") return std::make_unique<MinimumVariance>(false, 0.5, 0.01, 0.0);
    if (name == "eigmv") return std::make_unique<MinimumVariance>(true, 0.5, 0.01, 0.5);
    throw std::invalid_argument("unknown beamforming method: " + name);
}

std::vector<std::string> available_methods() {
    return {"das", "das_cf", "das_scf", "pdas", "pdas3", "dmas", "fdmas", "mv", "eigmv"};
}

} // namespace usbf
