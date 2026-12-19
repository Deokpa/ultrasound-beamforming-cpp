// Channel combiners. Equation numbers refer to Table 1 / Section 2.3 of Prakash et al. 2024.
#include "usbf/beamform.hpp"
#include "usbf/linalg.hpp"
#include "usbf/signal.hpp"

#include <algorithm>
#include <complex>
#include <numeric>
#include <vector>

#include <cmath>
#include <numbers>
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

// DAS weighted by the generalized coherence factor (P.-C. Li and M.-L. Li, "Adaptive imaging using
// the generalized coherence factor," IEEE TUFFC 50(2), 128-141, 2003, doi:10.1109/TUFFC.2003.1182117).
// With the N active channels v_n = w_n s_n and their aperture DFT p(k) = sum_n v_n e^{-2 pi i k n / N},
//   GCF = sum_{|k| <= M0} |p(k)|^2 / sum_k |p(k)|^2 = sum_{|k| <= M0} |p(k)|^2 / (N sum_n v_n^2)   (Parseval)
// i.e. the share of the aperture energy at the lowest spatial frequencies. M0 = 0 is the coherence
// factor; M0 > 0 also keeps the slowly varying aperture patterns of speckle (diffuse scatterers) and
// darkens it less. Here v is real RF (the paper does not tie the GCF to RF or baseband data), so
// p(-k) = conj(p(k)) and only k = 0..M0 is evaluated.
class DasGcf final : public Combiner {
public:
    explicit DasGcf(int m0) : m0_(m0) {}
    std::string name() const override { return "das_gcf"; }
    float combine(const PixelChannels& px) const override {
        thread_local std::vector<double> v;
        v.clear();
        for (std::size_t e = 0; e < px.s.size(); ++e)
            if (px.w[e] > 0.0f) v.push_back(static_cast<double>(px.w[e]) * px.s[e]);
        const std::size_t n = v.size();
        double sum = 0.0, energy = 0.0;
        for (double x : v) { sum += x; energy += x * x; }
        if (n == 0 || !(energy > 0.0)) return 0.0f;
        double low = sum * sum;  // k = 0
        const auto kmax = std::min<std::size_t>(static_cast<std::size_t>(m0_), (n - 1) / 2);
        for (std::size_t k = 1; k <= kmax; ++k) {
            double re = 0.0, im = 0.0;
            const double w = -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
            for (std::size_t i = 0; i < n; ++i) {
                re += v[i] * std::cos(w * static_cast<double>(i));
                im += v[i] * std::sin(w * static_cast<double>(i));
            }
            low += 2.0 * (re * re + im * im);  // k and -k
        }
        const double gcf = std::min(1.0, low / (static_cast<double>(n) * energy));
        return static_cast<float>(sum * gcf);
    }
private:
    int m0_;
};

// DAS weighted by the phase coherence factor (J. Camacho, M. Parrilla, C. Fritsch, "Phase coherence
// imaging," IEEE TUFFC 56(5), 958-974, 2009, doi:10.1109/TUFFC.2009.1128). From the instantaneous
// phase phi_n = atan2(Q_n, I_n) of each delayed channel (I + jQ = analytic signal, see
// with_quadrature()) and the auxiliary phase phi_n^a = phi_n -+ pi (shifted by pi towards 0), which moves the
// +-pi wrap to 0:
//   s_f = min(std(phi), std(phi^a)),   PCF = max(0, 1 - gamma s_f / sigma_0),   sigma_0 = pi / sqrt(3)
// sigma_0 is the standard deviation of a phase uniform on (-pi, pi], i.e. of fully incoherent
// channels. gamma = 1. The pixel is PCF x DAS (DAS over the in-phase samples, apodized). The
// sign coherence factor below is the 1-bit version of the same idea. No moving-maximum/average
// smoothing of the factor is applied (as for CF and SCF here).
class DasPcf final : public Combiner {
public:
    explicit DasPcf(double gamma) : gamma_(gamma) {}
    std::string name() const override { return "das_pcf"; }
    bool needs_quadrature() const override { return true; }
    float combine(const PixelChannels& px) const override {
        double sum = 0.0, m1 = 0.0, m2 = 0.0, a1 = 0.0, a2 = 0.0;
        std::size_t n = 0;
        for (std::size_t e = 0; e + 1 < px.s.size(); e += 2) {
            if (px.w[e] <= 0.0f) continue;
            const double i = px.s[e], q = px.s[e + 1];
            sum += px.w[e] * i;
            const double phi = std::atan2(q, i);
            const double pha = phi >= 0.0 ? phi - std::numbers::pi : phi + std::numbers::pi;
            m1 += phi; m2 += phi * phi; a1 += pha; a2 += pha * pha;
            ++n;
        }
        if (n == 0) return 0.0f;
        const double nn = static_cast<double>(n);
        const double sd = std::sqrt(std::max(0.0, m2 / nn - (m1 / nn) * (m1 / nn)));
        const double sda = std::sqrt(std::max(0.0, a2 / nn - (a1 / nn) * (a1 / nn)));
        const double sigma0 = std::numbers::pi / std::sqrt(3.0);
        const double pcf = std::max(0.0, 1.0 - gamma_ * std::min(sd, sda) / sigma0);
        return static_cast<float>(sum * pcf);
    }
private:
    double gamma_;
};

// Joint coherence factor for plane-wave compounding (Khetan & Mertz, Ultrasonics 149:107573,
// 2025; arXiv:2404.12533, doi:10.48550/arXiv.2404.12533, eq. 4). With the delayed analytic
// samples s_mn (transmit m of M, active receive element n of N, apodization w_n included),
//   w_mn = |sum_m' s_m'n|^a |sum_n' s_mn'|^a / ((MN)^(a-1) sum_m'|s_m'n|^a sum_n'|s_mn'|^a)
//   B    = (1/MN) sum_mn w_mn s_mn,     output |B|
// The numerator is the coherent sum over transmits of column n times the coherent sum over
// elements of row m, so each sample is weighed by the coherence of both its transmit and its
// receive cross-section. a = 0 gives |DAS|/MN; for a = 2 the weight is exactly
// CF_transmit(n) x CF_receive(m) (Mallart & Fink CF along each direction). By the power-mean
// inequality every weight lies in [0, 1] for a >= 1. The paper's example uses a = 2.
class DasJcf final : public Combiner {
public:
    explicit DasJcf(double alpha) : alpha_(alpha) {}
    std::string name() const override { return "das_jcf"; }
    bool needs_quadrature() const override { return true; }
    bool needs_transmits() const override { return true; }
    bool output_is_amplitude() const override { return true; }
    // Already-compounded channels (one "transmit"): only the receive half of the weight is left.
    float combine(const PixelChannels& px) const override {
        return combine_transmits(TransmitChannels{px.s.data(), px.w, 1, px.s.size(), px.n_active});
    }
    float combine_transmits(const TransmitChannels& px) const override {
        const std::size_t M = px.n_tx;
        thread_local std::vector<std::size_t> act;
        thread_local std::vector<double> wa;
        act.clear();
        wa.clear();
        for (std::size_t e = 0; e + 1 < px.n_elem; e += 2)
            if (px.w[e] > 0.0f) { act.push_back(e); wa.push_back(px.w[e]); }
        const std::size_t N = act.size();
        if (M == 0 || N == 0) return 0.0f;
        // Pass 1: coherent and incoherent sums of every transmit row and element column.
        thread_local std::vector<double> row_re, row_im, rowa, col_re, col_im, cola;
        row_re.assign(M, 0.0); row_im.assign(M, 0.0); rowa.assign(M, 0.0);
        col_re.assign(N, 0.0); col_im.assign(N, 0.0); cola.assign(N, 0.0);
        for (std::size_t m = 0; m < M; ++m) {
            double sre = 0.0, sim = 0.0, sa = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                const std::size_t e = act[k];
                const double re = wa[k] * static_cast<double>(px.at(m, e)), im = wa[k] * static_cast<double>(px.at(m, e + 1));
                sre += re; sim += im;
                col_re[k] += re; col_im[k] += im;
                const double pa = power(re * re + im * im);
                sa += pa;
                cola[k] += pa;
            }
            row_re[m] = sre; row_im[m] = sim; rowa[m] = sa;
        }
        // w_mn = a_m b_n / (MN)^(a-1): the weight factorises into a transmit-row and an
        // element-column term. A row or column with no signal gets weight 0.
        for (std::size_t m = 0; m < M; ++m)
            rowa[m] = rowa[m] > 0.0 ? power(row_re[m] * row_re[m] + row_im[m] * row_im[m]) / rowa[m] : 0.0;
        for (std::size_t k = 0; k < N; ++k)
            cola[k] = cola[k] > 0.0 ? wa[k] * power(col_re[k] * col_re[k] + col_im[k] * col_im[k]) / cola[k] : 0.0;
        // Pass 2: sum_m a_m sum_n b_n v_mn (w_n folded into b_n above).
        double bre = 0.0, bim = 0.0;
        for (std::size_t m = 0; m < M; ++m) {
            if (rowa[m] == 0.0) continue;
            double are = 0.0, aim = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                const std::size_t e = act[k];
                are += cola[k] * static_cast<double>(px.at(m, e));
                aim += cola[k] * static_cast<double>(px.at(m, e + 1));
            }
            bre += rowa[m] * are;
            bim += rowa[m] * aim;
        }
        const double scale = std::pow(static_cast<double>(M * N), alpha_ - 1.0) * static_cast<double>(M * N);
        return static_cast<float>(std::hypot(bre, bim) / scale);
    }
private:
    // |z|^alpha from |z|^2; alpha = 2 (the default) skips pow().
    double power(double norm2) const { return alpha_ == 2.0 ? norm2 : std::pow(norm2, 0.5 * alpha_); }
    double alpha_;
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

// DAS weighted by the SNR-dependent coherence factor (Prakash et al. eq. 17; Wang & Li 2014,
// doi:10.1109/TUFFC.2014.3051). With N active channels v_i = w_i s_i,
//   CF     = |sum v|^2 / (N sum v^2)                       (coherent / incoherent energy)
//   Ps/Pn  = CF / (1 - CF)                                  (DC of the aperture spectrum vs the rest)
//   eta    = (N-1)/(2N) [1 - tanh(alpha (Ps/Pn - beta))] + 1/N        in [1/N, 1]
//   W      = CF / (CF + eta (1 - CF))
// Low SNR: eta -> 1 and W -> CF (noise suppressed as by CF). High SNR: eta -> 1/N, so W is close
// to 1 and the speckle is not darkened as with plain CF. alpha = pi, beta = 0.5 follow Zimbico et
// al. 2018 (plane-wave ultrasound, doi:10.1186/s12938-018-0541-1).
class DasSnrd final : public Combiner {
public:
    DasSnrd(double alpha, double beta) : alpha_(alpha), beta_(beta) {}
    std::string name() const override { return "das_snrd"; }
    float combine(const PixelChannels& px) const override {
        double sum = 0.0, energy = 0.0;
        for (std::size_t e = 0; e < px.s.size(); ++e) {
            if (px.w[e] <= 0.0f) continue;
            const double v = px.w[e] * px.s[e];
            sum += v;
            energy += v * v;
        }
        return static_cast<float>(sum * weight(sum, energy, static_cast<double>(px.n_active)));
    }
    double weight(double sum, double energy, double n) const {
        if (energy <= 0.0 || n < 1.0) return 0.0;
        const double cf = std::min(1.0, (sum * sum) / (n * energy));
        if (cf >= 1.0) return 1.0;
        const double snr = cf / (1.0 - cf);
        const double eta = (n - 1.0) / (2.0 * n) * (1.0 - std::tanh(alpha_ * (snr - beta_))) + 1.0 / n;
        return cf / (cf + eta * (1.0 - cf));
    }
private:
    double alpha_, beta_;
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
//
// GSC (eq. 12; L. J. Griffiths, C. W. Jim, "An alternative approach to linearly constrained
// adaptive beamforming," IEEE Trans. Antennas Propag. 30(1) 27-34, 1982,
// doi:10.1109/TAP.1982.1142739) splits the same constrained problem into a fixed and an adaptive
// path: w = w_q - B w_a, with the quiescent weights w_q = a / L (plain DAS of the subarray), a
// blocking matrix B whose columns are orthogonal to a (B^T a = 0, here first differences
// e_i - e_(i+1), so the focus signal cannot leak into the adaptive path), and the unconstrained
// Wiener solution w_a = (B^T R B)^-1 B^T R w_q, which cancels whatever of the DAS output the
// blocked channels can predict. For the same R this is algebraically the MV solution (any full-rank
// B spanning the null space of a gives the same w); computing it this way checks the MV code
// independently and is the form used for adaptive (LMS) and FPGA implementations.
class MinimumVariance final : public Combiner {
public:
    MinimumVariance(bool eigenspace, double subarray_fraction, double loading, double gamma, bool gsc = false)
        : eig_(eigenspace), gsc_(gsc), frac_(subarray_fraction), delta_(loading), gamma_(gamma) {}
    std::string name() const override { return gsc_ ? "gsc" : eig_ ? "eigmv" : "mv"; }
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

        if (gsc_) {
            // Fixed path w_q = 1/L; adaptive path through B (L x L-1), B[i][c] = d(i,c) - d(i,c+1).
            thread_local std::vector<double> rq, rb, wa;
            const std::size_t n = l - 1;
            rq.assign(l, 0.0);  // R w_q
            for (std::size_t i = 0; i < l; ++i)
                for (std::size_t j = 0; j < l; ++j) rq[i] += r[i * l + j] / static_cast<double>(l);
            rb.assign(n * n, 0.0);  // B^T R B
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    rb[i * n + j] = r[i * l + j] - r[i * l + j + 1] - r[(i + 1) * l + j] + r[(i + 1) * l + j + 1];
            wa.resize(n);  // B^T R w_q
            for (std::size_t i = 0; i < n; ++i) wa[i] = rq[i] - rq[i + 1];
            if (!la::cholesky_solve(rb, n, wa)) return static_cast<float>(std::accumulate(xbar.begin(), xbar.end(), 0.0) / l);
            // w = w_q - B w_a, (B w_a)[i] = wa[i] - wa[i-1]
            double out = 0.0;
            for (std::size_t i = 0; i < l; ++i) {
                const double bw = (i < n ? wa[i] : 0.0) - (i > 0 ? wa[i - 1] : 0.0);
                out += (1.0 / static_cast<double>(l) - bw) * xbar[i];
            }
            return static_cast<float>(out);
        }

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
    bool eig_, gsc_;
    double frac_, delta_, gamma_;
};

// Minimum variance on the delayed analytic signal ("mv_iq"). Capon's beamformer is a narrowband
// method with complex weights (I. K. Holfort, F. Gran, J. A. Jensen, IEEE TUFFC 56(2) 314-325,
// 2009, doi:10.1109/TUFFC.2009.1040, apply it per frequency subband for that reason). On real RF
// samples ("mv") the covariance of one depth sample depends on the instantaneous phase of each
// echo, so two nearby targets whose echoes are not in phase give an image that breaks up into
// several maxima (docs/validation.md section 3.1). Here x is the analytic signal of each active
// channel (Hilbert transform per raw channel, then the same delays), R = (1/K) sum_l x_l x_l^H
// + eps I, w = R^-1 a / (a^H R^-1 a) with a = 1, and the output is |w^H mean_l(x_l)|, an envelope.
// The Hermitian system (A + iB)(u + iv) = a is solved as the real symmetric positive definite
// system [A -B; B A][u; v] = [a; 0] with the existing Cholesky solver.
//
// "mv_iq_ta" adds temporal averaging: R is also averaged over 2K+1 depth samples around the pixel
// (K = 8 rows, about one wavelength in total on the README grid), as in J.-F. Synnevag, A. Austeng,
// S. Holm, "Benefits of minimum-variance beamforming in medical ultrasound imaging", IEEE TUFFC
// 56(9) 1868-1879, 2009, doi:10.1109/TUFFC.2009.1263 (written out as eq. 13 of M. Mozaffarzadeh
// et al., J. Biomed. Opt. 23(2) 026002, 2018, doi:10.1117/1.JBO.23.2.026002). With one sample per pixel the covariance of speckle is too noisy and
// the weights change from pixel to pixel; averaging over about a pulse length steadies them.
// The output still uses x̄ of the pixel's own depth only.
class MinimumVarianceIq final : public Combiner {
public:
    // halfwidth > 0: temporal (axial) averaging of R over 2*halfwidth + 1 depth rows ("mv_iq_ta").
    MinimumVarianceIq(double subarray_fraction, double loading, std::size_t halfwidth = 0)
        : frac_(subarray_fraction), delta_(loading), h_(halfwidth) {}
    std::string name() const override { return h_ ? "mv_iq_ta" : "mv_iq"; }
    bool needs_quadrature() const override { return true; }
    bool output_is_amplitude() const override { return true; }
    std::size_t axial_halfwidth() const override { return h_; }
    float combine(const PixelChannels& px) const override {
        const std::size_t na = px.n_active;
        const ChannelTile t{px.s.data(), px.w.data(), &na, px.s.size(), 1};
        Window win;
        return pixel(t, 0, 0, 1, win);
    }
    void combine_rows(const ChannelTile& t, std::size_t first, std::size_t count, float* out) const override {
        Window win; // running sum of R over the axial window, carried from one row to the next
        for (std::size_t k = 0; k < count; ++k) {
            const std::size_t row = first + k;
            const std::size_t r0 = row >= h_ ? row - h_ : 0, r1 = std::min(t.rows, row + h_ + 1);
            out[k] = t.n_active[row] ? pixel(t, row, r0, r1, win) : 0.0f;
        }
    }
private:
    // Sum over rows [r0, r1) and subarrays of x_i conj(x_j) = A + iB (lower triangles), for the
    // channel set idx. Consecutive rows with the same channel set update it by adding the row
    // entering the window and subtracting the one leaving it, so the cost per pixel does not grow
    // with the window length.
    struct Window {
        std::vector<std::size_t> idx;
        std::size_t r0 = 0, r1 = 0, l = 0;
        std::vector<double> a, b;
    };
    void add_row(const ChannelTile& t, std::size_t r, Window& win, double sign) const {
        thread_local std::vector<double> xr, xi;
        const std::size_t m = win.idx.size(), l = win.l, k = m - l + 1;
        const float* sr = t.s + r * t.n_elem;
        xr.resize(m);
        xi.resize(m);
        for (std::size_t i = 0; i < m; ++i) { xr[i] = sr[win.idx[i]]; xi[i] = sr[win.idx[i] + 1]; }
        for (std::size_t s0 = 0; s0 < k; ++s0) {
            const double* pr = xr.data() + s0;
            const double* pi = xi.data() + s0;
            for (std::size_t i = 0; i < l; ++i) {
                for (std::size_t j = 0; j < i; ++j) {
                    win.a[i * l + j] += sign * (pr[i] * pr[j] + pi[i] * pi[j]);
                    win.b[i * l + j] += sign * (pi[i] * pr[j] - pr[i] * pi[j]);
                }
                win.a[i * l + i] += sign * (pr[i] * pr[i] + pi[i] * pi[i]);
            }
        }
    }
    // Output of row `row`, with R averaged over rows [r0, r1) and over the subarrays. The channels
    // are the ones active at `row` (its f-number aperture); x̄ is taken from `row` only.
    float pixel(const ChannelTile& t, std::size_t row, std::size_t r0, std::size_t r1, Window& win) const {
        thread_local std::vector<std::size_t> idx;
        thread_local std::vector<double> br, bi, sys, y;
        const std::size_t ne = t.n_elem;
        idx.clear();
        for (std::size_t e = 0; e + 1 < ne; e += 2)
            if (t.w[row * ne + e] > 0.0f) idx.push_back(e);
        const std::size_t m = idx.size();
        const float* srow = t.s + row * ne;
        if (m < 4) {
            win.idx.clear();
            double sr = 0.0, si = 0.0;
            for (auto e : idx) { sr += srow[e]; si += srow[e + 1]; }
            return static_cast<float>(std::hypot(sr, si) / static_cast<double>(std::max<std::size_t>(m, 1)));
        }
        const std::size_t l = std::clamp<std::size_t>(static_cast<std::size_t>(std::lround(frac_ * m)), 2, m);
        const std::size_t k = m - l + 1;
        // Update the running sum only when that touches fewer rows than a fresh sum (always for
        // a window of one row, i.e. mv_iq without temporal averaging).
        const bool slide = win.idx == idx && win.r0 <= r0 && win.r1 <= r1 && r0 <= win.r1 &&
                           (r0 - win.r0) + (r1 - win.r1) < r1 - r0;
        if (slide) {
            for (std::size_t r = win.r0; r < r0; ++r) add_row(t, r, win, -1.0);
            for (std::size_t r = win.r1; r < r1; ++r) add_row(t, r, win, +1.0);
        } else {
            win.idx = idx;
            win.l = l;
            win.a.assign(l * l, 0.0);
            win.b.assign(l * l, 0.0);
            for (std::size_t r = r0; r < r1; ++r) add_row(t, r, win, +1.0);
        }
        win.r0 = r0;
        win.r1 = r1;
        br.assign(l, 0.0);
        bi.assign(l, 0.0);
        for (std::size_t s0 = 0; s0 < k; ++s0)
            for (std::size_t i = 0; i < l; ++i) { br[i] += srow[idx[s0 + i]]; bi[i] += srow[idx[s0 + i] + 1]; }
        const double kk = static_cast<double>(k), nn = kk * static_cast<double>(r1 - r0);
        double tr = 0.0;
        for (std::size_t i = 0; i < l; ++i) {
            br[i] /= kk;
            bi[i] /= kk;
            tr += win.a[i * l + i] / nn;
        }
        if (!(tr > 0.0)) return 0.0f;
        const double eps = delta_ * tr / static_cast<double>(l);
        // The Hermitian system (A + iB)(u + iv) = a as the real SPD system [A -B; B A][u; v] = [a; 0].
        const std::size_t n2 = 2 * l;
        sys.assign(n2 * n2, 0.0);
        for (std::size_t i = 0; i < l; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                const double av = win.a[i * l + j] / nn + (i == j ? eps : 0.0);
                const double bv = win.b[i * l + j] / nn; // B_ij; B_ji = -B_ij, B_ii = 0
                sys[i * n2 + j] = sys[j * n2 + i] = av;
                sys[(l + i) * n2 + (l + j)] = sys[(l + j) * n2 + (l + i)] = av;
                sys[(l + i) * n2 + j] = sys[j * n2 + (l + i)] = bv;  // M[l+i][j] = B_ij
                sys[(l + j) * n2 + i] = sys[i * n2 + (l + j)] = -bv; // M[l+j][i] = B_ji
            }
        y.assign(n2, 0.0);
        std::fill(y.begin(), y.begin() + static_cast<std::ptrdiff_t>(l), 1.0);
        if (!la::cholesky_solve(sys, n2, y)) {
            double sr = 0.0, si = 0.0;
            for (std::size_t i = 0; i < l; ++i) { sr += br[i]; si += bi[i]; }
            return static_cast<float>(std::hypot(sr, si) / static_cast<double>(l));
        }
        // a^H R^-1 a = sum u (real); w^H x̄ = sum (u - iv)(x̄r + i x̄i) / den.
        double den = 0.0, outr = 0.0, outi = 0.0;
        for (std::size_t i = 0; i < l; ++i) {
            const double u = y[i], v = y[l + i];
            den += u;
            outr += u * br[i] + v * bi[i];
            outi += u * bi[i] - v * br[i];
        }
        if (!(den > 0.0)) return 0.0f;
        return static_cast<float>(std::hypot(outr, outi) / den);
    }
    double frac_, delta_;
    std::size_t h_;
};

// Short-lag spatial coherence (Prakash et al. eq. 11; M. A. Lediju, G. E. Trahey, B. C. Byram,
// J. J. Dahl, IEEE TUFFC 58(7) 1377-1388, 2011, doi:10.1109/TUFFC.2011.1957).
//
//   R(m) = 1/(N-m) sum_i  sum_k s_i(k) s_{i+m}(k) / sqrt( sum_k s_i(k)^2  sum_k s_{i+m}(k)^2 )
//   SLSC = sum_{m=1..M} R(m),  M = round(Q N)
//
// over the N active (unapodized) channels and an axial kernel of 2h+1 depths. The output is a
// coherence value, not RF: speckle and tissue are partially coherent, anechoic regions and noise
// are not, independently of the echo amplitude.
class Slsc final : public Combiner {
public:
    Slsc(double q, std::size_t halfwidth) : q_(q), h_(halfwidth) {}
    std::string name() const override { return "slsc"; }
    std::size_t axial_halfwidth() const override { return h_; }
    bool output_is_amplitude() const override { return true; }
    float combine(const PixelChannels& px) const override {
        // One depth only (used by the per-pixel kernels): kernel of a single sample.
        const std::size_t n_active = px.n_active;
        std::vector<std::size_t> na{n_active};
        std::vector<float> s(px.s.begin(), px.s.end()), w(px.w.begin(), px.w.end());
        float out = 0.0f;
        const ChannelTile t{s.data(), w.data(), na.data(), s.size(), 1};
        rows(t, 0, 1, &out, 0);
        return out;
    }
    void combine_rows(const ChannelTile& t, std::size_t first, std::size_t count, float* out) const override {
        rows(t, first, count, out, h_);
    }
private:
    void rows(const ChannelTile& t, std::size_t first, std::size_t count, float* out, std::size_t h) const {
        const std::size_t ne = t.n_elem;
        // Prefix sums along depth of s_i^2 and of s_i s_{i+m}: kernel sums in O(1) per row.
        thread_local std::vector<double> e2, pm;
        e2.assign((t.rows + 1) * ne, 0.0);
        for (std::size_t r = 0; r < t.rows; ++r)
            for (std::size_t i = 0; i < ne; ++i) {
                const double v = t.s[r * ne + i];
                e2[(r + 1) * ne + i] = e2[r * ne + i] + v * v;
            }
        // Active range of each output row and the largest lag needed.
        std::size_t m_max = 0;
        thread_local std::vector<std::size_t> lo, hi;
        lo.assign(count, 0);
        hi.assign(count, 0);
        for (std::size_t k = 0; k < count; ++k) {
            const float* w = t.w + (first + k) * ne;
            std::size_t a = 0;
            while (a < ne && w[a] <= 0.0f) ++a;
            std::size_t b = ne;
            while (b > a && w[b - 1] <= 0.0f) --b;
            lo[k] = a;
            hi[k] = b;
            const std::size_t n = b - a;
            m_max = std::max(m_max, std::min(n > 1 ? n - 1 : 0, lag(n)));
            out[k] = 0.0f;
        }
        pm.assign((t.rows + 1) * ne, 0.0);
        for (std::size_t m = 1; m <= m_max; ++m) {
            for (std::size_t r = 0; r < t.rows; ++r)
                for (std::size_t i = 0; i + m < ne; ++i)
                    pm[(r + 1) * ne + i] = pm[r * ne + i] +
                                           static_cast<double>(t.s[r * ne + i]) * t.s[r * ne + i + m];
            for (std::size_t k = 0; k < count; ++k) {
                const std::size_t n = hi[k] - lo[k];
                if (n < 2 || m > std::min(n - 1, lag(n))) continue;
                const std::size_t row = first + k;
                const std::size_t r0 = row >= h ? row - h : 0, r1 = std::min(t.rows, row + h + 1);
                double rm = 0.0;
                std::size_t pairs = 0;
                for (std::size_t i = lo[k]; i + m < hi[k]; ++i) {
                    const double num = pm[r1 * ne + i] - pm[r0 * ne + i];
                    const double d1 = e2[r1 * ne + i] - e2[r0 * ne + i];
                    const double d2 = e2[r1 * ne + i + m] - e2[r0 * ne + i + m];
                    if (d1 > 0.0 && d2 > 0.0) rm += num / std::sqrt(d1 * d2);
                    ++pairs;
                }
                if (pairs) out[k] += static_cast<float>(rm / static_cast<double>(pairs));
            }
        }
        for (std::size_t k = 0; k < count; ++k) out[k] = std::max(out[k], 0.0f);
    }
    std::size_t lag(std::size_t n) const {
        return std::max<std::size_t>(1, static_cast<std::size_t>(std::lround(q_ * static_cast<double>(n))));
    }
    double q_;
    std::size_t h_;
};

} // namespace

Image detect(const Image& beamformed, const Combiner& comb) {
    if (!comb.output_is_amplitude()) return envelope(beamformed);
    Image out = beamformed;
    for (auto& v : out.data) v = std::max(v, 0.0f);
    return out;
}

std::unique_ptr<Combiner> make_combiner(const std::string& name) {
    if (name == "das") return std::make_unique<Das>();
    if (name == "das_cf") return std::make_unique<DasCf>();
    if (name == "das_gcf") return std::make_unique<DasGcf>(1);
    if (name == "das_jcf") return std::make_unique<DasJcf>(2.0);
    if (name == "das_pcf") return std::make_unique<DasPcf>(1.0);
    if (name == "das_scf") return std::make_unique<DasScf>(1.0);
    if (name == "das_snrd") return std::make_unique<DasSnrd>(std::numbers::pi, 0.5);
    if (name == "pdas") return std::make_unique<PDas>(2.0);
    if (name == "pdas3") return std::make_unique<PDas>(3.0);
    if (name == "dmas") return std::make_unique<Dmas>(false);
    if (name == "fdmas") return std::make_unique<Dmas>(true);
    if (name == "slsc") return std::make_unique<Slsc>(0.2, 8);
    if (name == "mv") return std::make_unique<MinimumVariance>(false, 0.5, 0.01, 0.0);
    if (name == "eigmv") return std::make_unique<MinimumVariance>(true, 0.5, 0.01, 0.5);
    if (name == "gsc") return std::make_unique<MinimumVariance>(false, 0.5, 0.01, 0.0, true);
    if (name == "mv_iq") return std::make_unique<MinimumVarianceIq>(0.5, 0.01);
    if (name == "mv_iq_ta") return std::make_unique<MinimumVarianceIq>(0.5, 0.01, 8);
    throw std::invalid_argument("unknown beamforming method: " + name);
}

std::vector<std::string> available_methods() {
    return {"das", "das_cf", "das_gcf", "das_jcf", "das_pcf", "das_scf", "das_snrd", "pdas", "pdas3", "dmas", "fdmas", "mv", "mv_iq", "mv_iq_ta", "eigmv", "gsc", "slsc"};
}

} // namespace usbf
