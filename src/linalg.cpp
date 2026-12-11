#include "usbf/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace usbf::la {

bool cholesky_solve(std::vector<double>& a, std::size_t n, std::vector<double>& b) {
    // A = L L^T, L stored in the lower triangle.
    for (std::size_t j = 0; j < n; ++j) {
        double d = a[j * n + j];
        for (std::size_t k = 0; k < j; ++k) d -= a[j * n + k] * a[j * n + k];
        if (!(d > 0.0)) return false;
        const double ljj = std::sqrt(d);
        a[j * n + j] = ljj;
        for (std::size_t i = j + 1; i < n; ++i) {
            double v = a[i * n + j];
            for (std::size_t k = 0; k < j; ++k) v -= a[i * n + k] * a[j * n + k];
            a[i * n + j] = v / ljj;
        }
    }
    for (std::size_t i = 0; i < n; ++i) { // L y = b
        double v = b[i];
        for (std::size_t k = 0; k < i; ++k) v -= a[i * n + k] * b[k];
        b[i] = v / a[i * n + i];
    }
    for (std::size_t i = n; i-- > 0;) { // L^T x = y
        double v = b[i];
        for (std::size_t k = i + 1; k < n; ++k) v -= a[k * n + i] * b[k];
        b[i] = v / a[i * n + i];
    }
    return true;
}

namespace {

// Apply the plane rotation [c -s; s c] to rows and columns k, k+1 of symmetric t (t <- G t G^T)
// and accumulate it into q (q <- q G^T).
void rotate(std::vector<double>& t, std::vector<double>& q, std::size_t n, std::size_t k, double c, double s) {
    for (std::size_t j = 0; j < n; ++j) {
        const double t1 = t[k * n + j], t2 = t[(k + 1) * n + j];
        t[k * n + j] = c * t1 - s * t2;
        t[(k + 1) * n + j] = s * t1 + c * t2;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double t1 = t[i * n + k], t2 = t[i * n + k + 1];
        t[i * n + k] = c * t1 - s * t2;
        t[i * n + k + 1] = s * t1 + c * t2;
        const double q1 = q[i * n + k], q2 = q[i * n + k + 1];
        q[i * n + k] = c * q1 - s * q2;
        q[i * n + k + 1] = s * q1 + c * q2;
    }
}

} // namespace

void symmetric_eigen(std::vector<double>& a, std::size_t n, std::vector<double>& lambda) {
    std::vector<double> q(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) q[i * n + i] = 1.0;
    std::vector<double> v(n), p(n);

    // 1) Householder tridiagonalisation: A = Q T Q^T.
    for (std::size_t k = 0; k + 2 < n; ++k) {
        double norm = 0.0;
        for (std::size_t i = k + 1; i < n; ++i) norm += a[i * n + k] * a[i * n + k];
        norm = std::sqrt(norm);
        if (norm == 0.0) continue;
        const double x0 = a[(k + 1) * n + k];
        const double alpha = x0 >= 0 ? -norm : norm;
        double vn = 0.0;
        for (std::size_t i = k + 1; i < n; ++i) {
            v[i] = a[i * n + k] - (i == k + 1 ? alpha : 0.0);
            vn += v[i] * v[i];
        }
        vn = std::sqrt(vn);
        if (vn == 0.0) continue;
        for (std::size_t i = k + 1; i < n; ++i) v[i] /= vn;
        // H A H with H = I - 2 v v^T on the trailing block: A -= 2 (v q^T + q v^T), q = p - (v.p) v.
        double vp = 0.0;
        for (std::size_t i = k + 1; i < n; ++i) {
            double s = 0.0;
            for (std::size_t j = k + 1; j < n; ++j) s += a[i * n + j] * v[j];
            p[i] = s;
            vp += v[i] * s;
        }
        for (std::size_t i = k + 1; i < n; ++i) p[i] -= vp * v[i];
        for (std::size_t i = k + 1; i < n; ++i)
            for (std::size_t j = k + 1; j < n; ++j) a[i * n + j] -= 2.0 * (v[i] * p[j] + p[i] * v[j]);
        a[(k + 1) * n + k] = a[k * n + k + 1] = alpha;
        for (std::size_t i = k + 2; i < n; ++i) a[i * n + k] = a[k * n + i] = 0.0;
        // Q <- Q H
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (std::size_t j = k + 1; j < n; ++j) s += q[i * n + j] * v[j];
            for (std::size_t j = k + 1; j < n; ++j) q[i * n + j] -= 2.0 * s * v[j];
        }
    }

    // 2) Implicit symmetric QR with Wilkinson shift on the tridiagonal T (held dense in a).
    const double eps = std::numeric_limits<double>::epsilon();
    std::size_t hi = n ? n - 1 : 0;
    std::size_t iter = 0;
    while (hi > 0 && iter < 50 * n) {
        // Deflate converged sub-diagonal entries from the bottom.
        if (std::abs(a[hi * n + hi - 1]) <= eps * (std::abs(a[hi * n + hi]) + std::abs(a[(hi - 1) * n + hi - 1]))) {
            a[hi * n + hi - 1] = a[(hi - 1) * n + hi] = 0.0;
            --hi;
            continue;
        }
        std::size_t lo = hi - 1;
        while (lo > 0 && std::abs(a[lo * n + lo - 1]) >
                             eps * (std::abs(a[lo * n + lo]) + std::abs(a[(lo - 1) * n + lo - 1])))
            --lo;
        if (lo > 0) a[lo * n + lo - 1] = a[(lo - 1) * n + lo] = 0.0;
        ++iter;
        // Wilkinson shift from the trailing 2 x 2 block.
        const double dn = a[hi * n + hi], dm = a[(hi - 1) * n + hi - 1], en = a[hi * n + hi - 1];
        const double dd = 0.5 * (dm - dn);
        const double mu = dn - en * en / (dd + (dd >= 0 ? 1.0 : -1.0) * std::hypot(dd, en));
        double x = a[lo * n + lo] - mu, z = a[(lo + 1) * n + lo];
        for (std::size_t k = lo; k < hi; ++k) {
            const double r = std::hypot(x, z);
            const double c = r > 0 ? x / r : 1.0, s = r > 0 ? -z / r : 0.0;
            rotate(a, q, n, k, c, s);
            if (k + 1 < hi) {
                x = a[(k + 1) * n + k];
                z = a[(k + 2) * n + k];
            }
        }
    }

    // 3) Sort eigenpairs, descending.
    std::vector<double> d(n);
    for (std::size_t i = 0; i < n; ++i) d[i] = a[i * n + i];
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) { return d[i] > d[j]; });
    lambda.resize(n);
    for (std::size_t k = 0; k < n; ++k) {
        lambda[k] = d[order[k]];
        for (std::size_t i = 0; i < n; ++i) a[i * n + k] = q[i * n + order[k]];
    }
}

} // namespace usbf::la
