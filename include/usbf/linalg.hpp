// Small dense linear algebra for the adaptive beamformers (matrices up to ~128 x 128).
// Row-major std::vector<double> storage, a[i * n + j]. No external dependency, so the same code
// can be ported to an embedded or FPGA-adjacent target.
#pragma once

#include <cstddef>
#include <vector>

namespace usbf::la {

// Solve A x = b for symmetric positive definite A (Cholesky). A is overwritten by its factor.
// Returns false if A is not positive definite.
bool cholesky_solve(std::vector<double>& a, std::size_t n, std::vector<double>& b);

// Eigen-decomposition of a symmetric matrix: A = V diag(lambda) V^T.
// Householder tridiagonalisation followed by implicit QR with Wilkinson shifts.
// On return `a` holds V (column k = eigenvector of lambda[k]); lambda is sorted descending.
void symmetric_eigen(std::vector<double>& a, std::size_t n, std::vector<double>& lambda);

} // namespace usbf::la
