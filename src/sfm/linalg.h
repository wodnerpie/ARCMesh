#pragma once

// Small dense linear algebra for the native SfM solves. Everything here is FP64 and
// CPU: these are the reference solvers the A770 stages are compared against, so they
// must be deterministic and exact rather than fast. Sizes are bounded by the problem
// shapes (an essential-matrix normal matrix is 9x9, a PnP DLT matrix is 12x12), which
// is what makes a dense symmetric eigensolver the right tool instead of a sparse
// library dependency.

#include <cstddef>
#include <vector>

namespace arcmesh::sfm {

// Symmetric Jacobi eigendecomposition of a row-major n x n matrix. Returns eigenvalues
// sorted ascending with their eigenvectors as columns (eigenvectors[i] is the i-th
// column). Throws std::invalid_argument for a non-square or non-finite input.
[[nodiscard]] std::vector<double> jacobiEigen(std::vector<std::vector<double>> matrix,
                                               std::vector<std::vector<double>>& eigenvectors);

// Smallest-eigenvalue eigenvector of a symmetric matrix, i.e. the null-space direction
// used by the 8-point algorithm and by DLT homogeneous solves. Returns false when the
// eigensolver does not converge or the input is rejected.
[[nodiscard]] bool smallestEigenvector(const std::vector<std::vector<double>>& matrix,
                                       std::vector<double>& direction);

// Solves A x = b for a symmetric positive definite matrix by Cholesky. Returns false
// when the matrix is not positive definite (the caller then increases damping).
[[nodiscard]] bool choleskySolve(std::vector<std::vector<double>> matrix,
                                 std::vector<double> rhs, std::vector<double>& solution);

// Factorizes A once (the same lower-triangular factor choleskySolve derives) so several
// right-hand sides can be solved against the same matrix. Both routines copy the
// corresponding halves of choleskySolve statement-for-statement, so a factor produced by
// choleskyFactorize and applied by choleskySolveLower is bit-identical to calling
// choleskySolve separately for each right-hand side. Used by the bundle adjustment point
// blocks, which are factored once per LM iteration and solved for five right-hand sides.
[[nodiscard]] bool choleskyFactorize(const std::vector<std::vector<double>>& matrix,
                                     std::vector<std::vector<double>>& factor);
[[nodiscard]] bool choleskySolveLower(const std::vector<std::vector<double>>& factor,
                                      const std::vector<double>& rhs,
                                      std::vector<double>& solution);

} // namespace arcmesh::sfm
