#include "sfm/linalg.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace arcmesh::sfm {
namespace {

bool finiteMatrix(const std::vector<std::vector<double>>& matrix)
{
    for (const auto& row : matrix) {
        for (const double value : row) {
            if (!std::isfinite(value)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

std::vector<double> jacobiEigen(std::vector<std::vector<double>> matrix,
                                std::vector<std::vector<double>>& eigenvectors)
{
    const std::size_t n = matrix.size();
    if (n == 0) {
        throw std::invalid_argument("jacobiEigen: empty matrix");
    }
    for (const auto& row : matrix) {
        if (row.size() != n) {
            throw std::invalid_argument("jacobiEigen: matrix is not square");
        }
    }
    if (!finiteMatrix(matrix)) {
        throw std::invalid_argument("jacobiEigen: non-finite entry");
    }
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = row + 1; column < n; ++column) {
            if (matrix[row][column] != matrix[column][row]) {
                throw std::invalid_argument("jacobiEigen: matrix is not symmetric");
            }
        }
    }

    eigenvectors.assign(n, std::vector<double>(n, 0.0));
    for (std::size_t index = 0; index < n; ++index) {
        eigenvectors[index][index] = 1.0;
    }
    std::vector<double> diagonal = matrix.empty() ? std::vector<double>{}
                                                   : std::vector<double>(n, 0.0);
    for (std::size_t index = 0; index < n; ++index) {
        diagonal[index] = matrix[index][index];
    }

    // Cyclic Jacobi sweeps; convergence is quadratic near the end, so a fixed sweep cap
    // with a strict off-diagonal tolerance is enough for these small matrices.
    for (int sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (std::size_t row = 0; row < n; ++row) {
            for (std::size_t column = row + 1; column < n; ++column) {
                off += matrix[row][column] * matrix[row][column];
            }
        }
        if (off <= 1e-30 * static_cast<double>(n)) {
            break;
        }
        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const double apq = matrix[p][q];
                if (std::fabs(apq) <= 1e-300) {
                    continue;
                }
                const double app = diagonal[p];
                const double aqq = diagonal[q];
                const double theta = 0.5 * (aqq - app) / apq;
                const double tangent = theta >= 0.0 ? 1.0 / (theta + std::sqrt(1.0 + theta * theta))
                                                   : 1.0 / (theta - std::sqrt(1.0 + theta * theta));
                const double cosine = 1.0 / std::sqrt(1.0 + tangent * tangent);
                const double sine = tangent * cosine;
                // One similarity update A <- J^T A J: the off-diagonal entries of rows and
                // columns p and q together, then the two diagonal entries explicitly.
                for (std::size_t k = 0; k < n; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double akp = matrix[k][p];
                    const double akq = matrix[k][q];
                    matrix[k][p] = cosine * akp - sine * akq;
                    matrix[p][k] = matrix[k][p];
                    matrix[k][q] = sine * akp + cosine * akq;
                    matrix[q][k] = matrix[k][q];
                }
                diagonal[p] = cosine * cosine * app - 2.0 * sine * cosine * apq + sine * sine * aqq;
                diagonal[q] = sine * sine * app + 2.0 * sine * cosine * apq + cosine * cosine * aqq;
                matrix[p][p] = diagonal[p];
                matrix[q][q] = diagonal[q];
                matrix[p][q] = 0.0;
                matrix[q][p] = 0.0;
                for (std::size_t k = 0; k < n; ++k) {
                    const double vkp = eigenvectors[k][p];
                    const double vkq = eigenvectors[k][q];
                    eigenvectors[k][p] = cosine * vkp - sine * vkq;
                    eigenvectors[k][q] = sine * vkp + cosine * vkq;
                }
            }
        }
    }

    // Sort ascending by eigenvalue, carrying the eigenvector columns along.
    std::vector<std::size_t> order(n);
    for (std::size_t index = 0; index < n; ++index) {
        order[index] = index;
    }
    std::sort(order.begin(), order.end(),
              [&](std::size_t a, std::size_t b) { return diagonal[a] < diagonal[b]; });
    std::vector<double> eigenvalues(n);
    std::vector<std::vector<double>> sorted(n, std::vector<double>(n, 0.0));
    for (std::size_t column = 0; column < n; ++column) {
        eigenvalues[column] = diagonal[order[column]];
        for (std::size_t row = 0; row < n; ++row) {
            sorted[row][column] = eigenvectors[row][order[column]];
        }
    }
    eigenvectors = std::move(sorted);
    return eigenvalues;
}

bool smallestEigenvector(const std::vector<std::vector<double>>& matrix,
                         std::vector<double>& direction)
{
    std::vector<std::vector<double>> eigenvectors;
    const auto eigenvalues = jacobiEigen(matrix, eigenvectors);
    if (eigenvalues.empty() || !std::isfinite(eigenvalues.front())) {
        return false;
    }
    direction.assign(eigenvectors.size(), 0.0);
    for (std::size_t row = 0; row < eigenvectors.size(); ++row) {
        direction[row] = eigenvectors[row][0];
    }
    double length = 0.0;
    for (const double value : direction) {
        length += value * value;
    }
    length = std::sqrt(length);
    if (!(length > 0.0) || !std::isfinite(length)) {
        return false;
    }
    for (double& value : direction) {
        value /= length;
    }
    return true;
}

bool choleskySolve(std::vector<std::vector<double>> matrix, std::vector<double> rhs,
                   std::vector<double>& solution)
{
    const std::size_t n = matrix.size();
    if (n == 0 || rhs.size() != n) {
        return false;
    }
    if (!finiteMatrix(matrix)) {
        return false;
    }
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < row; ++column) {
            if (matrix[row][column] != matrix[column][row]) {
                return false;
            }
        }
    }
    std::vector<std::vector<double>> lower(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = matrix[i][j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= lower[i][k] * lower[j][k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                lower[i][j] = std::sqrt(sum);
            } else {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = rhs[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= lower[i][k] * y[k];
        }
        y[i] = sum / lower[i][i];
    }
    solution.assign(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double sum = y[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            sum -= lower[k][i] * solution[k];
        }
        solution[i] = sum / lower[i][i];
    }
    for (const double value : solution) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

bool choleskyFactorize(const std::vector<std::vector<double>>& matrix,
                       std::vector<std::vector<double>>& factor)
{
    const std::size_t n = matrix.size();
    if (n == 0) {
        return false;
    }
    if (!finiteMatrix(matrix)) {
        return false;
    }
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t column = 0; column < row; ++column) {
            if (matrix[row][column] != matrix[column][row]) {
                return false;
            }
        }
    }
    std::vector<std::vector<double>> lower(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = matrix[i][j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= lower[i][k] * lower[j][k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                lower[i][j] = std::sqrt(sum);
            } else {
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    factor = std::move(lower);
    return true;
}

bool choleskySolveLower(const std::vector<std::vector<double>>& lower,
                        const std::vector<double>& rhs, std::vector<double>& solution)
{
    const std::size_t n = lower.size();
    if (n == 0 || rhs.size() != n) {
        return false;
    }
    std::vector<double> y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double sum = rhs[i];
        for (std::size_t k = 0; k < i; ++k) {
            sum -= lower[i][k] * y[k];
        }
        y[i] = sum / lower[i][i];
    }
    solution.assign(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double sum = y[i];
        for (std::size_t k = i + 1; k < n; ++k) {
            sum -= lower[k][i] * solution[k];
        }
        solution[i] = sum / lower[i][i];
    }
    for (const double value : solution) {
        if (!std::isfinite(value)) {
            return false;
        }
    }
    return true;
}

} // namespace arcmesh::sfm
