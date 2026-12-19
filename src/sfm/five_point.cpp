#include "sfm/five_point.h"
#include "sfm/linalg.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstddef>
#include <limits>
#include <vector>

namespace arcmesh::sfm {
namespace {

// Monomial order used by the five-point action-matrix elimination:
// x^3, x^2y, x^2z, xy^2, xyz, xz^2, y^3, y^2z, yz^2, z^3,
// x^2, xy, xz, y^2, yz, z^2, x, y, z, 1.
constexpr int kMonomialExponents[20][3] = {
    {3, 0, 0}, {2, 1, 0}, {2, 0, 1}, {1, 2, 0}, {1, 1, 1}, {1, 0, 2},
    {0, 3, 0}, {0, 2, 1}, {0, 1, 2}, {0, 0, 3}, {2, 0, 0}, {1, 1, 0},
    {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}, {1, 0, 0}, {0, 1, 0},
    {0, 0, 1}, {0, 0, 0}};

int monomialIndex(int x, int y, int z)
{
    for (int index = 0; index < 20; ++index) {
        if (kMonomialExponents[index][0] == x && kMonomialExponents[index][1] == y &&
            kMonomialExponents[index][2] == z) {
            return index;
        }
    }
    return -1;
}

using Poly20 = std::array<double, 20>;

Poly20 multiply(const Poly20& a, const Poly20& b)
{
    Poly20 out{};
    for (int i = 0; i < 20; ++i) {
        if (a[static_cast<std::size_t>(i)] == 0.0) {
            continue;
        }
        for (int j = 0; j < 20; ++j) {
            if (b[static_cast<std::size_t>(j)] == 0.0) {
                continue;
            }
            const int index = monomialIndex(kMonomialExponents[i][0] + kMonomialExponents[j][0],
                                            kMonomialExponents[i][1] + kMonomialExponents[j][1],
                                            kMonomialExponents[i][2] + kMonomialExponents[j][2]);
            if (index >= 0) {
                out[static_cast<std::size_t>(index)] +=
                    a[static_cast<std::size_t>(i)] * b[static_cast<std::size_t>(j)];
            }
        }
    }
    return out;
}

Poly20 add(const Poly20& a, const Poly20& b, double scaleA = 1.0, double scaleB = 1.0)
{
    Poly20 out{};
    for (int i = 0; i < 20; ++i) {
        out[static_cast<std::size_t>(i)] =
            scaleA * a[static_cast<std::size_t>(i)] + scaleB * b[static_cast<std::size_t>(i)];
    }
    return out;
}

Poly20 linear(double x, double y, double z, double constant)
{
    Poly20 out{};
    out[16] = x;
    out[17] = y;
    out[18] = z;
    out[19] = constant;
    return out;
}

using PolyMatrix = std::array<std::array<Poly20, 3>, 3>;

PolyMatrix multiplyMatrix(const PolyMatrix& a, const PolyMatrix& b)
{
    PolyMatrix out{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Poly20 sum{};
            for (int k = 0; k < 3; ++k) {
                sum = add(sum, multiply(a[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)],
                                        b[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)]));
            }
            out[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
        }
    }
    return out;
}

// Real roots of a monic degree-10 polynomial by Durand-Kerner, then a few Newton
// polish steps on the real roots. Coefficients are c[0]=1 (lambda^10) .. c[10].
int realPolynomialRoots(const std::array<double, 11>& coefficients, std::array<double, 10>& roots)
{
    constexpr int n = 10;
    auto evaluate = [&](std::complex<double> value) {
        std::complex<double> result = coefficients[0];
        for (int index = 1; index <= n; ++index) {
            result = result * value + coefficients[static_cast<std::size_t>(index)];
        }
        return result;
    };
    double radius = 1.0;
    for (int index = 1; index <= n; ++index) {
        radius = std::max(radius, 1.0 + std::fabs(coefficients[static_cast<std::size_t>(index)]));
    }
    radius = std::min(radius, 1e12);
    std::array<std::complex<double>, n> current;
    for (int index = 0; index < n; ++index) {
        const double angle = 2.0 * 3.14159265358979323846 *
                             (static_cast<double>(index) + 0.5) / static_cast<double>(n);
        current[static_cast<std::size_t>(index)] =
            std::polar(0.4 * radius, angle);
    }
    for (int iteration = 0; iteration < 400; ++iteration) {
        double change = 0.0;
        for (int i = 0; i < n; ++i) {
            std::complex<double> denominator(1.0, 0.0);
            for (int j = 0; j < n; ++j) {
                if (j == i) {
                    continue;
                }
                denominator *= current[static_cast<std::size_t>(i)] -
                               current[static_cast<std::size_t>(j)];
            }
            if (std::abs(denominator) < 1e-300) {
                continue;
            }
            const std::complex<double> delta =
                evaluate(current[static_cast<std::size_t>(i)]) / denominator;
            current[static_cast<std::size_t>(i)] -= delta;
            change = std::max(change, std::abs(delta));
        }
        if (change < 1e-12) {
            break;
        }
    }
    int count = 0;
    for (const std::complex<double>& root : current) {
        if (std::fabs(root.imag()) > 1e-6 * (1.0 + std::fabs(root.real()))) {
            continue;
        }
        double value = root.real();
        // Newton polish on the real polynomial.
        for (int polish = 0; polish < 6; ++polish) {
            const std::complex<double> p = evaluate(std::complex<double>(value, 0.0));
            // Derivative from the same complex evaluation (Cauchy-Riemann keeps it real).
            constexpr double epsilon = 1e-7;
            const std::complex<double> plus =
                evaluate(std::complex<double>(value + epsilon, 0.0));
            const std::complex<double> minus =
                evaluate(std::complex<double>(value - epsilon, 0.0));
            const double derivative = (plus.real() - minus.real()) / (2.0 * epsilon);
            if (!std::isfinite(derivative) || std::fabs(derivative) < 1e-14) {
                break;
            }
            value -= p.real() / derivative;
        }
        if (!std::isfinite(value)) {
            continue;
        }
        roots[static_cast<std::size_t>(count++)] = value;
    }
    return count;
}

// Characteristic polynomial of a 10x10 matrix by Faddeev-LeVerrier:
// p(lambda) = lambda^n + c1 lambda^(n-1) + ... + cn.
bool characteristicPolynomial(
    const std::array<std::array<double, 10>, 10>& matrix,
    std::array<double, 11>& coefficients)
{
    constexpr int n = 10;
    std::array<std::array<double, 10>, 10> work = matrix;
    coefficients[0] = 1.0;
    for (int k = 1; k <= n; ++k) {
        double trace = 0.0;
        for (int i = 0; i < n; ++i) {
            trace += work[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
        }
        if (!std::isfinite(trace)) {
            return false;
        }
        const double coefficient = -trace / static_cast<double>(k);
        coefficients[static_cast<std::size_t>(k)] = coefficient;
        if (k == n) {
            break;
        }
        std::array<std::array<double, 10>, 10> shifted{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                shifted[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    work[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] +
                    (i == j ? coefficient : 0.0);
            }
        }
        std::array<std::array<double, 10>, 10> next{};
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double sum = 0.0;
                for (int inner = 0; inner < n; ++inner) {
                    sum += matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(inner)] *
                           shifted[static_cast<std::size_t>(inner)][static_cast<std::size_t>(j)];
                }
                next[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
                if (!std::isfinite(sum)) {
                    return false;
                }
            }
        }
        work = next;
    }
    return true;
}

// Smallest eigenvector of a symmetric 10x10 matrix.
bool smallestEigenvector10(const std::array<std::array<double, 10>, 10>& matrix,
                           std::array<double, 10>& direction)
{
    std::vector<std::vector<double>> input(10, std::vector<double>(10, 0.0));
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            input[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    std::vector<std::vector<double>> eigenvectors;
    std::vector<double> eigenvalues;
    try {
        eigenvalues = jacobiEigen(input, eigenvectors);
    } catch (const std::exception&) {
        return false;
    }
    if (eigenvalues.empty() || !std::isfinite(eigenvalues.front())) {
        return false;
    }
    double length = 0.0;
    for (int row = 0; row < 10; ++row) {
        direction[static_cast<std::size_t>(row)] =
            eigenvectors[static_cast<std::size_t>(row)][0];
        length += direction[static_cast<std::size_t>(row)] *
                  direction[static_cast<std::size_t>(row)];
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

} // namespace

int solveEssentialFivePoint(const std::array<Vec2, 5>& first,
                            const std::array<Vec2, 5>& second,
                            std::array<Mat3, 10>& essential)
{
    // 1. Four-dimensional null space of the five epipolar equations.
    std::vector<std::vector<double>> normal(9, std::vector<double>(9, 0.0));
    for (int i = 0; i < 5; ++i) {
        const double x1 = first[static_cast<std::size_t>(i)].x;
        const double y1 = first[static_cast<std::size_t>(i)].y;
        const double x2 = second[static_cast<std::size_t>(i)].x;
        const double y2 = second[static_cast<std::size_t>(i)].y;
        const double row[9] = {x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1.0};
        for (int a = 0; a < 9; ++a) {
            for (int b = 0; b < 9; ++b) {
                normal[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +=
                    row[a] * row[b];
            }
        }
    }
    std::vector<std::vector<double>> eigenvectors;
    std::vector<double> eigenvalues;
    try {
        eigenvalues = jacobiEigen(normal, eigenvectors);
    } catch (const std::exception&) {
        return 0;
    }
    std::array<Mat3, 4> basis{};
    for (int b = 0; b < 4; ++b) {
        const int column = b; // four smallest eigenvalues (jacobiEigen sorts ascending)
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                basis[static_cast<std::size_t>(b)].at(static_cast<std::size_t>(row),
                                                       static_cast<std::size_t>(col)) =
                    eigenvectors[static_cast<std::size_t>(row * 3 + col)]
                                [static_cast<std::size_t>(column)];
            }
        }
    }

    // 2. Cubic constraints det(E)=0 and 2 E E^T E - tr(E E^T) E = 0 with
    // E = x E0 + y E1 + z E2 + E3.
    PolyMatrix e{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            e[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                linear(basis[0].at(static_cast<std::size_t>(i), static_cast<std::size_t>(j)),
                       basis[1].at(static_cast<std::size_t>(i), static_cast<std::size_t>(j)),
                       basis[2].at(static_cast<std::size_t>(i), static_cast<std::size_t>(j)),
                       basis[3].at(static_cast<std::size_t>(i), static_cast<std::size_t>(j)));
        }
    }
    PolyMatrix eet{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Poly20 sum{};
            for (int k = 0; k < 3; ++k) {
                sum = add(sum, multiply(e[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)],
                                        e[static_cast<std::size_t>(j)][static_cast<std::size_t>(k)]));
            }
            eet[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
        }
    }
    Poly20 trace{};
    for (int i = 0; i < 3; ++i) {
        trace = add(trace, eet[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)]);
    }
    const PolyMatrix eetE = multiplyMatrix(eet, e);
    std::array<std::array<double, 20>, 10> constraints{};
    int rowIndex = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Poly20 row = add(eetE[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)],
                             multiply(trace, e[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]),
                             2.0, -1.0);
            constraints[static_cast<std::size_t>(rowIndex++)] = row;
        }
    }
    {
        const Poly20& e00 = e[0][0];
        const Poly20& e01 = e[0][1];
        const Poly20& e02 = e[0][2];
        const Poly20& e10 = e[1][0];
        const Poly20& e11 = e[1][1];
        const Poly20& e12 = e[1][2];
        const Poly20& e20 = e[2][0];
        const Poly20& e21 = e[2][1];
        const Poly20& e22 = e[2][2];
        const Poly20 firstTerm =
            multiply(e00, add(multiply(e11, e22), multiply(e12, e21), 1.0, -1.0));
        const Poly20 secondTerm =
            multiply(e01, add(multiply(e10, e22), multiply(e12, e20), 1.0, -1.0));
        const Poly20 thirdTerm =
            multiply(e02, add(multiply(e10, e21), multiply(e11, e20), 1.0, -1.0));
        constraints[static_cast<std::size_t>(rowIndex)] =
            add(add(firstTerm, secondTerm, 1.0, -1.0), thirdTerm, 1.0, 1.0);
    }

    // 3. Gauss-Jordan on the 10x20 coefficient matrix: [I | B] means the ten cubic
    // monomials are h = -B b with b the ten lower monomials.
    std::array<std::array<double, 20>, 10> matrix = constraints;
    for (int column = 0; column < 10; ++column) {
        int pivot = column;
        double best = std::fabs(matrix[static_cast<std::size_t>(column)]
                                      [static_cast<std::size_t>(column)]);
        for (int row = column + 1; row < 10; ++row) {
            const double value = std::fabs(matrix[static_cast<std::size_t>(row)]
                                                 [static_cast<std::size_t>(column)]);
            if (value > best) {
                best = value;
                pivot = row;
            }
        }
        if (!(best > 1e-12) || !std::isfinite(best)) {
            return 0;
        }
        if (pivot != column) {
            std::swap(matrix[static_cast<std::size_t>(pivot)],
                      matrix[static_cast<std::size_t>(column)]);
        }
        const double diagonal = matrix[static_cast<std::size_t>(column)]
                                      [static_cast<std::size_t>(column)];
        for (int j = 0; j < 20; ++j) {
            matrix[static_cast<std::size_t>(column)][static_cast<std::size_t>(j)] /= diagonal;
        }
        for (int row = 0; row < 10; ++row) {
            if (row == column) {
                continue;
            }
            const double factor = matrix[static_cast<std::size_t>(row)]
                                        [static_cast<std::size_t>(column)];
            if (factor == 0.0) {
                continue;
            }
            for (int j = 0; j < 20; ++j) {
                matrix[static_cast<std::size_t>(row)][static_cast<std::size_t>(j)] -=
                    factor * matrix[static_cast<std::size_t>(column)][static_cast<std::size_t>(j)];
            }
        }
    }
    std::array<std::array<double, 10>, 10> b{};
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            b[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                matrix[static_cast<std::size_t>(i)][static_cast<std::size_t>(10 + j)];
        }
    }

    // 4. Action matrix of multiplication by z on the basis
    // [x^2, xy, xz, y^2, yz, z^2, x, y, z, 1]. The left eigenvectors of this matrix are
    // the monomial values at the solutions; its eigenvalues are z.
    std::array<std::array<double, 10>, 10> action{};
    for (int j = 0; j < 10; ++j) {
        for (int i = 0; i < 10; ++i) {
            action[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = 0.0;
        }
    }
    const auto setColumnFromRow = [&](int column, int row, double sign) {
        for (int i = 0; i < 10; ++i) {
            action[static_cast<std::size_t>(i)][static_cast<std::size_t>(column)] =
                sign * b[static_cast<std::size_t>(row)][static_cast<std::size_t>(i)];
        }
    };
    setColumnFromRow(0, 2, -1.0); // z*x^2 = x^2 z
    setColumnFromRow(1, 4, -1.0); // z*xy  = xyz
    setColumnFromRow(2, 5, -1.0); // z*xz  = xz^2
    setColumnFromRow(3, 7, -1.0); // z*y^2 = y^2 z
    setColumnFromRow(4, 8, -1.0); // z*yz  = yz^2
    setColumnFromRow(5, 9, -1.0); // z*z^2 = z^3
    action[2][6] = 1.0;           // z*x = xz
    action[4][7] = 1.0;           // z*y = yz
    action[5][8] = 1.0;           // z*z = z^2
    action[8][9] = 1.0;           // z*1 = z

    // Left eigenvectors of `action` are right eigenvectors of its transpose.
    std::array<std::array<double, 10>, 10> transposed{};
    double scale = 1.0;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            transposed[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                action[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)];
            scale = std::max(scale, std::fabs(transposed[static_cast<std::size_t>(i)]
                                                         [static_cast<std::size_t>(j)]));
        }
    }
    for (auto& row : transposed) {
        for (double& value : row) {
            value /= scale;
        }
    }
    std::array<double, 11> coefficients{};
    if (!characteristicPolynomial(transposed, coefficients)) {
        return 0;
    }
    std::array<double, 10> roots{};
    const int rootCount = realPolynomialRoots(coefficients, roots);
    int solutions = 0;
    for (int rootIndex = 0; rootIndex < rootCount && solutions < 10; ++rootIndex) {
        const double z = roots[static_cast<std::size_t>(rootIndex)] * scale;
        std::array<std::array<double, 10>, 10> shifted{};
        for (int i = 0; i < 10; ++i) {
            for (int j = 0; j < 10; ++j) {
                // M^T - z I
                shifted[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                    action[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)] -
                    (i == j ? z : 0.0);
            }
        }
        std::array<std::array<double, 10>, 10> normalEquations{};
        for (int i = 0; i < 10; ++i) {
            for (int j = 0; j < 10; ++j) {
                double sum = 0.0;
                for (int k = 0; k < 10; ++k) {
                    sum += shifted[static_cast<std::size_t>(k)][static_cast<std::size_t>(i)] *
                           shifted[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
                }
                normalEquations[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = sum;
            }
        }
        std::array<double, 10> monomials{};
        if (!smallestEigenvector10(normalEquations, monomials)) {
            continue;
        }
        if (std::fabs(monomials[9]) < 1e-12) {
            continue;
        }
        const double x = monomials[6] / monomials[9];
        const double y = monomials[7] / monomials[9];
        const double zValue = monomials[8] / monomials[9];
        Mat3 candidate = x * basis[0] + y * basis[1] + zValue * basis[2] + basis[3];
        if (!isFinite(candidate)) {
            continue;
        }
        // Reject a root whose extracted monomial vector does not satisfy the sample
        // equations (a repeated-eigenvalue artifact): the candidate must explain all five
        // samples to a tight normalized tolerance.
        bool valid = true;
        for (int i = 0; i < 5 && valid; ++i) {
            const Vec3 a{first[static_cast<std::size_t>(i)].x,
                         first[static_cast<std::size_t>(i)].y, 1.0};
            const Vec3 c{second[static_cast<std::size_t>(i)].x,
                         second[static_cast<std::size_t>(i)].y, 1.0};
            const double residual = std::fabs(dot(c, candidate * a));
            if (!(residual < 1e-5)) {
                valid = false;
            }
        }
        if (valid) {
            essential[static_cast<std::size_t>(solutions++)] = candidate;
        }
    }
    return solutions;
}

} // namespace arcmesh::sfm
