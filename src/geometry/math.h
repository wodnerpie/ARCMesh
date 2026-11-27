#pragma once

#include <cmath>
#include <cstddef>

namespace arcmesh {

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// Row-major 3x3 matrix.
struct Mat3 {
    double m[9] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

    [[nodiscard]] double& at(std::size_t row, std::size_t column) { return m[row * 3 + column]; }
    [[nodiscard]] double at(std::size_t row, std::size_t column) const
    {
        return m[row * 3 + column];
    }
};

[[nodiscard]] inline Vec3 operator+(const Vec3& a, const Vec3& b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] inline Vec3 operator-(const Vec3& a, const Vec3& b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] inline Vec3 operator-(const Vec3& value) { return {-value.x, -value.y, -value.z}; }
[[nodiscard]] inline Vec3 operator*(const Vec3& value, double scale)
{
    return {value.x * scale, value.y * scale, value.z * scale};
}
[[nodiscard]] inline Vec3 operator*(double scale, const Vec3& value) { return value * scale; }
[[nodiscard]] inline Vec3 operator/(const Vec3& value, double scale) { return value * (1.0 / scale); }

[[nodiscard]] inline double dot(const Vec3& a, const Vec3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline double norm(const Vec3& value) { return std::sqrt(dot(value, value)); }
[[nodiscard]] inline Vec3 normalized(const Vec3& value) { return value / norm(value); }

[[nodiscard]] inline Mat3 identity3() { return {}; }

[[nodiscard]] inline Mat3 transpose(const Mat3& value)
{
    Mat3 result;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            result.at(row, column) = value.at(column, row);
        }
    }
    return result;
}

[[nodiscard]] inline Mat3 operator*(const Mat3& a, const Mat3& b)
{
    Mat3 result{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            double sum = 0.0;
            for (std::size_t inner = 0; inner < 3; ++inner) {
                sum += a.at(row, inner) * b.at(inner, column);
            }
            result.at(row, column) = sum;
        }
    }
    return result;
}

[[nodiscard]] inline Vec3 operator*(const Mat3& matrix, const Vec3& vector)
{
    return {
        matrix.at(0, 0) * vector.x + matrix.at(0, 1) * vector.y + matrix.at(0, 2) * vector.z,
        matrix.at(1, 0) * vector.x + matrix.at(1, 1) * vector.y + matrix.at(1, 2) * vector.z,
        matrix.at(2, 0) * vector.x + matrix.at(2, 1) * vector.y + matrix.at(2, 2) * vector.z,
    };
}

[[nodiscard]] inline Mat3 operator+(const Mat3& a, const Mat3& b)
{
    Mat3 result;
    for (std::size_t index = 0; index < 9; ++index) {
        result.m[index] = a.m[index] + b.m[index];
    }
    return result;
}

[[nodiscard]] inline Mat3 operator-(const Mat3& a, const Mat3& b)
{
    Mat3 result;
    for (std::size_t index = 0; index < 9; ++index) {
        result.m[index] = a.m[index] - b.m[index];
    }
    return result;
}

[[nodiscard]] inline Mat3 operator*(double scale, const Mat3& value)
{
    Mat3 result;
    for (std::size_t index = 0; index < 9; ++index) {
        result.m[index] = value.m[index] * scale;
    }
    return result;
}

[[nodiscard]] inline double determinant(const Mat3& value)
{
    return value.at(0, 0) * (value.at(1, 1) * value.at(2, 2) - value.at(1, 2) * value.at(2, 1)) -
           value.at(0, 1) * (value.at(1, 0) * value.at(2, 2) - value.at(1, 2) * value.at(2, 0)) +
           value.at(0, 2) * (value.at(1, 0) * value.at(2, 1) - value.at(1, 1) * value.at(2, 0));
}

// Cross-product matrix: skew(v) * w == v x w.
[[nodiscard]] inline Mat3 skew(const Vec3& value)
{
    return {{0.0, -value.z, value.y, value.z, 0.0, -value.x, -value.y, value.x, 0.0}};
}

[[nodiscard]] inline Vec3 vee(const Mat3& matrix)
{
    return {(matrix.at(2, 1) - matrix.at(1, 2)) * 0.5,
            (matrix.at(0, 2) - matrix.at(2, 0)) * 0.5,
            (matrix.at(1, 0) - matrix.at(0, 1)) * 0.5};
}

[[nodiscard]] inline bool isFinite(const Vec3& value)
{
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

[[nodiscard]] inline bool isFinite(const Mat3& value)
{
    for (const auto entry : value.m) {
        if (!std::isfinite(entry)) {
            return false;
        }
    }
    return true;
}

[[nodiscard]] inline bool isApproxRotation(const Mat3& rotation, double tolerance = 1e-9)
{
    const auto product = transpose(rotation) * rotation;
    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            const auto expected = row == column ? 1.0 : 0.0;
            if (std::abs(product.at(row, column) - expected) > tolerance) {
                return false;
            }
        }
    }
    return std::abs(determinant(rotation) - 1.0) <= tolerance * 10.0;
}

} // namespace arcmesh
