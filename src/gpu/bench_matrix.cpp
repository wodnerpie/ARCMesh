#include "bench_detail.h"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

namespace arcmesh::bench {
namespace {

namespace ex = sycl::ext::oneapi::experimental;
namespace mx = ex::matrix;

constexpr std::size_t rows = 256;
constexpr std::size_t columns = 256;
constexpr std::size_t inner = 128;
constexpr std::size_t tileM = 8;
constexpr std::size_t tileN = 8;
constexpr std::size_t tileK = 16;
constexpr std::size_t subgroupSize = 8;

class BenchXmxGemm;

template<class T>
auto globalPointer(T* pointer)
{
    return sycl::address_space_cast<sycl::access::address_space::global_space,
                                   sycl::access::decorated::no>(pointer);
}

sycl::event launchXmx(DeviceContext& context, Buffer<sycl::half>& a, Buffer<sycl::half>& b,
                      Buffer<float>& c)
{
    return context.submit([](sycl::handler& command, const sycl::half* left,
                             const sycl::half* right, float* output) {
        constexpr auto tiles = (rows / tileM) * (columns / tileN);
        command.parallel_for<BenchXmxGemm>(
            sycl::nd_range<1>{tiles * subgroupSize, subgroupSize},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroupSize)]] {
                const auto row = (item.get_group(0) / (columns / tileN)) * tileM;
                const auto column = (item.get_group(0) % (columns / tileN)) * tileN;
                const auto group = item.get_sub_group();
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, tileM, tileK,
                                 mx::layout::row_major> leftTile;
                mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, tileK, tileN,
                                 mx::layout::ext_intel_packed> rightTile;
                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, tileM, tileN> sum;
                mx::joint_matrix_fill(group, sum, 0.0f);
                for (std::size_t k = 0; k < inner; k += tileK) {
                    mx::joint_matrix_load(group, leftTile, globalPointer(left + row * inner + k), inner);
                    mx::joint_matrix_load(group, rightTile, globalPointer(right + k * columns + column * 2),
                                          columns * 2);
                    mx::joint_matrix_mad(group, sum, leftTile, rightTile, sum);
                }
                mx::joint_matrix_store(group, sum, globalPointer(output + row * columns + column),
                                       columns, mx::layout::row_major);
            });
    }, a, b, c);
}

const char* typeName(mx::matrix_type type)
{
    using enum mx::matrix_type;
    switch (type) {
    case bf16: return "bf16";
    case fp16: return "fp16";
    case tf32: return "tf32";
    case fp32: return "fp32";
    case fp64: return "fp64";
    case sint8: return "sint8";
    case sint16: return "sint16";
    case sint32: return "sint32";
    case sint64: return "sint64";
    case uint8: return "uint8";
    case uint16: return "uint16";
    case uint32: return "uint32";
    case uint64: return "uint64";
    default: return "unknown";
    }
}

bool supportsTile(const sycl::device& device, BenchReport& report)
{
    if (!device.has(sycl::aspect::ext_intel_matrix)) {
        return false;
    }
    bool supported = false;
    for (const auto& combination : device.get_info<ex::info::device::matrix_combinations>()) {
        const std::array shape{combination.msize, combination.nsize, combination.ksize};
        const std::array maxShape{combination.max_msize, combination.max_nsize, combination.max_ksize};
        report.matrixCombinations.push_back({shape, maxShape,
            {typeName(combination.atype), typeName(combination.btype),
             typeName(combination.ctype), typeName(combination.dtype)}});
        constexpr std::array tile{tileM, tileN, tileK};
        bool shapeMatches = true;
        // Alchemist can report a bounded M with fixed N and K in the same row.
        for (std::size_t dimension = 0; dimension < tile.size(); ++dimension) {
            shapeMatches &= shape[dimension] != 0
                ? shape[dimension] == tile[dimension]
                : maxShape[dimension] >= tile[dimension];
        }
        supported |= shapeMatches &&
            combination.atype == mx::matrix_type::fp16 && combination.btype == mx::matrix_type::fp16 &&
            combination.ctype == mx::matrix_type::fp32 && combination.dtype == mx::matrix_type::fp32;
    }
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    return supported && std::ranges::find(sizes, subgroupSize) != sizes.end();
}

} // namespace

void runMatrixCases(DeviceContext& context, const sycl::device& device, BenchReport& report)
{
    const bool xmxSupported = supportsTile(device, report);
    // Dyadic inputs stay exact in both FP16 and FP32, including the reference sum.
    std::vector<float> a(rows * inner), b(inner * columns), expected(rows * columns);
    std::vector<sycl::half> halfA(a.size()), packedB(b.size());
    std::vector<float> reference(rows * columns);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(static_cast<int>((i * 17 + i / inner) % 29) - 14) / 16;
        halfA[i] = a[i];
    }
    for (std::size_t k = 0; k < inner; ++k) {
        for (std::size_t column = 0; column < columns; ++column) {
            const auto index = k * columns + column;
            b[index] = static_cast<float>(static_cast<int>((index * 11 + k) % 23) - 11) / 16;
            packedB[(k / 2) * (columns * 2) + column * 2 + k % 2] = b[index];
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            double sum = 0;
            for (std::size_t k = 0; k < inner; ++k) {
                sum += static_cast<double>(a[row * inner + k]) * b[k * columns + column];
            }
            expected[row * columns + column] = static_cast<float>(sum);
        }
    }

    constexpr auto operations = 2 * rows * columns * inner;
    {
        auto left = context.allocate<float>(a.size());
        auto right = context.allocate<float>(b.size());
        auto output = context.allocate<float>(reference.size());
        upload(context, a.data(), left);
        upload(context, b.data(), right);
        auto& result = report.cases.emplace_back(
            "gemm", "sycl_fp32", std::vector{rows, columns, inner}, 0, operations);
        measure(context, result, [&] {
            auto event = context.submit([](sycl::handler& command, const float* leftData,
                                           const float* rightData, float* outputData) {
                command.parallel_for(sycl::range<2>{rows, columns}, [=](sycl::id<2> index) {
                    const auto row = index[0];
                    const auto column = index[1];
                    float sum = 0;
                    for (std::size_t k = 0; k < inner; ++k) {
                        sum += leftData[row * inner + k] * rightData[k * columns + column];
                    }
                    outputData[row * columns + column] = sum;
                });
            }, left, right, output);
            return Events{event, event};
        });
        context.wait(download(context, output, reference.data()));
        check<float>(result, expected, reference);
    }
    if (!xmxSupported) {
        report.error = "The device did not advertise the FP16/FP32 8x8x16 matrix tile and subgroup size 8.";
        return;
    }
    std::ranges::fill(reference, 0);
    auto left = context.allocate<sycl::half>(a.size());
    auto right = context.allocate<sycl::half>(b.size());
    auto output = context.allocate<float>(reference.size());
    upload(context, halfA.data(), left);
    upload(context, packedB.data(), right);
    auto& result = report.cases.emplace_back(
        "gemm", "joint_matrix_fp16_fp32", std::vector{rows, columns, inner}, 0, operations);
    measure(context, result, [&] {
        auto event = launchXmx(context, left, right, output);
        return Events{event, event};
    });
    context.wait(download(context, output, reference.data()));
    check<float>(result, expected, reference);
}

} // namespace arcmesh::bench
