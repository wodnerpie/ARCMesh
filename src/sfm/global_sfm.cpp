#include "sfm/global_sfm.h"

#include "geometry/camera.h"
#include "sfm/linalg.h"
#include "sfm/solve.h"
#include "sfm/two_view.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace arcmesh::sfm {
namespace {

constexpr double kPi = 3.14159265358979323846;

struct Edge {
    int first = 0;
    int second = 0;
    Rigid3 relative; // second w.r.t. first camera frame (first -> second)
    int weight = 0;
    double sampson = 0.0;
};

Mat3 orthonormalize(const Mat3& matrix, const Mat3& fallback)
{
    Vec3 c0{matrix.m[0], matrix.m[3], matrix.m[6]};
    Vec3 c1{matrix.m[1], matrix.m[4], matrix.m[7]};
    if (norm(c0) < 1e-12) return fallback;
    c0 = normalized(c0);
    c1 = c1 - c0 * dot(c1, c0);
    if (norm(c1) < 1e-12) return fallback;
    c1 = normalized(c1);
    const Vec3 c2 = cross(c0, c1);
    Mat3 out;
    out.m[0] = c0.x; out.m[1] = c1.x; out.m[2] = c2.x;
    out.m[3] = c0.y; out.m[4] = c1.y; out.m[5] = c2.y;
    out.m[6] = c0.z; out.m[7] = c1.z; out.m[8] = c2.z;
    return out;
}

double rotationAngle(const Mat3& a, const Mat3& b)
{
    const Mat3 relative = transpose(a) * b;
    double cosine = (relative.m[0] + relative.m[4] + relative.m[8] - 1.0) * 0.5;
    cosine = std::clamp(cosine, -1.0, 1.0);
    return std::acos(cosine) * 180.0 / kPi;
}

Mat3 rotationAboutX(double degrees)
{
    const double angle = degrees * kPi / 180.0;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Mat3 rotation = identity3();
    rotation.m[4] = cosine;
    rotation.m[5] = -sine;
    rotation.m[7] = sine;
    rotation.m[8] = cosine;
    return rotation;
}

Rigid3 poseFromRotationCenter(const Mat3& rC2w, const Vec3& center)
{
    Rigid3 pose;
    pose.rotation = transpose(rC2w);
    pose.translation = -(pose.rotation * center);
    return pose;
}

Vec3 poseCenter(const Rigid3& pose)
{
    return pose.applyInverse({0.0, 0.0, 0.0});
}

bool connected(const std::vector<std::vector<int>>& adjacency)
{
    if (adjacency.empty()) return false;
    std::vector<char> seen(adjacency.size(), 0);
    std::queue<int> queue;
    queue.push(0);
    seen[0] = 1;
    int count = 0;
    while (!queue.empty()) {
        const int current = queue.front();
        queue.pop();
        ++count;
        for (const int next : adjacency[current]) {
            if (!seen[next]) {
                seen[next] = 1;
                queue.push(next);
            }
        }
    }
    return count == static_cast<int>(adjacency.size());
}

class UnionFind {
public:
    explicit UnionFind(std::size_t count) : parent_(count)
    {
        std::iota(parent_.begin(), parent_.end(), 0);
    }
    int find(int value)
    {
        int root = value;
        while (parent_[root] != root) root = parent_[root];
        while (parent_[value] != value) {
            const int next = parent_[value];
            parent_[value] = root;
            value = next;
        }
        return root;
    }
    void unite(int a, int b)
    {
        const int ra = find(a);
        const int rb = find(b);
        if (ra != rb) parent_[rb] = ra;
    }

private:
    std::vector<int> parent_;
};

// Relative rotation taking camera `from` coordinates to camera `to` coordinates.
Mat3 edgeRelativeRotation(const Edge& edge, int from, int to)
{
    if (edge.first == from && edge.second == to) return edge.relative.rotation;
    if (edge.first == to && edge.second == from) return transpose(edge.relative.rotation);
    return identity3();
}

// Unit world direction from the first camera centre to the second. The relative
// translation lives in the second camera frame, so its world lift is
// -C2w(second) * t(first->second).
bool edgeWorldDirection(const Edge& edge, const std::vector<Mat3>& rotations, Vec3& direction)
{
    if (norm(edge.relative.translation) < 1e-12) return false;
    const Vec3 world = -(rotations[edge.second] * edge.relative.translation);
    if (!(norm(world) > 1e-12)) return false;
    direction = normalized(world);
    return true;
}

double cauchyCost(double residual, double scale)
{
    const double ratio = residual / scale;
    return scale * scale * std::log1p(ratio * ratio);
}

void irlsRotations(const std::vector<int>& edgeList, const std::vector<Edge>& edges, int viewCount,
                   double kernelDeg, int iterations, std::vector<Mat3>& rotations)
{
    for (int iteration = 0; iteration < iterations; ++iteration) {
        // Graduated non-convexity: start wide enough to average through a bad tree,
        // finish at the fixed Cauchy scale.
        const double scale =
            iteration < 12
                ? kernelDeg + (20.0 - kernelDeg) *
                                  std::exp(-static_cast<double>(iteration) / 4.0)
                : kernelDeg;
        std::vector<Mat3> sums(static_cast<std::size_t>(viewCount));
        std::vector<double> weights(static_cast<std::size_t>(viewCount), 1.0);
        for (int index = 0; index < viewCount; ++index) sums[index] = rotations[index];
        for (const int index : edgeList) {
            const Edge& edge = edges[index];
            const Mat3 predictedSecond =
                rotations[edge.first] * transpose(edge.relative.rotation);
            const Mat3 predictedFirst = rotations[edge.second] * edge.relative.rotation;
            const double residual = rotationAngle(rotations[edge.second], predictedSecond);
            const double ratio = residual / scale;
            const double weight = 1.0 / (1.0 + ratio * ratio);
            for (int k = 0; k < 9; ++k) {
                sums[edge.second].m[k] += predictedSecond.m[k] * weight;
                sums[edge.first].m[k] += predictedFirst.m[k] * weight;
            }
            weights[edge.second] += weight;
            weights[edge.first] += weight;
        }
        double maximumChange = 0.0;
        for (int index = 0; index < viewCount; ++index) {
            for (int k = 0; k < 9; ++k) sums[index].m[k] /= weights[index];
            const Mat3 next = orthonormalize(sums[index], rotations[index]);
            maximumChange = std::max(maximumChange, rotationAngle(rotations[index], next));
            rotations[index] = next;
        }
        if (maximumChange < 1e-7) break;
    }
}

struct RotationFit {
    bool ok = false;
    std::string decision;
    std::vector<Mat3> rotations;
    std::vector<char> inlier; // indexed by global edge index
    int inlierCount = 0;
    int restarts = 0;
    double rmsDeg = 0.0;
    double p90Deg = 0.0;
    double maxDeg = 0.0;
    double robustCost = 0.0;
};

bool buildSpanningTree(const std::vector<int>& edgeList, const std::vector<Edge>& edges,
                       const std::vector<int>& support, int viewCount, int seedEdge,
                       std::vector<Mat3>& rotations)
{
    std::vector<int> order = edgeList;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (support[a] != support[b]) return support[a] > support[b];
        if (edges[a].weight != edges[b].weight) return edges[a].weight > edges[b].weight;
        if (edges[a].sampson != edges[b].sampson) return edges[a].sampson < edges[b].sampson;
        return a < b;
    });
    rotations.assign(static_cast<std::size_t>(viewCount), identity3());
    std::vector<char> visited(static_cast<std::size_t>(viewCount), 0);
    const Edge& seed = edges[seedEdge];
    rotations[seed.first] = identity3();
    rotations[seed.second] = transpose(seed.relative.rotation);
    visited[seed.first] = 1;
    visited[seed.second] = 1;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const int index : order) {
            const Edge& edge = edges[index];
            if (visited[edge.first] && !visited[edge.second]) {
                rotations[edge.second] = rotations[edge.first] *
                                         transpose(edge.relative.rotation);
                visited[edge.second] = 1;
                changed = true;
            } else if (visited[edge.second] && !visited[edge.first]) {
                rotations[edge.first] = rotations[edge.second] * edge.relative.rotation;
                visited[edge.first] = 1;
                changed = true;
            }
        }
    }
    for (const char value : visited) {
        if (!value) return false;
    }
    return true;
}

std::vector<int> maximumWeightTree(const std::vector<int>& edgeList,
                                   const std::vector<Edge>& edges, int viewCount)
{
    std::vector<int> order = edgeList;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (edges[a].weight != edges[b].weight) return edges[a].weight > edges[b].weight;
        if (edges[a].sampson != edges[b].sampson) return edges[a].sampson < edges[b].sampson;
        return a < b;
    });
    UnionFind unionFind(static_cast<std::size_t>(viewCount));
    std::vector<int> tree;
    for (const int index : order) {
        if (unionFind.find(edges[index].first) == unionFind.find(edges[index].second)) {
            continue;
        }
        unionFind.unite(edges[index].first, edges[index].second);
        tree.push_back(index);
        if (tree.size() == static_cast<std::size_t>(viewCount - 1)) break;
    }
    return tree;
}

bool rotationsFromTree(const std::vector<int>& tree, const std::vector<Edge>& edges,
                       int viewCount, std::vector<Mat3>& rotations)
{
    if (tree.empty()) return false;
    rotations.assign(static_cast<std::size_t>(viewCount), identity3());
    std::vector<char> visited(static_cast<std::size_t>(viewCount), 0);
    const Edge& seed = edges[tree.front()];
    rotations[seed.first] = identity3();
    rotations[seed.second] = transpose(seed.relative.rotation);
    visited[seed.first] = 1;
    visited[seed.second] = 1;
    bool changed = true;
    while (changed) {
        changed = false;
        for (const int index : tree) {
            const Edge& edge = edges[index];
            if (visited[edge.first] && !visited[edge.second]) {
                rotations[edge.second] =
                    rotations[edge.first] * transpose(edge.relative.rotation);
                visited[edge.second] = 1;
                changed = true;
            } else if (visited[edge.second] && !visited[edge.first]) {
                rotations[edge.first] = rotations[edge.second] * edge.relative.rotation;
                visited[edge.first] = 1;
                changed = true;
            }
        }
    }
    for (const char value : visited) {
        if (!value) return false;
    }
    return true;
}

RotationFit makeRotationFit(const std::vector<Mat3>& rotations,
                            const std::vector<int>& edgeList,
                            const std::vector<Edge>& edges, int viewCount,
                            const GlobalSfmOptions& options)
{
    (void)viewCount;
    RotationFit fit;
    fit.rotations = rotations;
    fit.inlier.assign(edges.size(), 0);
    double squared = 0.0;
    std::vector<double> values;
    for (const int index : edgeList) {
        const Edge& edge = edges[index];
        const double residual = rotationAngle(
            rotations[edge.second],
            rotations[edge.first] * transpose(edge.relative.rotation));
        fit.robustCost += cauchyCost(residual, options.rotationKernelDeg);
        if (residual <= options.rotationGateDeg) {
            fit.inlier[index] = 1;
            ++fit.inlierCount;
            squared += residual * residual;
            values.push_back(residual);
        }
    }
    if (!values.empty()) {
        std::sort(values.begin(), values.end());
        fit.rmsDeg = std::sqrt(squared / static_cast<double>(values.size()));
        fit.p90Deg = values[static_cast<std::size_t>(0.9 * (values.size() - 1))];
        fit.maxDeg = values.back();
    }
    fit.ok = fit.inlierCount >= 2;
    fit.decision = fit.ok ? "rotation_consensus" : "rotation_consensus_too_small";
    return fit;
}

void polishRotationCandidate(RotationFit& fit, const std::vector<int>& edgeList,
                             const std::vector<Edge>& edges, int viewCount,
                             const GlobalSfmOptions& options)
{
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<int> inliers;
        for (const int index : edgeList) {
            if (fit.inlier[index]) inliers.push_back(index);
        }
        if (inliers.size() < 2) break;
        irlsRotations(inliers, edges, viewCount, options.rotationKernelDeg, 20,
                      fit.rotations);
        RotationFit next =
            makeRotationFit(fit.rotations, edgeList, edges, viewCount, options);
        next.restarts = fit.restarts;
        bool same = true;
        for (const int index : edgeList) {
            if (next.inlier[index] != fit.inlier[index]) {
                same = false;
                break;
            }
        }
        fit = std::move(next);
        if (same) break;
    }
}

RotationFit estimateRotations(const std::vector<int>& edgeList,
                              const std::vector<Edge>& edges, int viewCount,
                              const GlobalSfmOptions& options, int maxCandidates = 1,
                              std::vector<RotationFit>* candidateOutput = nullptr)
{
    RotationFit empty;
    empty.inlier.assign(edges.size(), 0);
    if (edgeList.size() < 2) {
        empty.decision = "insufficient_rotation_edges";
        return empty;
    }

    // Cycle support is only an initialization priority. It never removes an edge from
    // the joint IRLS solve; the gated candidate is a separate hypothesis, not a filter
    // applied to the robust candidate.
    std::vector<int> support(edges.size(), 0);
    std::vector<std::vector<int>> pairEdge(
        static_cast<std::size_t>(viewCount),
        std::vector<int>(static_cast<std::size_t>(viewCount), -1));
    for (const int index : edgeList) {
        pairEdge[edges[index].first][edges[index].second] = index;
        pairEdge[edges[index].second][edges[index].first] = index;
    }
    for (int a = 0; a < viewCount; ++a) {
        for (int b = a + 1; b < viewCount; ++b) {
            for (int c = b + 1; c < viewCount; ++c) {
                const int ab = pairEdge[a][b];
                const int bc = pairEdge[b][c];
                const int ac = pairEdge[a][c];
                if (ab < 0 || bc < 0 || ac < 0) continue;
                const Mat3 predicted = edgeRelativeRotation(edges[bc], b, c) *
                                       edgeRelativeRotation(edges[ab], a, b);
                if (rotationAngle(edgeRelativeRotation(edges[ac], a, c), predicted) <=
                    options.rotationGateDeg) {
                    ++support[ab];
                    ++support[bc];
                    ++support[ac];
                }
            }
        }
    }

    std::vector<int> ordered = edgeList;
    std::sort(ordered.begin(), ordered.end(), [&](int a, int b) {
        if (support[a] != support[b]) return support[a] > support[b];
        if (edges[a].weight != edges[b].weight) return edges[a].weight > edges[b].weight;
        if (edges[a].sampson != edges[b].sampson) return edges[a].sampson < edges[b].sampson;
        return a < b;
    });

    std::vector<std::size_t> seedPositions;
    if (ordered.size() <= 64) {
        // Small graphs are cheap: seed the joint solve from every edge, so the
        // alternative consensus is not missed by a sparse seed sample.
        for (std::size_t index = 0; index < ordered.size(); ++index) {
            seedPositions.push_back(index);
        }
    } else {
        const std::size_t firstBatch = std::min<std::size_t>(12, ordered.size());
        for (std::size_t index = 0; index < firstBatch; ++index) {
            seedPositions.push_back(index);
        }
        const int spread =
            std::max(1, options.rotationRestarts - static_cast<int>(firstBatch));
        for (int index = 0; index < spread; ++index) {
            const std::size_t position =
                std::min(ordered.size() - 1,
                         static_cast<std::size_t>((static_cast<long long>(index) *
                                                  static_cast<long long>(ordered.size())) /
                                                 spread));
            seedPositions.push_back(position);
        }
    }
    std::sort(seedPositions.begin(), seedPositions.end());
    seedPositions.erase(std::unique(seedPositions.begin(), seedPositions.end()),
                        seedPositions.end());

    std::vector<RotationFit> raw;
    std::vector<RotationFit> frozenCandidates;
    int restarts = 0;
    const auto addFrozenFromTree = [&](const std::vector<Mat3>& treeRotations) {
        const RotationFit gated =
            makeRotationFit(treeRotations, edgeList, edges, viewCount, options);
        std::vector<int> subset;
        for (const int index : edgeList) {
            if (gated.inlier[index]) subset.push_back(index);
        }
        if (subset.size() < 2) return;
        std::vector<Mat3> refined = treeRotations;
        irlsRotations(subset, edges, viewCount, options.rotationKernelDeg, 20, refined);
        RotationFit frozen;
        frozen.rotations = refined;
        frozen.inlier.assign(edges.size(), 0);
        double squared = 0.0;
        std::vector<double> values;
        for (const int index : subset) {
            frozen.inlier[index] = 1;
            ++frozen.inlierCount;
            const Edge& edge = edges[index];
            const double residual = rotationAngle(
                refined[edge.second],
                refined[edge.first] * transpose(edge.relative.rotation));
            squared += residual * residual;
            values.push_back(residual);
            frozen.robustCost += cauchyCost(residual, options.rotationKernelDeg);
        }
        std::sort(values.begin(), values.end());
        frozen.rmsDeg = std::sqrt(squared / static_cast<double>(subset.size()));
        frozen.p90Deg = values[static_cast<std::size_t>(0.9 * (values.size() - 1))];
        frozen.maxDeg = values.back();
        frozen.ok = true;
        frozen.decision = "rotation_frozen_consensus";
        frozen.restarts = 0;
        bool duplicate = false;
        for (const RotationFit& existing : frozenCandidates) {
            int intersection = 0;
            int unionCount = 0;
            for (const int index : edgeList) {
                const bool a = frozen.inlier[index] != 0;
                const bool b = existing.inlier[index] != 0;
                if (a || b) ++unionCount;
                if (a && b) ++intersection;
            }
            if (unionCount > 0 &&
                static_cast<double>(intersection) / static_cast<double>(unionCount) >
                    0.95) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) frozenCandidates.push_back(frozen);
        raw.push_back(std::move(frozen));
    };
    {
        // The maximum-weight spanning tree is the historical greedy hypothesis. Keep
        // it as a frozen candidate: refine rotations on the tree-consistent set
        // without letting IRLS re-expand the consensus. The held-out tracks decide
        // whether this alternative interpretation is the physically consistent one.
        const std::vector<int> weightTree =
            maximumWeightTree(edgeList, edges, viewCount);
        std::vector<Mat3> treeRotations;
        if (weightTree.size() == static_cast<std::size_t>(viewCount - 1) &&
            rotationsFromTree(weightTree, edges, viewCount, treeRotations)) {
            addFrozenFromTree(treeRotations);
        }
    }
    {
        // Also keep the BFS weight hypothesis (the exact previous greedy growth rule):
        // a few strongest seeds grown through the heaviest available edges, with no
        // cycle-support ordering.
        std::vector<int> zeroSupport(edges.size(), 0);
        std::vector<int> weightOrder = edgeList;
        std::sort(weightOrder.begin(), weightOrder.end(), [&](int a, int b) {
            if (edges[a].weight != edges[b].weight) {
                return edges[a].weight > edges[b].weight;
            }
            if (edges[a].sampson != edges[b].sampson) {
                return edges[a].sampson < edges[b].sampson;
            }
            return a < b;
        });
        const std::size_t weightSeedCount =
            std::min<std::size_t>(4, weightOrder.size());
        for (std::size_t seed = 0; seed < weightSeedCount; ++seed) {
            std::vector<Mat3> tree;
            if (buildSpanningTree(edgeList, edges, zeroSupport, viewCount,
                                  weightOrder[seed], tree)) {
                addFrozenFromTree(tree);
            }
        }
    }
    for (const std::size_t position : seedPositions) {
        std::vector<Mat3> tree;
        if (!buildSpanningTree(edgeList, edges, support, viewCount, ordered[position],
                               tree)) {
            continue;
        }
        ++restarts;
        {
            std::vector<Mat3> rotations = tree;
            irlsRotations(edgeList, edges, viewCount, options.rotationKernelDeg, 30,
                          rotations);
            RotationFit candidate =
                makeRotationFit(rotations, edgeList, edges, viewCount, options);
            candidate.restarts = restarts;
            if (candidate.ok) raw.push_back(std::move(candidate));
        }
        {
            RotationFit gated =
                makeRotationFit(tree, edgeList, edges, viewCount, options);
            std::vector<int> subset;
            for (const int index : edgeList) {
                if (gated.inlier[index]) subset.push_back(index);
            }
            if (subset.size() >= 2) {
                std::vector<Mat3> rotations = tree;
                irlsRotations(subset, edges, viewCount, options.rotationKernelDeg, 20,
                              rotations);
                RotationFit candidate =
                    makeRotationFit(rotations, edgeList, edges, viewCount, options);
                candidate.restarts = restarts;
                if (candidate.ok) raw.push_back(std::move(candidate));
            }
        }
    }
    if (raw.empty()) {
        empty.decision = "rotation_initialization_failed";
        return empty;
    }
    std::sort(raw.begin(), raw.end(), [](const RotationFit& a, const RotationFit& b) {
        if (a.inlierCount != b.inlierCount) return a.inlierCount > b.inlierCount;
        if (a.robustCost != b.robustCost) return a.robustCost < b.robustCost;
        return a.p90Deg < b.p90Deg;
    });

    std::vector<RotationFit> kept;
    const std::size_t maxKept =
        static_cast<std::size_t>(std::max(2, maxCandidates * 3));
    for (RotationFit& candidate : raw) {
        bool duplicate = false;
        for (const RotationFit& existing : kept) {
            int intersection = 0;
            int unionCount = 0;
            for (const int index : edgeList) {
                const bool a = candidate.inlier[index] != 0;
                const bool b = existing.inlier[index] != 0;
                if (a || b) ++unionCount;
                if (a && b) ++intersection;
            }
            if (unionCount == 0 ||
                static_cast<double>(intersection) / static_cast<double>(unionCount) >
                    0.95) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        candidate.restarts = restarts;
        polishRotationCandidate(candidate, edgeList, edges, viewCount, options);
        if (candidate.ok) kept.push_back(std::move(candidate));
        if (kept.size() >= maxKept) break;
    }
    if (kept.empty()) {
        empty.decision = "rotation_initialization_failed";
        return empty;
    }
    std::sort(kept.begin(), kept.end(), [](const RotationFit& a, const RotationFit& b) {
        if (a.inlierCount != b.inlierCount) return a.inlierCount > b.inlierCount;
        if (a.robustCost != b.robustCost) return a.robustCost < b.robustCost;
        return a.p90Deg < b.p90Deg;
    });
    if (candidateOutput != nullptr) {
        candidateOutput->clear();
        const std::size_t count = std::min<std::size_t>(
            kept.size(), static_cast<std::size_t>(std::max(1, maxCandidates)));
        for (std::size_t index = 0; index < count; ++index) {
            candidateOutput->push_back(kept[index]);
        }
        for (const RotationFit& frozen : frozenCandidates) {
            bool present = false;
            for (const RotationFit& existing : *candidateOutput) {
                int intersection = 0;
                int unionCount = 0;
                for (const int index : edgeList) {
                    const bool a = frozen.inlier[index] != 0;
                    const bool b = existing.inlier[index] != 0;
                    if (a || b) ++unionCount;
                    if (a && b) ++intersection;
                }
                if (unionCount > 0 &&
                    static_cast<double>(intersection) /
                            static_cast<double>(unionCount) >
                        0.95) {
                    present = true;
                    break;
                }
            }
            if (!present) candidateOutput->push_back(frozen);
        }
    }
    RotationFit best = kept.front();
    best.ok = best.inlierCount >= 2;
    best.decision = best.ok ? "rotation_consensus" : "rotation_consensus_too_small";
    return best;
}

struct TranslationFit {
    bool ok = false;
    std::string decision;
    std::vector<Vec3> centers;
    double rms = 0.0;
    double minEigenvalue = 0.0;
    double maxEigenvalue = 0.0;
    double condition = 0.0;
    int nullity = 0;
    double negativeScaleFraction = 0.0;
    int edgeCount = 0;
};

TranslationFit solveTranslation(const std::vector<int>& edgeIndices,
                                const std::vector<Edge>& edges,
                                const std::vector<Mat3>& rotations, int viewCount,
                                const GlobalSfmOptions& options)
{
    TranslationFit fit;
    std::vector<int> valid;
    std::vector<Vec3> directions;
    for (const int index : edgeIndices) {
        Vec3 direction;
        if (!edgeWorldDirection(edges[index], rotations, direction)) continue;
        valid.push_back(index);
        directions.push_back(direction);
    }
    fit.edgeCount = static_cast<int>(valid.size());
    if (valid.size() < static_cast<std::size_t>(viewCount - 1)) {
        fit.decision = "insufficient_translation_edges";
        return fit;
    }
    std::vector<std::vector<int>> adjacency(static_cast<std::size_t>(viewCount));
    for (const int index : valid) {
        adjacency[edges[index].first].push_back(edges[index].second);
        adjacency[edges[index].second].push_back(edges[index].first);
    }
    if (!connected(adjacency)) {
        fit.decision = "translation_graph_disconnected";
        return fit;
    }

    // Perpendicular constraints P_e (C_second - C_first) = 0. With the root centre
    // pinned this removes the three translation gauge directions. The homogeneous
    // scale is the only remaining gauge; the eigen-spectrum of B^T B therefore
    // certifies rank and conditioning under the actual gauge.
    const int variables = 3 * (viewCount - 1);
    std::vector<std::vector<double>> matrixB(2 * valid.size(),
                                             std::vector<double>(static_cast<std::size_t>(variables), 0.0));
    const auto addBlock = [&](int row, int camera, const Vec3& value, double sign) {
        if (camera == 0) return;
        const int base = 3 * (camera - 1);
        matrixB[static_cast<std::size_t>(row)][static_cast<std::size_t>(base + 0)] += sign * value.x;
        matrixB[static_cast<std::size_t>(row)][static_cast<std::size_t>(base + 1)] += sign * value.y;
        matrixB[static_cast<std::size_t>(row)][static_cast<std::size_t>(base + 2)] += sign * value.z;
    };
    for (std::size_t k = 0; k < valid.size(); ++k) {
        const Edge& edge = edges[valid[k]];
        const Vec3 direction = directions[k];
        Vec3 axis = std::fabs(direction.x) < 0.9 ? Vec3{1.0, 0.0, 0.0}
                                                 : Vec3{0.0, 1.0, 0.0};
        Vec3 u = cross(direction, axis);
        if (norm(u) < 1e-12) {
            axis = Vec3{0.0, 0.0, 1.0};
            u = cross(direction, axis);
        }
        if (norm(u) < 1e-12) {
            fit.decision = "translation_direction_degenerate";
            return fit;
        }
        u = normalized(u);
        const Vec3 v = cross(direction, u);
        const int row = 2 * static_cast<int>(k);
        addBlock(row, edge.second, u, 1.0);
        addBlock(row, edge.first, u, -1.0);
        addBlock(row + 1, edge.second, v, 1.0);
        addBlock(row + 1, edge.first, v, -1.0);
    }
    std::vector<std::vector<double>> normal(static_cast<std::size_t>(variables),
                                            std::vector<double>(static_cast<std::size_t>(variables), 0.0));
    for (const auto& row : matrixB) {
        for (int a = 0; a < variables; ++a) {
            if (row[static_cast<std::size_t>(a)] == 0.0) continue;
            for (int b = 0; b < variables; ++b) {
                normal[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] +=
                    row[static_cast<std::size_t>(a)] * row[static_cast<std::size_t>(b)];
            }
        }
    }
    std::vector<std::vector<double>> eigenvectors;
    std::vector<double> eigenvalues;
    try {
        eigenvalues = jacobiEigen(normal, eigenvectors);
    } catch (const std::exception&) {
        fit.decision = "translation_eigen_failed";
        return fit;
    }
    for (double& value : eigenvalues) {
        if (value < 0.0) value = 0.0;
    }
    const double maximum = std::max(1e-30, eigenvalues.back());
    const double rankTolerance =
        std::max(options.translationRankEps * maximum, 1e-14);
    int nullity = 0;
    for (const double value : eigenvalues) {
        if (value <= rankTolerance) ++nullity;
    }
    fit.maxEigenvalue = maximum;
    fit.minEigenvalue = eigenvalues.front();
    fit.nullity = nullity;
    if (nullity > 1 || nullity >= variables) {
        fit.decision = "translation_rank_deficient";
        return fit;
    }
    const double smallestNonzero = eigenvalues[static_cast<std::size_t>(nullity)];
    fit.condition = std::sqrt(maximum / std::max(smallestNonzero, 1e-300));
    if (!(fit.condition <= options.translationMaxCondition)) {
        fit.decision = "translation_ill_conditioned";
        return fit;
    }

    std::vector<Vec3> centers(static_cast<std::size_t>(viewCount), {0.0, 0.0, 0.0});
    for (int camera = 1; camera < viewCount; ++camera) {
        const int base = 3 * (camera - 1);
        centers[static_cast<std::size_t>(camera)] = {
            eigenvectors[static_cast<std::size_t>(base + 0)][0],
            eigenvectors[static_cast<std::size_t>(base + 1)][0],
            eigenvectors[static_cast<std::size_t>(base + 2)][0]};
    }
    const auto scalesOf = [&]() {
        std::vector<double> scales(valid.size(), 0.0);
        for (std::size_t k = 0; k < valid.size(); ++k) {
            const Edge& edge = edges[valid[k]];
            scales[k] = dot(centers[static_cast<std::size_t>(edge.second)] -
                                centers[static_cast<std::size_t>(edge.first)],
                            directions[k]);
        }
        return scales;
    };
    std::vector<double> scales = scalesOf();
    double sum = std::accumulate(scales.begin(), scales.end(), 0.0);
    if (!(sum > 0.0)) {
        for (Vec3& center : centers) center = center * -1.0;
        scales = scalesOf();
        sum = std::accumulate(scales.begin(), scales.end(), 0.0);
    }
    if (!(sum > 0.0)) {
        fit.decision = "translation_scale_degenerate";
        return fit;
    }
    std::vector<double> positive;
    for (const double scale : scales) {
        if (scale > 0.0) positive.push_back(scale);
    }
    if (positive.empty()) {
        fit.decision = "translation_scale_degenerate";
        return fit;
    }
    std::sort(positive.begin(), positive.end());
    double median = positive[positive.size() / 2];
    if (!(median > 1e-12)) {
        fit.decision = "translation_scale_degenerate";
        return fit;
    }
    for (Vec3& center : centers) center = center * (1.0 / median);
    scales = scalesOf();
    int negative = 0;
    for (const double scale : scales) {
        if (scale < 0.0) ++negative;
    }
    fit.negativeScaleFraction = static_cast<double>(negative) /
                                static_cast<double>(valid.size());
    if (fit.negativeScaleFraction > 0.5) {
        fit.decision = "translation_scale_sign_inconsistent";
        return fit;
    }

    // Weighted alternating least squares from the certified shape. The per-edge scale
    // is eliminated analytically (one-sided projection), so this is the same
    // perpendicular objective with robust weights.
    for (int iteration = 0; iteration < 30; ++iteration) {
        scales = scalesOf();
        std::vector<std::vector<double>> equations(
            static_cast<std::size_t>(variables),
            std::vector<double>(static_cast<std::size_t>(variables), 0.0));
        std::vector<double> rhs(static_cast<std::size_t>(variables), 0.0);
        for (std::size_t k = 0; k < valid.size(); ++k) {
            const Edge& edge = edges[valid[k]];
            const Vec3 direction = directions[k];
            const double rawScale = scales[k];
            const double lambda = std::max(0.0, rawScale);
            const Vec3 residual = centers[static_cast<std::size_t>(edge.second)] -
                                  centers[static_cast<std::size_t>(edge.first)] -
                                  direction * rawScale;
            const double ratio = norm(residual) / options.translationKernel;
            const double weight = 1.0 / (1.0 + ratio * ratio);
            const Vec3 target = direction * lambda;
            for (int axis = 0; axis < 3; ++axis) {
                const double value = axis == 0 ? target.x : axis == 1 ? target.y : target.z;
                const int a = edge.first == 0 ? -1 : 3 * (edge.first - 1) + axis;
                const int b = edge.second == 0 ? -1 : 3 * (edge.second - 1) + axis;
                if (a >= 0) {
                    equations[static_cast<std::size_t>(a)][static_cast<std::size_t>(a)] += weight;
                    rhs[static_cast<std::size_t>(a)] -= weight * value;
                }
                if (b >= 0) {
                    equations[static_cast<std::size_t>(b)][static_cast<std::size_t>(b)] += weight;
                    rhs[static_cast<std::size_t>(b)] += weight * value;
                }
                if (a >= 0 && b >= 0) {
                    equations[static_cast<std::size_t>(a)][static_cast<std::size_t>(b)] -= weight;
                    equations[static_cast<std::size_t>(b)][static_cast<std::size_t>(a)] -= weight;
                }
            }
        }
        for (int index = 0; index < variables; ++index) {
            equations[static_cast<std::size_t>(index)][static_cast<std::size_t>(index)] += 1e-12;
        }
        std::vector<double> solution;
        if (!choleskySolve(equations, rhs, solution)) {
            fit.decision = "translation_solve_failed";
            return fit;
        }
        double change = 0.0;
        for (int camera = 1; camera < viewCount; ++camera) {
            const int base = 3 * (camera - 1);
            const Vec3 next{solution[static_cast<std::size_t>(base + 0)],
                            solution[static_cast<std::size_t>(base + 1)],
                            solution[static_cast<std::size_t>(base + 2)]};
            change = std::max(change, norm(next - centers[static_cast<std::size_t>(camera)]));
            centers[static_cast<std::size_t>(camera)] = next;
        }
        if (change < 1e-10) break;
    }

    scales = scalesOf();
    positive.clear();
    for (const double scale : scales) {
        if (scale > 0.0) positive.push_back(scale);
    }
    if (positive.empty()) {
        fit.decision = "translation_scale_degenerate";
        return fit;
    }
    std::sort(positive.begin(), positive.end());
    median = positive[positive.size() / 2];
    if (!(median > 1e-12)) {
        fit.decision = "translation_scale_degenerate";
        return fit;
    }
    for (Vec3& center : centers) center = center * (1.0 / median);
    scales = scalesOf();
    double squared = 0.0;
    for (std::size_t k = 0; k < valid.size(); ++k) {
        const Edge& edge = edges[valid[k]];
        const double lambda = std::max(0.0, scales[k]);
        const Vec3 residual = centers[static_cast<std::size_t>(edge.second)] -
                              centers[static_cast<std::size_t>(edge.first)] -
                              directions[k] * lambda;
        squared += dot(residual, residual);
    }
    fit.rms = std::sqrt(squared / static_cast<double>(valid.size()));
    if (!(fit.rms <= options.translationGate)) {
        fit.decision = "translation_graph_inconsistent";
        return fit;
    }
    fit.centers = std::move(centers);
    fit.ok = true;
    fit.decision = "translation_certified";
    return fit;
}

struct TrackData {
    std::vector<std::pair<int, int>> observations; // image index, keypoint index
};

std::vector<TrackData> buildTracks(const std::vector<ImageFeatures>& features,
                                   const std::vector<VerifiedPair>& pairs,
                                   const std::vector<int>& edgeOfPair,
                                   const std::vector<char>& edgeInlier, int viewCount)
{
    std::vector<std::size_t> offsets(static_cast<std::size_t>(viewCount) + 1, 0);
    for (int index = 0; index < viewCount; ++index) {
        offsets[static_cast<std::size_t>(index) + 1] =
            offsets[static_cast<std::size_t>(index)] +
            features[static_cast<std::size_t>(index)].keypoints.size();
    }
    if (offsets.back() == 0) return {};
    UnionFind unionFind(offsets.back());
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const int edge = edgeOfPair[pairIndex];
        if (edge < 0 || !edgeInlier[static_cast<std::size_t>(edge)]) continue;
        const VerifiedPair& pair = pairs[pairIndex];
        if (pair.first >= features.size() || pair.second >= features.size()) continue;
        const std::size_t count =
            std::min(pair.firstIndices.size(), pair.secondIndices.size());
        for (std::size_t index = 0; index < count; ++index) {
            const std::uint32_t a = pair.firstIndices[index];
            const std::uint32_t b = pair.secondIndices[index];
            if (a >= features[pair.first].keypoints.size() ||
                b >= features[pair.second].keypoints.size()) {
                continue;
            }
            unionFind.unite(
                static_cast<int>(offsets[pair.first] + a),
                static_cast<int>(offsets[pair.second] + b));
        }
    }
    std::unordered_map<int, std::vector<std::pair<int, int>>> grouped;
    for (int image = 0; image < viewCount; ++image) {
        for (std::size_t keypoint = 0;
             keypoint < features[static_cast<std::size_t>(image)].keypoints.size();
             ++keypoint) {
            const int root = unionFind.find(
                static_cast<int>(offsets[static_cast<std::size_t>(image)] + keypoint));
            grouped[root].push_back({image, static_cast<int>(keypoint)});
        }
    }
    std::vector<TrackData> tracks;
    tracks.reserve(grouped.size());
    for (auto& [root, observations] : grouped) {
        (void)root;
        std::sort(observations.begin(), observations.end());
        std::vector<std::pair<int, int>> unique;
        for (const auto& observation : observations) {
            if (unique.empty() || unique.back().first != observation.first) {
                unique.push_back(observation);
            }
        }
        if (unique.size() < 2) continue;
        TrackData track;
        track.observations = std::move(unique);
        tracks.push_back(std::move(track));
    }
    std::sort(tracks.begin(), tracks.end(), [](const TrackData& a, const TrackData& b) {
        if (a.observations.front() != b.observations.front()) {
            return a.observations.front() < b.observations.front();
        }
        return a.observations.size() < b.observations.size();
    });
    return tracks;
}

bool triangulateTrack(const TrackData& track, const std::vector<SfmImage>& images,
                      const std::vector<ImageFeatures>& features, Vec3& world,
                      std::vector<double>& errors)
{
    if (track.observations.size() < 2) return false;
    int bestA = -1;
    int bestB = -1;
    double bestBaseline = -1.0;
    for (std::size_t a = 0; a < track.observations.size(); ++a) {
        for (std::size_t b = a + 1; b < track.observations.size(); ++b) {
            const Vec3 centerA =
                poseCenter(images[static_cast<std::size_t>(track.observations[a].first)]
                               .camera.worldToCamera);
            const Vec3 centerB =
                poseCenter(images[static_cast<std::size_t>(track.observations[b].first)]
                               .camera.worldToCamera);
            const double baseline = norm(centerA - centerB);
            if (baseline > bestBaseline) {
                bestBaseline = baseline;
                bestA = static_cast<int>(a);
                bestB = static_cast<int>(b);
            }
        }
    }
    if (bestA < 0 || bestB < 0 || !(bestBaseline > 0.0)) return false;
    const int imageA = track.observations[static_cast<std::size_t>(bestA)].first;
    const int keyA = track.observations[static_cast<std::size_t>(bestA)].second;
    const int imageB = track.observations[static_cast<std::size_t>(bestB)].first;
    const int keyB = track.observations[static_cast<std::size_t>(bestB)].second;
    const Camera& cameraA = images[static_cast<std::size_t>(imageA)].camera;
    const Camera& cameraB = images[static_cast<std::size_t>(imageB)].camera;
    if (!triangulatePoint(cameraA.intrinsics, cameraA.worldToCamera, cameraB.intrinsics,
                          cameraB.worldToCamera,
                          {features[static_cast<std::size_t>(imageA)].keypoints[static_cast<std::size_t>(keyA)].x,
                           features[static_cast<std::size_t>(imageA)].keypoints[static_cast<std::size_t>(keyA)].y},
                          {features[static_cast<std::size_t>(imageB)].keypoints[static_cast<std::size_t>(keyB)].x,
                           features[static_cast<std::size_t>(imageB)].keypoints[static_cast<std::size_t>(keyB)].y},
                          world)) {
        return false;
    }
    errors.clear();
    for (const auto& observation : track.observations) {
        const Camera& camera = images[static_cast<std::size_t>(observation.first)].camera;
        const Vec3 inCamera = camera.worldToCamera.apply(world);
        if (inCamera.z <= minimumCameraDepth) return false;
        const ProjectedPoint projected = project(camera, world);
        if (!projected.valid) return false;
        const FeaturePoint& pixel =
            features[static_cast<std::size_t>(observation.first)]
                .keypoints[static_cast<std::size_t>(observation.second)];
        errors.push_back(std::hypot(projected.u - pixel.x, projected.v - pixel.y));
    }
    return true;
}

std::vector<SfmPoint> buildPoints(const std::vector<TrackData>& tracks,
                                  const std::vector<SfmImage>& images,
                                  const std::vector<ImageFeatures>& features,
                                  double trackGatePx, int& rejected)
{
    std::vector<SfmPoint> points;
    rejected = 0;
    for (const TrackData& track : tracks) {
        Vec3 world;
        std::vector<double> errors;
        if (!triangulateTrack(track, images, features, world, errors)) {
            ++rejected;
            continue;
        }
        bool consistent = true;
        for (const double error : errors) {
            if (error > trackGatePx) {
                consistent = false;
                break;
            }
        }
        if (!consistent) {
            ++rejected;
            continue;
        }
        SfmPoint point;
        point.position = world;
        for (const auto& observation : track.observations) {
            point.observations.push_back(
                {features[static_cast<std::size_t>(observation.first)].imageId,
                 static_cast<std::uint32_t>(observation.second)});
        }
        points.push_back(std::move(point));
    }
    return points;
}

std::vector<BaObservation> buildBaObservations(const std::vector<SfmImage>& images,
                                               const std::vector<SfmPoint>& points,
                                               const std::vector<ImageFeatures>& features)
{
    std::unordered_map<std::uint64_t, std::size_t> imageOfId;
    for (std::size_t index = 0; index < images.size(); ++index) {
        imageOfId[images[index].id] = index;
    }
    std::vector<BaObservation> observations;
    for (std::size_t pointIndex = 0; pointIndex < points.size(); ++pointIndex) {
        for (const TrackObservation& observation : points[pointIndex].observations) {
            const auto found = imageOfId.find(observation.imageId);
            if (found == imageOfId.end()) continue;
            const std::size_t imageIndex = found->second;
            if (observation.keypointIndex >=
                features[imageIndex].keypoints.size()) {
                continue;
            }
            const FeaturePoint& pixel =
                features[imageIndex].keypoints[observation.keypointIndex];
            observations.push_back({imageIndex, pointIndex, {pixel.x, pixel.y}});
        }
    }
    return observations;
}

double percentile(std::vector<double> values, double fraction)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t index = static_cast<std::size_t>(
        std::clamp(fraction, 0.0, 1.0) * static_cast<double>(values.size() - 1));
    return values[index];
}

// ---------------------------------------------------------------------------
// Synthetic controls
// ---------------------------------------------------------------------------

bool buildSyntheticScene(int cameraCount, bool chainOnly, bool disconnected,
                         std::vector<ImageFeatures>& features,
                         std::vector<VerifiedPair>& pairs,
                         std::vector<Camera>& cameras)
{
    constexpr int width = 640;
    constexpr int height = 480;
    constexpr double focal = 800.0;
    std::vector<Rigid3> poses(static_cast<std::size_t>(cameraCount));
    for (int index = 0; index < cameraCount; ++index) {
        const double angle = 2.0 * kPi * index / cameraCount;
        const Vec3 center{5.0 * std::cos(angle), 1.5 * std::sin(angle),
                          5.0 * std::sin(angle)};
        Vec3 forward = normalized(Vec3{0.0, 0.0, 0.0} - center);
        Vec3 right = cross(Vec3{0.0, 1.0, 0.0}, forward);
        if (norm(right) < 1e-9) right = Vec3{1.0, 0.0, 0.0};
        right = normalized(right);
        const Vec3 down = cross(forward, right);
        Mat3 rC2w;
        rC2w.m[0] = right.x; rC2w.m[1] = down.x; rC2w.m[2] = forward.x;
        rC2w.m[3] = right.y; rC2w.m[4] = down.y; rC2w.m[5] = forward.y;
        rC2w.m[6] = right.z; rC2w.m[7] = down.z; rC2w.m[8] = forward.z;
        poses[static_cast<std::size_t>(index)] = poseFromRotationCenter(rC2w, center);
        Camera camera;
        camera.id = static_cast<std::uint64_t>(index + 1);
        camera.width = width;
        camera.height = height;
        camera.intrinsics.model = CameraModel::pinhole;
        camera.intrinsics.fx = focal;
        camera.intrinsics.fy = focal;
        camera.intrinsics.cx = width * 0.5;
        camera.intrinsics.cy = height * 0.5;
        camera.worldToCamera = poses[static_cast<std::size_t>(index)];
        cameras.push_back(camera);
    }
    std::vector<Vec3> points;
    for (int index = 0; index < 60; ++index) {
        const double a = 0.7 * std::sin(index * 1.7);
        const double b = 0.7 * std::cos(index * 2.3);
        const double c = 0.5 * std::sin(index * 0.9 + 0.4);
        points.push_back({a, b, c});
    }
    features.assign(static_cast<std::size_t>(cameraCount), ImageFeatures{});
    std::vector<std::vector<int>> keypointOfPoint(
        static_cast<std::size_t>(cameraCount),
        std::vector<int>(points.size(), -1));
    for (int image = 0; image < cameraCount; ++image) {
        features[static_cast<std::size_t>(image)].imageId =
            static_cast<std::uint64_t>(image + 1);
        features[static_cast<std::size_t>(image)].name =
            "synthetic-" + std::to_string(image);
        features[static_cast<std::size_t>(image)].width = width;
        features[static_cast<std::size_t>(image)].height = height;
        for (std::size_t point = 0; point < points.size(); ++point) {
            const ProjectedPoint projected =
                project(cameras[static_cast<std::size_t>(image)], points[point]);
            if (!projected.valid ||
                !inImage(cameras[static_cast<std::size_t>(image)], projected.u,
                         projected.v)) {
                continue;
            }
            keypointOfPoint[static_cast<std::size_t>(image)][point] =
                static_cast<int>(features[static_cast<std::size_t>(image)]
                                     .keypoints.size());
            features[static_cast<std::size_t>(image)].keypoints.push_back(
                {projected.u, projected.v});
        }
    }
    for (int first = 0; first < cameraCount; ++first) {
        for (int second = first + 1; second < cameraCount; ++second) {
            if (chainOnly && second != first + 1) continue;
            if (disconnected && !(first < cameraCount / 2 && second < cameraCount / 2) &&
                !(first >= cameraCount / 2 && second >= cameraCount / 2)) {
                continue;
            }
            VerifiedPair pair;
            pair.first = static_cast<std::uint64_t>(first);
            pair.second = static_cast<std::uint64_t>(second);
            pair.worldToCameraSecond =
                poses[static_cast<std::size_t>(second)].compose(
                    poses[static_cast<std::size_t>(first)].inverse());
            for (std::size_t point = 0; point < points.size(); ++point) {
                const int a = keypointOfPoint[static_cast<std::size_t>(first)][point];
                const int b = keypointOfPoint[static_cast<std::size_t>(second)][point];
                if (a < 0 || b < 0) continue;
                pair.firstIndices.push_back(static_cast<std::uint32_t>(a));
                pair.secondIndices.push_back(static_cast<std::uint32_t>(b));
            }
            pair.inlierCount = static_cast<int>(pair.firstIndices.size());
            if (pair.inlierCount >= 8) pairs.push_back(std::move(pair));
        }
    }
    return pairs.size() >= static_cast<std::size_t>(cameraCount - 1);
}

bool buildCollinearScene(int cameraCount, std::vector<ImageFeatures>& features,
                         std::vector<VerifiedPair>& pairs,
                         std::vector<Camera>& cameras)
{
    constexpr int width = 1600;
    constexpr int height = 1200;
    constexpr double focal = 800.0;
    std::vector<Rigid3> poses(static_cast<std::size_t>(cameraCount));
    for (int index = 0; index < cameraCount; ++index) {
        Rigid3 pose;
        pose.rotation = identity3();
        pose.translation = Vec3{-static_cast<double>(index), 0.0, 0.0};
        poses[static_cast<std::size_t>(index)] = pose;
        Camera camera;
        camera.id = static_cast<std::uint64_t>(index + 1);
        camera.width = width;
        camera.height = height;
        camera.intrinsics.model = CameraModel::pinhole;
        camera.intrinsics.fx = focal;
        camera.intrinsics.fy = focal;
        camera.intrinsics.cx = width * 0.5;
        camera.intrinsics.cy = height * 0.5;
        camera.worldToCamera = pose;
        cameras.push_back(camera);
    }
    std::vector<Vec3> points;
    for (int index = 0; index < 60; ++index) {
        const double x = -20.0 + 40.0 * static_cast<double>(index % 10) / 9.0;
        const double y = -10.0 + 20.0 * static_cast<double>(index / 10) / 5.0;
        points.push_back({x, y, 50.0});
    }
    features.assign(static_cast<std::size_t>(cameraCount), ImageFeatures{});
    std::vector<std::vector<int>> keypointOfPoint(
        static_cast<std::size_t>(cameraCount),
        std::vector<int>(points.size(), -1));
    for (int image = 0; image < cameraCount; ++image) {
        features[static_cast<std::size_t>(image)].imageId =
            static_cast<std::uint64_t>(image + 1);
        features[static_cast<std::size_t>(image)].name =
            "collinear-" + std::to_string(image);
        features[static_cast<std::size_t>(image)].width = width;
        features[static_cast<std::size_t>(image)].height = height;
        for (std::size_t point = 0; point < points.size(); ++point) {
            const ProjectedPoint projected =
                project(cameras[static_cast<std::size_t>(image)], points[point]);
            if (!projected.valid ||
                !inImage(cameras[static_cast<std::size_t>(image)], projected.u,
                         projected.v)) {
                continue;
            }
            keypointOfPoint[static_cast<std::size_t>(image)][point] =
                static_cast<int>(features[static_cast<std::size_t>(image)]
                                     .keypoints.size());
            features[static_cast<std::size_t>(image)].keypoints.push_back(
                {projected.u, projected.v});
        }
    }
    std::vector<std::pair<int, int>> selected;
    for (int index = 0; index + 1 < cameraCount; ++index) {
        selected.push_back({index, index + 1});
    }
    for (int index = 0; index + 2 < cameraCount; ++index) {
        selected.push_back({index, index + 2});
    }
    selected.push_back({0, cameraCount - 1});
    selected.push_back({0, cameraCount / 2});
    selected.push_back({cameraCount / 2, cameraCount - 1});
    for (const auto& [first, second] : selected) {
        VerifiedPair pair;
        pair.first = static_cast<std::uint64_t>(first);
        pair.second = static_cast<std::uint64_t>(second);
        pair.worldToCameraSecond =
            poses[static_cast<std::size_t>(second)].compose(
                poses[static_cast<std::size_t>(first)].inverse());
        for (std::size_t point = 0; point < points.size(); ++point) {
            const int a = keypointOfPoint[static_cast<std::size_t>(first)][point];
            const int b = keypointOfPoint[static_cast<std::size_t>(second)][point];
            if (a < 0 || b < 0) continue;
            pair.firstIndices.push_back(static_cast<std::uint32_t>(a));
            pair.secondIndices.push_back(static_cast<std::uint32_t>(b));
        }
        pair.inlierCount = static_cast<int>(pair.firstIndices.size());
        if (pair.inlierCount >= 8) pairs.push_back(std::move(pair));
    }
    return pairs.size() == static_cast<std::size_t>(2 * cameraCount);
}

bool buildConventionScene(std::vector<ImageFeatures>& features,
                          std::vector<VerifiedPair>& pairs,
                          std::vector<Camera>& cameras)
{
    constexpr int width = 1600;
    constexpr int height = 1200;
    constexpr double focal = 800.0;
    const std::array<Vec3, 3> centers = {
        Vec3{0.0, 0.0, 0.0}, Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}};
    std::vector<Rigid3> poses;
    for (int index = 0; index < 3; ++index) {
        Rigid3 pose;
        pose.rotation = identity3();
        pose.translation = centers[static_cast<std::size_t>(index)] * -1.0;
        poses.push_back(pose);
        Camera camera;
        camera.id = static_cast<std::uint64_t>(index + 1);
        camera.width = width;
        camera.height = height;
        camera.intrinsics.model = CameraModel::pinhole;
        camera.intrinsics.fx = focal;
        camera.intrinsics.fy = focal;
        camera.intrinsics.cx = width * 0.5;
        camera.intrinsics.cy = height * 0.5;
        camera.worldToCamera = pose;
        cameras.push_back(camera);
    }
    std::vector<Vec3> points;
    for (int index = 0; index < 40; ++index) {
        const double x = -1.0 + 2.0 * static_cast<double>(index % 8) / 7.0;
        const double y = -1.0 + 2.0 * static_cast<double>(index / 8) / 4.0;
        points.push_back({x, y, 5.0});
    }
    features.assign(3, ImageFeatures{});
    std::vector<std::vector<int>> keypointOfPoint(3, std::vector<int>(points.size(), -1));
    for (int image = 0; image < 3; ++image) {
        features[static_cast<std::size_t>(image)].imageId =
            static_cast<std::uint64_t>(image + 1);
        features[static_cast<std::size_t>(image)].name =
            "convention-" + std::to_string(image);
        features[static_cast<std::size_t>(image)].width = width;
        features[static_cast<std::size_t>(image)].height = height;
        for (std::size_t point = 0; point < points.size(); ++point) {
            const ProjectedPoint projected =
                project(cameras[static_cast<std::size_t>(image)], points[point]);
            if (!projected.valid ||
                !inImage(cameras[static_cast<std::size_t>(image)], projected.u,
                         projected.v)) {
                continue;
            }
            keypointOfPoint[static_cast<std::size_t>(image)][point] =
                static_cast<int>(features[static_cast<std::size_t>(image)]
                                     .keypoints.size());
            features[static_cast<std::size_t>(image)].keypoints.push_back(
                {projected.u, projected.v});
        }
    }
    for (int first = 0; first < 3; ++first) {
        for (int second = first + 1; second < 3; ++second) {
            VerifiedPair pair;
            pair.first = static_cast<std::uint64_t>(first);
            pair.second = static_cast<std::uint64_t>(second);
            pair.worldToCameraSecond =
                poses[static_cast<std::size_t>(second)].compose(
                    poses[static_cast<std::size_t>(first)].inverse());
            for (std::size_t point = 0; point < points.size(); ++point) {
                const int a = keypointOfPoint[static_cast<std::size_t>(first)][point];
                const int b = keypointOfPoint[static_cast<std::size_t>(second)][point];
                if (a < 0 || b < 0) continue;
                pair.firstIndices.push_back(static_cast<std::uint32_t>(a));
                pair.secondIndices.push_back(static_cast<std::uint32_t>(b));
            }
            pair.inlierCount = static_cast<int>(pair.firstIndices.size());
            if (pair.inlierCount >= 8) pairs.push_back(std::move(pair));
        }
    }
    return pairs.size() == 3;
}

void makeHighestWeightTreeWrong(std::vector<VerifiedPair>& pairs, int cameraCount)
{
    for (int index = 0; index + 1 < cameraCount; ++index) {
        for (VerifiedPair& pair : pairs) {
            const bool forward = pair.first == static_cast<std::uint64_t>(index) &&
                                 pair.second == static_cast<std::uint64_t>(index + 1);
            const bool reverse = pair.second == static_cast<std::uint64_t>(index) &&
                                 pair.first == static_cast<std::uint64_t>(index + 1);
            if (!forward && !reverse) continue;
            pair.worldToCameraSecond.rotation =
                rotationAboutX(90.0) * pair.worldToCameraSecond.rotation;
            pair.inlierCount = 1000;
            pair.meanSampsonError = 0.1;
            break;
        }
    }
}

} // namespace

bool initializeGlobalSfm(const std::vector<ImageFeatures>& features,
                         const std::vector<VerifiedPair>& pairs,
                         const std::vector<Camera>& cameras,
                         const GlobalSfmOptions& options, SfmModel& model,
                         GlobalSfmReport& report)
{
    report = GlobalSfmReport{};
    const int viewCount = static_cast<int>(features.size());
    report.views = viewCount;
    if (viewCount < options.minViews || cameras.size() != features.size()) {
        report.decision = "insufficient_views";
        return false;
    }

    std::vector<std::vector<int>> adjacency(static_cast<std::size_t>(viewCount));
    std::vector<Edge> edges;
    std::vector<int> edgeOfPair(pairs.size(), -1);
    for (std::size_t pairIndex = 0; pairIndex < pairs.size(); ++pairIndex) {
        const VerifiedPair& pair = pairs[pairIndex];
        if (pair.first >= features.size() || pair.second >= features.size() ||
            pair.first == pair.second || pair.inlierCount <= 0) {
            continue;
        }
        const int first = static_cast<int>(pair.first);
        const int second = static_cast<int>(pair.second);
        edgeOfPair[pairIndex] = static_cast<int>(edges.size());
        edges.push_back({first, second, pair.worldToCameraSecond, pair.inlierCount,
                         pair.meanSampsonError});
        adjacency[static_cast<std::size_t>(first)].push_back(second);
        adjacency[static_cast<std::size_t>(second)].push_back(first);
    }
    report.edges = static_cast<int>(edges.size());
    const int requiredEdges = std::max(options.minEdges, viewCount - 1);
    if (edges.size() < static_cast<std::size_t>(requiredEdges)) {
        report.decision = "insufficient_edges";
        return false;
    }
    if (!connected(adjacency)) {
        report.decision = "disconnected_graph";
        return false;
    }

    // Deterministic maximum-weight spanning tree. Its complement is the only valid
    // validation set: removing non-tree edges cannot disconnect the fit graph, so
    // every validation edge is a genuine held-out constraint.
    std::vector<int> order(edges.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (edges[a].weight != edges[b].weight) return edges[a].weight > edges[b].weight;
        if (edges[a].sampson != edges[b].sampson) return edges[a].sampson < edges[b].sampson;
        return a < b;
    });
    std::vector<char> inTree(edges.size(), 0);
    UnionFind treeUnion(static_cast<std::size_t>(viewCount));
    int treeEdges = 0;
    for (const int index : order) {
        if (treeUnion.find(edges[index].first) == treeUnion.find(edges[index].second)) {
            continue;
        }
        treeUnion.unite(edges[index].first, edges[index].second);
        inTree[index] = 1;
        if (++treeEdges == viewCount - 1) break;
    }
    if (treeEdges != viewCount - 1) {
        report.decision = "disconnected_graph";
        return false;
    }
    std::vector<int> nonTree;
    for (std::size_t index = 0; index < edges.size(); ++index) {
        if (!inTree[index]) nonTree.push_back(static_cast<int>(index));
    }
    if (nonTree.empty()) {
        report.decision = "insufficient_validation_edges";
        return false;
    }
    std::vector<char> validation(edges.size(), 0);
    // Stratify the held-out set across edge quality instead of taking a contiguous
    // slice: a cluster of weak pairs must not own the whole validation partition.
    std::vector<int> nonTreeOrdered = nonTree;
    std::sort(nonTreeOrdered.begin(), nonTreeOrdered.end(), [&](int a, int b) {
        if (edges[a].weight != edges[b].weight) return edges[a].weight > edges[b].weight;
        if (edges[a].sampson != edges[b].sampson) return edges[a].sampson < edges[b].sampson;
        return a < b;
    });
    const int stride = std::max(1, options.heldOutStride);
    for (std::size_t index = 0; index < nonTreeOrdered.size();
         index += static_cast<std::size_t>(stride)) {
        validation[static_cast<std::size_t>(nonTreeOrdered[index])] = 1;
    }
    int validationCount = 0;
    for (const char value : validation) validationCount += value;
    for (std::size_t index = 0;
         index < nonTreeOrdered.size() && validationCount < options.minHeldOutEdges; ++index) {
        if (!validation[static_cast<std::size_t>(nonTreeOrdered[index])]) {
            validation[static_cast<std::size_t>(nonTreeOrdered[index])] = 1;
            ++validationCount;
        }
    }
    const int maximumValidation = std::max(1, static_cast<int>(edges.size()) / 3);
    if (validationCount > maximumValidation) {
        int kept = 0;
        for (std::size_t index = 0; index < edges.size(); ++index) {
            if (!validation[index]) continue;
            if ((kept % 2) == 1) validation[index] = 0;
            ++kept;
        }
        validationCount = 0;
        for (const char value : validation) validationCount += value;
    }
    if (validationCount < options.minHeldOutEdges) {
        report.decision = "insufficient_validation_edges";
        return false;
    }
    std::vector<int> fitEdgeList;
    std::vector<int> heldOutEdgeList;
    for (std::size_t index = 0; index < edges.size(); ++index) {
        (validation[index] ? heldOutEdgeList : fitEdgeList).push_back(static_cast<int>(index));
    }
    report.fitEdges = static_cast<int>(fitEdgeList.size());
    report.heldOutEdges = static_cast<int>(heldOutEdgeList.size());

    const RotationFit fitRotations = estimateRotations(fitEdgeList, edges, viewCount, options);
    if (!fitRotations.ok) {
        report.decision = fitRotations.decision;
        return false;
    }
    report.rotationFitRmsDeg = fitRotations.rmsDeg;
    report.rotationFitInlierEdges = fitRotations.inlierCount;
    const bool trace = std::getenv("ARCMESH_GLOBAL_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr,
                     "[global] views=%d edges=%zu fit=%zu heldout=%zu fit_inliers=%d "
                     "fit_rms=%.4f fit_p90=%.4f\n",
                     viewCount, edges.size(), fitEdgeList.size(), heldOutEdgeList.size(),
                     fitRotations.inlierCount, fitRotations.rmsDeg, fitRotations.p90Deg);
        for (const int index : fitEdgeList) {
            if (fitRotations.inlier[static_cast<std::size_t>(index)]) continue;
            const Edge& edge = edges[index];
            const double residual = rotationAngle(
                fitRotations.rotations[static_cast<std::size_t>(edge.second)],
                fitRotations.rotations[static_cast<std::size_t>(edge.first)] *
                    transpose(edge.relative.rotation));
            std::fprintf(stderr,
                         "[global] fit_outlier %s-%s weight=%d sampson=%.3f residual=%.4f\n",
                         features[static_cast<std::size_t>(edge.first)].name.c_str(),
                         features[static_cast<std::size_t>(edge.second)].name.c_str(),
                         edge.weight, edge.sampson, residual);
        }
    }
    std::vector<double> heldOutResiduals;
    for (const int index : heldOutEdgeList) {
        const Edge& edge = edges[index];
        heldOutResiduals.push_back(rotationAngle(
            fitRotations.rotations[static_cast<std::size_t>(edge.second)],
            fitRotations.rotations[static_cast<std::size_t>(edge.first)] *
                transpose(edge.relative.rotation)));
    }
    if (trace) {
        for (std::size_t index = 0; index < heldOutEdgeList.size(); ++index) {
            const Edge& edge = edges[heldOutEdgeList[index]];
            std::fprintf(stderr,
                         "[global] heldout %s-%s weight=%d sampson=%.3f residual=%.4f\n",
                         features[static_cast<std::size_t>(edge.first)].name.c_str(),
                         features[static_cast<std::size_t>(edge.second)].name.c_str(),
                         edge.weight, edge.sampson, heldOutResiduals[index]);
        }
    }
    std::sort(heldOutResiduals.begin(), heldOutResiduals.end());
    const double heldOutMean =
        std::accumulate(heldOutResiduals.begin(), heldOutResiduals.end(), 0.0) /
        static_cast<double>(heldOutResiduals.size());
    const double heldOutMedian =
        heldOutResiduals[heldOutResiduals.size() / 2];
    const double heldOutP90 =
        heldOutResiduals[static_cast<std::size_t>(
            0.9 * static_cast<double>(heldOutResiduals.size() - 1))];
    int heldOutInliers = 0;
    for (const double residual : heldOutResiduals) {
        if (residual <= options.rotationHeldOutGateDeg) ++heldOutInliers;
    }
    const double heldOutFraction = static_cast<double>(heldOutInliers) /
                                   static_cast<double>(heldOutResiduals.size());
    report.rotationHeldOutMeanDeg = heldOutMean;
    report.rotationHeldOutMedianDeg = heldOutMedian;
    report.rotationHeldOutP90Deg = heldOutP90;
    report.rotationHeldOutInlierFraction = heldOutFraction;
    if (heldOutMedian > options.rotationHeldOutGateDeg || heldOutFraction < 0.6) {
        report.decision = "rotation_validation_failed";
        return false;
    }

    std::vector<int> allEdges(edges.size());
    std::iota(allEdges.begin(), allEdges.end(), 0);
    std::vector<RotationFit> candidates;
    const RotationFit finalRotations =
        estimateRotations(allEdges, edges, viewCount, options, 12, &candidates);
    if (!finalRotations.ok || candidates.empty()) {
        report.decision = finalRotations.decision;
        return false;
    }
    if (trace) {
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            const RotationFit& candidate = candidates[index];
            std::fprintf(stderr,
                         "[global] candidate %zu inliers=%d rms=%.4f p90=%.4f "
                         "restarts=%d\n",
                         index, candidate.inlierCount, candidate.rmsDeg,
                         candidate.p90Deg, candidate.restarts);
        }
    }

    const auto buildCandidate = [&](const RotationFit& candidate,
                                    SfmModel& outputModel,
                                    GlobalSfmReport& outputReport) -> bool {
        outputReport = report;
        outputReport.rotationRmsDeg = candidate.rmsDeg;
        outputReport.rotationP90Deg = candidate.p90Deg;
        outputReport.rotationMaxDeg = candidate.maxDeg;
        outputReport.inlierEdges = candidate.inlierCount;
        outputReport.edgesRemoved = static_cast<int>(edges.size()) - candidate.inlierCount;
        outputReport.rotationRestartsUsed = candidate.restarts;

        // The final candidate must also close the held-out edge set. This is
        // gauge-invariant and catches a consensus that differs from the training fit.
        std::vector<double> candidateHeldOutResiduals;
        for (const int index : heldOutEdgeList) {
            const Edge& edge = edges[index];
            candidateHeldOutResiduals.push_back(rotationAngle(
                candidate.rotations[static_cast<std::size_t>(edge.second)],
                candidate.rotations[static_cast<std::size_t>(edge.first)] *
                    transpose(edge.relative.rotation)));
        }
        std::sort(candidateHeldOutResiduals.begin(), candidateHeldOutResiduals.end());
        const double candidateHeldOutMedian =
            candidateHeldOutResiduals[candidateHeldOutResiduals.size() / 2];
        int candidateHeldOutInliers = 0;
        for (const double residual : candidateHeldOutResiduals) {
            if (residual <= options.rotationHeldOutGateDeg) ++candidateHeldOutInliers;
        }
        const double candidateHeldOutFraction =
            static_cast<double>(candidateHeldOutInliers) /
            static_cast<double>(candidateHeldOutResiduals.size());
        if (candidateHeldOutMedian > options.rotationHeldOutGateDeg ||
            candidateHeldOutFraction < 0.6) {
            if (trace) {
                std::fprintf(stderr,
                             "[global] candidate held-out rotation median=%.4f "
                             "fraction=%.3f\n",
                             candidateHeldOutMedian, candidateHeldOutFraction);
            }
            outputReport.decision = "rotation_validation_failed";
            return false;
        }

        std::vector<double> inlierResiduals;
        for (const int index : allEdges) {
            if (!candidate.inlier[static_cast<std::size_t>(index)]) continue;
            const Edge& edge = edges[index];
            inlierResiduals.push_back(rotationAngle(
                candidate.rotations[static_cast<std::size_t>(edge.second)],
                candidate.rotations[static_cast<std::size_t>(edge.first)] *
                    transpose(edge.relative.rotation)));
        }
        if (!inlierResiduals.empty()) {
            const double mean = std::accumulate(inlierResiduals.begin(),
                                                inlierResiduals.end(), 0.0) /
                                static_cast<double>(inlierResiduals.size());
            double variance = 0.0;
            for (const double value : inlierResiduals) {
                variance += (value - mean) * (value - mean);
            }
            outputReport.rotationSigmaDeg =
                std::sqrt(variance / static_cast<double>(inlierResiduals.size()));
        }

        std::vector<int> finalInlierEdges;
        for (const int index : allEdges) {
            if (candidate.inlier[static_cast<std::size_t>(index)]) {
                finalInlierEdges.push_back(index);
            }
        }
        const TranslationFit translation = solveTranslation(
            finalInlierEdges, edges, candidate.rotations, viewCount, options);
        outputReport.translationRms = translation.rms;
        outputReport.translationMinEigenvalue = translation.minEigenvalue;
        outputReport.translationMaxEigenvalue = translation.maxEigenvalue;
        outputReport.translationCondition = translation.condition;
        outputReport.translationNullity = translation.nullity;
        outputReport.translationNegativeScaleFraction =
            translation.negativeScaleFraction;
        if (!translation.ok) {
            outputReport.decision = translation.decision;
            return false;
        }

        outputModel.images.resize(static_cast<std::size_t>(viewCount));
        for (int index = 0; index < viewCount; ++index) {
            outputModel.images[static_cast<std::size_t>(index)].id =
                features[static_cast<std::size_t>(index)].imageId;
            outputModel.images[static_cast<std::size_t>(index)].name =
                features[static_cast<std::size_t>(index)].name;
            outputModel.images[static_cast<std::size_t>(index)].camera =
                cameras[static_cast<std::size_t>(index)];
            outputModel.images[static_cast<std::size_t>(index)].registered = true;
            outputModel.images[static_cast<std::size_t>(index)].camera.worldToCamera =
                poseFromRotationCenter(
                    candidate.rotations[static_cast<std::size_t>(index)],
                    translation.centers[static_cast<std::size_t>(index)]);
        }
        outputModel.registeredCount = viewCount;
        outputModel.points.clear();
        if (trace) {
            for (int index = 0; index < viewCount; ++index) {
                const Rigid3& pose =
                    outputModel.images[static_cast<std::size_t>(index)].camera.worldToCamera;
                const Vec3 center = poseCenter(pose);
                std::fprintf(stderr,
                             "[global] cam %s center %.12g %.12g %.12g rot",
                             outputModel.images[static_cast<std::size_t>(index)].name.c_str(),
                             center.x, center.y, center.z);
                for (int k = 0; k < 9; ++k) {
                    std::fprintf(stderr, " %.12g", pose.rotation.m[k]);
                }
                std::fprintf(stderr, "\n");
            }
        }

        const std::vector<TrackData> tracks =
            buildTracks(features, pairs, edgeOfPair, candidate.inlier, viewCount);
        outputReport.tracks = static_cast<int>(tracks.size());
        if (tracks.empty()) {
            outputReport.decision = "insufficient_tracks";
            return false;
        }
        const int trackStride = std::max(1, options.heldOutStride);
        std::vector<TrackData> fitTracks;
        std::vector<TrackData> heldOutTracks;
        for (std::size_t index = 0; index < tracks.size(); ++index) {
            if (index % static_cast<std::size_t>(trackStride) == 0) {
                heldOutTracks.push_back(tracks[index]);
            } else {
                fitTracks.push_back(tracks[index]);
            }
        }
        if (heldOutTracks.size() < static_cast<std::size_t>(options.minHeldOutTracks)) {
            outputReport.decision = "insufficient_held_out_tracks";
            return false;
        }
        int rejected = 0;
        outputModel.points = buildPoints(fitTracks, outputModel.images, features,
                                         options.trackGatePx, rejected);
        outputReport.points = static_cast<int>(outputModel.points.size());
        if (outputModel.points.size() < static_cast<std::size_t>(options.minPoints)) {
            outputReport.decision = "insufficient_triangulated_points";
            return false;
        }

        BaOptions ba;
        ba.maxIterations = options.baIterations;
        ba.refineSharedIntrinsics = false;
        const std::vector<BaObservation> fitObservations =
            buildBaObservations(outputModel.images, outputModel.points, features);
        const BaResult fit =
            bundleAdjust(outputModel.images, outputModel.points, fitObservations, ba);
        const BaResult fitStats =
            reprojectionStats(outputModel.images, outputModel.points, fitObservations);
        outputReport.fitMeanReprojection = fitStats.meanReprojectionError;
        outputReport.fitMedianReprojection = fitStats.medianReprojectionError;
        if (!fit.ok || !fitStats.ok) {
            outputReport.decision = "global_ba_failed";
            return false;
        }

        std::vector<double> heldOutErrors;
        int heldOutFailed = 0;
        for (const TrackData& track : heldOutTracks) {
            Vec3 world;
            std::vector<double> errors;
            if (!triangulateTrack(track, outputModel.images, features, world, errors)) {
                ++heldOutFailed;
                continue;
            }
            heldOutErrors.insert(heldOutErrors.end(), errors.begin(), errors.end());
        }
        outputReport.heldOutTracks = static_cast<int>(heldOutTracks.size());
        if (heldOutErrors.empty()) {
            outputReport.decision = "held_out_track_failed";
            return false;
        }
        const double heldOutTrackMean =
            std::accumulate(heldOutErrors.begin(), heldOutErrors.end(), 0.0) /
            static_cast<double>(heldOutErrors.size());
        const double heldOutTrackP90 = percentile(heldOutErrors, 0.9);
        int heldOutPass = 0;
        for (const double error : heldOutErrors) {
            if (error <= options.heldOutTrackGatePx) ++heldOutPass;
        }
        const double heldOutPassFraction =
            static_cast<double>(heldOutPass) / static_cast<double>(heldOutErrors.size());
        outputReport.heldOutMeanReprojection = heldOutTrackMean;
        outputReport.heldOutP90Reprojection = heldOutTrackP90;
        outputReport.heldOutPassFraction = heldOutPassFraction;
        if (heldOutTrackMean > options.heldOutTrackGatePx ||
            heldOutPassFraction < options.heldOutTrackPassFraction ||
            heldOutFailed > static_cast<int>(heldOutTracks.size() / 5)) {
            outputReport.decision = "held_out_track_failed";
            return false;
        }

        outputModel.points = buildPoints(tracks, outputModel.images, features,
                                         options.trackGatePx, rejected);
        outputReport.points = static_cast<int>(outputModel.points.size());
        if (outputModel.points.size() < static_cast<std::size_t>(options.minPoints)) {
            outputReport.decision = "insufficient_triangulated_points";
            return false;
        }
        const std::vector<BaObservation> allObservations =
            buildBaObservations(outputModel.images, outputModel.points, features);
        const BaResult final =
            bundleAdjust(outputModel.images, outputModel.points, allObservations, ba);
        const BaResult finalStats =
            reprojectionStats(outputModel.images, outputModel.points, allObservations);
        outputReport.meanReprojection = finalStats.meanReprojectionError;
        outputReport.medianReprojection = finalStats.medianReprojectionError;
        if (!final.ok || !finalStats.ok ||
            !(finalStats.meanReprojectionError <=
              options.finalMeanReprojectionGatePx) ||
            !(finalStats.medianReprojectionError <=
              options.finalMedianReprojectionGatePx)) {
            outputReport.decision = "global_ba_failed";
            return false;
        }
        outputReport.ok = true;
        outputReport.decision = "accepted_global_initialization";
        return true;
    };

    SfmModel chosenModel;
    GlobalSfmReport chosenReport;
    GlobalSfmReport firstFailure;
    std::string firstFailureDecision;
    bool haveFailure = false;
    bool sameFailure = true;
    bool accepted = false;
    for (std::size_t index = 0; index < candidates.size(); ++index) {
        SfmModel candidateModel;
        GlobalSfmReport candidateReport;
        if (buildCandidate(candidates[index], candidateModel, candidateReport)) {
            chosenModel = std::move(candidateModel);
            chosenReport = std::move(candidateReport);
            accepted = true;
            if (trace) {
                std::fprintf(stderr, "[global] accepted candidate %zu\n", index);
            }
            break;
        }
        if (trace) {
            std::fprintf(stderr, "[global] candidate %zu rejected: %s\n", index,
                         candidateReport.decision.c_str());
        }
        if (!haveFailure) {
            firstFailure = std::move(candidateReport);
            firstFailureDecision = firstFailure.decision;
            haveFailure = true;
        } else if (candidateReport.decision != firstFailureDecision) {
            sameFailure = false;
        }
    }
    if (!accepted) {
        if (haveFailure) {
            report = std::move(firstFailure);
        }
        report.ok = false;
        report.decision = sameFailure ? firstFailureDecision
                                      : "no_track_consistent_global_model";
        return false;
    }
    model = std::move(chosenModel);
    report = std::move(chosenReport);
    return true;
}

bool globalSfmSelfTest(std::string& detail)
{
    std::ostringstream out;
    bool ok = true;
    bool firstCase = true;

    const auto appendCase = [&](const char* name, bool pass, const GlobalSfmReport& report,
                                const std::string& extra = std::string()) {
        if (!firstCase) out << ",";
        firstCase = false;
        out << "{\"name\":\"" << name << "\",\"pass\":" << (pass ? "true" : "false")
            << ",\"decision\":\"" << report.decision << "\",\"views\":" << report.views
            << ",\"edges\":" << report.edges << ",\"fit_edges\":" << report.fitEdges
            << ",\"held_out_edges\":" << report.heldOutEdges
            << ",\"tracks\":" << report.tracks
            << ",\"inlier_edges\":" << report.inlierEdges
            << ",\"rotation_rms_deg\":" << report.rotationRmsDeg
            << ",\"rotation_held_out_mean_deg\":" << report.rotationHeldOutMeanDeg
            << ",\"translation_nullity\":" << report.translationNullity
            << ",\"translation_condition\":" << report.translationCondition
            << ",\"points\":" << report.points
            << ",\"held_out_tracks\":" << report.heldOutTracks
            << ",\"held_out_mean_reproj\":" << report.heldOutMeanReprojection
            << ",\"mean_reproj\":" << report.meanReprojection;
        if (!extra.empty()) out << "," << extra;
        out << "}";
    };

    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildSyntheticScene(8, false, false, features, pairs, cameras);
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, GlobalSfmOptions{}, model, report);
        const bool pass = accepted && report.views == 8 && report.points >= 30 &&
                          report.rotationRmsDeg < 1.0 && report.meanReprojection < 1.0;
        ok = ok && pass;
        appendCase("synthetic_recoverable", pass, report);
    }
    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildSyntheticScene(6, true, false, features, pairs, cameras);
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, GlobalSfmOptions{}, model, report);
        const bool pass = !accepted && (report.decision == "insufficient_edges" ||
                                        report.decision == "insufficient_validation_edges" ||
                                        report.decision == "translation_rank_deficient");
        ok = ok && pass;
        appendCase("synthetic_weak_graph", pass, report);
    }
    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildSyntheticScene(8, false, true, features, pairs, cameras);
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, GlobalSfmOptions{}, model, report);
        const bool pass = !accepted && (report.decision == "disconnected_graph" ||
                                        report.decision == "insufficient_edges");
        ok = ok && pass;
        appendCase("synthetic_disconnected", pass, report);
    }
    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildSyntheticScene(8, false, false, features, pairs, cameras);
        makeHighestWeightTreeWrong(pairs, 8);
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, GlobalSfmOptions{}, model, report);
        const bool pass = accepted && report.inlierEdges >= 20 &&
                          report.rotationRmsDeg < 1.0 && report.meanReprojection < 1.0;
        ok = ok && pass;
        appendCase("synthetic_adversarial_wrong_tree", pass, report);
    }
    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildCollinearScene(10, features, pairs, cameras);
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, GlobalSfmOptions{}, model, report);
        const bool pass = !accepted && report.decision == "translation_rank_deficient";
        ok = ok && pass;
        appendCase("synthetic_rank_deficient_enough_edges", pass, report);
    }
    {
        std::vector<ImageFeatures> features;
        std::vector<VerifiedPair> pairs;
        std::vector<Camera> cameras;
        buildConventionScene(features, pairs, cameras);
        GlobalSfmOptions options;
        options.heldOutStride = 5;
        options.minHeldOutEdges = 1;
        options.minHeldOutTracks = 6;
        SfmModel model;
        GlobalSfmReport report;
        const bool accepted =
            initializeGlobalSfm(features, pairs, cameras, options, model, report);
        bool directionsOk = false;
        if (accepted && model.images.size() == 3) {
            const Rigid3& firstPose = model.images[0].camera.worldToCamera;
            const Vec3 center0 = poseCenter(firstPose);
            const Vec3 center1 = poseCenter(model.images[1].camera.worldToCamera);
            const Vec3 center2 = poseCenter(model.images[2].camera.worldToCamera);
            const Vec3 dir1 = normalized(firstPose.rotation * (center1 - center0));
            const Vec3 dir2 = normalized(firstPose.rotation * (center2 - center0));
            directionsOk = dot(dir1, Vec3{1.0, 0.0, 0.0}) > 0.99 &&
                           std::fabs(dot(dir1, Vec3{0.0, 1.0, 0.0})) < 0.05 &&
                           dot(dir2, Vec3{0.0, 1.0, 0.0}) > 0.99 &&
                           std::fabs(dot(dir2, Vec3{1.0, 0.0, 0.0})) < 0.05;
        }
        const bool pass = accepted && directionsOk;
        ok = ok && pass;
        appendCase("synthetic_direction_convention", pass, report,
                   std::string("\"directions_ok\":") + (directionsOk ? "true" : "false"));
    }

    detail = out.str();
    return ok;
}

} // namespace arcmesh::sfm
