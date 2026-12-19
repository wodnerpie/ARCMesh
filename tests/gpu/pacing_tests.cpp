// Launch pacing keeps every device dispatch short enough that WDDM can service
// the display between them. The policy is pure arithmetic, so it is checked
// without touching the device; the GPU tests additionally assert that a real
// high-resolution pass never issues one long dispatch.
#include "gpu/runtime.h"

#include <chrono>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using arcmesh::LaunchPacer;
using arcmesh::LaunchPacing;
using arcmesh::LaunchSlice;

namespace {

int failures = 0;

void require(bool condition, const std::string& message)
{
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

void run(const std::string& name, const std::function<void()>& test)
{
    const int before = failures;
    try {
        test();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL: " << name << " threw: " << error.what() << '\n';
    }
    std::cout << (failures == before ? "PASS " : "FAIL ") << name << std::endl;
}

using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::nanoseconds;

// A pass whose launches are all far below the target must grow its slices instead
// of staying at one item per launch: that is what kept a 768x576 sweep from
// issuing hundreds of launches.
void testCheapLaunchesGrow()
{
    const LaunchPacing pacing{milliseconds(8), 1, 512};
    LaunchPacer pacer(576, pacing);
    const nanoseconds measured = microseconds(200);
    std::vector<std::size_t> issued;
    while (const auto slice = pacer.next()) {
        issued.push_back(slice->count);
        pacer.advance(measured, slice->count);
    }
    require(issued.size() <= 12, "cheap launches must not issue one launch per row");
    require(issued.size() >= 2 && issued[1] >= 4 * issued[0], "each step may grow up to 4x");
}

// Work that overshoots the target shrinks the next slice, and work far below it
// grows the next slice, so the pass settles near the target.
void testAdaptsTowardsTarget()
{
    const LaunchPacing pacing{milliseconds(8), 1, 512};
    LaunchPacer pacer(576, pacing);
    const auto first = pacer.next();
    require(first.has_value(), "the pass hands out a first slice");
    pacer.advance(microseconds(200), first->count);
    const std::size_t afterCheap = pacer.sliceSize();
    pacer.advance(milliseconds(80), afterCheap); // far above an 8 ms target
    const std::size_t afterOvershoot = pacer.sliceSize();
    require(afterOvershoot < afterCheap, "an 80 ms launch must shrink the next slice");
    pacer.advance(microseconds(1000), afterOvershoot); // far below the 8 ms target
    require(pacer.sliceSize() > afterOvershoot, "a cheap launch must grow the slice");
}

// The slice budget caps how many launches a pass may issue, and the floor keeps
// a minimum amount of work per launch.
void testSliceBudget()
{
    LaunchPacing pacing{milliseconds(8), 1, 16};
    LaunchPacer pacer(576, pacing);
    require(pacer.sliceSize() >= 36,
            "a 16-slice budget must give at least 576/16 items per slice");
    LaunchPacing wide{milliseconds(8), 64, 512};
    LaunchPacer other(100, wide);
    require(other.sliceSize() >= 64, "the minimum slice is honoured");
    LaunchPacer empty(0, pacing);
    require(empty.finished(), "an empty pass is finished immediately");
    require(!empty.next().has_value(), "an empty pass hands out nothing");
}

// The device-free half of the driving loop: every item is handed out exactly
// once, slices stay in range, and the pass always terminates.
void testCoversEveryItemOnce()
{
    const LaunchPacing pacing{milliseconds(8), 1, 512};
    LaunchPacer pacer(1000, pacing);
    std::vector<int> hits(1000, 0);
    const std::vector<nanoseconds> durations{microseconds(6800), milliseconds(30), milliseconds(2),
                                            milliseconds(12), milliseconds(9)};
    std::size_t steps = 0;
    std::size_t expectedFirst = 0;
    while (const auto slice = pacer.next()) {
        require(slice->first == expectedFirst, "slices are handed out in order");
        require(slice->count > 0, "no empty slice");
        for (std::size_t index = slice->first; index < slice->first + slice->count; ++index) {
            require(index < hits.size(), "slice index stays in range");
            ++hits[index];
        }
        expectedFirst = slice->first + slice->count;
        pacer.advance(durations[steps % durations.size()], slice->count);
        if (++steps >= 4096) {
            require(false, "the pass terminates");
            break;
        }
    }
    require(expectedFirst == 1000, "the slices reach the end of the pass");
    for (std::size_t index = 0; index < hits.size(); ++index) {
        require(hits[index] == 1, "item " + std::to_string(index) + " covered exactly once");
    }
}

// Regression: the pacer once advanced its cursor only when the queued batch was
// drained, so in the steady state it re-handed the same slice and the pass never
// finished. Handing out must retire work regardless of batching, which is what
// keeps the pass bounded.
void testManyInFlightStillFinishes()
{
    for (const std::size_t inFlight : {1u, 2u, 4u, 8u}) {
        LaunchPacing pacing{milliseconds(20), 1, 8192};
        pacing.maxInflight = inFlight;
        LaunchPacer pacer(576, pacing);
        std::size_t items = 0;
        std::size_t slices = 0;
        while (const auto slice = pacer.next()) {
            items += slice->count;
            pacer.advance(microseconds(500), slice->count);
            if (++slices > 10000) {
                require(false, "a " + std::to_string(inFlight) + "-deep batch must not loop");
                break;
            }
        }
        require(items == 576, "every item is handed out with " + std::to_string(inFlight) +
                                  " in flight");
        require(slices <= 8192, "the slice budget is respected with " +
                                    std::to_string(inFlight) + " in flight");
    }
}

// A learned seed (previous pass over the same item count) replaces the
// floor start, clamped to the same floor/total bounds, so a repeated dense
// pass does not re-spend its first launches calibrating from one row.
void testSeededPacerStartsAtSeed()
{
    const LaunchPacing pacing{milliseconds(20), 1, 8192};
    LaunchPacer seeded(208, pacing, 52);
    require(seeded.sliceSize() == 52, "seeded pacer starts at the learned slice");
    LaunchPacer unseeded(208, pacing);
    require(unseeded.sliceSize() < 52, "unseeded pacer still starts at the floor");
    LaunchPacer oversized(208, pacing, 100000);
    require(oversized.sliceSize() == 208, "seed is clamped to the pass total");
    LaunchPacer undersized(576, LaunchPacing{milliseconds(8), 64, 512}, 1);
    require(undersized.sliceSize() >= 64, "seed is clamped up to the slice floor");
    LaunchPacer empty(0, pacing, 52);
    require(empty.sliceSize() == 0 && empty.finished(), "an empty seeded pass stays empty");
    // The seeded pass still covers every item exactly once.
    std::size_t covered = 0;
    while (const auto slice = seeded.next()) {
        covered += slice->count;
    }
    require(covered == 208, "seeded slices still cover the pass exactly");
}

// Seeds are keyed by (tag, total): a slice learned for one pass shape must
// never be offered to a different one.
void testSliceSeedStoreKeys()
{
    arcmesh::SliceSeedStore store;
    require(!store.seed(1, 208).has_value(), "no seed before any pass records one");
    store.record(1, 208, 52);
    require(store.seed(1, 208) == std::optional<std::size_t>{52}, "recorded seed round-trips");
    require(!store.seed(2, 208).has_value(), "a different tag does not see the seed");
    require(!store.seed(1, 104).has_value(), "a different total does not see the seed");
    store.record(1, 208, 0);
    require(store.seed(1, 208) == std::optional<std::size_t>{52},
            "a zero slice never overwrites a learned seed");
    store.record(1, 208, 26);
    require(store.seed(1, 208) == std::optional<std::size_t>{26}, "the latest pass wins");
}

} // namespace

int main()
{
    run("cheap launches grow the slice", testCheapLaunchesGrow);
    run("slice adapts towards the target", testAdaptsTowardsTarget);
    run("slice budget and floor", testSliceBudget);
    run("every item covered exactly once", testCoversEveryItemOnce);
    run("many launches in flight still finish", testManyInFlightStillFinishes);
    run("seeded pacer starts at the learned slice", testSeededPacerStartsAtSeed);
    run("slice seeds are keyed by tag and total", testSliceSeedStoreKeys);
    if (failures != 0) {
        std::cerr << failures << " launch pacing check(s) failed.\n";
        return 1;
    }
    std::cout << "All launch pacing tests passed.\n";
    return 0;
}
