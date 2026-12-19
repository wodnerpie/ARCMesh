#include "sfm/verify_opencv.h"

#include <iostream>
#include <string>

namespace {

bool require(bool condition, const std::string& name, int& failures)
{
    if (!condition) {
        std::cerr << "FAIL " << name << '\n';
        ++failures;
    } else {
        std::cout << "ok " << name << '\n';
    }
    return condition;
}

arcmesh::sfm::PairRefitGate gate(std::size_t supported, double baselineRatio,
                                 double angleDeg, double meanSampson)
{
    arcmesh::sfm::PairRefitGate value;
    value.supported = supported;
    value.baselineRatio = baselineRatio;
    value.medianAngleDeg = angleDeg;
    value.meanSampson = meanSampson;
    return value;
}

} // namespace

int main()
{
    using arcmesh::sfm::PairRefitGate;
    using arcmesh::sfm::pairGatePasses;
    using arcmesh::sfm::pairRefitAccepted;
    using arcmesh::sfm::TwoViewOptions;
    TwoViewOptions options;
    int failures = 0;

    const PairRefitGate viable = gate(30, 0.05, 2.0, 0.5);
    const PairRefitGate higherSupportInadmissible = gate(40, 0.001, 2.0, 0.3);
    const PairRefitGate higherSupportAdmissible = gate(40, 0.05, 2.0, 0.3);
    const PairRefitGate equalSupportBetter = gate(30, 0.05, 2.0, 0.3);
    const PairRefitGate equalSupportWorse = gate(30, 0.05, 2.0, 0.7);
    const PairRefitGate angleInadmissible = gate(40, 0.05, 0.5, 0.3);
    const PairRefitGate baselineInadmissible = gate(20, 0.001, 2.0, 0.3);

    require(pairGatePasses(viable, options), "viable original passes", failures);
    require(!pairGatePasses(higherSupportInadmissible, options),
            "higher-support refit with bad baseline fails the gate", failures);
    // RED: the old support-first contract would choose the higher-support refit and then
    // reject the pair. The fallback must retain the viable original instead.
    require(!pairRefitAccepted(viable, higherSupportInadmissible, options),
            "red: higher-support inadmissible refit cannot knock out viable original",
            failures);
    // GREEN: a gate-passing refit with higher support is accepted.
    require(pairRefitAccepted(viable, higherSupportAdmissible, options),
            "green: higher-support admissible refit is accepted", failures);
    require(pairRefitAccepted(viable, equalSupportBetter, options),
            "equal-support lower-Sampson refit is accepted", failures);
    require(!pairRefitAccepted(viable, equalSupportWorse, options),
            "equal-support higher-Sampson refit is rejected", failures);
    require(!pairRefitAccepted(viable, angleInadmissible, options),
            "bad-angle refit cannot knock out viable original", failures);
    require(pairRefitAccepted(baselineInadmissible, higherSupportAdmissible, options),
            "gate-passing refit rescues an inadmissible original", failures);
    require(!pairRefitAccepted(baselineInadmissible, higherSupportInadmissible, options),
            "both inadmissible: no false rescue", failures);

    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "pair-refit admission contract: all checks passed\n";
    return 0;
}
