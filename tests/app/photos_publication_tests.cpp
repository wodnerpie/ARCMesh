#include "app/photos_publication.h"

#include <chrono>
#include <iostream>

namespace fs = std::filesystem;
using namespace arcmesh::app::photos;

void require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main()
{
    const std::string valid = R"({"triangles":200,"components":20,"largest_component_faces":180,"largest_component_face_fraction":0.9,"boundary_edges":100,"non_manifold_edges":4})";
    const auto accepted = assess(valid);
    require(accepted.passed, "inclusive limits must pass");
    const auto reject = [&](std::string key, std::string replacement) {
        auto text = valid;
        text.replace(text.find(key), key.size(), replacement);
        require(!assess(text).passed, "invalid audit admitted");
    };
    reject("\"boundary_edges\":100,", "");
    reject(",\"non_manifold_edges\":4", "");
    reject("100", "101");
    reject("100", "-1");
    reject("100", "1.25");
    reject("100", "1e100");
    reject("100", "false");
    reject("100", "0,\"boundary_edges\":123");
    reject("4}", "5}");
    reject("4}", "4} garbage");
    reject("0.9", "1.1");
    reject("20,", "21,");
    reject("180", "179");
    const auto fragmented = assess(R"({"triangles":200,"components":2,"largest_component_faces":120,"largest_component_face_fraction":0.6,"boundary_edges":0,"non_manifold_edges":0})");
    require(!fragmented.passed, "two closed substantial pieces cannot pass");

    // Reliable-geometry sparse-check parsing/aggregation (manifest depth details).
    const auto sparseOf = [](const std::vector<double>& meanRelatives) {
        std::string text;
        for (const double value : meanRelatives) {
            text += "\"detail\":\"sparse check on 100 points: median 0.01, p95 0.02, mean relative " +
                    std::to_string(value) + ", backend cpu\"";
        }
        return parseSparseCheck(text);
    };
    const auto accurate = sparseOf({0.02, 0.03, 0.04, 0.03, 0.02, 0.05, 0.03, 0.04, 0.02, 0.03});
    require(accurate.views == 10, "sparse check view count");
    require(accurate.medianMeanRelative > 0.029 && accurate.medianMeanRelative < 0.031,
            "sparse check median");
    require(accurate.p90MeanRelative > 0.039 && accurate.p90MeanRelative < 0.051,
            "sparse check p90 nearest-rank");
    require(!sparseCheckUnreliable(accurate), "accurate agreement must not refuse");
    const auto unreliable = sparseOf({0.07, 0.08, 0.19, 0.06, 0.09, 0.20, 0.07, 0.08, 0.06, 0.21});
    require(sparseCheckUnreliable(unreliable),
            "joint median+p90 disagreement must refuse");
    const auto medianOnly = sparseOf({0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09});
    require(!sparseCheckUnreliable(medianOnly),
            "median alone above its limit must not refuse (joint clause)");
    const auto fewViews = sparseOf({0.09, 0.19});
    require(!sparseCheckUnreliable(fewViews), "too few sparse-check views must not refuse");
    require(parseSparseCheck("no depth stages here").views == 0,
            "empty sparse check parses to zero views");

    const auto root = fs::current_path() / ("photos publication " +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    for (int scenario = 0; scenario < 4; ++scenario) {
        const auto parent = root / std::to_string(scenario);
        const auto stage = parent / "run-candidate";
        require(fs::create_directories(stage), "staging collision");
        std::ofstream(stage / "mesh.ply") << "diagnostic";
        const auto path = stage.generic_string();
        std::ofstream(stage / "manifest.json")
            << "{\"run\":{\"directory\":\"" << path << "\"},\"stages\":[]}";
        std::ofstream(stage / "run-provenance.json")
            << "{\"run\":\"" << path << "\",\"images\":\"" << path << "/images\"}";
        const auto destination = finish(stage, scenario != 1, scenario != 2,
                                        scenario == 3 ? fragmented : accepted);
        require(fs::exists(parent / "run") == (scenario == 0), "partial output published");
        require(fs::exists(destination / "mesh.ply") && !fs::exists(stage), "output lost");
        for (const bool manifest : {true, false}) {
            std::ifstream in(destination / (manifest ? "manifest.json" : "run-provenance.json"));
            std::string text;
            std::getline(in, text);
            require(text.find(destination.generic_string()) != std::string::npos, "stale run path");
            if (!manifest) {
                require(text.find(path + "/images") != std::string::npos, "input path changed");
            }
        }
    }
    std::cout << "Photos audit, publication and refusal checks passed\n";
}
