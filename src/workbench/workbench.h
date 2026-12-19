#pragma once

// W4 desktop workbench: shared declarations for the native Win32 slice.
// Everything in src/workbench/ is new W4 code; no existing source is modified.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "geometry/camera.h"
#include "geometry/math.h"
#include "geometry/se3.h"

namespace wb {

// Job notifications posted to the main window (defined once here, used by
// job.cpp and main.cpp).
#ifndef WM_WB_JOB_LINE
#define WM_WB_JOB_LINE (WM_APP + 10) // lParam = new std::wstring(line)
#define WM_WB_JOB_DONE (WM_APP + 11) // lParam = new JobResult
#endif

// ---------------------------------------------------------------------------
// Project / run model
// ---------------------------------------------------------------------------

struct StageInfo {
    std::wstring name;
    std::wstring status;   // succeeded | failed | pending | ...
    std::wstring detail;
    std::vector<std::wstring> artifacts;
};

struct ProjectState {
    std::filesystem::path imagesDir;  // picked photos folder
    std::filesystem::path modelDir;   // COLMAP text model directory
    std::filesystem::path runDir;     // opened run directory

    std::wstring projectName = L"(no project loaded)";
    std::size_t photoCount = 0;
    std::wstring photoError;          // set when the folder read failed

    bool manifestOk = false;
    std::wstring manifestError;
    std::vector<StageInfo> stages;
    int selectedStage = -1;

    // Viewport content
    std::size_t meshVertices = 0;
    std::size_t meshTriangles = 0;
    std::size_t cameraCount = 0;
    std::wstring sceneNote;           // e.g. display decimation note

    // Asset counts for the UI (from model.json / texture.json of the run).
    std::size_t viewCount = 0;      // registered model views (cameras), model.json
    long long bakeViews = -1;       // views actually used by the bake, texture.json
    long long triTexels = -1;       // triangle texels (requested surface), texture.json
    long long triObservedTexels = -1; // observed triangle texels
    double triCoverage = -1.0;      // triObserved/triTexels

    // Typed export result state: the VERIFIED previous successful export (policy,
    // GLB path and sha256, re-hashed on disk) kept separately from the exact LAST
    // ATTEMPT (which may be a refusal). Persisted in the run dir as
    // workbench-state.json so it survives refusal, cancellation and restart.
    struct ExportResultState {
        bool hasVerified = false;
        std::wstring verifiedPolicy;
        std::string verifiedGlbSha256;
        // Run dir that owns the verified pair. For an adopt handoff this is the
        // published destination, not the producer run currently shown on the left;
        // it keeps a previous asset attributable after a later refusal.
        std::filesystem::path verifiedRunDir;
        bool glbOnDiskMatchesVerified = false;
        bool hasAttempt = false;
        std::wstring attemptPolicy;
        bool attemptOk = false;
        std::wstring attemptRefusal;
        long long inferredFaces = -1;   // latest ATTEMPT's inferred count
        double inferredArea = 0.0;      // latest ATTEMPT's inferred area
        // Published pair's inferred count/area (from the authoritative export.json),
        // kept separate from the latest attempt.
        long long publishedInferredFaces = -1;
        double publishedInferredArea = 0.0;
        // Preflight invalidation marker (export_invalidated.json naming stage "export"):
        // while set, reopening fails closed on the record until the CLI revalidates or
        // re-publishes it. Reading never mutates the marker.
        bool invalidated = false;
        std::wstring invalidatedReason;
    };
    ExportResultState exportState;

    // Export inspector (W3 contract: preserve | watertight, labelled fill)
    std::wstring exportPolicy = L"preserve";
    bool exportKnown = false;         // a typed export record was parsed
    long long inferredFaces = -1;     // -1 = unknown (latest attempt)
    double inferredArea = 0.0;        // latest attempt
    long long publishedInferredFaces = -1; // published pair, -1 = unknown
    double publishedInferredArea = 0.0;
    std::wstring exportNote = L"No export artifact loaded.";

    // Advisory readiness preview (CLI `arcmesh readiness`). It is never a gate:
    // Mesh/Texture/Export remain available regardless of status. The report is
    // bound to the model/images it was produced from; input changes clear it.
    struct ReadinessState {
        bool known = false;
        std::wstring status;   // proceed | warn | inconclusive
        std::wstring reason;   // the CLI's actual reason
        std::wstring advice;   // optional CLI advice
        std::wstring note;     // why no advisory (missing/malformed/stale/failed)
    };
    ReadinessState readiness;

    // Verified monitored-geometry handoff: a GPU-origin producer run whose OWNED
    // monitored receipt was ok AND whose artifacts/baseline verified against the
    // exact pinned model/images/run/job. Texture/Export consume it through the CPU
    // --adopt-geometry handoff; the source run is never written or remeshed.
    struct GeometryHandoff {
        enum class State { None, Pending, Unsupported, Invalid, Valid };
        State state = State::None;
        bool valid = false; // mirror of state == State::Valid
        std::filesystem::path sourceRun;  // producer run dir (read-only for adopt)
        std::filesystem::path baseline;   // producer <run>/baseline.json
        std::string meshSha256;
        std::wstring viewsArg;     // producer view ids, passed back on adopt
        std::wstring invalidReason;       // set when a handoff was refused and why
    };
    GeometryHandoff geometryHandoff;
    // Where the current run's geometry comes from. Monitored-origin runs (a GPU
    // producer launch, or a reopened run carrying a producer baseline) refuse
    // Texture/Export unless a verified handoff exists — they never fall back to
    // the writable CPU --resume flow. CPU-origin runs keep the legacy behavior.
    enum class GeometryOrigin { Cpu, Monitored };
    GeometryOrigin geometryOrigin = GeometryOrigin::Cpu;
    // Run dir of the latest typed hash-verified published export, tracked separately
    // from the handoff source: a refusal in a fresh adopt destination never moves it.
    std::filesystem::path exportRunDir;

    // Primary photos journey state: the latest `arcmesh photos` (photos-v6, CPU)
    // attempt launched from the workbench, kept SEPARATE from the verified export
    // above. A refusal records its named stage and measured reason here and never
    // overwrites the previously published run/export; a publication is recorded
    // only after the typed photos.json, the surface-quality verdict and the
    // export.json/GLB hash pair all verify on disk. Reopening a photos output
    // root (or its published run dir) re-derives this state from photos.json.
    struct PhotosBuildState {
        bool known = false;      // a typed photos attempt result is on record
        bool published = false;  // the attempt verified and was published in the UI
        std::wstring policy;     // photos.json policy (e.g. photos-v6)
        std::wstring failedStage; // named refusal stage (align|capture-envelope|surface-quality|...)
        std::wstring reason;      // measured refusal / publication reason
        std::filesystem::path outputDir; // photos --output root of this attempt
        std::filesystem::path runDir;    // published run dir (empty unless published)
        std::filesystem::path imagesDir; // pinned input photos dir of this attempt
        std::string glbSha256;           // verified GLB hash when published
    };
    PhotosBuildState photosBuild;
};

// ---------------------------------------------------------------------------
// Viewport: software-rendered scene of a real mesh plus registered cameras
// ---------------------------------------------------------------------------

struct Frustum {
    std::wstring label;
    arcmesh::Vec3 apex;                                  // camera center in world
    std::array<arcmesh::Vec3, 4> corners;                 // image plane corners in world
};

class Viewport {
public:
    Viewport() = default;

    // Scene loading. Each returns false with `error` set on failure.
    bool loadMesh(const std::filesystem::path& plyPath, std::wstring& error);
    // Loads a published GLB (the exported textured object): positions, UVs,
    // indices and the EMBEDDED PNG base-colour texture are read from the GLB
    // itself, so the preview shows the actual exported texture. Primitives
    // without UVs/material texture render flat-shaded (PLY behaviour).
    bool loadGlb(const std::filesystem::path& glbPath, std::wstring& error);
    bool loadCameras(const std::filesystem::path& colmapDir, std::wstring& error);

    [[nodiscard]] bool textured() const { return hasTexture_; }
    std::size_t texturedTriangles = 0;   // triangles carrying a base-colour texture
    std::uint32_t textureWidth = 0;      // first embedded texture, 0 when untextured
    std::uint32_t textureHeight = 0;
    void clearScene();

    // Fit the view to the current scene bounds.
    void fit();

    // Interaction (coordinates are relative to the viewport rect).
    void onMouseDown(int x, int y, bool leftButton);
    void onMouseMove(int x, int y);
    void onMouseUp();
    void onMouseWheel(int x, int y, int delta);
    bool onKeyDown(WPARAM vk); // returns true if handled (F = fit)

    // Render into an ARGB32 buffer (row-major, width*height). Bounded CPU:
    // large meshes are displayed with a stride so the rasterizer stays cheap.
    void render(std::uint32_t width, std::uint32_t height,
                std::vector<std::uint32_t>& pixels) const;

    [[nodiscard]] bool dirty() const { return dirty_; }
    void clearDirty() { dirty_ = false; }
    void invalidate() { dirty_ = true; }

    [[nodiscard]] std::wstring viewNote() const; // orbit hint / decimation note
    [[nodiscard]] double distance() const { return distance_; }

    // Bounded-work accounting, exposed for the self-test.
    std::size_t sourceTriangles = 0;
    std::size_t displayedTriangles = 0;

    // Raw raster statistics of the last render() call, independent of any GDI
    // composition: how many triangles were rasterized and how many pixels were
    // actually written. The blank-viewport gate checks these.
    struct RenderStats {
        std::size_t trianglesRasterized = 0;
        std::size_t pixelsWritten = 0;
        std::size_t texturedPixels = 0; // pixels whose colour came from a GLB texture
    };
    mutable RenderStats lastStats;
    // Optional debug sink for the first projected triangles (render-test).
    std::ostream* debugSample = nullptr;

private:
    void projectView(double right[3], double up[3], double fwd[3]) const;
    void finishLoad(); // bounds + displayed-triangle accounting + fit, shared by loaders

    // Scene
    struct TextureImage {
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::vector<std::uint32_t> rgba; // display bytes packed 0xFF000000|B<<16|G<<8|R
    };
    std::vector<arcmesh::Vec3> verts_;
    std::vector<std::array<std::uint32_t, 3>> tris_;
    std::vector<std::array<double, 2>> uvs_; // per-vertex, aligned with verts_ (GLB only)
    std::vector<int> triTexture_;            // per-triangle texture index, -1 = flat
    std::vector<TextureImage> textures_;
    bool hasTexture_ = false;
    std::vector<Frustum> frustums_;
    arcmesh::Vec3 boundsMin_{}, boundsMax_{};
    bool hasBounds_ = false;

    // Orbit camera
    arcmesh::Vec3 target_{};
    double yaw_ = 0.6, pitch_ = 0.45, distance_ = 5.0;
    double fovY_ = 50.0 * 3.14159265358979323846 / 180.0;

    // Interaction state
    bool dragging_ = false;
    bool panning_ = false;
    int lastX_ = 0, lastY_ = 0;
    bool dirty_ = true;
};

// ---------------------------------------------------------------------------
// Job runner: one owned CLI worker at a time, off the UI thread
// ---------------------------------------------------------------------------

struct JobResult {
    int exitCode = 0;
    bool cancelled = false;
    std::wstring label;
};

// Notify the window with:
//   WM_APP + 10, lParam = new std::wstring(line)        (worker stdout/stderr line)
//   WM_APP + 11, lParam = new JobResult                 (worker finished)
class JobRunner {
public:
    JobRunner() = default;
    ~JobRunner();
    JobRunner(const JobRunner&) = delete;
    JobRunner& operator=(const JobRunner&) = delete;

    [[nodiscard]] bool running() const { return running_.load(); }
    [[nodiscard]] std::wstring label() const { return label_; }
    [[nodiscard]] unsigned long lastError() const { return lastError_; }
    // Pid of the owned child while running (0 otherwise) — for orphan checks.
    [[nodiscard]] unsigned long childPid() const { return childPid_; }

    // Positive zero job members: ActiveProcesses of THIS runner's Job Object
    // (authoritative accounting for the owned tree). -1 when there is no job
    // object or the accounting query fails — a failed query is never zero.
    [[nodiscard]] int jobObjectMemberCount() const;

    // Starts the owned CLI worker. Returns false when a job is already active
    // (duplicate active jobs are refused) or the process cannot be created.
    bool start(HWND notify, const std::filesystem::path& cliExe,
               const std::vector<std::wstring>& args,
               const std::filesystem::path& logPath, const std::wstring& label);

    // Cancellation scoped to the owned worker only.
    void cancel();

    void waitForExit(); // used by the self-test

private:
    void threadMain();

    HWND notify_ = nullptr;
    std::filesystem::path cliExe_;
    std::vector<std::wstring> args_;
    std::filesystem::path logPath_;
    std::wstring label_;

    std::atomic<bool> running_{false};
    std::atomic<bool> cancelRequested_{false};
    unsigned long lastError_ = 0;
    unsigned long childPid_ = 0;
    HANDLE child_ = nullptr;
    HANDLE pipeRead_ = nullptr;
    HANDLE job_ = nullptr; // Job Object with kill-on-close: only this job's tree dies
    std::thread thread_;
};

// ---------------------------------------------------------------------------
// Small helpers shared by the UI and the self-test
// ---------------------------------------------------------------------------

std::wstring toWide(const std::string& utf8);
std::string toUtf8(const std::wstring& wide);

// Minimal scraper for the fields the workbench reads out of the pipeline's own
// JSON (manifest.json, model.json, audit.json). Not a general JSON parser.
std::wstring jsonStringField(const std::string& text, const std::string& key);
double jsonNumberField(const std::string& text, const std::string& key, double fallback);
bool jsonBoolField(const std::string& text, const std::string& key, bool fallback);

// Reads manifest.json into stages; returns false with error set when the file
// is missing or incomplete (an incomplete manifest is an honest state, not a crash).
bool readManifest(const std::filesystem::path& runDir, ProjectState& state);

// Reads the export facts of a run directory. Authority rules:
//  - a typed, hash-verified current export.json (ok:true with glb_sha256 == sha256 of the
//    model.glb bytes on disk) is authoritative for every modern publication — the
//    verified (safe) result and the published inferred count/area come from it;
//    verifiedRunDir records which run dir owns that pair;
//  - the last attempt comes from the attempt sidecar export_attempt.json; a typed
//    export.json doubles as the attempt record for success sidecars and, only as explicit
//    legacy evidence (no attempt sidecar + typed failed export.json + cached
//    workbench-state.json whose hash still matches the actual GLB bytes), for the old
//    refusal format;
//  - a missing/malformed/mismatched export.json is never authoritative and the cached
//    workbench-state.json can never override it;
//  - an export_invalidated.json marker naming the export stage is surfaced and makes
//    reopening fail closed on the record (never mutated on read) until the CLI
//    revalidates or re-publishes it.
void readExportFacts(const std::filesystem::path& runDir, ProjectState& state);

// Persists the typed export result state into the run dir (workbench-state.json).
void writeExportState(const std::filesystem::path& runDir, const ProjectState& state);

// Scans a directory for supported image files (development fixtures).
std::size_t countPhotos(const std::filesystem::path& dir, std::wstring& error);

// SHA-256 of a file via CNG (bcrypt), hex encoded. Empty on failure.
std::string sha256File(const std::filesystem::path& path);

} // namespace wb
