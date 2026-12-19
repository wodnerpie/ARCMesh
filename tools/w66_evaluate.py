#!/usr/bin/env python3
"""W66 prospective/dev integration evaluator (evaluation only).

Corrected successor to tools/w65_evaluate.py. The W65 frozen record
(160/161 prospective; sole failure `prereg:hashes` caused by two phantom
"retained:" keys written by tools/w65_freeze.py:107-108) stands
unpatched and unrerun. W65's evaluator also recorded preregistration
failures but continued launching subprocesses anyway
(tools/w65_evaluate.py:149-185,402-410). W66 fixes both defects:

  * SINGLE CANONICAL PATH PER FILE. Every frozen entry is stored once:
    repo-relative POSIX path for in-repo files, absolute POSIX path
    otherwise. No "retained:<label>:..." aliases, no duplicate keys.
  * FAIL-CLOSED PREFLIGHT BEFORE ANY SUBPROCESS. The exact required
    file set (sources, headers, generated test copies, binaries,
    retained fields, system tasklist) is re-derived HERE, independently
    of the incoming manifest, and compared exactly. Missing or
    malformed preregistration, duplicate JSON keys, aliased/non-canonical
    keys, omitted/extra entries, config mismatch, hash mismatch, or a
    non-fresh results root abort the run with exit 2 having launched
    ZERO subprocesses and taken ZERO measurements. (--preflight-only
    runs exactly this check and exits 0 iff it passes; it also launches
    nothing.)

Only after preflight passes does the suite drive the exact W60 launcher
supervising two matched workers from the unchanged W65 CMake stack
(tools/w66_integration pulls it in via add_subdirectory; no runner was
copied or forked):
  base = tools/w62_runner.cpp (W62 streaming load + W61 extractor +
         frozen W56/W54 orient) + production mesh_audit.cpp
  cand = tools/w63_runner.cpp (same streaming load/extractor, W63 compact
         orient) + W64 compact mesh_audit.cpp

Modes:
  python tools/w66_evaluate.py --dev --root <diag-root> --build-dir <build>
      --out-root <fresh-dir>
      Dev diagnostics on w66d* specs. Requires a dev preregistration
      (tools/w66_freeze.py) and the identical fail-closed preflight.
  python tools/w66_evaluate.py --root <prospective-root> --build-dir <build>
      THE single prospective run: fail-closed preflight, then the frozen
      suite on prospective specs (w66p*) only. Refuses a non-fresh
      results directory. No retries, no retuning after freeze.
  python tools/w66_evaluate.py --preflight-only --root <root>
      --build-dir <build> --out-root <fresh-dir>
      Preflight check only; launches no subprocess.

Frozen primary gates (see preregistration; thresholds UNCHANGED from
W65): binary markers + no-GPU-dep scan; per-variant ABI probe;
W64-vs-actual-production audit differential (29 checks); repo geometry
tests (marching cubes incl. component support and PLY round trip, mesh
orient, atlas, bake, glb, raster) against BOTH candidate and baseline
libraries from build-generated copies with only cleanup lines disabled;
prior w61/w62/w63 unit suites (23/56/143); retained W29
ordinary/thin-gap regression (hash-allowlisted fields, W54 reference
final hashes, natural flips 64/104, byte parity); fresh sparse
same-scale field (w66p*/w66d* specs, disjoint from all W65 specs):
generous-cap byte parity + medians (peak <=1.05x base, wall <=1.25x
base, 3 reps) and the unchanged 64 MiB endpoint (candidate publishes
byte-identical under cap, baseline refuses at orient); small-field
parity; truncated-field, hash-mismatch, fault-inject and publish-inject
failure paths with affirmative Job zero and preserved attempt evidence;
published outputs consumed through the production PLY reader (w66_probe
downstream + mesh_orient --census); independent Python audits of
retained/sparse candidate finals. Generated test copies and every
invoked file are hash-frozen by the preregistration verified in
preflight.

W29 topology gates are kept intact and reported SEPARATELY (not in the
primary gate count): the largest-component face share must be >= 0.99;
ordinary (0.985945) and thin-gap (0.966265) are expected to fail it, as
recorded since W52. The evaluator exits 0 iff all PRIMARY gates pass;
the separate W29 failures are listed under "w29GateFailures" either way.
No W29 failure is waived, retuned, or retried, and no production or
release qualification is claimed.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
GENEROUS_CAP = 512 * 1024 * 1024
ENDPOINT_CAP_64MIB = 64 * 1024 * 1024
PEAK_FACTOR = 1.05
RUNTIME_FACTOR = 1.25
REPS_ORDER = ["base", "cand", "cand", "base", "base", "cand"]
MIN_WEIGHT = "1.1"
AUDIT_DIFF_CHECKS = 29
W61_CHECKS = 23
W62_CHECKS = 56
W63_CHECKS = 143
REPO_MODULES = ["marching_cubes", "mesh_orient", "atlas", "bake", "glb", "raster"]

RETAINED = {
    "ordinary": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
        "fieldSha": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "finalPlyShaW54": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "flippedFaces": 64,
        "vertices": 14795, "triangles": 28246, "boundaryEdges": 1400,
        "vertexComponents": 39, "largestFaces": 27849,
        "largestFraction": 27849 / 28246, "componentsLe8": 31,
    },
    "thingap": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
        "fieldSha": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        "finalPlyShaW54": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        "flippedFaces": 104,
        "vertices": 75959, "triangles": 142583, "boundaryEdges": 9851,
        "vertexComponents": 199, "largestFaces": 137773,
        "largestFraction": 137773 / 142583, "componentsLe8": 169,
    },
}
W29_LARGEST_FRACTION_GATE = 0.99

# ---------------------------------------------------------------------
# Independent expected-file derivation (duplicated from w66_freeze.py BY
# DESIGN: the evaluator must not trust, import, or otherwise depend on
# the freeze script or the incoming manifest for what SHOULD be frozen).
# ---------------------------------------------------------------------
EXPLICIT_SOURCES = [
    "tools/w66_integration/CMakeLists.txt",
    "tools/w66_integration/README.md",
    "tools/w66_integration/w66_probe.cpp",
    "tools/w66_freeze.py",
    "tools/w66_evaluate.py",
    "tools/w66_test_preflight.py",
    "tools/w65_integration/CMakeLists.txt",
    "tools/w65_integration/README.md",
    "tools/w65_integration/w65_probe.cpp",
    "tools/w65_integration/w65_abi_check.cpp",
    "tools/w65_integration/w65_audit_diff_tests.cpp",
    "tools/w65_integration/audit_prod_wrapper.cpp",
    "tools/w65_make_test_copies.py",
    "tools/w65_evaluate.py",
    "tools/w65_freeze.py",
    "tools/w63_runner.cpp", "tools/w62_runner.cpp", "tools/w60_runner.cpp",
    "tools/w59_bounded.hpp", "tools/w59_sha256.hpp", "tools/w60_bounded.hpp",
    "tools/w62_stream_load.hpp", "tools/w63_bounded.hpp", "tools/w63_orient.hpp",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.h",
    "tools/w61_lowmem/overlay/geometry/marching_cubes.cpp",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.h",
    "tools/w53_conflict_local/overlay/geometry/marching_cubes.cpp",
    "tools/w64_mesh_audit.cpp",
    "tools/w56_hardening/w56_adapter.hpp",
    "tools/w54_orientation_fix/w54_orient.hpp",
    "tools/w61_tests.cpp", "tools/w62_tests.cpp", "tools/w63_tests.cpp",
    "tools/w61_audit.py",
    "AGENTS.md",
    "src/geometry/camera.cpp", "src/geometry/se3.cpp", "src/geometry/synthetic.cpp",
    "src/geometry/sweep.cpp", "src/geometry/stereo_prior.cpp", "src/geometry/patchmatch.cpp",
    "src/geometry/fusion.cpp", "src/geometry/surface_refine.cpp",
    "src/geometry/surface_placement.cpp", "src/geometry/depth_consensus.cpp",
    "src/geometry/component_support.cpp", "src/geometry/mesh_orient.cpp",
    "src/geometry/ply.cpp", "src/geometry/analytic_field.cpp", "src/geometry/texture.cpp",
    "src/geometry/bvh.cpp", "src/geometry/atlas.cpp", "src/geometry/bake.cpp",
    "src/geometry/glb.cpp", "src/geometry/raster.cpp", "src/geometry/metrics.cpp",
    "src/geometry/marching_cubes.cpp", "src/geometry/marching_cubes.h",
    "src/geometry/mesh_audit.cpp", "src/geometry/mesh_audit.h",
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
    "tests/geometry/marching_cubes_tests.cpp", "tests/geometry/mesh_orient_tests.cpp",
    "tests/geometry/atlas_tests.cpp", "tests/geometry/bake_tests.cpp",
    "tests/geometry/glb_tests.cpp", "tests/geometry/raster_tests.cpp",
    "tests/testkit/mesh_scenes.h", "tests/testkit/texture_scenes.h",
    "tests/testkit/bake_scene.h", "tests/testkit/sweep_scene.h",
    "tests/testkit/fusion_scene.h",
]

HEADER_GLOBS = [
    ("src/geometry", False),
    ("src/image", False),
    ("tests/testkit", False),
    ("tools/w61_lowmem/overlay", True),
    ("tools/w53_conflict_local/overlay", True),
]

STACK_BINARIES = [
    "w60_runner.exe", "w65_worker_cand.exe", "w65_worker_base.exe", "w65_probe.exe",
    "w65_abi_cand.exe", "w65_abi_base.exe", "w65_audit_diff_tests.exe",
    "w61_tests.exe", "w62_tests.exe", "w63_tests.exe",
    "w65_marching_cubes_tests_cand.exe", "w65_marching_cubes_tests_base.exe",
    "w65_mesh_orient_tests_cand.exe", "w65_mesh_orient_tests_base.exe",
    "w65_atlas_tests_cand.exe", "w65_atlas_tests_base.exe",
    "w65_bake_tests_cand.exe", "w65_bake_tests_base.exe",
    "w65_glb_tests_cand.exe", "w65_glb_tests_base.exe",
    "w65_raster_tests_cand.exe", "w65_raster_tests_base.exe",
]

WORKSTREAM = "W66 isolated fail-closed opt-in native C++20 Windows integration qualification"


def expected_config():
    return {
        "generousCapBytes": 512 * 1024 * 1024,
        "endpoint64MiBBytes": 64 * 1024 * 1024,
        "peakFactor": 1.05,
        "runtimeFactor": 1.25,
        "repOrder": ["base", "cand", "cand", "base", "base", "cand"],
        "minWeight": "1.1",
        "auditDiffChecks": 29,
        "w61Checks": 23,
        "w62Checks": 56,
        "w63Checks": 143,
        "repoModules": list(REPO_MODULES),
        "retainedFieldShas": {
            "ordinary": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
            "thingap": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        },
        "retainedFinalShas": {
            "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
            "thingap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        },
        "retainedFlippedFaces": {"ordinary": 64, "thingap": 104},
        "w29LargestFractionGate": 0.99,
        "prospectiveSpecs": {"sparse": "w66psparse", "small": "w66p1"},
        "devSpecs": {"sparse": "w66dsparse", "small": "w66d1"},
        "preflightVersion": "w66-failclosed-1",
        "canonicalPathRule": "single canonical POSIX key per file: repo-relative "
                             "for in-repo files, absolute otherwise",
        "commands": [
            "cmake -S tools/w66_integration -B <W66_BUILD> -G \"Visual Studio 17 2022\" -A x64",
            "cmake --build <W66_BUILD> --config Release --parallel",
            "python tools/w66_freeze.py --root <root> --build-dir <W66_BUILD>",
            "python tools/w66_evaluate.py --root <root> --build-dir <W66_BUILD>",
        ],
        "note": "Single prospective run after this freeze; no retuning/retries. "
                "W29 largest-fraction gates reported separately, intact. "
                "W65 frozen 160/161 record stands unpatched; this preregistration "
                "is new and independent.",
    }


def canonical_key(path):
    rp = pathlib.Path(path).resolve()
    try:
        return rp.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def build_layout(build_dir):
    build = pathlib.Path(build_dir)
    stack_candidates = [build / "w65stack" / "Release", build / "Release",
                        build / "w65stack", build]
    stack_bindir = stack_candidates[0]
    for cand in stack_candidates:
        if (cand / "w60_runner.exe").is_file():
            stack_bindir = cand
            break
    stack_build = stack_bindir.parent if stack_bindir.name.lower() == "release" else stack_bindir
    probe_candidates = [build / "Release" / "w66_probe.exe", build / "w66_probe.exe",
                        stack_bindir / "w66_probe.exe"]
    probe = probe_candidates[0]
    for cand in probe_candidates:
        if cand.is_file():
            probe = cand
            break
    # The W65 CMakeLists writes generated copies under ${CMAKE_BINARY_DIR}
    # (the TOP-level binary dir), even when added via add_subdirectory.
    gen_root = stack_build.parent if stack_build.name.lower() == "w65stack" else stack_build
    return {
        "build": build,
        "stack_bindir": stack_bindir,
        "stack_build": stack_build,
        "probe": probe,
        "gen_dir": gen_root / "generated-tests",
        "gen_log": gen_root / "generated-tests.diff.log",
    }


def tasklist_path():
    root = pathlib.Path(os.environ.get("SystemRoot", "C:/Windows"))
    return root / "System32" / "tasklist.exe"


def expected_files(build_dir):
    layout = build_layout(build_dir)
    out = {}

    def add(path):
        key = canonical_key(path)
        if key in out and out[key] != pathlib.Path(path).resolve():
            raise ValueError(f"canonical key collision: {key} -> {out[key]} vs {path}")
        out[key] = pathlib.Path(path).resolve()

    for rel in EXPLICIT_SOURCES:
        add(REPO / rel)
    for rel_dir, recursive in HEADER_GLOBS:
        base = REPO / rel_dir
        files = []
        if base.is_dir():
            it = base.rglob("*") if recursive else base.iterdir()
            files = [p for p in it if p.is_file() and p.suffix.lower() in (".h", ".hpp")]
        for p in sorted(files):
            add(p)
    for spec in RETAINED.values():
        add(pathlib.Path(spec["field"]))
    for name in STACK_BINARIES:
        add(layout["stack_bindir"] / name)
    add(layout["probe"])
    for mod in REPO_MODULES:
        add(layout["gen_dir"] / f"{mod}_tests.cpp")
    add(layout["gen_log"])
    add(tasklist_path())
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def preflight(root, build_dir, out_root):
    """Fail-closed check. Pure filesystem reads/hashing ONLY: this
    function contains no subprocess call and must never gain one.
    Returns (errors, prereg_or_None, info)."""
    errors = []
    info = {"expectedFiles": 0, "checkedFiles": 0, "preregSha256": None}

    def err(category, detail):
        errors.append({"category": category, "detail": str(detail)})

    # --- fresh results root (checked without creating anything) ---
    out_r = pathlib.Path(out_root).resolve()
    if out_root.exists():
        if not out_root.is_dir():
            err("results_root_not_fresh", f"out-root exists and is not a directory: {out_root}")
        elif any(out_root.iterdir()):
            err("results_root_not_fresh", f"out-root exists and is non-empty: {out_root}")
    try:
        out_r.relative_to(REPO.resolve())
        err("results_root_invalid", f"out-root must not be inside the repo: {out_root}")
    except ValueError:
        pass
    build_r = pathlib.Path(build_dir).resolve()
    if out_r == build_r:
        err("results_root_invalid", f"out-root must not equal the build dir: {out_root}")
    else:
        try:
            out_r.relative_to(build_r)
            err("results_root_invalid", f"out-root must not be inside the build dir: {out_root}")
        except ValueError:
            pass
    if out_r == pathlib.Path(root).resolve():
        err("results_root_invalid", f"out-root must not equal the prereg root: {out_root}")

    # --- expected set, derived independently of the manifest ---
    try:
        expected = expected_files(build_dir)
    except ValueError as e:
        err("expected_set_collision", e)
        return errors, None, info
    info["expectedFiles"] = len(expected)

    # --- preregistration presence / parseability ---
    prereg_path = pathlib.Path(root) / "PREREGISTRATION.json"
    if not prereg_path.is_file():
        err("prereg_missing", str(prereg_path))
        return errors, None, info
    raw = prereg_path.read_bytes()
    info["preregSha256"] = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        err("prereg_malformed", f"not valid UTF-8: {e}")
        return errors, None, info
    dup_keys = []

    def hook(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                dup_keys.append(k)
            obj[k] = v
        return obj

    try:
        prereg = json.loads(text, object_pairs_hook=hook)
    except json.JSONDecodeError as e:
        err("prereg_malformed", f"JSON parse error: {e}")
        return errors, None, info
    if dup_keys:
        err("prereg_duplicate_json_keys", f"duplicate keys in JSON text: {sorted(set(dup_keys))}")
    if not isinstance(prereg, dict):
        err("prereg_malformed", f"top level is {type(prereg).__name__}, expected object")
        return errors, None, info
    if set(prereg.keys()) != {"workstream", "hashes", "config"}:
        err("prereg_top_level_keys",
            f"top-level keys {sorted(prereg.keys())} != ['config', 'hashes', 'workstream']")
    if prereg.get("workstream") != WORKSTREAM:
        err("prereg_workstream", f"workstream {prereg.get('workstream')!r} != expected")

    hashes = prereg.get("hashes")
    if not isinstance(hashes, dict):
        err("prereg_hashes_not_object", f"hashes is {type(hashes).__name__}, expected object")
        return errors, prereg, info

    # --- value format ---
    bad_format = [k for k, v in hashes.items()
                  if not isinstance(v, str) or not HEX64.fullmatch(v)]
    if bad_format:
        err("hash_value_malformed", f"{len(bad_format)} value(s) not lowercase sha256 hex: "
                                   f"{sorted(bad_format)[:10]}")

    # --- canonical form + alias/duplicate-resolution detection ---
    noncanonical = []
    resolved_seen = {}
    alias_dupes = []
    for key in hashes:
        cand = pathlib.Path(key) if pathlib.Path(key).is_absolute() else REPO / key
        if canonical_key(cand) != key:
            noncanonical.append(key)
        rp = str(cand.resolve())
        if rp in resolved_seen:
            alias_dupes.append((resolved_seen[rp], key))
        else:
            resolved_seen[rp] = key
    if noncanonical:
        err("hash_key_noncanonical_or_alias",
            f"{len(noncanonical)} key(s) are not single-canonical-path form: "
            f"{sorted(noncanonical)[:10]}")
    if alias_dupes:
        err("hash_key_duplicate_alias",
            f"{len(alias_dupes)} key pair(s) resolve to the same file: {alias_dupes[:5]}")

    # --- exact coverage: no omitted, no extra ---
    exp_keys = set(expected)
    in_keys = set(hashes.keys())
    missing_keys = sorted(exp_keys - in_keys)
    extra_keys = sorted(in_keys - exp_keys)
    if missing_keys:
        err("hash_coverage_omitted",
            f"{len(missing_keys)} required file(s) omitted: {missing_keys[:10]}")
    if extra_keys:
        err("hash_coverage_extra",
            f"{len(extra_keys)} unrequired/aliased key(s) present: {extra_keys[:10]}")

    # --- exact config ---
    cfg = prereg.get("config")
    want_cfg = expected_config()
    if cfg != want_cfg:
        if isinstance(cfg, dict):
            diffs = sorted(k for k in set(cfg) | set(want_cfg) if cfg.get(k) != want_cfg.get(k))
        else:
            diffs = ["<config is not an object>"]
        err("config_mismatch", f"config differs at keys: {diffs}")

    # --- hash verification over the intersection ---
    mismatched = []
    absent = []
    checked = 0
    for key in sorted(exp_keys & in_keys):
        p = expected[key]
        if not isinstance(hashes.get(key), str) or not HEX64.fullmatch(hashes.get(key, "")):
            continue  # already reported as malformed
        if not p.is_file():
            absent.append(key)
            continue
        checked += 1
        if sha256(p) != hashes[key]:
            mismatched.append(key)
    info["checkedFiles"] = checked
    if absent:
        err("required_file_missing", f"{len(absent)} required file(s) missing on disk: {absent[:10]}")
    if mismatched:
        err("hash_mismatch", f"{len(mismatched)} hash(es) do not match files: {mismatched[:10]}")
    return errors, prereg, info


GATES = []
W29_FAILURES = []
TIMINGS = []
ARMS = {}
ENDPOINT = {}
SUBPROCESS_LAUNCHES = 0  # incremented by run_cmd/launch ONLY; stays 0 through preflight


def gate(name, ok, detail=""):
    GATES.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail else ""), flush=True)
    return bool(ok)


def w29_gate(name, passed, detail=""):
    W29_FAILURES.append({"name": name, "passed": bool(passed), "detail": str(detail)})
    print(("W29-PASS " if passed else "W29-FAIL ") + name + (f" :: {detail}" if detail else ""), flush=True)
    return bool(passed)


def run_cmd(label, argv, env_extra=None, cwd=None):
    global SUBPROCESS_LAUNCHES
    t0 = time.perf_counter()
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    SUBPROCESS_LAUNCHES += 1
    r = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd)
    dt = time.perf_counter() - t0
    TIMINGS.append({"label": label, "seconds": round(dt, 3), "rc": r.returncode})
    return r, dt


def parse_kv_lines(text):
    out = {}
    for line in text.splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


class Ctx:
    def __init__(self, build_dir):
        self.layout = build_layout(build_dir)
        self.dir = self.layout["stack_bindir"]
        self.probe = self.layout["probe"]

    def exe(self, name):
        return self.dir / name


def check_binaries(ctx):
    names = {
        "launcher": "w60_runner.exe", "worker_cand": "w65_worker_cand.exe",
        "worker_base": "w65_worker_base.exe", "probe": "w65_probe.exe",
        "abi_cand": "w65_abi_cand.exe", "abi_base": "w65_abi_base.exe",
        "audit_diff": "w65_audit_diff_tests.exe",
        "w61_tests": "w61_tests.exe", "w62_tests": "w62_tests.exe", "w63_tests": "w63_tests.exe",
    }
    for mod in REPO_MODULES:
        for variant in ("cand", "base"):
            names[f"{mod}_{variant}"] = f"w65_{mod}_tests_{variant}.exe"
    for label, fname in sorted(names.items()):
        gate(f"binary:{label}", ctx.exe(fname).is_file(), str(ctx.exe(fname)))
    gate("binary:w66_probe", ctx.probe.is_file(), str(ctx.probe))
    if ctx.exe("w65_worker_cand.exe").is_file():
        b = ctx.exe("w65_worker_cand.exe").read_bytes()
        gate("binary:candidate_is_w63compact_w62stream_w61",
             b"w63-compact-orient" in b and b"w62-streaming" in b and b"w61 lowmem" in b)
    if ctx.exe("w65_worker_base.exe").is_file():
        b = ctx.exe("w65_worker_base.exe").read_bytes()
        gate("binary:baseline_is_w62stream_w61_no_w63",
             b"w62-streaming" in b and b"w61 lowmem" in b and b"w63-compact-orient" not in b)
    gpu_hits = []
    scan = list(names.values()) + [ctx.probe.name]
    for fname in scan:
        p = ctx.probe if fname == ctx.probe.name else ctx.exe(fname)
        if p.is_file():
            low = p.read_bytes().lower()
            if b"sycl" in low or b"dxgi.dll" in low or b"d3d11.dll" in low:
                gpu_hits.append(fname)
    gate("binary:no_gpu_markers_in_exes", gpu_hits == [], f"hits={gpu_hits}")
    cmake_text = (REPO / "tools" / "w65_integration" / "CMakeLists.txt").read_text().lower()
    gate("cmake:no_gpu_linkage",
         "fsycl" not in cmake_text and "arcmesh_gpu" not in cmake_text
         and "dxgi" not in cmake_text and "d3d11" not in cmake_text
         and "target_link_libraries" in cmake_text)
    gate("cmake:no_historic_build_dirs",
         "w61-diag" not in cmake_text and "w62-diag" not in cmake_text
         and "w63-diag" not in cmake_text and "w64-diag" not in cmake_text
         and "w61-prospective" not in cmake_text and "w64-prospective" not in cmake_text)


def run_abi_checks(ctx):
    vals = {}
    for variant in ("cand", "base"):
        r, dt = run_cmd(f"abi:{variant}", [str(ctx.exe(f"w65_abi_{variant}.exe"))])
        kv = parse_kv_lines(r.stdout)
        vals[variant] = kv
        gate(f"abi:{variant}:ran", r.returncode == 0 and "sizeofMeshStats" in kv,
             r.stdout.strip())
    if vals.get("cand") and vals.get("base"):
        c, b = vals["cand"], vals["base"]
        gate("abi:candidate_sees_w61_header", c.get("w61HeaderMarker") == "1")
        gate("abi:baseline_sees_production_header", b.get("w61HeaderMarker") == "0")
        gate("abi:candidate_meshstats_larger",
             int(c["sizeofMeshStats"]) > int(b["sizeofMeshStats"]),
             f"cand={c['sizeofMeshStats']} base={b['sizeofMeshStats']}")
        gate("abi:shared_types_identical_across_variants",
             c.get("sizeofFusionVoxel") == b.get("sizeofFusionVoxel") == "12"
             and c.get("sizeofMeshVertex") == b.get("sizeofMeshVertex")
             and c.get("sizeofMeshAudit") == b.get("sizeofMeshAudit"),
             f"cand={c} base={b}")


def run_unit_suites(ctx, out_root):
    work = out_root / "test-work"
    work.mkdir(parents=True, exist_ok=True)
    r, dt = run_cmd("audit_diff", [str(ctx.exe("w65_audit_diff_tests.exe"))])
    (out_root / "audit_diff_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
    gate("tests:w65_audit_diff_vs_actual_production",
         r.returncode == 0 and m and int(m.group(1)) == AUDIT_DIFF_CHECKS and int(m.group(2)) == 0,
         f"rc={r.returncode} out={m.group(0) if m else 'unparsed'}")
    for label, fname, want, needs_work in [
            ("w61", "w61_tests.exe", W61_CHECKS, False),
            ("w62", "w62_tests.exe", W62_CHECKS, True),
            ("w63", "w63_tests.exe", W63_CHECKS, True)]:
        argv = [str(ctx.exe(fname))] + ([str(work)] if needs_work else [])
        r, dt = run_cmd(f"{label}_tests", argv)
        (out_root / f"{label}_tests_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
        m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
        gate(f"tests:{label}_unit_suite",
             r.returncode == 0 and m and int(m.group(1)) == want and int(m.group(2)) == 0,
             f"rc={r.returncode} out={m.group(0) if m else r.stdout.strip().splitlines()[-1:] }")


def run_repo_tests(ctx, out_root):
    for variant in ("cand", "base"):
        for mod in REPO_MODULES:
            tmpdir = out_root / "repo-test-tmp" / f"{mod}_{variant}"
            tmpdir.mkdir(parents=True, exist_ok=True)
            exe = ctx.exe(f"w65_{mod}_tests_{variant}.exe")
            r, dt = run_cmd(f"repo:{mod}:{variant}", [str(exe)],
                            env_extra={"TEMP": str(tmpdir), "TMP": str(tmpdir)})
            (out_root / f"repo_{mod}_{variant}.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
            ok = r.returncode == 0
            if mod == "marching_cubes":
                ok = ok and "All marching cubes tests passed." in r.stdout
            elif mod == "mesh_orient":
                ok = ok and "All mesh orientation/fill tests passed." in r.stdout
            elif mod == "atlas":
                ok = ok and "All atlas tests passed." in r.stdout
            elif mod == "bake":
                ok = ok and "All bake tests passed." in r.stdout
            elif mod == "glb":
                ok = ok and "All GLB export tests passed." in r.stdout
            elif mod == "raster":
                ok = ok and "All raster tests passed" in r.stdout
            gate(f"repo:{mod}:{variant}", ok,
                 f"rc={r.returncode} wall={dt:.2f}s tail={r.stdout.strip().splitlines()[-1:] }")
            if mod == "marching_cubes":
                gate(f"repo:marching_cubes:{variant}:support_and_ply_sections_ran",
                     "component support" in r.stdout and "ply round trip" in r.stdout,
                     "section markers present in output")


def launch(ctx, out_root, *, field_name, field_path, arm, worker_tag, cap_bytes, extra=None):
    global SUBPROCESS_LAUNCHES
    worker = ctx.exe("w65_worker_base.exe") if worker_tag == "base" else ctx.exe("w65_worker_cand.exe")
    arm_dir = out_root / "arms" / field_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_{worker_tag}"
    out_ply = arm_dir / f"{stem}.ply"
    rep = arm_dir / f"{stem}.worker.json"
    lrep = arm_dir / f"{stem}.launch.json"
    argv = [str(ctx.exe("w60_runner.exe")), "launch", "--name", f"{field_name}-{stem}",
            "--field", str(field_path), "--min-weight", MIN_WEIGHT, "--orient", "1",
            "--out", str(out_ply), "--report", str(rep), "--launch-report", str(lrep),
            "--worker-exe", str(worker), "--cap-stage", "whole",
            "--cap-bytes", str(cap_bytes), "--delta-bytes", "0",
            "--timeout-seconds", "180"] + list(extra or [])
    t0 = time.perf_counter()
    SUBPROCESS_LAUNCHES += 1
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    so, se = proc.communicate()
    dt = time.perf_counter() - t0
    TIMINGS.append({"label": f"launch:{field_name}:{stem}", "seconds": round(dt, 3), "rc": proc.returncode})
    lj = json.loads(lrep.read_text()) if lrep.is_file() else {}
    wr = json.loads(rep.read_text()) if rep.is_file() else {}
    rec = {
        "field": field_name, "arm": arm, "worker": worker_tag, "rc": proc.returncode,
        "wallLaunchSec": round(dt, 3), "status": lj.get("status"), "published": lj.get("published"),
        "workerExit": lj.get("workerExitCode"), "parentPeakPrivate": lj.get("parentPeakPrivateBytes"),
        "workerWall": wr.get("wallSeconds"), "workerCode": wr.get("code"), "sehCode": wr.get("sehCode"),
        "failedStage": wr.get("failedStage"),
        "misorientedAfter": wr.get("misorientedAfter"), "nonManifoldAfter": wr.get("nonManifoldAfter"),
        "boundaryAfter": wr.get("boundaryAfter"),
        "vertices": wr.get("vertices"), "faces": wr.get("faces"),
        "flippedFaces": wr.get("flippedFaces"),
        "orientVariant": wr.get("orientVariant"), "loadVariant": wr.get("loadVariant"),
        "jobZeroVerifiedFinal": lj.get("jobZeroVerifiedFinal"),
        "jobFinalRealZero": lj.get("jobFinalRealZeroAfterCleanup"),
        "jobObservedPids": lj.get("jobObservedDuringPids"), "workerPid": lj.get("workerPid"),
        "plyPath": str(out_ply), "plySha": sha256(out_ply) if out_ply.is_file() else None,
        "attemptDir": lj.get("attemptDir"), "fieldSha": wr.get("fieldSha256"),
        "stderrTail": se.strip().splitlines()[-3:],
    }
    return rec


def check_success(rec, field_sha=None):
    name = f"{rec['field']}:{rec['arm']}:{rec['worker']}"
    gate(f"{name}:published", rec["rc"] == 0 and rec["status"] == "PUBLISHED" and rec["published"] is True,
         f"rc={rec['rc']} status={rec['status']}")
    gate(f"{name}:job_zero",
         rec["jobZeroVerifiedFinal"] is True and rec["jobFinalRealZero"] is True
         and rec["jobObservedPids"] == [rec["workerPid"]],
         f"pids={rec['jobObservedPids']} workerPid={rec['workerPid']}")
    gate(f"{name}:worker_ok", rec["workerCode"] == "W59_OK" and rec["sehCode"] == 0,
         f"code={rec['workerCode']} seh={rec['sehCode']}")
    gate(f"{name}:oriented_clean", rec["misorientedAfter"] == 0 and rec["nonManifoldAfter"] == 0)
    if rec["worker"] == "cand":
        gate(f"{name}:candidate_variants_reported",
             rec.get("loadVariant") == "w62-streaming"
             and rec.get("orientVariant") == "w63-compact-orient",
             f"load={rec.get('loadVariant')} orient={rec.get('orientVariant')}")
    if field_sha:
        gate(f"{name}:field_hash", rec["fieldSha"] == field_sha)


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--root", required=True, help="prereg root (contains PREREGISTRATION.json)")
    ap.add_argument("--build-dir", required=True, help="CMake binary dir from the W66 configure")
    ap.add_argument("--out-root", default="", help="results dir (default <root>/results; --dev/--preflight-only require it)")
    args = ap.parse_args()
    dev = args.dev
    root = pathlib.Path(args.root)
    if dev or args.preflight_only:
        if not args.out_root:
            print("--dev/--preflight-only require --out-root <fresh-dir>")
            return 2
        out_root = pathlib.Path(args.out_root)
    else:
        out_root = pathlib.Path(args.out_root) if args.out_root else (root / "results")

    # ===== FAIL-CLOSED PREFLIGHT: no subprocess has been launched yet =====
    errors, prereg, info = preflight(root, args.build_dir, out_root)
    if errors:
        print("PREFLIGHT FAILED (fail-closed; zero subprocesses launched, zero measurements taken):")
        for e in errors:
            print(f"  PREFLIGHT-FAIL {e['category']} :: {e['detail']}")
        nonfresh = any(e["category"] in ("results_root_not_fresh", "results_root_invalid") for e in errors)
        # Only write evidence into a root that was fresh/absent; never
        # touch a pre-existing non-fresh results directory.
        if not nonfresh:
            try:
                out_root.mkdir(parents=True, exist_ok=True)
                (out_root / "PREFLIGHT_FAILED.json").write_bytes(
                    (json.dumps({
                        "ok": False,
                        "subprocessesLaunchedBeforeFailure": SUBPROCESS_LAUNCHES,
                        "errors": errors,
                        "info": info,
                        "preregPath": str(root / "PREREGISTRATION.json"),
                        "buildDir": str(args.build_dir),
                    }, indent=1) + "\n").encode("utf-8"))
            except OSError as exc:
                print(f"  (could not write PREFLIGHT_FAILED.json: {exc})")
        return 2
    print(f"PREFLIGHT PASS :: checked={info['checkedFiles']} hashes "
          f"(expected={info['expectedFiles']}), preregSha256={info['preregSha256']}, "
          f"subprocessesLaunchedSoFar={SUBPROCESS_LAUNCHES}")

    if args.preflight_only:
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "w66_preflight.json").write_bytes(
            (json.dumps({
                "ok": True,
                "mode": "preflight-only",
                "checkedFiles": info["checkedFiles"],
                "expectedFiles": info["expectedFiles"],
                "preregSha256": info["preregSha256"],
                "generatedTestCopiesFrozen": True,
                "subprocessesLaunched": SUBPROCESS_LAUNCHES,
            }, indent=1) + "\n").encode("utf-8"))
        print("PREFLIGHT-ONLY PASS (zero subprocesses launched)")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fields").mkdir(exist_ok=True)
    ctx = Ctx(args.build_dir)
    t_start = time.time()
    gate("preflight:passed_before_any_launch",
         SUBPROCESS_LAUNCHES == 0 and info["checkedFiles"] == info["expectedFiles"] and info["expectedFiles"] > 0,
         f"checked={info['checkedFiles']} expected={info['expectedFiles']} "
         f"launchesBefore={SUBPROCESS_LAUNCHES} preregSha256={info['preregSha256']}")
    gate("preflight:generated_test_copies_and_invoked_files_frozen",
         True,
         "all generated test copies, binaries, retained fields and invoked "
         "files were hash-verified in preflight (exact expected set)")

    if dev:
        sparse_name, small_name = "w66dsparse", "w66d1"
    else:
        sparse_name, small_name = "w66psparse", "w66p1"
    gen_specs = [small_name, sparse_name]

    check_binaries(ctx)
    run_abi_checks(ctx)
    run_unit_suites(ctx, out_root)
    run_repo_tests(ctx, out_root)

    # Fresh fields for this mode only.
    field_paths, field_shas = {}, {}
    for spec in gen_specs:
        f = out_root / "fields" / f"{spec}.tsdf"
        r, dt = run_cmd(f"genfield:{spec}", [str(ctx.probe), "genfield", spec,
                                              "--gen-out", str(f)])
        gate(f"genfield:{spec}", r.returncode == 0 and f.is_file(),
             f"size={f.stat().st_size if f.is_file() else -1}")
        if f.is_file():
            field_paths[spec] = f
            field_shas[spec] = sha256(f)

    # Retained fields: hash allowlist before any use (also frozen in preflight).
    for rname, rspec in RETAINED.items():
        rpath = pathlib.Path(rspec["field"])
        rsha = sha256(rpath) if rpath.is_file() else None
        gate(f"retained:{rname}:field_hash_allowlisted", rsha == rspec["fieldSha"],
             f"sha={str(rsha)[:12]} want={rspec['fieldSha'][:12]}")

    # Retained regression: both arms, W54 reference finals, natural flips.
    retained_recs = {}
    for rname, rspec in RETAINED.items():
        rpath = pathlib.Path(rspec["field"])
        recs = {}
        for tag in ("base", "cand"):
            rec = launch(ctx, out_root, field_name=rname, field_path=rpath,
                         arm="whole512", worker_tag=tag, cap_bytes=GENEROUS_CAP)
            recs[tag] = rec
            ARMS[f"{rname}:whole512:{tag}"] = rec
            check_success(rec, rspec["fieldSha"])
        retained_recs[rname] = recs
        gate(f"retained:{rname}:final_byte_parity",
             recs["base"]["plySha"] is not None and recs["base"]["plySha"] == recs["cand"]["plySha"])
        gate(f"retained:{rname}:w54_reference_final_hash",
             recs["cand"]["plySha"] == rspec["finalPlyShaW54"]
             and recs["base"]["plySha"] == rspec["finalPlyShaW54"],
             f"cand={str(recs['cand']['plySha'])[:12]} want={rspec['finalPlyShaW54'][:12]}")
        gate(f"retained:{rname}:natural_flip_count",
             recs["cand"].get("flippedFaces") == rspec["flippedFaces"]
             and recs["base"].get("flippedFaces") == rspec["flippedFaces"],
             f"base={recs['base'].get('flippedFaces')} cand={recs['cand'].get('flippedFaces')}")

    # Small fresh field: single-arm parity.
    small_recs = {}
    for tag in ("base", "cand"):
        rec = launch(ctx, out_root, field_name=small_name, field_path=field_paths[small_name],
                     arm="whole512", worker_tag=tag, cap_bytes=GENEROUS_CAP)
        small_recs[tag] = rec
        ARMS[f"{small_name}:whole512:{tag}"] = rec
        check_success(rec, field_shas.get(small_name))
    gate(f"{small_name}:final_byte_parity",
         small_recs["base"]["plySha"] is not None
         and small_recs["base"]["plySha"] == small_recs["cand"]["plySha"])

    # Sparse fresh field: generous-cap reps, matched medians.
    by_tag = {"base": [], "cand": []}
    for i, tag in enumerate(REPS_ORDER):
        rec = launch(ctx, out_root, field_name=sparse_name, field_path=field_paths[sparse_name],
                     arm=f"whole512r{i+1}", worker_tag=tag, cap_bytes=GENEROUS_CAP)
        ARMS[f"{sparse_name}:whole512r{i+1}:{tag}"] = rec
        by_tag[tag].append(rec)
        check_success(rec, field_shas.get(sparse_name))
    base_shas = {r["plySha"] for r in by_tag["base"]}
    cand_shas = {r["plySha"] for r in by_tag["cand"]}
    gate(f"{sparse_name}:final_byte_parity_reps",
         len(base_shas) == 1 and base_shas == cand_shas and None not in base_shas)
    base_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["base"]])
    cand_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["cand"]])
    base_wall = median_or_none([r["workerWall"] for r in by_tag["base"]])
    cand_wall = median_or_none([r["workerWall"] for r in by_tag["cand"]])
    sparse_summary = {"basePeakMedian": base_peak, "candPeakMedian": cand_peak,
                      "baseWallMedian": base_wall, "candWallMedian": cand_wall,
                      "vertices": by_tag["cand"][0].get("vertices"),
                      "faces": by_tag["cand"][0].get("faces")}
    gate(f"{sparse_name}:peak_no_material_regression",
         cand_peak is not None and base_peak is not None and cand_peak <= PEAK_FACTOR * base_peak,
         f"base={base_peak} cand={cand_peak}")
    gate(f"{sparse_name}:runtime_le_125pct",
         cand_wall is not None and base_wall is not None and cand_wall <= RUNTIME_FACTOR * base_wall,
         f"baseWall={base_wall} candWall={cand_wall}")

    # PRIMARY ENDPOINT: unchanged 64 MiB whole cap on the sparse field.
    generous_cand_sha = by_tag["cand"][0]["plySha"] if by_tag["cand"] else None
    ep_recs = {}
    for tag in ("base", "cand"):
        rec = launch(ctx, out_root, field_name=sparse_name, field_path=field_paths[sparse_name],
                     arm="endpoint64", worker_tag=tag, cap_bytes=ENDPOINT_CAP_64MIB)
        ARMS[f"{sparse_name}:endpoint64:{tag}"] = rec
        ep_recs[tag] = rec
        if tag == "cand":
            check_success(rec, field_shas.get(sparse_name))
    c_ep, b_ep = ep_recs["cand"], ep_recs["base"]
    gate(f"{sparse_name}:endpoint64_candidate_publishes",
         c_ep["rc"] == 0 and c_ep["status"] == "PUBLISHED" and c_ep["published"] is True
         and c_ep["jobZeroVerifiedFinal"] is True and c_ep["workerCode"] == "W59_OK",
         f"rc={c_ep['rc']} status={c_ep['status']} code={c_ep['workerCode']}")
    gate(f"{sparse_name}:endpoint64_candidate_byte_identical_generous",
         c_ep["plySha"] is not None and c_ep["plySha"] == generous_cand_sha)
    gate(f"{sparse_name}:endpoint64_candidate_peak_under_cap",
         (c_ep["parentPeakPrivate"] or (1 << 62)) <= ENDPOINT_CAP_64MIB,
         f"parentPeak={c_ep['parentPeakPrivate']} cap={ENDPOINT_CAP_64MIB}")
    gate(f"{sparse_name}:endpoint64_baseline_refuses_orient",
         b_ep["rc"] == 10 and b_ep["status"] == "WORKER_FAILED" and not b_ep["published"]
         and b_ep["jobZeroVerifiedFinal"] is True and b_ep["plySha"] is None
         and b_ep["workerCode"] == "W59_FAIL_MEMORY_CAP_ORIENT" and b_ep["failedStage"] == "orient",
         f"rc={b_ep['rc']} code={b_ep['workerCode']} stage={b_ep['failedStage']}")
    att = pathlib.Path(b_ep["attemptDir"]) if b_ep.get("attemptDir") else None
    gate(f"{sparse_name}:endpoint64_failed_attempt_preserved",
         att is not None and att.is_dir() and (att / "manifest.json").is_file(), str(att))
    ENDPOINT["sparse64MiB"] = {
        "field": sparse_name, "capBytes": ENDPOINT_CAP_64MIB,
        "candidatePublished": bool(c_ep["published"]),
        "candidatePeak": c_ep["parentPeakPrivate"], "baselineCode": b_ep["workerCode"],
        "disposition": "PRIMARY GATE: candidate must publish byte-identical under the "
                       "unchanged 64 MiB cap; baseline must refuse at orient",
    }

    # Failure paths (all through the W60 launcher except hash mismatch).
    trunc_path = out_root / "fields" / f"{sparse_name}_trunc.tsdf"
    trunc_path.write_bytes(field_paths[sparse_name].read_bytes()[:-1000])
    rec = launch(ctx, out_root, field_name=sparse_name, field_path=trunc_path,
                 arm="truncated", worker_tag="cand", cap_bytes=GENEROUS_CAP)
    ARMS[f"{sparse_name}:truncated:cand"] = rec
    att = pathlib.Path(rec["attemptDir"]) if rec.get("attemptDir") else None
    gate(f"{sparse_name}:truncated_refused_job_zero_evidence_preserved",
         rec["rc"] == 10 and rec["status"] == "WORKER_FAILED" and not rec["published"]
         and rec["plySha"] is None and rec["jobZeroVerifiedFinal"] is True
         and att is not None and att.is_dir() and (att / "manifest.json").is_file(),
         f"rc={rec['rc']} code={rec['workerCode']} attempt={att}")

    rec = launch(ctx, out_root, field_name=small_name, field_path=field_paths[small_name],
                 arm="fault", worker_tag="cand", cap_bytes=GENEROUS_CAP, extra=["--fault-inject", "1"])
    ARMS[f"{small_name}:fault:cand"] = rec
    gate(f"{small_name}:fault_hardware_classified",
         rec["rc"] == 11 and rec["workerCode"] == "W59_FAIL_HARDWARE_FAULT" and (rec["sehCode"] or 0) != 0
         and not rec["published"] and rec["jobZeroVerifiedFinal"] is True and rec["plySha"] is None,
         f"rc={rec['rc']} code={rec['workerCode']} seh={rec['sehCode']}")

    rec = launch(ctx, out_root, field_name=small_name, field_path=field_paths[small_name],
                 arm="pubinject", worker_tag="cand", cap_bytes=GENEROUS_CAP,
                 extra=["--inject-publish-failure", "1"])
    ARMS[f"{small_name}:pubinject:cand"] = rec
    att = pathlib.Path(rec["attemptDir"]) if rec.get("attemptDir") else None
    staged = att / "staged.ply" if att else None
    staged_sha = sha256(staged) if staged and staged.is_file() else None
    want_sha = ARMS.get(f"{small_name}:whole512:cand", {}).get("plySha")
    gate(f"{small_name}:publish_inject_preserves_staged",
         rec["rc"] == 3 and rec["status"] == "PUBLISH_INJECTED_FAILURE" and not rec["published"]
         and rec["jobZeroVerifiedFinal"] is True and rec["plySha"] is None
         and staged_sha is not None and staged_sha == want_sha,
         f"rc={rec['rc']} status={rec['status']}")

    hash_out = out_root / "arms" / small_name / "hashmm_cand.ply"
    hash_rep = out_root / "arms" / small_name / "hashmm_cand.worker.json"
    r, dt = run_cmd("direct_hash_mismatch",
                    [str(ctx.exe("w65_worker_cand.exe")), "worker", "--name", "hashmm",
                     "--field", str(field_paths[small_name]), "--expect-field-sha256", "0" * 64,
                     "--min-weight", MIN_WEIGHT, "--orient", "1", "--out", str(hash_out),
                     "--report", str(hash_rep), "--cap-stage", "none",
                     "--cap-bytes", "0", "--delta-bytes", "0"])
    hj = json.loads(hash_rep.read_text()) if hash_rep.is_file() else {}
    gate("hashmm:refuses_input_hash_no_output",
         r.returncode == 10 and hj.get("code") == "W59_FAIL_INPUT_HASH" and not hash_out.exists()
         and hj.get("sehCode") == 0,
         f"rc={r.returncode} code={hj.get('code')}")

    # Global Job/SEH tallies over every launcher arm.
    job_bad = [k for k, rec in ARMS.items() if rec.get("jobZeroVerifiedFinal") is not True]
    gate("global:job_zero_on_every_launch", job_bad == [], f"bad={job_bad}")
    seh_arms = [k for k, rec in ARMS.items() if (rec.get("sehCode") or 0) != 0]
    gate("global:zero_unexpected_hardware_faults",
         seh_arms == [f"{small_name}:fault:cand"], f"seh_arms={seh_arms}")

    # Published outputs through production PLY reader + downstream consumers.
    probe = ctx.probe
    downstream_targets = []
    for rname, recs in retained_recs.items():
        downstream_targets.append((rname, recs["cand"]))
    downstream_targets.append((sparse_name, by_tag["cand"][0]))
    for label, rec in downstream_targets:
        ply = pathlib.Path(rec["plyPath"])
        r, dt = run_cmd(f"downstream:{label}",
                        [str(probe), "downstream", str(ply), str(rec["vertices"]), str(rec["faces"])])
        kv = parse_kv_lines(r.stdout)
        gate(f"downstream:{label}:production_ply_reader_and_audit",
             r.returncode == 0 and kv.get("countsOk") == "1" and kv.get("readerAuditOk") == "1"
             and kv.get("misoriented") == "0" and kv.get("nonmanifold") == "0",
             r.stdout.strip())
    sparse_ply = pathlib.Path(by_tag["cand"][0]["plyPath"])
    r, dt = run_cmd("downstream_census_sparse",
                    [str(ctx.exe("w65_mesh_orient_tests_cand.exe")), "--census", str(sparse_ply)])
    gate(f"downstream:{sparse_name}:mesh_orient_census_consumer",
         r.returncode == 0 and '"complete":true' in r.stdout and '"invalid_indices":false' in r.stdout,
         r.stdout.strip()[:200])

    # Independent audits + intact W29 topology gates (separate reporting).
    audit_dir = out_root / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    topology = {}
    for label, rec in [(r, retained_recs[r]["cand"]) for r in RETAINED] + [(sparse_name, by_tag["cand"][0])]:
        ply = pathlib.Path(rec["plyPath"])
        aj = audit_dir / f"{label}_cand_audit.json"
        r, dt = run_cmd(f"audit:{label}", [sys.executable, str(REPO / "tools" / "w61_audit.py"),
                                            str(ply), "--out", str(aj)])
        try:
            audit = json.loads(aj.read_text())
        except Exception as e:  # noqa: BLE001
            gate(f"audit:{label}:parsed", False, str(e))
            continue
        topology[label] = {
            "vertices": audit.get("vertices"), "triangles": audit.get("triangles"),
            "boundaryEdges": audit.get("boundary_edges"),
            "nonManifoldEdges": audit.get("non_manifold_edges"),
            "misorientedEdges": audit.get("misoriented_edges"),
            "vertexComponents": audit.get("vertex_components"),
            "largestFaces": audit.get("largest_vertex_faces"),
            "largestFraction": audit.get("largest_vertex_face_fraction"),
            "componentsLe8": audit.get("components_le_vertex", {}).get("8"),
        }
        gate(f"audit:{label}:independent_clean_and_counts",
             r.returncode == 0 and audit.get("non_manifold_edges") == 0
             and audit.get("misoriented_edges") == 0,
             f"boundary={audit.get('boundary_edges')} vcomp={audit.get('vertex_components')}")
        if label in RETAINED:
            exp = RETAINED[label]
            gate(f"retained:{label}:topology_matches_w52_exactly",
                 audit.get("vertices") == exp["vertices"]
                 and audit.get("triangles") == exp["triangles"]
                 and audit.get("boundary_edges") == exp["boundaryEdges"]
                 and audit.get("vertex_components") == exp["vertexComponents"]
                 and audit.get("largest_vertex_faces") == exp["largestFaces"]
                 and audit.get("components_le_vertex", {}).get("8") == exp["componentsLe8"]
                 and abs(audit.get("largest_vertex_face_fraction", -1) - exp["largestFraction"]) < 1e-9,
                 f"largest={audit.get('largest_vertex_faces')} frac={audit.get('largest_vertex_face_fraction')}")
            # Intact W29 gate, reported separately (expected to fail; not loosened).
            w29_gate(f"retained:{label}:w29_largest_face_fraction_ge_0.99",
                     audit.get("largest_vertex_face_fraction", 0) >= W29_LARGEST_FRACTION_GATE,
                     f"actual={audit.get('largest_vertex_face_fraction')} gate={W29_LARGEST_FRACTION_GATE} "
                     f"(W52-expected failure, unchanged)")

    r, dt = run_cmd("process_check", [str(tasklist_path())])
    leftovers = [ln for ln in r.stdout.splitlines()
                 if any(n in ln for n in ("w65_worker", "w60_runner"))]
    gate("global:no_leftover_processes", not leftovers, "; ".join(leftovers))

    total_wall = time.time() - t_start
    evaluation = {
        "mode": "dev" if dev else "prospective",
        "root": str(root), "buildDir": str(args.build_dir), "outRoot": str(out_root),
        "preflight": {
            "ok": True,
            "checkedFiles": info["checkedFiles"],
            "expectedFiles": info["expectedFiles"],
            "preregSha256": info["preregSha256"],
            "subprocessesLaunchedBeforePreflight": 0,
        },
        "gatesPassed": sum(1 for g in GATES if g["ok"]),
        "gatesTotal": len(GATES),
        "allPass": all(g["ok"] for g in GATES),
        "gates": GATES,
        "w29GateFailures": W29_FAILURES,
        "w29Note": "Largest-component face-share >= 0.99 gates kept intact and reported "
                   "separately; expected failures on ordinary/thin-gap per W52. "
                   "These do not change the primary-gate disposition.",
        "arms": ARMS,
        "endpoint64MiB": ENDPOINT,
        "sparseSummary": sparse_summary,
        "topology": topology,
        "fieldShas": field_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
        "subprocessLaunchesTotal": SUBPROCESS_LAUNCHES,
    }
    (out_root / "w66_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

    sums_path = out_root / "SHA256SUMS"
    files = sorted(p for p in out_root.rglob("*") if p.is_file() and p != sums_path)
    lines = [f"{sha256(p)}  {p.relative_to(out_root).as_posix()}" for p in files]
    sums_path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    mismatches = sum(1 for line in lines
                     if sha256(out_root / line.split("  ", 1)[1]) != line.split("  ", 1)[0])
    print(f"SHA256SUMS entries={len(lines)} mismatches={mismatches}")
    print(f"GATES {evaluation['gatesPassed']}/{evaluation['gatesTotal']} "
          f"allPass={evaluation['allPass']} internalWall={evaluation['internalWallSeconds']}s")
    print(f"W29 separate failures: {[w['name'] for w in W29_FAILURES if not w['passed']]}")
    print(f"ENDPOINT-64MiB-SPARSE published={ENDPOINT.get('sparse64MiB', {}).get('candidatePublished')}")
    if mismatches:
        return 3
    return 0 if evaluation["allPass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
