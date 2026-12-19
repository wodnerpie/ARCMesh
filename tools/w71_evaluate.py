#!/usr/bin/env python3
"""W71 evaluator (evaluation only): paired preserve/watertight
verification of the ACTUAL application export
arcmesh::app::surface::exportGlbChecked (src/app/surface_export.cpp,
linked -- not mirrored) on six fresh deterministic synthetic
ORIGINAL textured surfaces (closed, small-hole, separated,
large-hole refusal, non-manifold refusal, intersecting refusal),
with native validateGlb round-trips, independent strict parsing
(tools/w71_oracle.py), sentinel/no-output refusal checks, and a
headless CPU-only Blender import of the filled sample.

Fail-closed preflight (the W66/W70 pattern): the exact required file
set is re-derived HERE independently of the incoming manifest
(explicit lists and config duplicated from tools/w71_freeze.py by
design) and the run aborts with exit 2 having launched ZERO
subprocesses on missing/malformed preregistration, duplicate keys,
non-canonical aliases, omitted/extra entries, config mismatch, hash
mismatch, or a non-fresh results root. --preflight-only runs exactly
that check.

No reconstruction, real/closed/reserved/W5/blind inputs, GPU
execution, production change or promotion is claimed. The W29
largest-component gate (>= 0.99) is reported SEPARATELY and
unchanged; it is not a primary gate. Single prospective run after
freeze; no tuning or retries.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent

# --- Independent expected-set derivation (duplicated from
# w71_freeze.py BY DESIGN; never imported from the freeze or the
# manifest). ---------------------------------------------------------
EXPLICIT_SOURCES = [
    "tools/w71_integration/CMakeLists.txt",
    "tools/w71_integration/README.md",
    "tools/w71_integration/w71_probe.cpp",
    "tools/w71_freeze.py",
    "tools/w71_evaluate.py",
    "tools/w71_oracle.py",
    "tools/w71_blender_check.py",
    "tools/w70_glb_strict.py",
    "tools/w66_integration/CMakeLists.txt",
    "tools/w66_integration/README.md",
    "tools/w66_integration/w66_probe.cpp",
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
    "src/geometry/marching_cubes.h",
    "src/image/color.cpp", "src/image/decode.cpp", "src/image/orientation.cpp",
    "src/image/pyramid.cpp", "src/image/tile_cache.cpp", "src/image/encode.cpp",
    "CMakeLists.txt",
    "src/app/surface_export.h", "src/app/surface_export.cpp",
    "src/app/surface_stage.h", "src/app/surface_stage.cpp",
    "src/app/dense_common.h",
]

HEADER_GLOBS = [
    ("src/geometry", False),
    ("src/image", False),
    ("src/app", False),
    ("tools/w61_lowmem/overlay", True),
    ("tools/w53_conflict_local/overlay", True),
]

W71_BINARIES = [
    "w71_probe_cand.exe", "w71_surface_export.lib",
    "w65_geom_cand.lib", "w65_image.lib",
]

WORKSTREAM = "W71 isolated CPU verification of actual application watertight GLB export (exportGlbChecked watertight policy paired against preserve)"


def find_blender():
    base = pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files"))
    root = base / "Blender Foundation"
    found = []
    if root.is_dir():
        for exe in root.rglob("blender.exe"):
            if exe.is_file():
                found.append(exe)
    if not found:
        return None
    return sorted(found, key=lambda p: p.as_posix())[-1]


def expected_config():
    blender = find_blender()
    return {
        "devSpec": "w71d1",
        "prospectiveSpec": "w71p1",
        "specs": {
            "w71d1": {
                "subdiv": 3,
                "closedCentre": [-0.42, 0.31, 0.18], "closedRadius": 0.54,
                "holeCentre": [0.38, -0.24, -0.30], "holeRadius": 0.62,
                "holeDirRaw": [0.45, 0.78, 0.44],
                "sepACentre": [-0.85, 0.42, -0.36], "sepARadius": 0.46,
                "sepHoleDirRaw": [-0.30, 0.88, 0.37],
                "sepBCentre": [0.78, -0.48, 0.44], "sepBRadius": 0.34,
                "largeCentre": [0.10, 0.52, -0.55], "largeRadius": 0.58,
                "largeDirRaw": [0.20, 0.35, 1.00],
                "nonmanCentre": [-0.15, -0.62, 0.48], "nonmanRadius": 0.52,
                "finDirRaw": [0.55, 0.45, 0.70],
                "interACentre": [-0.38, 0.10, 0.22], "interARadius": 0.55,
                "interBCentre": [0.42, -0.18, -0.14], "interBRadius": 0.48,
                "flipStride": 173, "flipOffset": 41,
            },
            "w71p1": {
                "subdiv": 3,
                "closedCentre": [0.47, -0.36, -0.14], "closedRadius": 0.50,
                "holeCentre": [-0.34, 0.28, 0.41], "holeRadius": 0.57,
                "holeDirRaw": [-0.62, 0.41, 0.67],
                "sepACentre": [0.82, 0.38, 0.30], "sepARadius": 0.43,
                "sepHoleDirRaw": [0.52, -0.74, 0.44],
                "sepBCentre": [-0.76, -0.44, -0.40], "sepBRadius": 0.37,
                "largeCentre": [-0.08, -0.48, 0.52], "largeRadius": 0.53,
                "largeDirRaw": [-0.31, 0.18, 1.00],
                "nonmanCentre": [0.18, 0.60, -0.44], "nonmanRadius": 0.48,
                "finDirRaw": [-0.48, 0.62, 0.61],
                "interACentre": [0.36, -0.12, -0.20], "interARadius": 0.51,
                "interBCentre": [-0.44, 0.20, 0.16], "interBRadius": 0.45,
                "flipStride": 149, "flipOffset": 97,
            },
        },
        "cases": [
            {"name": "closed", "expectedWatertightOk": True,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": ""},
            {"name": "hole_small", "expectedWatertightOk": True,
             "expectInferredPositive": True, "expectedComponents": 1,
             "refusalNeedle": ""},
            {"name": "separated", "expectedWatertightOk": True,
             "expectInferredPositive": True, "expectedComponents": 2,
             "refusalNeedle": ""},
            {"name": "large_hole_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": "inferred fill area"},
            {"name": "nonmanifold_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 1,
             "refusalNeedle": "not a valid orientable surface"},
            {"name": "intersecting_refuse", "expectedWatertightOk": False,
             "expectInferredPositive": False, "expectedComponents": 2,
             "refusalNeedle": "observed face pairs are invalid"},
        ],
        "atlas": {"targetSize": 512, "gutter": 4, "texelsPerUnit": 150.0,
                  "maxChartAngleDegrees": 54.0},
        "texturePattern": {
            "id": "w71-uv-smooth-v1",
            "formula": "r=0.24+0.46u+0.13sin(2pi(1.25u+0.65v)+phaseR);"
                       "g=0.22+0.42v+0.12cos(2pi(0.85u-1.45v)+phaseG);"
                       "b=0.80-0.40uv+0.11sin(2pi(1.90v-0.35u)+phaseB);"
                       "clamp[0.03,0.97]",
            "phases": {"w71d1": [0.7, 2.1, 4.0], "w71p1": [2.9, 0.4, 1.3]},
        },
        "textureSourceIds": ["7101", "7102"],
        "thresholds": {
            "textureMaxError": 0.03,
            "areaRelTol": 0.0001,
            "maxNormalError": 0.001,
            "blenderNormalMismatchFractionMax": 0.005,
            "blenderExtentTol": 0.001,
            "blenderVolumeRelTol": 0.02,
        },
        "w29LargestFractionGate": 0.99,
        "blenderExe": blender.as_posix() if blender is not None else None,
        "preflightVersion": "w71-failclosed-1",
        "canonicalPathRule": "single canonical POSIX key per file: repo-relative "
                             "for in-repo files, absolute otherwise",
        "commands": [
            "cmake -S tools/w71_integration -B <W71_BUILD> -G \"Visual Studio 17 2022\" -A x64",
            "cmake --build <W71_BUILD> --config Release --parallel --target w71_probe_cand",
            "python tools/w71_freeze.py --root <root> --build-dir <W71_BUILD>",
            "python tools/w71_evaluate.py --root <root> --build-dir <W71_BUILD>",
        ],
        "note": "Single prospective run after this freeze; no retuning/retries. "
                "Exports are the ACTUAL arcmesh::app::surface::exportGlbChecked "
                "linked from the CPU-only production module "
                "src/app/surface_export.cpp (no mirrored body, no shim, "
                "no stubs, no surface_stage.cpp link), paired preserve vs "
                "watertight on identical synthetic caller inputs. W29 "
                "largest-fraction gate reported separately, intact and "
                "unchanged (the separated fixture sits below 0.99 by "
                "design). No production promotion, no release claim.",
    }


def canonical_key(path):
    rp = pathlib.Path(path).resolve()
    try:
        return rp.relative_to(REPO.resolve()).as_posix()
    except ValueError:
        return rp.as_posix()


def find_in_build(build, name):
    hits = sorted(p for p in pathlib.Path(build).rglob(name) if p.is_file())
    if hits:
        return hits[0]
    return pathlib.Path(build) / "Release" / name


def build_layout(build_dir):
    build = pathlib.Path(build_dir)
    return {
        "build": build,
        "probe_cand": find_in_build(build, "w71_probe_cand.exe"),
        "surface_lib": find_in_build(build, "w71_surface_export.lib"),
        "geom_lib": find_in_build(build, "w65_geom_cand.lib"),
        "image_lib": find_in_build(build, "w65_image.lib"),
        "gen_log": build / "generated-tests.diff.log",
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
    for name in W71_BINARIES:
        add(find_in_build(layout["build"], name))
    add(layout["gen_log"])
    add(tasklist_path())
    blender = find_blender()
    if blender is not None:
        add(blender)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def preflight(root, build_dir, out_root):
    """Fail-closed check. Pure filesystem reads/hashing ONLY."""
    errors = []
    info = {"expectedFiles": 0, "checkedFiles": 0, "preregSha256": None}

    def err(category, detail):
        errors.append({"category": category, "detail": str(detail)})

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

    try:
        expected = expected_files(build_dir)
    except ValueError as e:
        err("expected_set_collision", e)
        return errors, None, info
    info["expectedFiles"] = len(expected)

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

    bad_format = [k for k, v in hashes.items()
                  if not isinstance(v, str) or not HEX64.fullmatch(v)]
    if bad_format:
        err("hash_value_malformed", f"{len(bad_format)} value(s) not lowercase sha256 hex: "
                                    f"{sorted(bad_format)[:10]}")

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

    cfg = prereg.get("config")
    want_cfg = expected_config()
    if cfg != want_cfg:
        if isinstance(cfg, dict):
            diffs = sorted(k for k in set(cfg) | set(want_cfg) if cfg.get(k) != want_cfg.get(k))
        else:
            diffs = ["<config is not an object>"]
        err("config_mismatch", f"config differs at keys: {diffs}")

    mismatched = []
    absent = []
    checked = 0
    for key in sorted(exp_keys & in_keys):
        p = expected[key]
        if not isinstance(hashes.get(key), str) or not HEX64.fullmatch(hashes.get(key, "")):
            continue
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
SUBPROCESS_LAUNCHES = 0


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


def dig(obj, *keys, default=None):
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def relerr(a, b):
    if b:
        return abs(a - b) / abs(b)
    return abs(a - b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--root", required=True)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-root", default="")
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

    errors, prereg, info = preflight(root, args.build_dir, out_root)
    if errors:
        print("PREFLIGHT FAILED (fail-closed; zero subprocesses, zero measurements):")
        for e in errors:
            print(f"  PREFLIGHT-FAIL {e['category']} :: {e['detail']}")
        nonfresh = any(e["category"] in ("results_root_not_fresh", "results_root_invalid")
                       for e in errors)
        if not nonfresh:
            try:
                out_root.mkdir(parents=True, exist_ok=True)
                (out_root / "PREFLIGHT_FAILED.json").write_bytes(
                    (json.dumps({
                        "ok": False,
                        "subprocessesLaunchedBeforeFailure": SUBPROCESS_LAUNCHES,
                        "errors": errors, "info": info,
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
        (out_root / "w71_preflight.json").write_bytes(
            (json.dumps({
                "ok": True, "mode": "preflight-only",
                "checkedFiles": info["checkedFiles"],
                "expectedFiles": info["expectedFiles"],
                "preregSha256": info["preregSha256"],
                "subprocessesLaunched": SUBPROCESS_LAUNCHES,
            }, indent=1) + "\n").encode("utf-8"))
        print("PREFLIGHT-ONLY PASS (zero subprocesses launched)")
        return 0

    cfg = prereg["config"]
    TH = cfg["thresholds"]
    spec_name = cfg["devSpec"] if dev else cfg["prospectiveSpec"]
    layout = build_layout(args.build_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cases_dir = out_root / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    gate("preflight:passed_before_any_launch",
         SUBPROCESS_LAUNCHES == 0 and info["checkedFiles"] == info["expectedFiles"]
         and info["expectedFiles"] > 0,
         f"checked={info['checkedFiles']} expected={info['expectedFiles']} "
         f"launchesBefore={SUBPROCESS_LAUNCHES}")
    gate("preflight:all_invoked_files_hash_frozen", True,
         "sources, headers, binaries, Blender and tasklist were "
         "hash-verified in preflight (exact expected set)")

    named = {
        "probe_cand": layout["probe_cand"], "surface_lib": layout["surface_lib"],
        "geom_lib": layout["geom_lib"], "image_lib": layout["image_lib"],
    }
    for label, p in sorted(named.items()):
        gate(f"binary:{label}", p.is_file(), str(p))
    gpu_hits = []
    probe_exe = layout["probe_cand"]
    if probe_exe.is_file():
        low = probe_exe.read_bytes().lower()
        if (b"sycl" in low or b"dxgi.dll" in low or b"d3d11.dll" in low
                or b"sweepplanesgpu" in low or b"fuseviewsgpu" in low
                or b"devicecontext" in low):
            gpu_hits.append("probe_cand")
    gate("binary:no_gpu_markers_in_probe_exe", gpu_hits == [], f"hits={gpu_hits}")
    surface_lib = layout["surface_lib"]
    surface_bytes = surface_lib.read_bytes() if surface_lib.is_file() else b""
    # The Release exe carries no symbol names (W70's exe scan cannot be
    # repeated here); the LINKED static library does: its object symbol
    # table holds the mangled production function, and the cmake/probe
    # gates below prove the probe calls and links exactly that TU.
    gate("binary:actual_export_symbol_present",
         b"?exportGlbChecked@surface@app@arcmesh@@" in surface_bytes,
         "mangled arcmesh::app::surface::exportGlbChecked in "
         "w71_surface_export.lib (built from src/app/surface_export.cpp)")
    cmake71_text = (REPO / "tools" / "w71_integration" / "CMakeLists.txt").read_text()
    cmake71 = cmake71_text.lower()
    cmake65 = (REPO / "tools" / "w65_integration" / "CMakeLists.txt").read_text().lower()
    cmake66 = (REPO / "tools" / "w66_integration" / "CMakeLists.txt").read_text().lower()
    gate("cmake:no_gpu_linkage",
         "fsycl" not in cmake71 and "arcmesh_gpu" not in cmake71
         and "fsycl" not in cmake65 and "arcmesh_gpu" not in cmake65
         and "fsycl" not in cmake66 and "arcmesh_gpu" not in cmake66)
    probe_src = (REPO / "tools" / "w71_integration" / "w71_probe.cpp").read_text()
    cmake71_code = "\n".join(
        ln for ln in cmake71_text.splitlines() if not ln.strip().startswith("#"))
    gate("cmake:actual_surface_export_linked_no_mirror",
         "src/app/surface_export.cpp" in cmake71_code
         and "src/app/surface_stage.cpp" not in cmake71_code
         and "sycl_shim" not in cmake71_code
         and '#include "surface_export.h"' in probe_src
         and '#include "surface_stage.h"' not in probe_src
         and "exportGlbChecked" in probe_src
         and "orientMeshConsistent(mesh)" not in probe_src
         and "writeGlb(" not in probe_src
         and "fillBoundaryLoops(" not in probe_src,
         "CMakeLists builds src/app/surface_export.cpp only (no "
         "surface_stage.cpp, no shim); probe includes surface_export.h, "
         "calls exportGlbChecked and contains no export/fill body")

    # Paired probe run (all six cases, both policies, in one process).
    probe_json_path = out_root / "probe.json"
    r, dt = run_cmd(f"probe:{spec_name}",
                    [str(probe_exe), "run", spec_name, str(cases_dir),
                     str(probe_json_path)],
                    env_extra={"TEMP": str(tmp_dir), "TMP": str(tmp_dir)},
                    cwd=str(cases_dir))
    (out_root / "probe.stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    probe = None
    if probe_json_path.is_file():
        try:
            probe = json.loads(probe_json_path.read_text())
        except Exception as e:  # noqa: BLE001
            gate("probe:json_parsed", False, str(e))
    gate("probe:ran_structural",
         r.returncode == 0 and probe is not None
         and probe.get("structuralOkAll") is True
         and probe.get("spec") == spec_name
         and [c.get("name") for c in probe.get("cases", [])]
         == [c["name"] for c in cfg["cases"]],
         f"rc={r.returncode} wall={dt:.2f}s "
         f"tail={(r.stdout + r.stderr).strip().splitlines()[-1:]}")
    probe_by_name = {c.get("name"): c for c in (probe or {}).get("cases", [])}

    # Independent oracle.
    oracle_json_path = out_root / "oracle.json"
    r2, dt2 = run_cmd("oracle",
                      [sys.executable, str(REPO / "tools" / "w71_oracle.py"),
                       "--spec", spec_name, "--cases-json", str(probe_json_path),
                       "--dir", str(cases_dir), "--out", str(oracle_json_path)],
                      env_extra={"TEMP": str(tmp_dir), "TMP": str(tmp_dir)},
                      cwd=str(out_root))
    (out_root / "oracle.stdout.txt").write_text(r2.stdout + "\nSTDERR\n" + r2.stderr)
    oracle = None
    if oracle_json_path.is_file():
        try:
            oracle = json.loads(oracle_json_path.read_text())
        except Exception as e:  # noqa: BLE001
            gate("oracle:json_parsed", False, str(e))
    gate("oracle:ran_ok", r2.returncode == 0 and oracle is not None
         and oracle.get("ok") is True and oracle.get("spec") == spec_name,
         f"rc={r2.returncode} wall={dt2:.2f}s tail={(r2.stdout + r2.stderr).strip().splitlines()[-1:]}")
    oracle_by_name = {c.get("name"): c for c in (oracle or {}).get("cases", [])}

    glb_paths = {}
    glb_shas = {}
    sentinel_shas = {}

    for case_cfg in cfg["cases"]:
        name = case_cfg["name"]
        cj = probe_by_name.get(name)
        oj = oracle_by_name.get(name)
        if cj is None or oj is None:
            gate(f"{name}:probe_and_oracle_present", False,
                 f"probe={'yes' if cj else 'missing'} oracle={'yes' if oj else 'missing'}")
            continue
        preserve_path = cases_dir / f"{name}_preserve.glb"
        watertight_path = cases_dir / f"{name}_watertight.glb"
        glb_paths[f"{name}:preserve"] = str(preserve_path)
        glb_shas[f"{name}:preserve"] = sha256(preserve_path) if preserve_path.is_file() else None
        if case_cfg["expectedWatertightOk"]:
            glb_paths[f"{name}:watertight"] = str(watertight_path)
            glb_shas[f"{name}:watertight"] = (sha256(watertight_path)
                                              if watertight_path.is_file() else None)
        else:
            sentinel_shas[name] = (sha256(watertight_path)
                                   if watertight_path.is_file() else None)
        A = cj["atlas"]
        RA = cj["raw"]["audit"]
        P = cj["preserve"]
        W = cj["watertight"]
        OP = oj.get("preserve") or {}
        OW = oj.get("watertight") or {}
        flipped_count = cj["raw"]["flippedFaceCount"]

        gate(f"{name}:atlas_valid_seams_present",
             A["valid"] is True and A["error"] == ""
             and A["triangles"] == cj["raw"]["triangles"]
             and A["duplicateVertices"] > 0 and A["seamEdges"] > 0
             and A["vertices"] == P["validation"]["vertices"]
             and dig(P, "validation", "vertices") == P["report"]["vertices"],
             f"{A['width']}x{A['height']} charts={A['charts']} "
             f"dup={A['duplicateVertices']} seamEdges={A['seamEdges']}")
        gate(f"{name}:caller_inputs_immutable",
             cj["raw"]["unmodified"] is True
             and cj["raw"]["hashBefore"] == cj["raw"]["hashAfterPreserve"]
             == cj["raw"]["hashAfterWatertight"]
             and A["unchanged"] is True and cj["texture"]["unchanged"] is True,
             f"raw={cj['raw']['hashBefore'][:12]} atlasHash={A['hashBefore'][:12]}")
        gate(f"{name}:orientation_flips_match_raw",
             P["orientation"]["flippedFaces"] == flipped_count
             and W["orientation"]["flippedFaces"] == flipped_count
             and P["orientation"]["flippedMaskCount"] == flipped_count,
             f"flippedRaw={flipped_count} "
             f"preserve={P['orientation']['flippedFaces']} "
             f"watertight={W['orientation']['flippedFaces']}")
        if flipped_count > 0:
            gate(f"{name}:hole_loop_seam_and_simple_loop",
                 A["holeLoopSeamVertexCount"] >= 1
                 and cj["raw"]["boundaryVertexCount"] >= 3
                 and cj["raw"]["boundaryVertexCount"] == RA["boundaryEdges"],
                 f"loopVerts={cj['raw']['boundaryVertexCount']} "
                 f"seamLoopVerts={A['holeLoopSeamVertexCount']} "
                 f"boundaryEdges={RA['boundaryEdges']}")

        # ---- preserve (every case publishes preserve) ----
        gate(f"{name}:preserve_export_native_ok",
             P["ok"] is True and P["threw"] is False and P["policy"] == "preserve"
             and P["refusal"] == "" and P["report"]["inferredFaces"] == 0
             and P["validation"]["ok"] is True and P["validation"]["errors"] == []
             and P["validation"]["hasFillPrimitive"] is False
             and P["validation"]["nonFiniteValues"] == 0
             and P["validation"]["uvOutOfRange"] == 0
             and P["validation"]["maxNormalError"] < TH["maxNormalError"]
             and P["roundtrip"]["positionUvMultisetMismatches"] == 0
             and P["roundtrip"]["triangleVsOrientedMismatches"] == 0
             and P["validation"]["vertices"] == A["vertices"]
             and P["validation"]["triangles"] == A["triangles"],
             f"verts={P['validation']['vertices']} tris={P['validation']['triangles']} "
             f"maxNormErr={P['validation']['maxNormalError']:.3g} "
             f"errors={P['validation']['errors']}")
        gate(f"{name}:preserve_oracle_parsed",
             OP.get("parsed") is True and OP.get("ok") is True
             and OP.get("errors") == [],
             f"errors={OP.get('errors')}")
        mats = OP.get("materials") or []
        mat0 = mats[0] if mats else {}
        extras = OP.get("extras") or {}
        gate(f"{name}:preserve_container_extras_material",
             dig(OP, "container", "magicOk") is True
             and dig(OP, "container", "version") == 2
             and dig(OP, "container", "declaredLength") == dig(OP, "container", "fileLength")
             and OP.get("primitiveCount") == 1 and OP.get("materialCount") == 1
             and OP.get("generator") == "ARCMesh"
             and extras.get("metric") is False
             and extras.get("textureSourceIds") == cfg["textureSourceIds"]
             and extras.get("textureWidth") == A["width"]
             and extras.get("textureHeight") == A["height"]
             and extras.get("vertices") == A["vertices"]
             and extras.get("triangles") == A["triangles"]
             and extras.get("inferredFaces") == 0
             and dig(OP, "prim0", "material") == 0
             and dig(OP, "prim0", "hasTexcoord0") is True
             and dig(OP, "prim0", "mode") == 4
             and dig(OP, "prim0", "indexOutOfRange") == 0
             and mat0.get("name") == "ARCMeshBaseColor"
             and dig(mat0, "pbrMetallicRoughness", "baseColorTexture", "index") == 0
             and dig(mat0, "pbrMetallicRoughness", "metallicFactor") == 0
             and dig(mat0, "pbrMetallicRoughness", "roughnessFactor") == 1
             and OP.get("positionMinMaxError", 9.9) < 1e-6,
             f"extras={extras} mat0={mat0.get('name')}")
        gate(f"{name}:preserve_layout_exact_triangle_bijection",
             OP.get("positionMismatchesVsLayout") == 0
             and OP.get("uvMismatchesVsLayout") == 0
             and OP.get("prim0TriangleUnmatchedVsRaw") == 0
             and OP.get("flippedFacesMatched") == flipped_count
             and OP.get("flippedFacesRepaired") == flipped_count
             and OP.get("unflippedFacesWrongDirection") == 0
             and dig(OP, "prim0", "vertices") == oj.get("layoutVertices")
             and dig(OP, "prim0", "triangles") == oj.get("layoutTriangles"),
             f"posMis={OP.get('positionMismatchesVsLayout')} "
             f"uvMis={OP.get('uvMismatchesVsLayout')} "
             f"unmatched={OP.get('prim0TriangleUnmatchedVsRaw')} "
             f"repaired={OP.get('flippedFacesRepaired')}/{flipped_count}")
        gate(f"{name}:preserve_topology_matches_raw",
             dig(OP, "prim0Topology", "boundaryEdges") == RA["boundaryEdges"]
             and dig(OP, "prim0Topology", "nonManifoldEdges") == RA["nonManifoldEdges"]
             and dig(OP, "prim0Topology", "misorientedEdges") == 0
             and dig(OP, "prim0Topology", "weldedVertices") == oj.get("rawUsedVertices")
             and dig(OP, "prim0Topology", "weldedTriangles") == cj["raw"]["triangles"]
             and dig(OP, "prim0Topology", "degenerateWeldedTriangles") == 0
             and dig(OP, "prim0Topology", "components") == RA["components"],
             f"boundary={dig(OP, 'prim0Topology', 'boundaryEdges')} "
             f"nonman={dig(OP, 'prim0Topology', 'nonManifoldEdges')} "
             f"misoriented={dig(OP, 'prim0Topology', 'misorientedEdges')} "
             f"comp={dig(OP, 'prim0Topology', 'components')}")
        gate(f"{name}:preserve_texture_preserved",
             dig(OP, "texture", "width") == A["width"]
             and dig(OP, "texture", "height") == A["height"]
             and dig(OP, "texture", "crcOk") is True
             and dig(OP, "texture", "hasSRGBChunk") is True
             and dig(OP, "texture", "mimeType") == "image/png"
             and dig(OP, "texture", "maxErrorAll", default=9.9) <= TH["textureMaxError"]
             and (flipped_count == 0
                  or (dig(OP, "texture", "maxErrorFlipped", default=9.9)
                      <= TH["textureMaxError"]
                      and dig(OP, "texture", "flippedFacesSampled") == flipped_count
                      and dig(OP, "texture", "maxErrorUnflipped", default=9.9)
                      <= TH["textureMaxError"])),
             f"maxAll={dig(OP, 'texture', 'maxErrorAll')} "
             f"flipped={dig(OP, 'texture', 'maxErrorFlipped')} "
             f"unflipped={dig(OP, 'texture', 'maxErrorUnflipped')}")
        gate(f"{name}:preserve_area_and_winding",
             OP.get("prim1Present") is False
             and relerr(dig(OP, "areas", "prim0Area", default=-1),
                        oj.get("rawAreaFloat32") or -1) <= TH["areaRelTol"]
             and OP.get("prim0WindingAgreementFraction") == 1.0,
             f"prim0Area={dig(OP, 'areas', 'prim0Area')} "
             f"rawArea={oj.get('rawAreaFloat32')} "
             f"windAgree={OP.get('prim0WindingAgreementFraction')}")

        # ---- watertight ----
        if case_cfg["expectedWatertightOk"]:
            inferred = W["fill"]["inferredFaces"]
            loops = 1 if case_cfg["expectInferredPositive"] else 0
            gate(f"{name}:watertight_export_fill_counts",
                 W["ok"] is True and W["threw"] is False
                 and W["policy"] == "watertight" and W["refusal"] == ""
                 and W["fill"]["ok"] is True
                 and W["fill"]["boundaryLoops"] == loops
                 and W["fill"]["filledLoops"] == loops
                 and W["report"]["inferredFaces"] == inferred
                 and W["fill"]["inferredFlagCount"] == inferred
                 and (inferred > 0) == case_cfg["expectInferredPositive"]
                 and W["fill"]["boundaryEdgesAfter"] == 0
                 and W["fill"]["nonManifoldEdges"] == 0
                 and W["fill"]["misorientedEdgesAfter"] == 0
                 and W["fill"]["capIntersections"] == 0
                 and W["fill"]["closedComponents"] == case_cfg["expectedComponents"]
                 and W["validation"]["ok"] is True
                 and W["validation"]["errors"] == []
                 and W["validation"]["hasFillPrimitive"]
                 == case_cfg["expectInferredPositive"]
                 and W["validation"]["fillTriangles"] == inferred
                 and W["validation"]["fillVertices"] == 3 * inferred
                 and W["validation"]["fillIndexOutOfRange"] == 0
                 and W["roundtrip"]["positionUvMultisetMismatches"] == 0
                 and W["roundtrip"]["triangleVsOrientedMismatches"] == 0,
                 f"loops={W['fill']['boundaryLoops']} inferred={inferred} "
                 f"fillArea={W['fill']['inferredArea']:.6g} "
                 f"obsArea={W['fill']['observedArea']:.6g} "
                 f"closedComp={W['fill']['closedComponents']}")
            gate(f"{name}:watertight_oracle_parsed",
                 OW.get("parsed") is True and OW.get("ok") is True
                 and OW.get("errors") == [],
                 f"errors={OW.get('errors')}")
            gate(f"{name}:watertight_combined_closed_topology",
                 dig(OW, "combinedTopology", "boundaryEdges") == 0
                 and dig(OW, "combinedTopology", "nonManifoldEdges") == 0
                 and dig(OW, "combinedTopology", "misorientedEdges") == 0
                 and dig(OW, "combinedTopology", "degenerateWeldedTriangles") == 0
                 and dig(OW, "combinedTopology", "components")
                 == case_cfg["expectedComponents"]
                 and dig(OW, "combinedTopology", "eulerCharacteristic")
                 == 2 * case_cfg["expectedComponents"]
                 and OW.get("combinedDuplicateWeldedTriples") == 0
                 and OW.get("combinedDuplicateExcessFaces") == 0
                 and OW.get("unknownComponentWeldedTriangles") == 0
                 and OW.get("crossComponentTriangles") == 0
                 and len(OW.get("perComponentVolumes") or {}) == case_cfg["expectedComponents"]
                 and all(v > 0 for v in (OW.get("perComponentVolumes") or {}).values()),
                 f"boundary={dig(OW, 'combinedTopology', 'boundaryEdges')} "
                 f"nonman={dig(OW, 'combinedTopology', 'nonManifoldEdges')} "
                 f"misoriented={dig(OW, 'combinedTopology', 'misorientedEdges')} "
                 f"euler={dig(OW, 'combinedTopology', 'eulerCharacteristic')} "
                 f"compVols={OW.get('perComponentVolumes')}")
            mats_w = OW.get("materials") or []
            mat1 = mats_w[1] if len(mats_w) > 1 else {}
            pbr1 = dig(mat1, "pbrMetallicRoughness") or {}
            gate(f"{name}:watertight_fill_labelled_separately",
                 OW.get("primitiveCount") == (2 if inferred > 0 else 1)
                 and OW.get("materialCount") == (2 if inferred > 0 else 1)
                 and OW.get("prim1Present") is case_cfg["expectInferredPositive"]
                 and dig(OW, "extras", "inferredFaces") == inferred
                 and OW.get("prim1LoopVertexViolations") == 0
                 and (inferred == 0
                      or (dig(OW, "prim1", "material") == 1
                          and dig(OW, "prim1", "hasTexcoord0") is False
                          and dig(OW, "prim1", "indexComponentType") == 5125
                          and dig(OW, "prim1", "triangles") == inferred
                          and dig(OW, "prim1", "vertices") == 3 * inferred
                          and dig(OW, "prim1", "indexOutOfRange") == 0
                          and mat1.get("name") == "ARCMeshInferredFill"
                          and "baseColorTexture" not in pbr1
                          and pbr1.get("baseColorFactor") == [1, 0.35, 0, 1])),
                 f"prims={OW.get('primitiveCount')} "
                 f"mats={[m.get('name') for m in mats_w]} "
                 f"prim1Tris={dig(OW, 'prim1', 'triangles')} "
                 f"prim1={OW.get('prim1')}")
            gate(f"{name}:watertight_areas_match_probe",
                 relerr(dig(OW, "areas", "prim0Area", default=-1),
                        W["fill"]["observedArea"]) <= TH["areaRelTol"]
                 and (inferred == 0
                      and dig(OW, "areas", "prim1Area") == 0.0
                      or relerr(dig(OW, "areas", "prim1Area", default=-1),
                                W["fill"]["inferredArea"]) <= TH["areaRelTol"]),
                 f"prim0Area={dig(OW, 'areas', 'prim0Area')} "
                 f"probeObs={W['fill']['observedArea']} "
                 f"prim1Area={dig(OW, 'areas', 'prim1Area')} "
                 f"probeFill={W['fill']['inferredArea']}")
            gate(f"{name}:watertight_prim0_identical_to_preserve",
                 OP.get("prim0DataSha256") is not None
                 and OP.get("prim0DataSha256") == OW.get("prim0DataSha256")
                 and OP.get("pngSha256") == OW.get("pngSha256"),
                 f"preservePrim0={str(OP.get('prim0DataSha256'))[:12]} "
                 f"watertightPrim0={str(OW.get('prim0DataSha256'))[:12]}")
            gate(f"{name}:watertight_texture_and_winding",
                 dig(OW, "texture", "maxErrorAll", default=9.9) <= TH["textureMaxError"]
                 and OW.get("combinedWindingAgreementFraction") == 1.0
                 and OW.get("prim0WindingAgreementFraction") == 1.0,
                 f"maxErr={dig(OW, 'texture', 'maxErrorAll')} "
                 f"combinedWind={OW.get('combinedWindingAgreementFraction')} "
                 f"prim0Wind={OW.get('prim0WindingAgreementFraction')}")
        else:
            gate(f"{name}:watertight_refused_cleanly",
                 W["ok"] is False and W["threw"] is False
                 and W["policy"] == "watertight"
                 and case_cfg["refusalNeedle"] in (W["refusal"] or "")
                 and W["fill"]["ok"] is False
                 and W["report"]["bytes"] == 0
                 and W["report"]["inferredFaces"] == 0
                 and W["validation"]["ok"] is False,
                 f"refusal={W['refusal']!r}")
            gate(f"{name}:watertight_sentinel_unchanged_no_output",
                 cj["sentinel"]["checked"] is True
                 and cj["sentinel"]["unchanged"] is True
                 and cj["sentinel"]["beforeHash"] == cj["sentinel"]["afterHash"]
                 and OW.get("sentinelUnchanged") is True
                 and (name != "nonmanifold_refuse"
                      or (cj["absentAttempt"]["checked"] is True
                          and cj["absentAttempt"]["stillAbsent"] is True
                          and oj.get("absentAttemptFileExists") is False)),
                 f"sentinelBefore={cj['sentinel']['beforeHash'][:12]} "
                 f"after={cj['sentinel']['afterHash'][:12]} "
                 f"oracle={OW.get('sentinelUnchanged')}")

    # Blender CPU import of the filled (hole_small watertight) sample.
    blender = find_blender()
    hole_cj = probe_by_name.get("hole_small") or {}
    hole_oj = oracle_by_name.get("hole_small") or {}
    hole_ow = hole_oj.get("watertight") or {}
    if blender is None:
        gate("blender:filled_sample_imported", False,
             "no local Blender found under Program Files/Blender Foundation")
    else:
        filled_path = cases_dir / "hole_small_watertight.glb"
        scratch = out_root / "blender" / "hole_small"
        (scratch / "user-config").mkdir(parents=True, exist_ok=True)
        bj_path = scratch / "hole_small.blender.json"
        env_extra = {
            "TEMP": str(scratch), "TMP": str(scratch),
            "BLENDER_USER_CONFIG": str(scratch / "user-config"),
        }
        r3, dt3 = run_cmd(
            "blender:hole_small",
            [str(blender), "--background", "--factory-startup",
             "--python", str(REPO / "tools" / "w71_blender_check.py"), "--",
             "--glb", str(filled_path), "--json", str(bj_path)],
            env_extra=env_extra, cwd=str(scratch))
        (scratch / "blender.stdout.txt").write_text(r3.stdout + "\nSTDERR\n" + r3.stderr)
        bj = None
        if bj_path.is_file():
            try:
                bj = json.loads(bj_path.read_text())
            except Exception as e:  # noqa: BLE001
                gate("blender:json_parsed", False, str(e))
        A = dig(hole_cj, "atlas") or {}
        observed_tris = A.get("triangles")
        inferred_tris = dig(hole_cj, "watertight", "fill", "inferredFaces")
        total_tris = (observed_tris + inferred_tris
                      if isinstance(observed_tris, int)
                      and isinstance(inferred_tris, int) else -1)
        gate("blender:filled_sample_imported",
             bj is not None and bj.get("passed") is True and bj.get("errors") == []
             and bj.get("objects") == 1
             and bj.get("polygons") == total_tris
             and bj.get("triangles") == total_tris
             and bj.get("uv_out_of_range") == 0
             and bj.get("nonfinite_vertices") == 0
             and bj.get("normal_mismatch_fraction", 1.0)
             <= TH["blenderNormalMismatchFractionMax"],
             f"rc={r3.returncode} wall={dt3:.2f}s verts={bj.get('vertices') if bj else None} "
             f"polys={bj.get('polygons') if bj else None}/{total_tris} "
             f"normMis={bj.get('normal_mismatch_fraction') if bj else None} "
             f"tail={(r3.stdout + r3.stderr).strip().splitlines()[-2:]}")
        per = bj["per_object"][0] if bj and bj.get("per_object") else {}
        by_mat = per.get("polygons_by_material") or {}
        gate("blender:fill_material_labelled",
             by_mat.get("ARCMeshBaseColor") == observed_tris
             and by_mat.get("ARCMeshInferredFill") == inferred_tris,
             f"byMaterial={by_mat} observed={observed_tris} inferred={inferred_tris}")
        imgs = bj.get("images") if bj else []
        strict_extents = sorted([
            hole_ow["combinedPositionMax"][i] - hole_ow["combinedPositionMin"][i]
            for i in range(3)]) if hole_ow.get("combinedPositionMax") else []
        b_ext = per.get("world_bbox_sorted_extents", [])
        ext_err = max((abs(a - b) for a, b in zip(strict_extents, b_ext)),
                      default=9.9) if len(b_ext) == 3 and len(strict_extents) == 3 else 9.9
        bvol = abs(per.get("object_space_signed_volume", 0.0))
        svol = abs(dig(hole_ow, "combinedTopology", "signedVolume") or 0.0)
        vol_rel = abs(bvol - svol) / svol if svol > 0 else 9.9
        gate("blender:image_extents_volume",
             len(imgs) >= 1 and imgs[0]["size"] == [A.get("width"), A.get("height")]
             and imgs[0]["packed"] is True and imgs[0]["colorspace"] == "sRGB"
             and ext_err <= TH["blenderExtentTol"]
             and vol_rel <= TH["blenderVolumeRelTol"]
             and abs(abs(per.get("matrix_world_determinant", 0.0)) - 1.0) <= 0.01,
             f"images={imgs} extErr={ext_err:.3g} blenderVol={bvol:.6f} "
             f"strictVol={svol:.6f} rel={vol_rel:.4f} "
             f"det={per.get('matrix_world_determinant')}")
        welded_v = dig(hole_ow, "combinedTopology", "weldedVertices")
        prim_vertices = (dig(hole_ow, "prim0", "vertices") or 0) + \
            (dig(hole_ow, "prim1", "vertices") or 0)
        gate("blender:vertex_count_bounded",
             bj is not None and welded_v is not None
             and welded_v <= bj.get("vertices", -1) <= prim_vertices,
             f"welded={welded_v} blender={bj.get('vertices') if bj else None} "
             f"primVertices={prim_vertices}")

    # W29 gate, separate and unchanged. The separated fixture has two
    # components by design, so its largest face share sits below 0.99;
    # the gate is reported, not loosened, and is not a primary gate.
    sep_ow = dig(oracle_by_name.get("separated") or {}, "watertight") or {}
    sizes = dig(sep_ow, "combinedTopology", "componentFaceSizes") or []
    total_faces = sum(sizes)
    frac = (max(sizes) / total_faces) if sizes and total_faces else 0.0
    w29_gate("separated:w29_largest_face_fraction_ge_0.99",
             frac >= cfg["w29LargestFractionGate"],
             f"largestFraction={frac:.6f} gate={cfg['w29LargestFractionGate']} "
             f"componentFaceSizes={sizes} (two-component fixture by design; "
             f"gate kept intact, reported separately)")

    r4, dt4 = run_cmd("process_check", [str(tasklist_path())])
    leftovers = [ln for ln in r4.stdout.splitlines()
                 if any(n in ln for n in ("w71_probe", "blender", "w65_worker",
                                          "w60_runner"))]
    gate("global:no_leftover_processes", not leftovers, "; ".join(leftovers))

    total_wall = time.time() - t_start
    evaluation = {
        "mode": "dev" if dev else "prospective",
        "spec": spec_name,
        "root": str(root), "buildDir": str(args.build_dir), "outRoot": str(out_root),
        "preflight": {
            "ok": True, "checkedFiles": info["checkedFiles"],
            "expectedFiles": info["expectedFiles"],
            "preregSha256": info["preregSha256"],
            "subprocessesLaunchedBeforePreflight": 0,
        },
        "config": cfg,
        "gatesPassed": sum(1 for g in GATES if g["ok"]),
        "gatesTotal": len(GATES),
        "allPass": all(g["ok"] for g in GATES),
        "gates": GATES,
        "w29GateFailures": W29_FAILURES,
        "w29Note": "Largest-component face-share >= 0.99 gate kept intact and "
                   "reported separately; unchanged. The separated fixture "
                   "is expected below it by design.",
        "glbPaths": glb_paths,
        "glbShas": glb_shas,
        "sentinelShas": sentinel_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
        "subprocessLaunchesTotal": SUBPROCESS_LAUNCHES,
        "blenderExe": blender.as_posix() if blender else None,
    }
    (out_root / "w71_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

    sums_path = out_root / "SHA256SUMS"
    files = sorted(p for p in out_root.rglob("*") if p.is_file() and p != sums_path)
    lines = [f"{sha256(p)}  {p.relative_to(out_root).as_posix()}" for p in files]
    sums_path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    mismatches = sum(1 for line in lines
                     if sha256(out_root / line.split("  ", 1)[1]) != line.split("  ", 1)[0])
    print(f"SHA256SUMS entries={len(lines)} mismatches={mismatches}")
    print(f"GATES {evaluation['gatesPassed']}/{evaluation['gatesTotal']} "
          f"allPass={evaluation['allPass']} internalWall={evaluation['internalWallSeconds']}s")
    print(f"W29 separate: {W29_FAILURES}")
    if mismatches:
        return 3
    return 0 if evaluation["allPass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
