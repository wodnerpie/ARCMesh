#!/usr/bin/env python3
"""Non-injected Windows rehearsal for the reusable next-capture path.

This harness builds a disposable synthetic 24-view bundle with a distinct
rehearsal identity, a disposable registry and admission record, a pinned
fixture profile, and harmless pinned subprocess fixtures.  It then invokes the
production successor path end to end:

    prepare -> preflight -> dry-run -> enable -> ReleaseRunner.execute -> verify

Every stage is launched through ``win_job.run_bounded``; the CPU stages run
through the production ``cpu_stage_executor``; the camera report, comparison
gate and GLB report are parsed by the production validators.  The fixtures only
write deterministic text/JSON/PLY assets.  No real capture, GPU, download,
historical W5/scissors payload or candidate pin is touched.

The harness also proves the deterministic refusal boundary with denied
identity, scope mismatch, stale/tampered pins, stale input, missing guard,
failed camera (no dense), supervisor non-zero ownership and a terminal stage
failure.  It writes a sealed report under the fresh evidence root.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Callable

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import capture_screen_fixtures as screen_fixtures  # noqa: E402
import dataset_admission as admission  # noqa: E402
import next_capture_release as successor  # noqa: E402
import real_benchmark_release as release  # noqa: E402
import release_subset as subset  # noqa: E402
import surface_score  # noqa: E402
from artifact_identity import tree_digest  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402

FIXTURES = ROOT / "tests" / "tools" / "fixtures" / "next_capture"
CAMERA_REPORT = TOOLS / "camera_report.py"
BENCHMARK_COMPARE = TOOLS / "benchmark_compare.py"
SURFACE_SCORE = TOOLS / "surface_score.py"
VALIDATE_GLB = TOOLS / "validate_glb.py"


def _write_json(path: Path, value: Any) -> None:
    subset.atomic_write_json(path, value)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return subset.sha256_file(path)


def _write_registry(path: Path, scene_status: str, scene: str) -> dict[str, Any]:
    registry = {
        "schema": "arcmesh-dataset-exclusion-registry-v1",
        "registry_id": "arcmesh-next-capture-rehearsal-20261210",
        "created_utc": "2026-12-10T00:00:00+00:00",
        "budget": {"cap_bytes": 10_000_000, "spent_bytes": 0,
                   "remaining_bytes": 10_000_000},
        "datasets": {
            "rehearsal-24": {
                "display_name": "Disposable 24-view next-capture rehearsal",
                "aliases": ["rehearsal-24", "rehearsal 24", "next-capture rehearsal"],
                "default_scene_status": "unknown",
                "provenance": ["Synthetic fixture authored for this repository; no capture."],
                "status": "active",
                "scenes": {
                    scene: {
                        "canonical_id": scene,
                        "status": scene_status,
                        "kind": "rehearsal",
                        "license": "CC0-1.0",
                        "license_evidence": "Synthetic fixture authored in this repository.",
                        "provenance": "Disposable rehearsal package; no real data.",
                        "requested_bytes_max": 0,
                    },
                    "other_rehearsal_scene": {
                        "canonical_id": "other_rehearsal_scene",
                        "status": "eligible",
                        "kind": "rehearsal",
                        "license": "CC0-1.0",
                        "license_evidence": "Synthetic fixture authored in this repository.",
                        "provenance": "Disposable second identity for scope-mismatch refusal.",
                        "requested_bytes_max": 0,
                    },
                },
            }
        },
    }
    _write_json(path, registry)
    # Load it through the production validator before anyone consumes it.
    admission.load_registry(path)
    return registry


def _reference(views: int) -> dict[str, Any]:
    frames = [f"rehearsal-view-{index:03d}.png" for index in range(views)]
    centers = [
        [100.0 * math.cos(2.0 * math.pi * index / views),
         20.0 * math.sin(4.0 * math.pi * index / views),
         100.0 * math.sin(2.0 * math.pi * index / views)]
        for index in range(views)
    ]
    return {
        "selected_frames": frames,
        "reference_focal_px": 200.0,
        "reference_principal_point_px": [64.0, 64.0],
        "image_size": [128, 128],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            for _ in frames
        ],
    }


def _tool_entry(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha(path)}


def _profile(bundle_root: Path, views: int, fault: str, guard: bool,
             cpu_extra: list[str] | None = None,
             camera_gates_override: dict[str, Any] | None = None) -> dict[str, Any]:
    params = (bundle_root / "fixtures" / "params.json").as_posix()
    fixture_dir = bundle_root / "fixtures" / "tools"
    tools = {
        "supervisor": _tool_entry(fixture_dir / "fixture_supervisor.py"),
        "monitor_script": _tool_entry(fixture_dir / "monitor-script.ps1"),
        "native_cli": _tool_entry(fixture_dir / "fixture_native_cli.py"),
        "fake_cpu_stage": _tool_entry(fixture_dir / "fixture_cpu_stage.py"),
        "native_preserve": _tool_entry(fixture_dir / "fixture_preserve.py"),
        "blender": _tool_entry(fixture_dir / "fixture_blender.py"),
        "fixture_common": _tool_entry(fixture_dir / "fixture_common.py"),
        "fixture_params": _tool_entry(bundle_root / "fixtures" / "params.json"),
        "fixture_repo_tools": _tool_entry(fixture_dir / "repo_tools.txt"),
        "camera_report": _tool_entry(CAMERA_REPORT),
        "benchmark_compare": _tool_entry(BENCHMARK_COMPARE),
        "surface_score": _tool_entry(SURFACE_SCORE),
        "validate_glb": _tool_entry(VALIDATE_GLB),
    }
    camera_gates = {
        "center_rms_mm_max": 5.0,
        "focal_error_pct_max": 10.0,
        "principal_point_error_px_max": 80.0,
        "registered_images_min": views,
        "rotation_p90_deg_max": 2.0,
    }
    if camera_gates_override:
        camera_gates.update(camera_gates_override)
    native_align_args = [
        "align", "--images", "{input}/images", "--output", "{align}",
        "--device", "gpu",
    ]
    if guard:
        native_align_args.append("--camera-qualification-guard")
    native_align_args += [
        "--max-images", str(views), "--rehearsal-fault", fault,
        "--rehearsal-params", str(params), "--json",
    ]
    native_dense_args = [
        "reconstruct", "--model", "{align}", "--images", "{input}/images",
        "--run", "{dense}", "--device", "gpu", "--scale", "0.25",
        "--refine", "8", "--consistency", "3", "--consistency-local-tol",
        "--extract-min-weight", "1.1",
        "--freeze", "{dense}/baseline.json", "--geometry-only",
        "--rehearsal-params", str(params), "--json",
    ]
    supervisor_command = [
        "{python}", "{tool.supervisor}", "--mode", "monitor",
        "--monitor-script", "{tool.monitor_script}", "--build-dir", "{build_dir}",
        "--run-root", "{run}/native-align-monitor", "--workload", "{workload}",
        "--workload-args", "{native_args}", "--timeout-seconds", "1800",
        "--lease-name", "{lease}",
        "--receipt", "{run}/native-align-monitor.receipt.json",
        "--log", "{run}/native-align-monitor.log",
    ]
    native_dense_command = [
        "{python}", "{tool.supervisor}", "--mode", "monitor",
        "--monitor-script", "{tool.monitor_script}", "--build-dir", "{build_dir}",
        "--run-root", "{run}/native-dense-monitor", "--workload", "{workload}",
        "--workload-args", "{native_args}", "--timeout-seconds", "1800",
        "--lease-name", "{lease}",
        "--receipt", "{run}/native-dense-monitor.receipt.json",
        "--log", "{run}/native-dense-monitor.log",
    ]
    cpu_common = [
        "{python}", "{tool.fake_cpu_stage}", "--params", str(params),
        "--fault", fault, "--images", "{input}/images",
        "--align", "{align}", "--dense", "{dense}",
    ] + list(cpu_extra or [])
    return {
        "schema": profiles.SCHEMA_PROFILE,
        "profile_id": f"next-capture-rehearsal-{views}-v1",
        "kind": "real",
        "execution": "plan-only",
        "description": "Disposable pinned fixture profile for the next-capture Windows "
                       "rehearsal. It is not a real capture profile.",
        "input": {"images": "images", "config": "align.json"},
        "evaluation": {"reference": "reference-cameras.json", "truth": "truth.ply"},
        "camera_admission": {"gates": camera_gates},
        "live_prerequisites": [
            "Disposable synthetic rehearsal only; no real capture, budget or admission.",
            "The pinned fixture profile and the exact 24-view intake are sealed.",
            "Real execution remains disabled until a separate reviewed enablement.",
        ],
        "physical_scoring": {
            "status": "independent_truth_scorer_bound",
            "scorer_tool": "surface_score",
            "tau_mm": 5.0,
            "gates": {
                "tau_mm": 5.0,
                "native_fscore_min": "reference_cpu_fscore",
                "native_recall_min": 0.95,
                "native_accuracy_p90_max_mm": 10.0,
                "require_both_arms": True,
            },
        },
        "runtime": {"path_prefix": [str(fixture_dir)]},
        "tools": tools,
        "supervisor": {
            "tool": "supervisor",
            "receipt_schema": "arcmesh-supervisor-launch-v1",
            "monitor_script_tool": "monitor_script",
            "build_dir_from": "native_cli",
            "lease": "Global\\ARCMeshNextCaptureRehearsalLease",
            "timeout_seconds": 1800,
        },
        "receipt": {
            "schema": "arcmesh-supervisor-launch-v1",
            "lease": "Global\\ARCMeshNextCaptureRehearsalLease",
            "lanes": ["ui", "graphics"],
            "phases": ["idle", "load", "recovery"],
            "max_errors": 0,
            "max_timeouts": 0,
            "require_assigned_before_resume": True,
            "require_owned_zero": True,
            "require_benchmark_disabled": True,
            "timeout_seconds": 1800,
        },
        "timeouts": {
            "camera_outer_seconds": 120,
            "comparison_outer_seconds": 300,
            "cpu_align_command_count": 1,
            "cpu_align_internal_command_seconds": 60,
            "cpu_align_outer_seconds": 900,
            "cpu_dense_command_count": 1,
            "cpu_dense_internal_command_seconds": 60,
            "cpu_dense_outer_seconds": 900,
            "native_outer_seconds": 2160,
            "native_supervisor_cleanup_headroom_seconds": 300,
            "native_worker_seconds": 1800,
            "post_score_outer_seconds": 600,
            "blender_outer_seconds": 300,
            "termination_grace_seconds": 30,
        },
        "post_score": {
            "preserve_launcher": ["{python}", "{tool.native_preserve}"],
            "blender_launcher": ["{python}", "{tool.blender}"],
        },
        "stages": {
            "cpu_align": {
                "side": "inference",
                "commands": [cpu_common + ["--stage", "cpu_align"]],
                "prepare_dirs": ["{align}/colmap"],
                "receipt": "{align}/colmap/sparse-txt-1/points3D.txt",
            },
            "cpu_dense": {
                "side": "inference",
                "commands": [cpu_common + ["--stage", "cpu_dense"]],
                "prepare_dirs": ["{dense}"],
                "artifact": "{dense}/mesh.ply",
            },
            "camera_cpu": {
                "side": "evaluation",
                "command": [
                    "{python}", "{tool.camera_report}", "--model",
                    "{align}/colmap/sparse-txt-1", "--reference", "{reference}",
                    "--out", "{camera_report}", "--arm", "cpu", "--receipt",
                    "{align}/colmap/sparse-txt-1/points3D.txt",
                ],
            },
            "camera_native": {
                "side": "evaluation",
                "command": [
                    "{python}", "{tool.camera_report}", "--model", "{align}",
                    "--reference", "{reference}", "--out", "{camera_report}",
                    "--arm", "native", "--receipt", "{align}/points3D.txt",
                ],
            },
            "comparison": {
                "side": "evaluation",
                "command": [
                    "{python}", "{tool.benchmark_compare}", "--manifest",
                    "{comparison_manifest}", "--native-model", "{native_align}",
                    "--reference-model", "{cpu_align}/colmap/sparse-txt-1",
                    "--native-mesh", "{native_dense}/mesh.ply",
                    "--reference-mesh", "{cpu_dense}/mesh.ply",
                    "--truth-mesh", "{truth}", "--reference-cameras", "{reference}",
                    "--tau-mm", "5", "--out", "{comparison_out}",
                ],
                "role": "independent_truth_gate",
                "scoring": "surface_f5_recall_p90_v1",
                "truth": "{truth}",
            },
            "native_align": {
                "side": "inference",
                "supervised": True,
                "workload": "Align",
                "args": native_align_args,
                "command": supervisor_command,
                "artifact": "{align}",
                "output_must_not_exist": "{align}",
                "evaluation_receipt": "{align}/points3D.txt",
                "receipt": "{run}/native-align-monitor.receipt.json",
                "publication": "{run}/native-align-monitor",
                "publication_format": "monitor-run-root",
                "launch_log": "{run}/native-align-monitor.log",
            },
            "native_dense": {
                "side": "inference",
                "supervised": True,
                "workload": "Reconstruct",
                "args": native_dense_args,
                "command": native_dense_command,
                "artifact": "{dense}/mesh.ply",
                "evaluation_receipt": "{dense}/mesh.ply",
                "receipt": "{run}/native-dense-monitor.receipt.json",
                "publication": "{run}/native-dense-monitor",
                "publication_format": "monitor-run-root",
                "launch_log": "{run}/native-dense-monitor.log",
            },
        },
    }


def build_bundle(bundle_root: Path, *, views: int = 24, fault: str = "none",
                 scene_status: str = "eligible", guard: bool = True,
                 scene: str = "distinct_rehearsal_scene",
                 cpu_extra: list[str] | None = None,
                 camera_gates_override: dict[str, Any] | None = None,
                 screen_kind: str = "positive") -> dict[str, Any]:
    """Create one disposable synthetic bundle and its sealed intake."""
    bundle_root = bundle_root.resolve()
    if bundle_root.exists() and any(bundle_root.iterdir()):
        raise RuntimeError(f"bundle root is not fresh: {bundle_root}")
    bundle_root.mkdir(parents=True, exist_ok=True)
    (bundle_root / "fixtures").mkdir(exist_ok=True)
    tools_dir = bundle_root / "fixtures" / "tools"
    tools_dir.mkdir(exist_ok=True)
    for name in ("fixture_common.py", "fixture_cpu_stage.py", "fixture_supervisor.py",
                 "fixture_preserve.py", "fixture_blender.py", "fixture_native_cli.py",
                 "monitor-script.ps1"):
        shutil.copyfile(FIXTURES / name, tools_dir / name)
    (tools_dir / "repo_tools.txt").write_text(str(TOOLS) + "\n", encoding="utf-8")
    (bundle_root / "input" / "images").mkdir(parents=True, exist_ok=True)
    (bundle_root / "evaluation").mkdir(exist_ok=True)
    (bundle_root / "admission").mkdir(exist_ok=True)
    (bundle_root / "claim-store").mkdir(exist_ok=True)
    (bundle_root / "markers").mkdir(exist_ok=True)
    registry_path = bundle_root / "registry.json"
    _write_registry(registry_path, scene_status, scene)

    reference = _reference(views)
    frames = reference["selected_frames"]
    screen_fixtures.render_set(bundle_root / "input" / "images", screen_kind, frames)
    _write_json(bundle_root / "input" / "frames.json", frames)
    _write_json(bundle_root / "input" / "align.json",
                {"schema": "arcmesh-next-capture-rehearsal-align-v1"})
    _write_json(bundle_root / "evaluation" / "reference-cameras.json", reference)
    vertices, triangles = surface_score._uv_sphere(20.0, 20, 40)
    write_ply(str(bundle_root / "evaluation" / "truth.ply"), vertices, triangles)
    params = {
        "frames": frames,
        "centers": reference["camera_centers_mm"],
        "focal": reference["reference_focal_px"],
        "principal": reference["reference_principal_point_px"],
        "image_size": reference["image_size"],
        "radius": 20.0,
        "segments": 20,
        "rings": 40,
        "marker_dir": str(bundle_root / "markers"),
        "repo_tools": str(TOOLS),
    }
    _write_json(bundle_root / "fixtures" / "params.json", params)

    request = {"dataset": "rehearsal-24", "scene": scene, "path": "",
               "requested_bytes": 0}
    registry = admission.load_registry(registry_path)
    result = admission.check(request, registry, registry_path=str(registry_path))
    admission_path = bundle_root / "admission" / "settlement.json"
    record = admission.write_record(result, admission_path)
    canonical = dict(result.get("canonical") or {})
    canonical.setdefault("dataset", "rehearsal-24")
    canonical.setdefault("scene", scene)
    canonical.setdefault("kind", "rehearsal")
    canonical.setdefault("license", "CC0-1.0")

    profile = _profile(bundle_root, views, fault, guard, cpu_extra,
                       camera_gates_override)
    profile_path = bundle_root / "fixtures" / "profile.json"
    _write_json(profile_path, profile)
    # Validate the profile through the production loader before sealing it.
    profiles.load_profile(profile_path)

    frame_entries = []
    for name in frames:
        path = bundle_root / "input" / "images" / name
        frame_entries.append({"name": name, "bytes": path.stat().st_size,
                              "sha256": _sha(path)})
    input_root = bundle_root / "input"
    evaluation_root = bundle_root / "evaluation"
    intake = {
        "schema": successor.SCHEMA_INTAKE,
        "intake_id": f"next-capture-rehearsal-{views}-{fault}",
        "release_id": f"next-capture-rehearsal-{views}-{fault}",
        "purpose": "rehearsal",
        "created_utc": release.utc_now(),
        "identity": {
            "dataset": canonical["dataset"],
            "scene": canonical["scene"],
            "kind": canonical["kind"],
            "license": canonical["license"],
        },
        "admission": {
            "path": "admission/settlement.json",
            "sha256": _sha(admission_path),
            "record_sha256": record["record_sha256"],
        },
        "frames": {
            "count": len(frames),
            "list_sha256": subset.sha256_bytes(
                subset.canonical_json(frames).encode("utf-8")),
            "frames": frame_entries,
        },
        "input": {
            "root": "input",
            "images": "images",
            "config": "align.json",
            "frames_sha256": _sha(input_root / "frames.json"),
            "config_sha256": _sha(input_root / "align.json"),
            "tree_sha256": tree_digest(input_root),
        },
        "evaluation": {
            "root": "evaluation",
            "reference": "reference-cameras.json",
            "truth": "truth.ply",
            "reference_sha256": _sha(evaluation_root / "reference-cameras.json"),
            "truth_sha256": _sha(evaluation_root / "truth.ply"),
            "tree_sha256": tree_digest(evaluation_root),
        },
        "profile": {
            "path": str(profile_path),
            "sha256": _sha(profile_path),
            "profile_id": profile["profile_id"],
        },
        "runner": {"path": str(Path(release.__file__).resolve()),
                   "sha256": _sha(Path(release.__file__))},
        "parser": {"path": str(Path(successor.__file__).resolve()),
                   "sha256": _sha(Path(successor.__file__))},
        "launcher": {"path": str(Path(release.win_job.__file__).resolve()),
                     "sha256": _sha(Path(release.win_job.__file__))},
        "cpu_executor": {"path": str(Path(release.CPU_EXECUTOR).resolve()),
                         "sha256": _sha(Path(release.CPU_EXECUTOR))},
        "supervisor": {
            "lease": profile["supervisor"]["lease"],
            "receipt_schema": profile["receipt"]["schema"],
            "timeout_seconds": profile["supervisor"]["timeout_seconds"],
        },
        "camera_gates": dict(profile["camera_admission"]["gates"]),
        "surface_gates": dict(subset.FULL_TRUTH_GATES),
    }
    intake = subset.seal(intake, "intake_sha256")
    intake_path = bundle_root / "intake.json"
    _write_json(intake_path, intake)
    return {
        "bundle_root": str(bundle_root),
        "intake_path": str(intake_path),
        "intake_sha256": intake["intake_sha256"],
        "registry_path": str(registry_path),
        "claim_store": str(bundle_root / "claim-store"),
        "marker_dir": str(bundle_root / "markers"),
        "admission_path": str(admission_path),
        "profile_path": str(profile_path),
        "canonical": canonical,
        "views": views,
        "fault": fault,
    }


def _expect_refusal(fn: Callable[[], Any], allowed: set[str]) -> dict[str, Any]:
    try:
        fn()
    except release.ReleaseRefusal as exc:
        if exc.code not in allowed:
            raise AssertionError(f"unexpected refusal {exc.code}: {exc.reason}") from exc
        return {"decision": "refuse", "code": exc.code, "reason": exc.reason,
                "phase": getattr(exc, "phase", "preflight"),
                "details": exc.details}
    except subset.ReleaseError as exc:
        if exc.code not in allowed:
            raise AssertionError(f"unexpected refusal {exc.code}: {exc.reason}") from exc
        return {"decision": "refuse", "code": exc.code, "reason": exc.reason}
    raise AssertionError("expected a refusal, but the call succeeded")


def _expect_stage_failure(fn: Callable[[], Any], allowed: set[str]) -> dict[str, Any]:
    try:
        fn()
    except release.StageFailure as exc:
        if exc.code not in allowed:
            raise AssertionError(f"unexpected stage failure {exc.code}: {exc.reason}") from exc
        return {"decision": "fail", "code": exc.code, "reason": exc.reason,
                "phase": exc.phase, "details": exc.details}
    raise AssertionError("expected a stage failure, but the call succeeded")


def _assert_no_child_evidence(bundle: dict[str, Any]) -> None:
    markers = list(Path(bundle["marker_dir"]).glob("*.json"))
    if markers:
        raise AssertionError(f"a fixture was launched during refusal: {markers}")
    claims = list(Path(bundle["claim_store"]).glob("claim-*.json"))
    if claims:
        raise AssertionError(f"a claim was created during refusal: {claims}")


def _assert_claimed(bundle: dict[str, Any]) -> None:
    claims = list(Path(bundle["claim_store"]).glob("claim-*.json"))
    if len(claims) != 1:
        raise AssertionError(f"expected exactly one claim, found {len(claims)}")


def _log_header(path: Path) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[:3]:
        if line.startswith("# outer_timeout_seconds="):
            return line
    raise AssertionError(f"dispatch header is missing from {path}")


def run_full(evidence_root: Path) -> dict[str, Any]:
    bundle = build_bundle(evidence_root / "bundle")
    release_root = evidence_root / "release"
    prepared = successor.prepare(
        release_root, Path(bundle["intake_path"]), Path(bundle["registry_path"]),
        Path(bundle["claim_store"]), rehearsal=True)
    pre = successor.preflight(release_root, Path(bundle["registry_path"]),
                              Path(bundle["claim_store"]))
    if pre.get("decision") != "pass":
        raise AssertionError(f"preflight did not pass: {pre.get('failed')}")
    screen = pre.get("capture_screen") or {}
    if screen.get("decision") != "matchable":
        raise AssertionError(f"the capture screen did not pass: {screen}")
    if screen.get("claim_accounting", {}).get(
            "excluded_from_measured_claim_budget") is not True:
        raise AssertionError("the capture screen is not excluded from the claim budget")
    if pre.get("claims_created") != 0 or pre.get("children_started") != 0:
        raise AssertionError("preflight created a claim or child")
    dry = successor.dry_run(release_root, Path(bundle["registry_path"]),
                            Path(bundle["claim_store"]))
    enablement = successor.enable(
        release_root, enabled=True, reviewed_intake_sha256=bundle["intake_sha256"],
        registry_path=Path(bundle["registry_path"]),
        claim_store=Path(bundle["claim_store"]))
    result = successor.run(
        release_root, enabled=True,
        enablement_path=release_root / "plan" / "release-enablement.json",
        claim_store=Path(bundle["claim_store"]))
    verified = successor.verify(release_root)
    plan, lock, gate = successor._load_plan(release_root)

    expected_order = ["cpu_align", "camera_cpu", "native_align", "camera_native",
                      "cpu_dense", "native_dense", "comparison", "preserve", "blender"]
    stages = result.get("stages") or {}
    if list(stages) != expected_order:
        raise AssertionError(f"stage order changed: {list(stages)}")
    phase_receipts = {}
    for phase in expected_order:
        receipt = stages[phase]
        raw = receipt.get("run") if phase in ("preserve", "blender") else receipt
        if raw.get("owned_zero") is not True or \
                raw.get("launch_ok") is not True or \
                raw.get("membership_verified") is not True or \
                raw.get("exit") != 0 or raw.get("timed_out") is not False:
            raise AssertionError(f"{phase} did not prove a clean owned child: {raw}")
        dispatch = release.phase_dispatch(plan, phase)
        log_paths = {
            "cpu_align": release_root / "run" / "logs" / "cpu-align.log",
            "native_align": release_root / "run" / "logs" / "native-align.log",
            "camera_cpu": release_root / "run" / "logs" / "camera-cpu.log",
            "camera_native": release_root / "run" / "logs" / "camera-native.log",
            "cpu_dense": release_root / "run" / "logs" / "cpu-dense.log",
            "native_dense": release_root / "run" / "logs" / "native-dense.log",
            "comparison": release_root / "run" / "logs" / "comparison.log",
            "preserve": release_root / "run" / "logs" / "preserve.log",
            "blender": release_root / "run" / "logs" / "blender.log",
        }
        expected_header = (f"# outer_timeout_seconds={dispatch['outer_timeout_seconds']} "
                           f"grace_seconds={dispatch['grace_seconds']}")
        actual_header = _log_header(log_paths[phase])
        if actual_header != expected_header:
            raise AssertionError(
                f"{phase} dispatch header {actual_header!r} != {expected_header!r}")
        phase_receipts[phase] = {
            "outer_timeout_seconds": dispatch["outer_timeout_seconds"],
            "grace_seconds": dispatch["grace_seconds"],
            "owned_zero": raw["owned_zero"],
            "launch_ok": raw["launch_ok"],
            "membership_verified": raw["membership_verified"],
            "log_header": actual_header,
            "log_sha256": _sha(log_paths[phase]),
        }
    for arm in ("cpu", "native"):
        metrics = result["arm_results"][arm]["camera"]["metrics"]
        if metrics.get("registered_images") != bundle["views"] or \
                metrics.get("reference_images") != bundle["views"]:
            raise AssertionError(f"{arm} camera did not register the exact view count: {metrics}")
    for arm in ("native", "cpu"):
        align_evidence = result["arm_results"][arm]["align"].get("supervisor") or {}
        supervisor = align_evidence.get("supervisor") or align_evidence
        if arm == "native" and (supervisor.get("owned_zero") is not True or
                                supervisor.get("lease_released") is not True or
                                supervisor.get("assigned_before_resume") is not True):
            raise AssertionError(f"native supervisor ownership is not clean: {supervisor}")
    dense_supervisor = (result["arm_results"]["native"]["dense"].get("supervisor") or {})
    if dense_supervisor.get("owned_zero") is not True or \
            dense_supervisor.get("lease_released") is not True:
        raise AssertionError(f"native dense supervisor ownership is not clean: {dense_supervisor}")
    if verified.get("verified") is not True:
        raise AssertionError(f"verify did not pass: {verified.get('failed')}")
    if plan["input"]["image_count"] != bundle["views"] or \
            plan["gates"]["camera"]["registered_images_min"] != bundle["views"] or \
            plan["native_argv"]["max_images"] != bundle["views"]:
        raise AssertionError("the plan does not carry the exact 24-view count")
    if plan["same_rgb"].get("same_rgb") is not True:
        raise AssertionError("both arms did not bind the same RGB root")
    if "capture_screen" in [item["phase"] for item in plan["release_order"]]:
        raise AssertionError("the capture screen became an executable release phase")
    if any("capture_screen" in str(key) for key in
           (plan["timeouts"]["timeouts"] or {})):
        raise AssertionError("the capture screen entered the release timeout hierarchy")
    comparison_gate = (result.get("comparison") or {}).get("document", {}).get("gate") or {}
    if comparison_gate.get("decision") != "pass":
        raise AssertionError(f"the independent truth gate did not pass: {comparison_gate}")
    if result.get("post_score", {}).get("executed_after_surface_gate") is not True:
        raise AssertionError("Preserve did not run after the surface gate")
    _assert_claimed(bundle)
    if not (release_root / "run" / "preserve" / "model.glb").is_file():
        raise AssertionError("Preserve/Blender output is missing")
    return {
        "bundle": bundle,
        "release_root": str(release_root),
        "prepared": prepared,
        "preflight": pre,
        "dry_run": dry,
        "enablement": enablement,
        "result": result,
        "verify": verified,
        "plan": plan,
        "lock": lock,
        "gate": gate,
        "phase_receipts": phase_receipts,
    }


def run_negative_cases(evidence_root: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def case(name: str, fn: Callable[[], dict[str, Any]]) -> None:
        try:
            outcome = fn()
        except Exception as exc:  # noqa: BLE001 - the report must carry the failure
            outcome = {"decision": "error", "error": f"{type(exc).__name__}: {exc}"}
        outcome["case"] = name
        cases.append(outcome)

    def denied() -> dict[str, Any]:
        root = evidence_root / "cases" / "denied"
        bundle = build_bundle(root / "bundle", scene_status="unknown")
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"admission_stale", "unknown_scene", "non_eligible_scene"})
        _assert_no_child_evidence(bundle)
        if (root / "release" / "plan" / "release-plan.json").exists():
            raise AssertionError("denied identity produced a plan")
        return outcome

    def scope() -> dict[str, Any]:
        root = evidence_root / "cases" / "scope"
        bundle = build_bundle(root / "bundle")
        intake = _load_json(Path(bundle["intake_path"]))
        intake["identity"]["scene"] = "other_rehearsal_scene"
        intake.pop("intake_sha256", None)
        intake = subset.seal(intake, "intake_sha256")
        _write_json(Path(bundle["intake_path"]), intake)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"admission_scope_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def tampered_intake() -> dict[str, Any]:
        root = evidence_root / "cases" / "tampered-intake"
        bundle = build_bundle(root / "bundle")
        intake = _load_json(Path(bundle["intake_path"]))
        intake["release_id"] = "tampered"
        _write_json(Path(bundle["intake_path"]), intake)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"intake_tampered"})
        _assert_no_child_evidence(bundle)
        return outcome

    def stale_profile() -> dict[str, Any]:
        root = evidence_root / "cases" / "stale-profile"
        bundle = build_bundle(root / "bundle")
        with open(bundle["profile_path"], "a", encoding="utf-8") as stream:
            stream.write("\n")
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"profile_hash_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def stale_tool() -> dict[str, Any]:
        root = evidence_root / "cases" / "stale-tool"
        bundle = build_bundle(root / "bundle")
        tool = Path(bundle["bundle_root"]) / "fixtures" / "tools" / "fixture_supervisor.py"
        tool.write_bytes(tool.read_bytes() + b"\n")
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"profile_tool_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def stale_runner() -> dict[str, Any]:
        root = evidence_root / "cases" / "stale-runner"
        bundle = build_bundle(root / "bundle")
        intake = _load_json(Path(bundle["intake_path"]))
        intake["runner"]["sha256"] = "0" * 64
        intake.pop("intake_sha256", None)
        intake = subset.seal(intake, "intake_sha256")
        _write_json(Path(bundle["intake_path"]), intake)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"runner_identity_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def stale_frame() -> dict[str, Any]:
        root = evidence_root / "cases" / "stale-frame"
        bundle = build_bundle(root / "bundle")
        image = next((Path(bundle["bundle_root"]) / "input" / "images").iterdir())
        image.write_bytes(image.read_bytes() + b"x")
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"frame_hash_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def relaxed_camera_gates() -> dict[str, Any]:
        root = evidence_root / "cases" / "relaxed-camera-gates"
        bundle = build_bundle(root / "bundle",
                              camera_gates_override={"center_rms_mm_max": 500.0})
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"camera_gate_policy_changed"})
        _assert_no_child_evidence(bundle)
        return outcome

    def cpu_calibration_option() -> dict[str, Any]:
        root = evidence_root / "cases" / "cpu-calibration-option"
        bundle = build_bundle(root / "bundle", cpu_extra=["--focal", "200"])
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"rgb_calibration_option"})
        _assert_no_child_evidence(bundle)
        return outcome

    def changed_launcher() -> dict[str, Any]:
        root = evidence_root / "cases" / "changed-launcher"
        bundle = build_bundle(root / "bundle")
        intake = _load_json(Path(bundle["intake_path"]))
        intake["launcher"]["sha256"] = "0" * 64
        intake.pop("intake_sha256", None)
        intake = subset.seal(intake, "intake_sha256")
        _write_json(Path(bundle["intake_path"]), intake)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"launcher_identity_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def changed_cpu_executor() -> dict[str, Any]:
        root = evidence_root / "cases" / "changed-cpu-executor"
        bundle = build_bundle(root / "bundle")
        intake = _load_json(Path(bundle["intake_path"]))
        intake["cpu_executor"]["sha256"] = "0" * 64
        intake.pop("intake_sha256", None)
        intake = subset.seal(intake, "intake_sha256")
        _write_json(Path(bundle["intake_path"]), intake)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"cpu_executor_identity_mismatch"})
        _assert_no_child_evidence(bundle)
        return outcome

    def missing_guard() -> dict[str, Any]:
        root = evidence_root / "cases" / "missing-guard"
        bundle = build_bundle(root / "bundle", guard=False)
        outcome = _expect_refusal(
            lambda: successor.prepare(root / "release", Path(bundle["intake_path"]),
                                      Path(bundle["registry_path"]),
                                      Path(bundle["claim_store"]), rehearsal=True),
            {"profile_native_guard_missing"})
        _assert_no_child_evidence(bundle)
        return outcome

    def stale_plan() -> dict[str, Any]:
        root = evidence_root / "cases" / "stale-plan"
        bundle = build_bundle(root / "bundle")
        successor.prepare(root / "release", Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        plan_path = root / "release" / "plan" / "release-plan.json"
        plan = _load_json(plan_path)
        plan["release_id"] = "tampered"
        _write_json(plan_path, plan)
        outcome = _expect_refusal(
            lambda: successor.run(
                root / "release", enabled=True,
                enablement_path=root / "release" / "plan" / "release-enablement.json",
                claim_store=Path(bundle["claim_store"])),
            {"plan_invalid", "plan_invalid_tampered", "preflight_failed"},
        )
        _assert_no_child_evidence(bundle)
        return outcome

    def preflight_stale() -> dict[str, Any]:
        root = evidence_root / "cases" / "preflight-stale"
        bundle = build_bundle(root / "bundle")
        successor.prepare(root / "release", Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        successor.enable(root / "release", enabled=True,
                         reviewed_intake_sha256=bundle["intake_sha256"],
                         registry_path=Path(bundle["registry_path"]),
                         claim_store=Path(bundle["claim_store"]))
        image = next((Path(bundle["bundle_root"]) / "input" / "images").iterdir())
        image.write_bytes(image.read_bytes() + b"x")
        outcome = _expect_refusal(
            lambda: successor.run(
                root / "release", enabled=True,
                enablement_path=root / "release" / "plan" / "release-enablement.json",
                claim_store=Path(bundle["claim_store"])),
            {"preflight_failed", "frame_hash_mismatch"},
        )
        _assert_no_child_evidence(bundle)
        return outcome

    def camera_failure() -> dict[str, Any]:
        root = evidence_root / "cases" / "camera-failure"
        bundle = build_bundle(root / "bundle", fault="cpu_camera_23")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        successor.enable(release_root, enabled=True,
                         reviewed_intake_sha256=bundle["intake_sha256"],
                         registry_path=Path(bundle["registry_path"]),
                         claim_store=Path(bundle["claim_store"]))
        outcome = _expect_stage_failure(
            lambda: successor.run(
                release_root, enabled=True,
                enablement_path=release_root / "plan" / "release-enablement.json",
                claim_store=Path(bundle["claim_store"])),
            {"camera_admission_failed"})
        _assert_claimed(bundle)
        if (release_root / "run" / "logs" / "cpu-dense.log").exists():
            raise AssertionError("dense started after a failed camera")
        if (release_root / "run" / "logs" / "native-align.log").exists():
            raise AssertionError("the native workload started before CPU camera admission")
        if (release_root / "run" / "native" / "align").exists():
            raise AssertionError("a native align model exists after CPU camera rejection")
        if (release_root / "run" / "native-align-monitor.receipt.json").exists():
            raise AssertionError("a native supervisor receipt exists after CPU camera rejection")
        if (release_root / "run" / "gates" / "native-dense-gate.json").exists():
            raise AssertionError("a dense gate was written after a failed camera")
        state = _load_json(release_root / "run" / "run_state.json")
        if state.get("status") != "failed" or state.get("terminal") is not True:
            raise AssertionError(f"camera failure is not terminal: {state}")
        if state.get("phase") not in ("camera:cpu", "camera_pre_dense", "camera_cpu"):
            raise AssertionError(f"camera failure did not stop at CPU admission: {state}")
        return outcome

    def terminal_cpu() -> dict[str, Any]:
        root = evidence_root / "cases" / "terminal-cpu"
        bundle = build_bundle(root / "bundle", fault="cpu_align_exit_7")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        successor.enable(release_root, enabled=True,
                         reviewed_intake_sha256=bundle["intake_sha256"],
                         registry_path=Path(bundle["registry_path"]),
                         claim_store=Path(bundle["claim_store"]))
        outcome = _expect_stage_failure(
            lambda: successor.run(
                release_root, enabled=True,
                enablement_path=release_root / "plan" / "release-enablement.json",
                claim_store=Path(bundle["claim_store"])),
            {"stage_failed"})
        _assert_claimed(bundle)
        if (release_root / "run" / "logs" / "native-align.log").exists():
            raise AssertionError("a later stage started after a terminal CPU failure")
        failure = _load_json(release_root / "run" / "failure.json")
        if failure.get("decision") != "fail" or failure.get("phase") != "cpu_align":
            raise AssertionError(f"terminal failure record is wrong: {failure}")
        return outcome

    def supervisor_nonzero() -> dict[str, Any]:
        root = evidence_root / "cases" / "supervisor-nonzero"
        bundle = build_bundle(root / "bundle", fault="supervisor_owned_nonzero")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        successor.enable(release_root, enabled=True,
                         reviewed_intake_sha256=bundle["intake_sha256"],
                         registry_path=Path(bundle["registry_path"]),
                         claim_store=Path(bundle["claim_store"]))
        outcome = _expect_stage_failure(
            lambda: successor.run(
                release_root, enabled=True,
                enablement_path=release_root / "plan" / "release-enablement.json",
                claim_store=Path(bundle["claim_store"])),
            {"supervisor_owned_nonzero", "supervisor_refused"})
        _assert_claimed(bundle)
        if not (release_root / "run" / "logs" / "camera-cpu.log").exists():
            raise AssertionError("CPU camera admission did not run before the supervisor")
        if (release_root / "run" / "logs" / "camera-native.log").exists():
            raise AssertionError("a stage started after a non-zero supervisor ownership receipt")
        if (release_root / "run" / "gates").exists():
            raise AssertionError("a dense gate was written after a supervisor refusal")
        return outcome

    def capture_screen_refused() -> dict[str, Any]:
        root = evidence_root / "cases" / "capture-screen-refused"
        bundle = build_bundle(root / "bundle", screen_kind="coverage_without_overlap")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        pre = successor.preflight(release_root, Path(bundle["registry_path"]),
                                  Path(bundle["claim_store"]))
        if pre.get("decision") != "refuse":
            raise AssertionError("an unmatchable capture passed preflight")
        if "capture_screen" not in pre.get("failed", []):
            raise AssertionError(f"the capture screen did not refuse: {pre.get('failed')}")
        screen = pre.get("capture_screen") or {}
        if screen.get("decision") not in ("refuse", "abstain"):
            raise AssertionError(f"the capture screen did not refuse or abstain: {screen}")
        outcome = _expect_refusal(
            lambda: successor.enable(
                release_root, enabled=True, reviewed_intake_sha256=bundle["intake_sha256"],
                registry_path=Path(bundle["registry_path"]),
                claim_store=Path(bundle["claim_store"])),
            {"preflight_failed"})
        _assert_no_child_evidence(bundle)
        if any(Path(bundle["claim_store"]).glob("claim-*.json")):
            raise AssertionError("an unmatchable capture created an attempt claim")
        if (release_root / "run").exists():
            raise AssertionError("an unmatchable capture created a run root")
        return outcome

    def capture_screen_abstained() -> dict[str, Any]:
        root = evidence_root / "cases" / "capture-screen-abstained"
        bundle = build_bundle(root / "bundle", screen_kind="borderline")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        pre = successor.preflight(release_root, Path(bundle["registry_path"]),
                                  Path(bundle["claim_store"]))
        if pre.get("decision") != "refuse":
            raise AssertionError("an inconclusive capture passed preflight")
        if "capture_screen" not in pre.get("failed", []):
            raise AssertionError(f"the capture screen did not block: {pre.get('failed')}")
        screen = pre.get("capture_screen") or {}
        if screen.get("decision") != "abstain" or screen.get("reason") != "inconclusive":
            raise AssertionError(f"the capture screen did not abstain: {screen}")
        outcome = _expect_refusal(
            lambda: successor.enable(
                release_root, enabled=True, reviewed_intake_sha256=bundle["intake_sha256"],
                registry_path=Path(bundle["registry_path"]),
                claim_store=Path(bundle["claim_store"])),
            {"preflight_failed"})
        _assert_no_child_evidence(bundle)
        if any(Path(bundle["claim_store"]).glob("claim-*.json")):
            raise AssertionError("an inconclusive capture created an attempt claim")
        if (release_root / "run").exists():
            raise AssertionError("an inconclusive capture created a run root")
        return outcome

    def capture_screen_evidence_tamper() -> dict[str, Any]:
        root = evidence_root / "cases" / "capture-screen-tamper"
        bundle = build_bundle(root / "bundle")
        release_root = root / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        evidence = release_root / "evidence" / "capture-screen.json"
        _write_json(evidence, {
            "schema": successor.SCHEMA_SCREEN_EVIDENCE,
            "decision": "matchable",
            "evidence_sha256": "0" * 64,
        })
        pre = successor.preflight(release_root, Path(bundle["registry_path"]),
                                  Path(bundle["claim_store"]))
        if pre.get("decision") != "refuse" or "capture_screen" not in \
                pre.get("failed", []):
            raise AssertionError(f"tampered screen evidence was not refused: {pre}")
        outcome = _expect_refusal(
            lambda: successor.enable(
                release_root, enabled=True, reviewed_intake_sha256=bundle["intake_sha256"],
                registry_path=Path(bundle["registry_path"]),
                claim_store=Path(bundle["claim_store"])),
            {"preflight_failed"})
        _assert_no_child_evidence(bundle)
        if any(Path(bundle["claim_store"]).glob("claim-*.json")):
            raise AssertionError("tampered screen evidence created an attempt claim")
        return outcome

    for name, function in (
            ("denied_identity", denied),
            ("scope_mismatch", scope),
            ("tampered_intake", tampered_intake),
            ("stale_profile", stale_profile),
            ("stale_tool", stale_tool),
            ("stale_runner_pin", stale_runner),
            ("stale_frame", stale_frame),
            ("relaxed_camera_gates", relaxed_camera_gates),
            ("cpu_calibration_option", cpu_calibration_option),
            ("changed_launcher", changed_launcher),
            ("changed_cpu_executor", changed_cpu_executor),
            ("missing_native_guard", missing_guard),
            ("stale_plan_read_only", stale_plan),
            ("stale_input_preflight", preflight_stale),
            ("capture_screen_refused", capture_screen_refused),
            ("capture_screen_abstained", capture_screen_abstained),
            ("capture_screen_tamper", capture_screen_evidence_tamper),
            ("camera_failure_no_dense", camera_failure),
            ("terminal_cpu_failure", terminal_cpu),
            ("supervisor_owned_nonzero", supervisor_nonzero),
    ):
        case(name, function)
    return cases


def rehearse(evidence_root: Path, *, views: int = 24) -> dict[str, Any]:
    evidence_root = evidence_root.resolve()
    if evidence_root.exists() and any(evidence_root.iterdir()):
        raise RuntimeError(f"evidence root is not fresh: {evidence_root}")
    evidence_root.mkdir(parents=True, exist_ok=True)
    started = release.utc_now()
    full = run_full(evidence_root)
    negatives = run_negative_cases(evidence_root)
    errors = [item for item in negatives if item.get("decision") == "error"]
    if errors:
        raise AssertionError(f"negative cases raised errors: {errors}")
    document = {
        "schema": "arcmesh-next-capture-rehearsal-report-v1",
        "decision": "pass",
        "started_utc": started,
        "ended_utc": release.utc_now(),
        "evidence_root": str(evidence_root),
        "views": views,
        "engine": "win_job.run_bounded",
        "injected_command_runner": False,
        "full_run": {
            "bundle": full["bundle"],
            "release_root": full["release_root"],
            "intake_sha256": full["plan"]["intake"]["intake_sha256"],
            "plan_sha256": full["plan"]["plan_sha256"],
            "lock_sha256": full["lock"]["lock_sha256"],
            "gate_sha256": full["gate"]["gate_sha256"],
            "canonical": full["plan"]["identity"]["canonical"],
            "stage_order": list(full["result"]["stages"]),
            "phase_receipts": full["phase_receipts"],
            "camera_metrics": {
                arm: full["result"]["arm_results"][arm]["camera"]["metrics"]
                for arm in ("cpu", "native")
            },
            "surface_gate": full["result"]["comparison"]["document"]["gate"],
            "qualified": full["result"]["qualified"]["native_metrics"],
            "preserve_after_surface_gate": True,
            "verify": full["verify"],
            "claim_count": len(list(Path(full["bundle"]["claim_store"]).glob("claim-*.json"))),
        },
        "negative_cases": negatives,
        "limits": [
            "The rehearsal identity is synthetic (rehearsal-24/distinct_rehearsal_scene); "
            "it is not a real measured capture and cannot satisfy a real capture gate.",
            "The fixtures validate orchestration, dispatch, receipts, exact frame identity, "
            "split and scoring order; they do not validate a real camera or surface result.",
            "The historical W6 qualification and the historical Martine/scissors plan are "
            "not read or reinterpreted.",
            "Real execution remains disabled for any real capture until a separate reviewed "
            "enablement bound to that admitted intake.",
        ],
    }
    document = subset.seal(document, "report_sha256")
    report_path = evidence_root / "rehearsal-report.json"
    _write_json(report_path, document)
    file_sha = _sha(report_path)
    (evidence_root / "rehearsal-report.sha256").write_text(
        f"{file_sha}  rehearsal-report.json\n", encoding="utf-8")
    result = dict(document)
    result["report_file_sha256"] = file_sha
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="fresh evidence root; never overwritten")
    parser.add_argument("--views", type=int, default=24)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = rehearse(args.root, views=args.views)
    except Exception as exc:  # noqa: BLE001 - preserve the exact rehearsal failure
        print(json.dumps({"decision": "fail", "error": f"{type(exc).__name__}: {exc}"},
                         indent=2, sort_keys=True))
        return 1
    print(json.dumps({
        "decision": report["decision"],
        "evidence_root": report["evidence_root"],
        "report_sha256": report["report_sha256"],
        "report_file_sha256": report.get("report_file_sha256"),
        "stage_order": report["full_run"]["stage_order"],
        "negative_cases": [item["case"] for item in report["negative_cases"]],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
