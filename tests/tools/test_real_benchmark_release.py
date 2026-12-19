#!/usr/bin/env python3
"""Inert end-to-end tests for the disabled real release orchestrator.

The fixture is synthetic: 64 text images, an analytic camera frame, a sphere
truth and fake stage outputs.  The real camera evaluator, the real CPU dense
gate validator and the real independent surface comparison are exercised; no
GPU, supervisor child or admitted capture is touched.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402
import cpu_stage_executor as cpu_executor  # noqa: E402
import dataset_admission as admission  # noqa: E402
import real_benchmark_release as release  # noqa: E402
import surface_score  # noqa: E402
from artifact_identity import tree_digest  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402

PROFILE_PATH = ROOT / "tools" / "benchmark_profiles" / \
    "martine-scissors-64-real-release-v2.json"
CAMERA_REPORT = TOOLS / "camera_report.py"
BENCHMARK_COMPARE = TOOLS / "benchmark_compare.py"
DISPATCH_FIXTURE = ROOT / "tests" / "tools" / "dispatch_fixture.py"
DISPATCH_FIXTURE_SHA256 = \
    "033e60e4dee8581b01d2b16302b585ec21281b2b2dca1573249824a91b3960d2"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reseal_plan(plan: dict) -> dict:
    plan.pop("plan_sha256", None)
    return release.seal(plan, "plan_sha256")


class Fixture:
    def __init__(self, *, cpu_model_images: int = 64) -> None:
        base = os.environ.get("ARCMESH_REAL_RELEASE_TEST_ROOT")
        if base:
            Path(base).mkdir(parents=True, exist_ok=True)
            self.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-real-release-", dir=base))
            self.keep = True
        else:
            self.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-real-release-"))
            self.keep = False
        self.root = self.tmp / "release"
        self.root.mkdir()
        self.claim_store = self.tmp / "claim-store"
        self.claim_store.mkdir()
        self.runtime_root = self.tmp / "runtime"
        self.runtime_root.mkdir()
        self.frames = [f"view-{index:03d}.png" for index in range(64)]
        self.input_root = self.root / "input"
        self.images = self.input_root / "images"
        self.images.mkdir(parents=True)
        for index, name in enumerate(self.frames):
            (self.images / name).write_text(f"inert frame {index}\n", encoding="utf-8")
        write_json(self.input_root / "frames.json", self.frames)
        write_json(self.input_root / "align.json", {"schema": "inert-align-v1"})
        self.eval_root = self.root / "evaluation"
        self.eval_root.mkdir()
        centers = [
            [100.0 * math.cos(2.0 * math.pi * index / 64.0),
             20.0 * math.sin(4.0 * math.pi * index / 64.0),
             100.0 * math.sin(2.0 * math.pi * index / 64.0)]
            for index in range(64)
        ]
        self.reference = {
            "selected_frames": self.frames,
            "reference_focal_px": 200.0,
            "reference_principal_point_px": [64.0, 64.0],
            "image_size": [128, 128],
            "camera_centers_mm": centers,
            "camera_rotation_camera_to_world": [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                for _ in self.frames
            ],
        }
        write_json(self.eval_root / "reference-cameras.json", self.reference)
        vertices, triangles = surface_score._uv_sphere(20.0, 20, 40)
        self.truth = self.eval_root / "truth.ply"
        write_ply(str(self.truth), vertices, triangles)
        self.admission_path = self.root / "admission.json"
        write_json(self.admission_path, {
            "schema": "arcmesh-dataset-admission-v1",
            "decision": "admit",
            "record_sha256": "a" * 64,
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
        })
        self.run_root = self.root / "run"
        native_images = (self.input_root / "images").as_posix()
        native_align = (self.run_root / "native" / "align").as_posix()
        native_dense = (self.run_root / "native" / "dense").as_posix()
        self.native_args = (
            f"align --images {native_images} "
            f"--output {native_align} --device gpu "
            "--camera-qualification-guard --max-images 64 --dense-pacing --json"
        )
        self.native_dense_args = (
            f"reconstruct --model {native_align} "
            f"--images {native_images} "
            f"--run {native_dense} --device gpu --scale 0.25 "
            "--refine 8 --consistency 3 --consistency-local-tol --extract-min-weight 1.1 "
            f"--freeze {native_dense}/baseline.json "
            "--geometry-only --json"
        )
        self.commands = self._commands()
        self.release_spec_path = self.root / "plan" / "release-spec.json"
        write_json(self.release_spec_path, self._release_spec())
        profile, _ = profiles.load_profile(PROFILE_PATH)
        self.plan = self._plan(profile)
        self.lock = self._lock(profile)
        self.gate = self._gate()
        self.enablement = self._enablement()
        self.cpu_model_images = cpu_model_images

    def _commands(self) -> dict:
        python = sys.executable
        cpu_common = [
            python, "-c", "pass", "--profile", str(PROFILE_PATH),
            "--input-root", str(self.input_root), "--align", str(self.run_root / "cpu" / "align"),
            "--dense", str(self.run_root / "cpu" / "dense"),
            "--frames", str(self.input_root / "frames.json"),
        ]
        return {
            "cpu_align": cpu_common + [
                "--receipt-dir", str(self.run_root / "cpu" / "receipts" / "align"),
                "--stage", "cpu_align", "--timeout-seconds", "1800",
            ],
            "cpu_dense": cpu_common + [
                "--receipt-dir", str(self.run_root / "cpu" / "receipts" / "dense"),
                "--stage", "cpu_dense",
                "--gate-receipt", str(self.run_root / "gates" / "cpu-dense-gate.json"),
                "--timeout-seconds", "1800",
            ],
            "native_align": [
                str(ROOT / "build" / "windows-relwithdebinfo-opt" /
                    "arcmesh_supervisor_launch.exe"),
                "--mode", "monitor",
                "--monitor-script", str(ROOT / "tools" / "placeholder-monitor.ps1"),
                "--build-dir", str(self.tmp / "bin"),
                "--run-root", str(self.run_root / "native-align-monitor"),
                "--workload", "Align", "--workload-args", self.native_args,
                "--timeout-seconds", "1800",
                "--lease-name", "Global\\ARCMeshW4MonitoredJobLease",
                "--receipt", str(self.run_root / "native-align-monitor.receipt.json"),
                "--log", str(self.run_root / "native-align-monitor.log"),
            ],
            "native_dense": [
                str(ROOT / "build" / "windows-relwithdebinfo-opt" /
                    "arcmesh_supervisor_launch.exe"),
                "--mode", "monitor",
                "--monitor-script", str(ROOT / "tools" / "placeholder-monitor.ps1"),
                "--build-dir", str(self.tmp / "bin"),
                "--run-root", str(self.run_root / "native-dense-monitor"),
                "--workload", "Reconstruct", "--workload-args", self.native_dense_args,
                "--timeout-seconds", "1800",
                "--lease-name", "Global\\ARCMeshW4MonitoredJobLease",
                "--receipt", str(self.run_root / "native-dense-monitor.receipt.json"),
                "--log", str(self.run_root / "native-dense-monitor.log"),
            ],
            "camera_cpu": [
                python, str(CAMERA_REPORT),
                "--model", str(self.run_root / "cpu" / "align" / "colmap" / "sparse-txt-1"),
                "--reference", str(self.eval_root / "reference-cameras.json"),
                "--out", str(self.run_root / "camera_cpu-report.json"),
                "--arm", "cpu",
                "--receipt", str(self.run_root / "cpu" / "align" / "colmap" /
                                  "sparse-txt-1" / "points3D.txt"),
            ],
            "camera_native": [
                python, str(CAMERA_REPORT),
                "--model", str(self.run_root / "native" / "align"),
                "--reference", str(self.eval_root / "reference-cameras.json"),
                "--out", str(self.run_root / "camera_native-report.json"),
                "--arm", "native",
                "--receipt", str(self.run_root / "native" / "align" / "points3D.txt"),
            ],
            "comparison": [
                python, str(BENCHMARK_COMPARE),
                "--manifest", str(self.root / "plan" / "comparison-manifest.json"),
                "--native-model", str(self.run_root / "native" / "align"),
                "--reference-model", str(self.run_root / "cpu" / "align" /
                                          "colmap" / "sparse-txt-1"),
                "--native-mesh", str(self.run_root / "native" / "dense" / "mesh.ply"),
                "--reference-mesh", str(self.run_root / "cpu" / "dense" / "mesh.ply"),
                "--truth-mesh", str(self.truth),
                "--reference-cameras", str(self.eval_root / "reference-cameras.json"),
                "--tau-mm", "5",
                "--out", str(self.run_root / "comparison.json"),
            ],
        }

    def _release_spec(self) -> dict:
        profile, _ = profiles.load_profile(PROFILE_PATH)
        return {
            "schema": workflow.SCHEMA_SPEC,
            "benchmark_id": "inert-release",
            "mode": "real",
            "dataset": "martine",
            "scene": "surgery_scissors",
            "input": {"root": str(self.input_root), "images": "images",
                      "config": "align.json"},
            "evaluation": {"root": str(self.eval_root),
                           "reference": "reference-cameras.json", "truth": "truth.ply"},
            "tools": [{"name": "camera_report", "path": str(CAMERA_REPORT)},
                      {"name": "benchmark_compare", "path": str(BENCHMARK_COMPARE)}],
            "camera_admission": {
                "expected_image_count": 64,
                "reference_focal_px": 200.0,
                "evaluator": str(CAMERA_REPORT),
                "gates": dict(profile["camera_admission"]["gates"]),
            },
            "arms": [
                {"name": "cpu", "device": "cpu",
                 "align_command": self.commands["cpu_align"],
                 "dense_command": self.commands["cpu_dense"],
                 "camera_evaluator_command": self.commands["camera_cpu"],
                 "align_receipt": "colmap/sparse-txt-1/points3D.txt",
                 "dense_artifact": "mesh.ply"},
                {"name": "native", "device": "gpu",
                 "align_command": self.commands["native_align"],
                 "dense_command": self.commands["native_dense"],
                 "camera_evaluator_command": self.commands["camera_native"],
                 "align_receipt": "points3D.txt",
                 "dense_artifact": "mesh.ply",
                 "align_output_must_not_exist": True},
            ],
            "comparison": {"evaluator": str(BENCHMARK_COMPARE),
                           "command": self.commands["comparison"],
                           "artifact": "comparison.json"},
            "limits": {"timeout_seconds": 1800},
        }

    def _plan(self, profile: dict) -> dict:
        canonical = {"dataset": "martine", "scene": "surgery_scissors",
                     "kind": "real_measured", "license": "CC-BY-4.0"}
        claim_key = workflow.claim_key(canonical)
        plan = {
            "schema": release.SCHEMA_PLAN,
            "release_id": "inert-release",
            "created_utc": release.utc_now(),
            "identity": {
                "canonical": canonical,
                "claim_key": claim_key,
                "claim_store": str(self.claim_store),
                "claim_path": str(workflow.claim_path(self.claim_store, claim_key)),
                "claim_absent": True,
                "admission_record_sha256": "a" * 64,
            },
            "profile": {"path": str(PROFILE_PATH),
                        "sha256": release.sha256_file(PROFILE_PATH),
                        "profile_id": profile["profile_id"]},
            "commands": self.commands,
            "native_argv": {
                "rendered": self.native_args, "guard_present": True,
                "max_images": 64, "images": str(self.input_root / "images"),
                "output": str(self.run_root / "native" / "align"),
            },
            "native_dense_argv": {"rendered": self.native_dense_args,
                                  "workload": "Reconstruct"},
            "runtime": {"path_prefix": [str(self.runtime_root)],
                        "dependency_identity": {"runtime_sha256": "e" * 64},
                        "native_cli_help": {"native_cli_help_sha256": "f" * 64}},
            "timeouts": release.validate_timeout_hierarchy(profile),
            "cpu_receipts": {
                "align_run": str(self.run_root / "cpu" / "receipts" / "align" / "run.json"),
                "dense_run": str(self.run_root / "cpu" / "receipts" / "dense" / "run.json"),
                "distinct": True,
            },
            "calibration_feed": {"clean": True},
            "gates": {
                "camera": dict(profile["camera_admission"]["gates"]),
                "surface": dict(release.subset.FULL_TRUTH_GATES),
                "supervisor": dict(profile["receipt"]),
            },
            "release_order": [
                {"phase": "cpu_align", "kind": "cpu", "command": self.commands["cpu_align"]},
                {"phase": "native_align", "kind": "supervisor",
                 "command": self.commands["native_align"]},
                {"phase": "camera_cpu", "kind": "evaluator",
                 "command": self.commands["camera_cpu"]},
                {"phase": "camera_native", "kind": "evaluator",
                 "command": self.commands["camera_native"]},
                {"phase": "dense_gate_cpu", "kind": "gate", "command": None},
                {"phase": "dense_gate_native", "kind": "gate", "command": None},
                {"phase": "cpu_dense", "kind": "cpu", "command": self.commands["cpu_dense"]},
                {"phase": "native_dense", "kind": "supervisor",
                 "command": self.commands["native_dense"]},
                {"phase": "comparison", "kind": "evaluator",
                 "command": self.commands["comparison"]},
                {"phase": "preserve", "kind": "cpu", "command": None},
                {"phase": "blender", "kind": "evaluator", "command": None},
            ],
            "post_score_handoff": {
                "status": "scheduled_after_surface_gate",
                "preserve_blender_eligible": True,
                "preserve_dir": str(self.run_root / "preserve"),
                "preserve_command": [
                    sys.executable, "-c", "pass",
                    "--model", str(self.run_root / "native" / "align"),
                    "--images", str(self.input_root / "images"),
                    "--run", str(self.run_root / "preserve"),
                    "--device", "cpu",
                    "--adopt-geometry", str(self.run_root / "native" / "dense"),
                    "--adopt-baseline", str(self.run_root / "native" / "dense" /
                                            "baseline.json"),
                    "--export-policy", "preserve",
                    "--texels-per-unit", "1000000",
                    "--atlas", "2048", "--gutter", "4",
                    "--budget-seconds", "1200", "--json",
                ],
                "blender_command": [
                    sys.executable, "-c", "pass",
                    "--background", "--factory-startup",
                    "--python", str(ROOT / "tools" / "validate_glb.py"), "--",
                    "--glb", str(self.run_root / "preserve" / "model.glb"),
                    "--json", str(self.run_root / "preserve" / "blender-report.json"),
                    "--expect", "any", "--samples", "16", "--resolution", "640x480",
                ],
            },
            "subset": {
                "selection": {"selection_sha256": "b" * 64},
                "assessment": {"assessment_sha256": "c" * 64},
            },
            "release_spec": {"path": str(self.release_spec_path),
                             "sha256": release.sha256_file(self.release_spec_path)},
            "execution": {"real_execution_enabled": False, "default": "disabled"},
            "input": {"frames": self.frames, "tree_sha256": tree_digest(self.input_root)},
        }
        return release.seal(plan, "plan_sha256")

    def _lock(self, profile: dict) -> dict:
        lock = {
            "schema": release.SCHEMA_LOCK,
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_spec_sha256": release.sha256_file(self.release_spec_path),
            "admission": {"path": str(self.admission_path),
                          "sha256": release.sha256_file(self.admission_path),
                          "record_sha256": "a" * 64},
            "registry": {"path": str(workflow.DEFAULT_REGISTRY),
                         "sha256": release.sha256_file(workflow.DEFAULT_REGISTRY)},
            "canonical": self.plan["identity"]["canonical"],
            "claim": {key: self.plan["identity"][key] for key in
                      ("claim_key", "claim_store", "claim_path", "claim_absent")},
            "identities": {
                "config": workflow.file_identity(self.input_root / "align.json", self.root),
                "input_tree": {
                    "path": "input", "tree_sha256": tree_digest(self.input_root),
                    "file_count": len(list(self.input_root.rglob("*"))),
                    "total_bytes": sum(path.stat().st_size for path in
                                       self.input_root.rglob("*") if path.is_file()),
                },
                "evaluation_tree": {
                    "path": "evaluation", "tree_sha256": tree_digest(self.eval_root),
                    "file_count": len(list(self.eval_root.rglob("*"))),
                    "total_bytes": sum(path.stat().st_size for path in
                                       self.eval_root.rglob("*") if path.is_file()),
                },
                "reference": workflow.file_identity(
                    self.eval_root / "reference-cameras.json", self.root),
                "truth": workflow.file_identity(self.truth, self.root),
                "tools": {},
            },
            "profile": {"path": str(PROFILE_PATH),
                        "sha256": release.sha256_file(PROFILE_PATH)},
            "created_utc": release.utc_now(),
        }
        return release.seal(lock, "lock_sha256")

    def _gate(self) -> dict:
        gate = {
            "schema": release.SCHEMA_GATE,
            "decision": "disabled",
            "enabled": False,
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "enablement_ready": True,
            "hard_checks": {},
            "blockers": [],
            "created_utc": release.utc_now(),
        }
        return release.seal(gate, "gate_sha256")

    def _enablement(self) -> dict:
        document = {
            "schema": release.SCHEMA_ENABLEMENT,
            "decision": "enabled",
            "enabled": True,
            "one_shot": True,
            "nonce": "inert",
            "release_plan_sha256": self.plan["plan_sha256"],
            "release_lock_sha256": self.lock["lock_sha256"],
            "release_gate_sha256": self.gate["gate_sha256"],
            "created_utc": release.utc_now(),
        }
        return release.seal(document, "enablement_sha256")

    def write_plan_files(self, *, enablement: bool = True) -> None:
        write_json(self.root / "plan" / "release-plan.json", self.plan)
        write_json(self.root / "plan" / "release-lock.json", self.lock)
        write_json(self.root / "plan" / "release-gate.json", self.gate)
        if enablement:
            write_json(self.root / "plan" / "release-enablement.json", self.enablement)
        write_json(self.root / "plan" / "comparison-manifest.json",
                   {"images": [{"file": name} for name in self.frames]})

    def update_plan(self, mutate) -> None:
        plan = json.loads(json.dumps(self.plan))
        plan.pop("plan_sha256", None)
        mutate(plan)
        self.plan = release.seal(plan, "plan_sha256")
        lock = json.loads(json.dumps(self.lock))
        lock.pop("lock_sha256", None)
        lock["release_plan_sha256"] = self.plan["plan_sha256"]
        self.lock = release.seal(lock, "lock_sha256")
        gate = json.loads(json.dumps(self.gate))
        gate.pop("gate_sha256", None)
        gate["release_plan_sha256"] = self.plan["plan_sha256"]
        gate["release_lock_sha256"] = self.lock["lock_sha256"]
        self.gate = release.seal(gate, "gate_sha256")
        enablement = json.loads(json.dumps(self.enablement))
        enablement.pop("enablement_sha256", None)
        enablement["release_plan_sha256"] = self.plan["plan_sha256"]
        enablement["release_lock_sha256"] = self.lock["lock_sha256"]
        enablement["release_gate_sha256"] = self.gate["gate_sha256"]
        self.enablement = release.seal(enablement, "enablement_sha256")
        self.write_plan_files()

    def cleanup(self) -> None:
        if not getattr(self, "keep", False):
            shutil.rmtree(self.tmp, ignore_errors=True)


class FakeRunner:
    def __init__(self, fixture: Fixture, *, cpu_images: int | None = None,
                 owned_zero: bool = True,
                 mutate_align_receipt_on_dense: bool = False,
                 geometry_only: bool = True,
                 tamper_baseline: bool = False,
                 blender_pass: bool = True) -> None:
        self.f = fixture
        self.cpu_images = fixture.cpu_model_images if cpu_images is None else cpu_images
        self.owned_zero = owned_zero
        self.mutate_align_receipt_on_dense = mutate_align_receipt_on_dense
        self.geometry_only = geometry_only
        self.tamper_baseline = tamper_baseline
        self.blender_pass = blender_pass
        self.calls: list[str] = []
        self.cpu_gate_checked = False

    def _write_model(self, target: Path, image_count: int) -> None:
        target.mkdir(parents=True, exist_ok=True)
        frames = self.f.frames[:image_count]
        centers = self.f.reference["camera_centers_mm"][:image_count]
        (target / "cameras.txt").write_text(
            f"1 PINHOLE 128 128 200 200 64 64\n", encoding="utf-8")
        lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME"]
        for index, (name, center) in enumerate(zip(frames, centers), start=1):
            quat = Rotation.from_matrix(np.eye(3)).as_quat()
            qw, qx, qy, qz = quat[3], quat[0], quat[1], quat[2]
            lines.append(
                f"{index} {qw:.17g} {qx:.17g} {qy:.17g} {qz:.17g} "
                f"{-center[0]:.17g} {-center[1]:.17g} {-center[2]:.17g} 1 {name}")
            lines.append("")
        (target / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (target / "points3D.txt").write_text("# empty\n", encoding="utf-8")

    def _write_cpu_run(self, stage: str, path: Path) -> None:
        write_json(path, {
            "schema": "arcmesh-cpu-stage-run-v1",
            "decision": "complete",
            "requested_stage": stage,
            "stages": [],
            "created_utc": release.utc_now(),
        })

    def _supervisor_receipt(self, command: list[str], workload: str,
                            workload_args: str) -> None:
        def value(name: str) -> str:
            return command[command.index(name) + 1]
        receipt_path = Path(value("--receipt"))
        run_root = Path(value("--run-root"))
        summary = run_root / "inert-summary" / "summary.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        write_json(summary, {"inert": True})
        lanes = []
        for phase in ("idle", "load", "recovery"):
            for lane in ("ui", "graphics"):
                lanes.append({"phase": phase, "lane": lane, "samples": 1,
                              "timeouts": 0, "errors": 0,
                              "sufficient_coverage": True})
        args = [
            "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(profiles.tool_path(*profiles.load_profile(PROFILE_PATH),
                                             "monitor_script")),
            "-BuildDir", str(profiles.tool_path(*profiles.load_profile(PROFILE_PATH),
                                                 "native_cli").parent),
            "-RunRoot", str(run_root), "-Workload", workload,
            f"-{workload}Args", workload_args, "-WorkerTimeoutSeconds", "1800",
        ]
        document = {
            "schema": profiles.SCHEMA_SUPERVISOR_RECEIPT,
            "decision": "pass",
            "failure_code": "",
            "failure_reason": "",
            "started_utc": release.utc_now(),
            "elapsed_seconds": 1.0,
            "lease": {"name": "Global\\ARCMeshW4MonitoredJobLease",
                      "acquired": True, "recovered_abandoned": False,
                      "released": True, "released_after_owned_zero": True,
                      "error": ""},
            "job": {"created": True, "assigned_before_resume": True,
                    "is_process_in_job_before_resume": True, "resume_thread_ok": True,
                    "active_processes_peak": 1, "total_processes": 1,
                    "active_processes_after": 0 if self.owned_zero else 1,
                    "owned_zero": bool(self.owned_zero), "pid_query_ok": True,
                    "observed_pids": [1]},
            "launch": {"executable": "inert", "args": args, "command_line": "inert",
                       "pid": 1, "exit_code": 0, "timed_out": False, "started": True},
            "monitor": {"present": True, "parsed": True, "ok": True,
                        "summary": str(summary), "worker_exit": "0",
                        "worker_timed_out": "false", "sampler_exit": "0",
                        "sampler_timed_out": "false",
                        "phases": ["idle", "load", "recovery"], "lanes": lanes,
                        "reasons": []},
            "fixture": {"first_action_present": False, "first_action_in_job": False,
                        "nested_first_action_present": False, "nested_in_job": False,
                        "full_evidence_present": False, "args_roundtrip": False,
                        "reasons": []},
            "test_seam": False,
            "benchmark": {"real_execution_enabled": False},
        }
        write_json(receipt_path, document)
        if workload == "Align":
            write_json(summary.parent / "workload.log", {
                "schema_version": 1,
                "images_found": 64,
                "images_used": 64,
                "images_registered": 64,
                "camera_qualification": {"enabled": True, "pass": True,
                                         "abstain": False, "decision": "pass"},
            })

    def __call__(self, command: list[str], log: Path, phase: str) -> dict:
        self.calls.append(phase)
        f = self.f
        if phase == "cpu_align":
            self._write_model(f.run_root / "cpu" / "align" / "colmap" /
                              "sparse-txt-1", self.cpu_images)
            self._write_cpu_run("cpu_align", Path(f.plan["cpu_receipts"]["align_run"]))
            return {"exit": 0}
        if phase == "native_align":
            self._write_model(f.run_root / "native" / "align", 64)
            self._supervisor_receipt(command, "Align", f.native_args)
            return {"exit": 0}
        if phase in ("camera_cpu", "camera_native"):
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=120)
            return {"exit": completed.returncode, "stdout": completed.stdout[-2000:],
                    "stderr": completed.stderr[-2000:]}
        if phase == "cpu_dense":
            gate_path = f.run_root / "gates" / "cpu-dense-gate.json"
            frames = {"frames": f.frames, "frames_sha256": release.sha256_text(
                release.canonical_json(f.frames))}
            cpu_executor.validate_dense_gate(
                gate_path, profiles.load_profile(PROFILE_PATH)[0], PROFILE_PATH,
                f.input_root, frames, f.run_root / "cpu" / "align",
                f.run_root / "cpu" / "dense")
            (f.run_root / "cpu" / "dense").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f.truth, f.run_root / "cpu" / "dense" / "mesh.ply")
            self._write_cpu_run("cpu_dense", Path(f.plan["cpu_receipts"]["dense_run"]))
            if self.mutate_align_receipt_on_dense:
                align_run = Path(f.plan["cpu_receipts"]["align_run"])
                align_run.write_text('{"tampered": true}\n', encoding="utf-8")
            return {"exit": 0}
        if phase == "native_dense":
            dense = f.run_root / "native" / "dense"
            dense.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f.truth, dense / "mesh.ply")
            vertices, triangles = surface_score.load_mesh(dense / "mesh.ply", "inert dense")
            mesh_sha = release.sha256_file(dense / "mesh.ply")
            write_json(dense / "audit.json", {
                "vertices": len(vertices), "triangles": len(triangles)})
            views = []
            for index, name in enumerate(f.frames, start=1):
                views.append({"id": index,
                              "sha256": release.sha256_file(f.images / name)})
            write_json(dense / "baseline.json", {
                "kind": "arcmesh_geometry_baseline",
                "schema_version": 1,
                "configuration": {
                    "model": str(f.run_root / "native" / "align"),
                    "images": str(f.input_root / "images"),
                    "views": list(range(1, 65)),
                },
                "comparability": {"model_digest": "inert", "views": views},
                "mesh": {"artifact": "mesh.ply", "sha256": mesh_sha,
                         "bytes": (dense / "mesh.ply").stat().st_size,
                         "vertices": len(vertices), "triangles": len(triangles)},
                "audit": {"vertices": len(vertices), "triangles": len(triangles)},
            })
            write_json(dense / "manifest.json", {
                "run": {"ok": True},
                "configuration": {"geometry_only": bool(self.geometry_only)},
                "stages": [
                    {"name": "extract", "status": "succeeded",
                     "artifacts": [{"path": "mesh.ply"}]},
                    {"name": "audit", "status": "succeeded",
                     "artifacts": [{"path": "audit.json"}]},
                ],
            })
            if self.tamper_baseline:
                baseline = json.loads((dense / "baseline.json").read_text(
                    encoding="utf-8"))
                baseline["mesh"]["sha256"] = "0" * 64
                write_json(dense / "baseline.json", baseline)
            self._supervisor_receipt(command, "Reconstruct", f.native_dense_args)
            return {"exit": 0}
        if phase == "preserve":
            preserve = f.run_root / "preserve"
            preserve.mkdir(parents=True, exist_ok=True)
            dense = f.run_root / "native" / "dense"
            shutil.copyfile(dense / "mesh.ply", preserve / "mesh.ply")
            baseline_sha = release.sha256_file(dense / "baseline.json")
            manifest_sha = release.sha256_file(dense / "manifest.json")
            audit_sha = release.sha256_file(dense / "audit.json")
            mesh_sha = release.sha256_file(dense / "mesh.ply")
            baseline = json.loads((dense / "baseline.json").read_text(encoding="utf-8"))
            write_json(preserve / "geometry_source.json", {
                "kind": "arcmesh_geometry_source",
                "stage": "adopt-geometry",
                "source_run": str(dense),
                "baseline": str(dense / "baseline.json"),
                "baseline_sha256": baseline_sha,
                "source_manifest_sha256": manifest_sha,
                "mesh": {"artifact": "mesh.ply", "sha256": mesh_sha,
                         "bytes": (dense / "mesh.ply").stat().st_size,
                         "vertices": baseline["mesh"]["vertices"],
                         "triangles": baseline["mesh"]["triangles"]},
                "audit_sha256": audit_sha,
            })
            (preserve / "model.glb").write_bytes(b"glTF-inert")
            (preserve / "export.json").write_text('{"inert": true}\n', encoding="utf-8")
            (preserve / "atlas.json").write_text('{"inert": true}\n', encoding="utf-8")
            write_json(preserve / "audit.json", {
                "vertices": baseline["mesh"]["vertices"],
                "triangles": baseline["mesh"]["triangles"]})
            write_json(preserve / "manifest.json", {
                "run": {"ok": True},
                "stages": [
                    {"name": "adopt-geometry", "status": "succeeded",
                     "artifacts": [{"path": "mesh.ply"},
                                   {"path": "geometry_source.json"}]},
                    {"name": "atlas", "status": "succeeded",
                     "artifacts": [{"path": "atlas.json"}]},
                    {"name": "export", "status": "succeeded",
                     "artifacts": [{"path": "model.glb"}]},
                ],
            })
            return {"exit": 0}
        if phase == "blender":
            preserve = f.run_root / "preserve"
            mesh_vertices, mesh_triangles = surface_score.load_mesh(
                preserve / "mesh.ply", "inert preserve")
            write_json(preserve / "blender-report.json", {
                "checks": {"imported": True, "triangle_mesh": True,
                           "uv_present": True, "uv_in_unit_square": True,
                           "has_material": True, "has_base_color_texture": True,
                           "texture_srgb": True},
                "passed": bool(self.blender_pass),
                "vertices": len(mesh_vertices),
                "triangles": len(mesh_triangles),
                "materials": ["inert"], "images": ["inert"],
            })
            return {"exit": 0}
        if phase == "comparison":
            completed = subprocess.run(command, capture_output=True, text=True,
                                       timeout=120)
            return {"exit": completed.returncode, "stdout": completed.stdout[-2000:],
                    "stderr": completed.stderr[-2000:]}
        raise AssertionError(f"unexpected phase {phase}")


class RealReleaseTests(unittest.TestCase):
    def make(self, **kwargs) -> Fixture:
        fixture = Fixture(**kwargs)
        self.addCleanup(fixture.cleanup)
        return fixture

    def setUp(self) -> None:
        self._real_check_store = workflow.check_real_claim_store
        self._real_verify = admission.verify_record
        self._real_preflight = release.preflight
        workflow.check_real_claim_store = lambda store: store
        admission.verify_record = lambda *args, **kwargs: {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        release.preflight = lambda root, registry_path=None, claim_store=None: {
            "decision": "pass", "failed": [], "preflight_sha256": "d" * 64}

    def tearDown(self) -> None:
        workflow.check_real_claim_store = self._real_check_store
        admission.verify_record = self._real_verify
        release.preflight = self._real_preflight

    def test_happy_path_reaches_comparison_and_qualified_geometry(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture)
        result = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store,
            command_runner=runner).execute(
                enabled=True,
                enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(result["decision"], "complete")
        self.assertEqual(runner.calls, [
            "cpu_align", "camera_cpu", "native_align", "camera_native",
            "cpu_dense", "native_dense", "comparison", "preserve", "blender"])
        self.assertTrue((fixture.run_root / "qualified.json").is_file())
        self.assertTrue((fixture.run_root / "result.json").is_file())
        self.assertEqual(result["qualified"]["preserve_blender_eligible"], True)
        self.assertTrue(result["qualified"]["executed_post_score"])
        self.assertTrue(result["qualified"]["post_score"]["executed_after_surface_gate"])
        self.assertEqual(result["post_score"]["producer_unchanged"], True)
        self.assertTrue((fixture.run_root / "preserve" / "model.glb").is_file())
        self.assertTrue((fixture.run_root / "preserve" /
                         "blender-report.json").is_file())
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))
        preserve = result["qualified"]["preserve_adopt_inputs"]["preserve_command"]
        self.assertIn("--adopt-geometry", preserve)
        self.assertEqual(preserve[preserve.index("--adopt-geometry") + 1],
                         str((fixture.run_root / "native" / "dense").resolve()))
        self.assertIn("--adopt-baseline", preserve)
        self.assertEqual(result["qualified"]["geometry_only_manifest"]["geometry_only"], True)
        self.assertTrue((fixture.run_root / "cpu" / "receipts" / "align" / "run.json").is_file())
        self.assertTrue((fixture.run_root / "cpu" / "receipts" / "dense" / "run.json").is_file())

    def test_disabled_refuses_before_claim_and_child(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture)
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=False,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "real_execution_disabled")
        self.assertEqual(runner.calls, [])
        self.assertFalse(any(fixture.claim_store.glob("claim-*.json")))

    def test_camera_failure_blocks_native_and_both_dense(self):
        fixture = self.make(cpu_model_images=63)
        fixture.write_plan_files()
        runner = FakeRunner(fixture)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "camera_admission_failed")
        self.assertEqual(runner.calls, ["cpu_align", "camera_cpu"])
        self.assertNotIn("native_align", runner.calls)
        self.assertNotIn("cpu_dense", runner.calls)
        self.assertNotIn("native_dense", runner.calls)
        self.assertFalse((fixture.run_root / "logs" / "native-align.log").exists())
        self.assertFalse((fixture.run_root / "native" / "align").exists())

    def test_missing_native_argv_guard_blocks_dense(self):
        fixture = self.make()
        fixture.update_plan(lambda plan: plan["native_argv"].__setitem__(
            "guard_present", False))
        runner = FakeRunner(fixture)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "native_argv_guard_missing")
        self.assertNotIn("cpu_dense", runner.calls)
        self.assertNotIn("native_dense", runner.calls)

    def test_supervisor_nonzero_blocks_dense(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture, owned_zero=False)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertIn(caught.exception.code, {"supervisor_owned_nonzero",
                                              "supervisor_refused"})
        self.assertNotIn("cpu_dense", runner.calls)
        self.assertNotIn("native_dense", runner.calls)

    def test_cpu_receipt_collision_is_refused(self):
        commands = {
            "cpu_align": [sys.executable, "-c", "pass", "--receipt-dir", "run/cpu/receipts"],
            "cpu_dense": [sys.executable, "-c", "pass", "--receipt-dir", "run/cpu/receipts"],
        }
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.validate_cpu_receipt_paths(commands, Path("run"))
        self.assertEqual(caught.exception.code, "cpu_receipt_collision")

    def test_cpu_align_receipt_is_immutable_through_dense(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture, mutate_align_receipt_on_dense=True)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "cpu_align_receipt_changed")
        self.assertNotIn("native_dense", runner.calls)

    def test_geometry_only_manifest_is_required_before_comparison(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture, geometry_only=False)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "geometry_only_manifest_failed")
        self.assertNotIn("comparison", runner.calls)

    def test_surface_gate_refusal_blocks_qualified_handoff(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture)
        refusal = {
            "schema": surface_score.SCHEMA_GATE,
            "decision": "refuse",
            "reasons": ["native_recall_below_min"],
            "native": {"fscore_at_tau": 0.9, "recall_at_tau": 0.94,
                       "accuracy_p90_mm": 4.0},
            "reference": {"fscore_at_tau": 0.8},
        }
        with mock.patch.object(release.surface_score, "gate", return_value=refusal):
            with self.assertRaises(release.StageFailure) as caught:
                release.ReleaseRunner(
                    fixture.root, claim_store=fixture.claim_store,
                    command_runner=runner).execute(
                        enabled=True,
                        enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "surface_gate_failed")
        self.assertNotIn("preserve", runner.calls)
        self.assertNotIn("blender", runner.calls)
        self.assertFalse((fixture.run_root / "qualified.json").exists())

    def test_existing_claim_refuses_before_child(self):
        fixture = self.make()
        fixture.write_plan_files()
        claim_path = Path(fixture.plan["identity"]["claim_path"])
        write_json(claim_path, {"schema": "inert-claim"})
        runner = FakeRunner(fixture)
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "attempt_already_claimed")
        self.assertEqual(runner.calls, [])

    def test_enable_requires_explicit_flag_and_creates_no_claim(self):
        fixture = self.make()
        fixture.write_plan_files(enablement=False)
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.enable(fixture.root, enabled=False,
                           registry_path=workflow.DEFAULT_REGISTRY,
                           claim_store=fixture.claim_store)
        self.assertEqual(caught.exception.code, "real_execution_disabled")
        self.assertFalse((fixture.root / "plan" / "release-enablement.json").exists())
        document = release.enable(fixture.root, enabled=True,
                                  registry_path=workflow.DEFAULT_REGISTRY,
                                  claim_store=fixture.claim_store)
        self.assertTrue(document["enabled"])
        self.assertTrue(document["one_shot"])
        self.assertFalse(any(fixture.claim_store.glob("claim-*.json")))

    def test_producer_identity_mismatch_blocks_post_score(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture, tamper_baseline=True)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "producer_identity_mismatch")
        self.assertNotIn("comparison", runner.calls)
        self.assertNotIn("preserve", runner.calls)
        self.assertNotIn("blender", runner.calls)

    def test_blender_failure_blocks_completed_result(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = FakeRunner(fixture, blender_pass=False)
        with self.assertRaises(release.StageFailure) as caught:
            release.ReleaseRunner(
                fixture.root, claim_store=fixture.claim_store,
                command_runner=runner).execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "blender_validation_failed")
        self.assertIn("comparison", runner.calls)
        self.assertIn("preserve", runner.calls)
        self.assertFalse((fixture.run_root / "result.json").exists())

    def test_nested_cpu_receipt_dirs_are_refused(self):
        commands = {
            "cpu_align": [sys.executable, "-c", "pass", "--receipt-dir",
                          "run/cpu/receipts/align"],
            "cpu_dense": [sys.executable, "-c", "pass", "--receipt-dir",
                          "run/cpu/receipts/align/dense"],
        }
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.validate_cpu_receipt_paths(commands, Path("run"))
        self.assertEqual(caught.exception.code, "cpu_receipt_collision")

    def test_calibration_feed_is_refused(self):
        commands = {
            "cpu_align": [sys.executable, "-c", "pass", "--input-root", "/tmp/input",
                          "--reference", "truth.ply"],
            "native_align": ["align"],
            "cpu_dense": [sys.executable, "-c", "pass", "--input-root", "/tmp/input"],
            "native_dense": ["reconstruct"],
        }
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.validate_no_calibration_feed(
                commands, Path("/tmp/evaluation"), Path("/tmp/input"))
        self.assertEqual(caught.exception.code, "cpu_calibration_feed")

    def test_dispatch_contract_reads_the_sealed_nested_hierarchy(self):
        fixture = self.make()
        profile, _ = profiles.load_profile(PROFILE_PATH)
        resolved = release._resolved_spec(fixture.release_spec_path)
        document = release.validate_dispatch_contract(
            fixture.plan, profile, resolved, root=fixture.root,
            run_root=fixture.run_root)
        self.assertEqual(document["schema"], release.SCHEMA_DISPATCH)
        self.assertEqual(document["phases"]["cpu_align"]["outer_timeout_seconds"], 9600)
        self.assertEqual(document["phases"]["cpu_dense"]["outer_timeout_seconds"], 6000)
        self.assertEqual(document["phases"]["camera_cpu"]["outer_timeout_seconds"], 300)
        self.assertEqual(document["phases"]["native_align"]["grace_seconds"], 30)
        self.assertEqual(document["limits"]["native_worker_seconds"], 1800)
        release.verify_seal(document, "dispatch_sha256", "dispatch_invalid")

    def test_dispatch_uses_sealed_nested_timeouts_and_grace_with_actual_processes(self):
        self.assertEqual(
            release.sha256_file(DISPATCH_FIXTURE), DISPATCH_FIXTURE_SHA256,
            "the pinned dispatch fixture changed")
        fixture = self.make()
        align_receipt = Path(fixture.plan["cpu_receipts"]["align_run"])
        dense_receipt = Path(fixture.plan["cpu_receipts"]["dense_run"])
        markers = fixture.tmp / "dispatch-evidence"
        align_command = [
            sys.executable, str(DISPATCH_FIXTURE), "--label", "cpu_align",
            "--timeout-seconds", "1800", "--receipt", str(align_receipt),
            "--marker", str(markers / "align-marker.json"),
        ]
        dense_command = [
            sys.executable, str(DISPATCH_FIXTURE), "--label", "cpu_dense",
            "--timeout-seconds", "1800", "--receipt", str(dense_receipt),
            "--marker", str(markers / "dense-marker.json"),
        ]

        def mutate(plan):
            plan["commands"]["cpu_align"] = list(align_command)
            plan["commands"]["cpu_dense"] = list(dense_command)
            plan["release_order"][0]["command"] = list(align_command)
            plan["release_order"][6]["command"] = list(dense_command)

        fixture.update_plan(mutate)
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        self.assertEqual(runner._phase_timeout("cpu_align"), 9600)
        self.assertEqual(runner._phase_timeout("cpu_dense"), 6000)

        align = runner._run_command(
            align_command, fixture.run_root / "logs" / "cpu-align.log", "cpu_align")
        dense = runner._run_command(
            dense_command, fixture.run_root / "logs" / "cpu-dense.log", "cpu_dense")
        self.assertEqual(align["exit"], 0)
        self.assertEqual(dense["exit"], 0)
        self.assertTrue(align["owned_zero"])
        self.assertTrue(dense["owned_zero"])
        self.assertEqual(runner.calls, ["cpu_align", "cpu_dense"])

        align_log = (fixture.run_root / "logs" / "cpu-align.log").read_text(
            encoding="utf-8")
        dense_log = (fixture.run_root / "logs" / "cpu-dense.log").read_text(
            encoding="utf-8")
        self.assertIn("# outer_timeout_seconds=9600 grace_seconds=30", align_log)
        self.assertIn("# outer_timeout_seconds=6000 grace_seconds=30", dense_log)

        align_marker = load_json(markers / "align-marker.json")
        dense_marker = load_json(markers / "dense-marker.json")
        self.assertEqual(align_marker["label"], "cpu_align")
        self.assertEqual(dense_marker["label"], "cpu_dense")
        self.assertEqual(align_marker["argv"], align_command[1:])
        self.assertEqual(dense_marker["argv"], dense_command[1:])
        self.assertEqual(align_marker["timeout_seconds"], 1800)
        self.assertEqual(dense_marker["timeout_seconds"], 1800)

        self.assertNotEqual(align_receipt.resolve(), dense_receipt.resolve())
        self.assertNotEqual(align_receipt.parent.resolve(), dense_receipt.parent.resolve())
        self.assertTrue(align_receipt.is_file())
        self.assertTrue(dense_receipt.is_file())
        self.assertEqual(load_json(align_receipt)["label"], "cpu_align")
        self.assertEqual(load_json(dense_receipt)["label"], "cpu_dense")

    def _broken_dispatch_fixture(self, mode: str) -> Fixture:
        fixture = self.make()

        def mutate(plan):
            document = json.loads(json.dumps(plan["timeouts"]))
            if mode == "missing":
                document["timeouts"].pop("cpu_align_outer_seconds")
                document.pop("timeout_sha256", None)
                plan["timeouts"] = release.seal(document, "timeout_sha256")
            else:
                document["timeouts"]["cpu_align_outer_seconds"] = 1
                plan["timeouts"] = document

        fixture.update_plan(mutate)
        return fixture

    def test_tampered_dispatch_is_refused_before_a_fake_claim(self):
        for mode, expected in (("missing", "timeout_hierarchy_missing"),
                               ("stale", "timeout_hierarchy_tampered")):
            with self.subTest(mode=mode):
                fixture = self._broken_dispatch_fixture(mode)
                runner = release.ReleaseRunner(
                    fixture.root, claim_store=fixture.claim_store)
                with mock.patch.object(release.workflow, "claim_attempt") as claim, \
                        mock.patch.object(release.win_job, "run_bounded") as bounded:
                    with self.assertRaises(release.ReleaseRefusal) as caught:
                        runner.execute(
                            enabled=True,
                            enablement_path=fixture.root / "plan" /
                            "release-enablement.json")
                self.assertEqual(caught.exception.code, expected)
                claim.assert_not_called()
                bounded.assert_not_called()
                self.assertFalse(any(fixture.claim_store.glob("claim-*.json")))
                self.assertFalse((fixture.run_root / "run_state.json").exists())

    def test_failed_dispatch_records_a_terminal_run_state(self):
        fixture = self.make()
        fixture.write_plan_files()
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store,
            command_runner=lambda command, log, phase: {"exit": 7})
        with self.assertRaises(release.StageFailure) as caught:
            runner.execute(
                enabled=True,
                enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "stage_failed")
        state = load_json(fixture.run_root / "run_state.json")
        self.assertEqual(state["status"], "failed")
        self.assertIs(state["terminal"], True)
        self.assertEqual(state["phase"], "cpu_align")
        self.assertEqual(state["failure"]["code"], "stage_failed")
        failure = load_json(fixture.run_root / "failure.json")
        self.assertEqual(failure["code"], "stage_failed")
        self.assertEqual(state["failure"]["failure_sha256"],
                         failure["failure_sha256"])
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))

    def test_preflight_refusal_creates_no_claim_or_process(self):
        fixture = self.make()
        fixture.write_plan_files()
        refusal = {"decision": "refuse", "failed": ["dispatch_contract"],
                   "preflight_sha256": "d" * 64}
        with mock.patch.object(release, "preflight", return_value=refusal), \
                mock.patch.object(release.win_job, "run_bounded") as bounded, \
                mock.patch.object(release.workflow, "claim_attempt") as claim:
            with self.assertRaises(release.ReleaseRefusal) as caught:
                release.ReleaseRunner(
                    fixture.root, claim_store=fixture.claim_store).execute(
                        enabled=True,
                        enablement_path=fixture.root / "plan" /
                        "release-enablement.json")
        self.assertEqual(caught.exception.code, "preflight_failed")
        bounded.assert_not_called()
        claim.assert_not_called()
        self.assertFalse(any(fixture.claim_store.glob("claim-*.json")))
        self.assertFalse((fixture.run_root / "run_state.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
