#!/usr/bin/env python3
"""Inert end-to-end benchmark dress rehearsal.

Runs the real contracts, not a real benchmark:

* the closed CPU executor executes a pinned fixture profile and preserves
  per-stage receipts;
* the verified ``arcmesh_supervisor_launch.exe`` runs its harmless CPU fixture
  and its real ``arcmesh-supervisor-launch-v1`` receipts are validated;
* the independent surface scorer applies the frozen F@5 / recall@5 / p90 gate;
* the benchmark workflow owns admission, the atomic attempt claim, both camera
  gates, zero dense before both gates pass, restart refusal and preservation.

No GPU, live claim, real capture, hold-out data, download or delete is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402
import surface_score  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402

SCHEMA_RESULTS = "arcmesh-benchmark-dress-rehearsal-v1"
CLAIM_STORE = Path("D:/ARCMesh/W2-reconstruction/benchmark-attempts")
SUPERVISOR = ROOT / "build" / "windows-relwithdebinfo-opt" / "arcmesh_supervisor_launch.exe"
FIXTURE = ROOT / "build" / "windows-relwithdebinfo-opt" / "arcmesh_supervisor_fixture.exe"
CAMERA_REPORT = TOOLS / "camera_report.py"
CPU_EXECUTOR = TOOLS / "cpu_stage_executor.py"
NATIVE_ADAPTER = TOOLS / "native_supervisor_adapter.py"
BENCHMARK_COMPARE = TOOLS / "benchmark_compare.py"
SURFACE_SCORE = TOOLS / "surface_score.py"
FAKE_CPU = ROOT / "tests" / "tools" / "fake_cpu_stage_tool.py"
RECORDED_MONITOR = Path("D:/ARCMesh/W4-supervisor-20261208/monitor-final2/receipt.json")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run_tool(module: Path, args: list[str], cwd: Path | None = None,
             timeout: int = 300) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        [sys.executable, str(module), *args], cwd=str(cwd or ROOT),
        capture_output=True, text=True, timeout=timeout)
    return completed


def parse_stdout(completed: subprocess.CompletedProcess) -> dict:
    text = completed.stdout.strip()
    try:
        return json.loads(text) if text else {}
    except json.JSONDecodeError:
        return {"unparsed_stdout": completed.stdout[-4000:],
                "stderr": completed.stderr[-4000:]}


def build_fixture(root: Path) -> dict[str, Any]:
    fixture = root / "fixture"
    input_root = fixture / "input"
    evaluation = fixture / "evaluation"
    images = input_root / "images"
    images.mkdir(parents=True)
    names = [f"view-{index:03d}.png" for index in range(1, 25)]
    for index, name in enumerate(names):
        (images / name).write_text(f"inert rehearsal frame {index + 1}\n", encoding="utf-8")
    write_json(input_root / "frames.json", names)
    write_json(input_root / "align.json", {"schema": "rehearsal-align-config-v1"})
    vertices, triangles = surface_score._uv_sphere(50.0, 20, 40)
    mesh_path = input_root / "template-mesh.ply"
    write_ply(str(mesh_path), vertices, triangles)
    centers = [
        [150.0 * math.cos(2 * math.pi * i / len(names)),
         90.0 * math.sin(4 * math.pi * i / len(names)),
         150.0 * math.sin(2 * math.pi * i / len(names))]
        for i in range(len(names))
    ]
    reference = {
        "selected_frames": names,
        "reference_focal_px": 100.0,
        "reference_principal_point_px": [32.0, 32.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] for _ in names],
    }
    write_json(evaluation / "reference-cameras.json", reference)
    write_ply(str(evaluation / "truth.ply"), vertices, triangles)
    good_model = input_root / "template-model"
    surface_score._write_model(good_model, centers, names)
    low_model = input_root / "template-model-lowreg"
    surface_score._write_model(low_model, [centers[i] for i in range(5)], names[:5])
    shift_model = input_root / "template-model-permute"
    order = list(range(len(centers)))
    random.Random(7).shuffle(order)
    surface_score._write_model(shift_model, [centers[index] for index in order], names)
    return {
        "fixture": fixture, "input": input_root, "evaluation": evaluation,
        "images": images, "frames": input_root / "frames.json",
        "reference": evaluation / "reference-cameras.json",
        "truth": evaluation / "truth.ply",
        "mesh": mesh_path, "model": good_model,
        "model_lowreg": low_model, "model_shift": shift_model,
        "names": names,
    }


def profile_document(fixture: dict[str, Any], variant: str) -> dict[str, Any]:
    fake = str(FAKE_CPU.resolve())
    template = "{input}/template-model"
    common_align = ["--fixture-template", template,
                    "--fixture-model-variant", variant,
                    "--fixture-run", "{run}"]
    commands = [
        ["{python}", "{tool.fake_cpu}", "feature_extractor",
         "--database-path", "{align}/colmap/database.db",
         "--image-path", "{input}/images", *common_align],
        ["{python}", "{tool.fake_cpu}", "exhaustive_matcher",
         "--database-path", "{align}/colmap/database.db", *common_align],
        ["{python}", "{tool.fake_cpu}", "mapper",
         "--database-path", "{align}/colmap/database.db",
         "--image-path", "{input}/images", "--output-path", "{align}/colmap/sparse",
         *common_align],
        ["{python}", "{tool.fake_cpu}", "model_converter",
         "--input-path", "{align}/colmap/sparse/0",
         "--output-path", "{align}/colmap/sparse-txt-1", "--output-type", "TXT",
         *common_align],
        ["{python}", "{tool.fake_cpu}", "image_undistorter",
         "--image-path", "{input}/images", "--input-path", "{align}/colmap/sparse/0",
         "--output-path", "{align}/colmap/undistorted", "--output-type", "COLMAP",
         *common_align],
    ]
    dense_commands = [
        ["{python}", "{tool.fake_cpu}", "interface", "-i", "{align}/colmap/undistorted",
         "-o", "{dense}/scene.mvs", *common_align],
        ["{python}", "{tool.fake_cpu}", "densify", "{dense}/scene.mvs",
         "--fixture-mesh", "{input}/template-mesh.ply", *common_align],
        ["{python}", "{tool.fake_cpu}", "reconstruct", "-i", "{dense}/scene_dense.mvs",
         "-o", "{dense}/mesh.ply", "--fixture-mesh", "{input}/template-mesh.ply",
         *common_align],
    ]
    return {
        "schema": profiles.SCHEMA_PROFILE,
        "profile_id": f"dress-rehearsal-cpu-{variant}-v1",
        "kind": "synthetic",
        "execution": "synthetic",
        "input": {"images": "images", "config": "align.json"},
        "evaluation": {"reference": "reference-cameras.json", "truth": "truth.ply"},
        "camera_admission": {"gates": {
            "registered_images_min": 24, "focal_error_pct_max": 10.0,
            "principal_point_error_px_max": 80.0, "center_rms_mm_max": 5.0,
            "rotation_p90_deg_max": 2.0,
        }},
        "tools": {"fake_cpu": {"path": fake, "sha256": sha256_file(FAKE_CPU)}},
        "workflow": {
            "camera_evaluator_tool": "fake_cpu",
            "comparison_evaluator_tool": "fake_cpu",
            "arms": {
                name: {
                    "device": "cpu",
                    "align_receipt": "receipt.json",
                    "dense_artifact": "mesh.ply",
                    "align": ["{python}", "{tool.fake_cpu}", "align", "--inference",
                              "{input}", "--out", "{align}", "--fixture-run", "{run}"],
                    "dense": ["{python}", "{tool.fake_cpu}", "dense", "--align", "{align}",
                              "--out", "{dense}", "--fixture-run", "{run}"],
                    "camera": ["{python}", "{tool.fake_cpu}", "camera", "--align", "{align}",
                               "--reference", "{reference}", "--out", "{camera_report}",
                               "--arm", "{arm.name}"],
                } for name in ("cpu", "native")
            },
            "comparison": ["{python}", "{tool.fake_cpu}", "compare", "--input",
                           "{comparison_input}", "--out", "{comparison_output}"],
        },
        "stages": {
            "cpu_align": {
                "side": "inference", "commands": commands,
                "prepare_dirs": ["{align}/colmap", "{align}/colmap/sparse"],
                "select": {"after_command": 2, "root": "{align}/colmap/sparse",
                           "bind": "{align}/colmap/sparse/0",
                           "receipt": "{align}/colmap/selection.json"},
                "model": "{align}/colmap/sparse-txt-1",
                "receipt": "{align}/colmap/sparse-txt-1/points3D.txt",
            },
            "cpu_dense": {
                "side": "inference", "commands": dense_commands,
                "prepare_dirs": ["{dense}"], "artifact": "{dense}/mesh.ply",
            },
        },
    }


def spec_document(fixture: dict[str, Any], profiles_by_name: dict[str, Path],
                  variant: str, native_model: Path, mode: str = "synthetic",
                  dataset: str = "synthetic", scene: str = "dev-object-001") -> dict[str, Any]:
    def arm(name: str) -> dict[str, Any]:
        is_native = name == "native"
        if is_native:
            align = [
                "{python}", str(NATIVE_ADAPTER), "fixture-align",
                "--supervisor", str(SUPERVISOR), "--fixture-exe", str(FIXTURE),
                "--inert-model", str(native_model), "--align", "{align}",
                "--receipt", "{run}/native-align.receipt.json",
                "--log", "{run}/native-align.log",
                "--evidence", "{run}/native-align.evidence.json",
                "--calls", "{run}/cpu-receipts/adapter-calls.log", "--json",
            ]
            dense = [
                "{python}", str(NATIVE_ADAPTER), "fixture-dense",
                "--supervisor", str(SUPERVISOR), "--fixture-exe", str(FIXTURE),
                "--inert-mesh", str(fixture["mesh"]), "--dense", "{dense}",
                "--receipt", "{run}/native-dense.receipt.json",
                "--log", "{run}/native-dense.log",
                "--evidence", "{run}/native-dense.evidence.json",
                "--calls", "{run}/cpu-receipts/adapter-calls.log", "--json",
            ]
            camera = [
                "{python}", str(CAMERA_REPORT), "--model", "{align}",
                "--reference", "{reference}", "--out", "{camera_report}",
                "--arm", "native", "--receipt", "{align}/points3D.txt",
            ]
        else:
            profile = profiles_by_name[variant]
            align = [
                "{python}", str(CPU_EXECUTOR), "run", "--profile", str(profile),
                "--stage", "cpu_align", "--input-root", "{input}",
                "--align", "{align}", "--dense", "{dense}",
                "--frames", str(fixture["frames"]),
                "--receipt-dir", "{run}/cpu-receipts/align",
                "--timeout-seconds", "120", "--json",
            ]
            dense = [
                "{python}", str(CPU_EXECUTOR), "run", "--profile", str(profile),
                "--stage", "cpu_dense", "--input-root", "{input}",
                "--align", "{align}", "--dense", "{dense}",
                "--frames", str(fixture["frames"]),
                "--receipt-dir", "{run}/cpu-receipts/dense",
                "--gate-receipt", "{dense_gate_receipt}",
                "--timeout-seconds", "120", "--json",
            ]
            camera = [
                "{python}", str(CAMERA_REPORT), "--model", "{align}/colmap/sparse-txt-1",
                "--reference", "{reference}", "--out", "{camera_report}",
                "--arm", "cpu", "--receipt", "{align}/colmap/sparse-txt-1/points3D.txt",
            ]
        result = {
            "name": name, "device": "cpu",
            "align_command": align, "camera_evaluator_command": camera,
            "align_receipt": "points3D.txt" if is_native else "colmap/sparse-txt-1/points3D.txt",
            "dense_command": dense,
            "dense_artifact": "mesh.ply", "params": {},
            "align_output_must_not_exist": is_native,
        }
        if not is_native:
            result["dense_gate_receipt"] = "dense-gate-cpu.json"
        return result
    tools = [
        {"name": "cpu_executor", "path": str(CPU_EXECUTOR)},
        {"name": "cpu_profile", "path": str(profiles_by_name[variant])},
        {"name": "supervisor", "path": str(SUPERVISOR)},
        {"name": "supervisor_fixture", "path": str(FIXTURE)},
        {"name": "native_adapter", "path": str(NATIVE_ADAPTER)},
        {"name": "camera_report", "path": str(CAMERA_REPORT)},
        {"name": "benchmark_compare", "path": str(BENCHMARK_COMPARE)},
        {"name": "surface_score", "path": str(SURFACE_SCORE)},
    ]
    return {
        "schema": workflow.SCHEMA_SPEC,
        "benchmark_id": f"dress-{variant}-{dataset}-{scene}",
        "mode": mode, "dataset": dataset, "scene": scene,
        "input": {"root": str(fixture["input"]), "images": "images", "config": "align.json"},
        "evaluation": {"root": str(fixture["evaluation"]),
                       "reference": "reference-cameras.json", "truth": "truth.ply"},
        "tools": tools,
        "camera_admission": {
            "expected_image_count": 24, "reference_focal_px": 100.0,
            "evaluator": str(CAMERA_REPORT),
            "gates": {"registered_images_min": 24, "focal_error_pct_max": 10.0,
                      "principal_point_error_px_max": 80.0, "center_rms_mm_max": 5.0,
                      "rotation_p90_deg_max": 2.0},
        },
        "arms": [arm("native"), arm("cpu")],
        "comparison": {
            "evaluator": str(BENCHMARK_COMPARE),
            "command": [
                "{python}", str(BENCHMARK_COMPARE), "--manifest", "{comparison_input}",
                "--native-model", "{run}/arms/native/align",
                "--reference-model", "{run}/arms/cpu/align/colmap/sparse-txt-1",
                "--native-mesh", "{run}/arms/native/dense/mesh.ply",
                "--reference-mesh", "{run}/arms/cpu/dense/mesh.ply",
                "--truth-mesh", "{truth}", "--reference-cameras", "{reference}",
                "--tau-mm", "5", "--out", "{comparison_output}",
            ],
            "artifact": "comparison.json",
        },
        "limits": {"timeout_seconds": 180},
    }


class Rehearsal:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.fixture = build_fixture(self.root)
        self.profiles: dict[str, Path] = {}
        for variant in ("pass", "low-registration", "permute"):
            document = profile_document(self.fixture, variant)
            path = self.root / "fixture" / "profiles" / f"cpu-{variant}.json"
            write_json(path, document)
            self.profiles[variant] = path
        self.checks: list[dict[str, Any]] = []
        self.details: dict[str, Any] = {}

    def check(self, name: str, condition: bool, **details: Any) -> bool:
        entry = {"name": name, "ok": bool(condition), "details": details}
        self.checks.append(entry)
        if not condition:
            print(json.dumps({"check_failed": entry}, indent=2, sort_keys=True))
        return bool(condition)

    def case_path(self, name: str) -> Path:
        path = self.root / "cases" / name
        path.mkdir(parents=True, exist_ok=False)
        return path

    def write_case(self, name: str, variant: str = "pass", native_model: Path | None = None,
                   mode: str = "synthetic", dataset: str = "synthetic",
                   scene: str = "dev-object-001") -> dict[str, Any]:
        case = self.case_path(name)
        store = case / "claim-store"
        store.mkdir()
        spec = spec_document(self.fixture, self.profiles, variant,
                             native_model or self.fixture["model"], mode, dataset, scene)
        spec_path = case / "spec.json"
        write_json(spec_path, spec)
        return {"case": case, "store": store, "spec": spec_path, "lock": case / "lock.json",
                "out": case / "run", "spec_document": spec}

    def workflow(self, command: str, case: dict[str, Any], *extra: str,
                 out: Path | None = None, registry: Path | None = None) -> tuple[int, dict]:
        args = [command, "--spec", str(case["spec"]), "--lock", str(case["lock"]),
                "--registry", str(registry or workflow.DEFAULT_REGISTRY)]
        if command in ("plan", "run", "verify"):
            args += ["--out", str(out or case["out"]),
                     "--claim-store", str(case["store"])]
        args += list(extra)
        completed = run_tool(TOOLS / "benchmark_workflow.py", args)
        payload = parse_stdout(completed)
        (case["case"] / f"{command}-{time.monotonic_ns()}.stdout.json").write_text(
            completed.stdout, encoding="utf-8")
        (case["case"] / f"{command}-{time.monotonic_ns()}.stderr.txt").write_text(
            completed.stderr, encoding="utf-8")
        return completed.returncode, payload

    def claim_files(self, case: dict[str, Any]) -> list[Path]:
        return sorted(case["store"].glob("claim-*.json"))

    def calls(self, out: Path) -> list[str]:
        path = out / "cpu-receipts" / "adapter-calls.log"
        return path.read_text(encoding="utf-8").splitlines() if path.is_file() else []

    def run_happy(self) -> dict[str, Any]:
        case = self.write_case("happy")
        code, payload = self.workflow("freeze", case)
        self.check("happy_freeze", code == 0 and payload.get("schema") == workflow.SCHEMA_LOCK,
                   code=code, payload=payload if code else None)
        code, plan = self.workflow("plan", case)
        self.check("happy_plan", code == 0 and plan.get("decision") == "admit", code=code)
        code, result = self.workflow("run", case)
        self.check("happy_run", code == 0 and result.get("decision") == "complete",
                   code=code, payload=result if code else None)
        code, verified = self.workflow("verify", case)
        self.check("happy_verify", code == 0 and verified.get("verified") is True,
                   code=code)
        claims = self.claim_files(case)
        self.check("happy_one_claim", len(claims) == 1, claims=[str(path) for path in claims])
        out = case["out"]
        align_run = read_json(out / "cpu-receipts" / "align" / "run.json")
        dense_run = read_json(out / "cpu-receipts" / "dense" / "run.json")
        self.check("happy_cpu_align_receipts", align_run["decision"] == "complete" and
                   len(align_run["stages"][0]["commands"]) == 5)
        self.check("happy_cpu_dense_receipts", dense_run["decision"] == "complete" and
                   len(dense_run["stages"][0]["commands"]) == 3)
        gate_path = out / "dense-gate-cpu.json"
        gate = read_json(gate_path)
        workflow.verify_seal(gate, "gate_sha256", "dense_gate_tampered")
        self.check("happy_dense_gate", gate["schema"] == workflow.SCHEMA_DENSE_GATE and
                   gate["target"]["dense"] == str((out / "arms" / "cpu" / "dense").resolve()) and
                   dense_run["gate"] is not None and
                   dense_run["gate"]["gate_sha256"] == gate["gate_sha256"],
                   arms=[arm["name"] for arm in gate["arms"]])
        self.check("happy_dense_gate_consumed",
                   Path(str(gate_path) + ".consumed").is_file())
        for arm in gate["arms"]:
            report = read_json(out / "arms" / arm["name"] / "camera-report.json")
            self.check(f"happy_dense_gate_camera_{arm['name']}",
                       arm["camera"]["report_sha256"] == sha256_file(
                           Path(arm["camera"]["report"])) and
                       arm["camera"]["metrics"]["registered_images"] == 24,
                       report=report["arm"])
        self.details["happy_gate"] = {"path": str(gate_path),
                                      "sha256": sha256_file(gate_path)}
        selection = read_json(out / "cpu-receipts" / "align" /
                              "cpu_align-selection.receipt.json")
        self.check("happy_selection", selection["selected"]["images"] == 24,
                   selected=selection["selected"])
        calls = self.calls(out)
        self.details["happy_calls"] = calls
        self.check("happy_calls",
                   sum(1 for line in calls if line.startswith("align:")) == 6 and
                   sum(1 for line in calls if line.startswith("dense:")) == 4,
                   calls=calls)
        for stage in ("align", "dense"):
            publication = read_json(out / "arms" / "native" / stage /
                                    "supervisor-publication.json")
            receipt = read_json(Path(publication["receipt"]))
            report = profiles.validate_supervisor_receipt(
                receipt, mode="fixture", require_nested=True,
                expected_arguments=publication["probe_arg"])
            self.check(f"happy_supervisor_{stage}",
                       report["valid"] and report["benchmark_real_execution_enabled"] is False,
                       probe_arg=publication["probe_arg"])
        for arm in ("native", "cpu"):
            report = read_json(out / "arms" / arm / "camera-report.json")
            self.check(f"happy_camera_{arm}",
                       report["registered_images"] == 24 and
                       report["center_rms_mm"] < 1e-6 and
                       report["rotation_p90_deg"] < 1e-6,
                       metrics={key: report[key] for key in (
                           "registered_images", "center_rms_mm", "rotation_p90_deg")})
        comparison = read_json(out / "evaluation" / "comparison.json")
        self.check("happy_surface_gate", comparison["gate"]["decision"] == "pass" and
                   comparison["decision"] == "pass", gate=comparison["gate"])
        for arm in comparison["arms"]:
            self.check(f"happy_score_{arm['name']}",
                       arm["status"] == "scored" and
                       arm["surface_score"]["fscore"]["f"] == 1.0 and
                       arm["surface_score"]["accuracy"]["p90"] < 1e-6)
        self.details["happy"] = {
            "out": str(out), "result": str(out / "result.json"),
            "claim": str(claims[0]) if claims else None,
            "surface_gate": comparison["gate"]["decision"],
        }
        return {"case": case, "result": result}

    def run_restart(self, happy: dict[str, Any]) -> None:
        case = happy["case"]
        out = case["out"]
        before = len(self.calls(out))
        code, payload = self.workflow("run", case)
        self.check("restart_same_out_refused",
                   code == 2 and payload.get("code") == "already_started", code=code)
        self.check("restart_no_new_dense", len(self.calls(out)) == before)
        fresh = case["case"] / "fresh-out"
        code, payload = self.workflow("run", case, out=fresh)
        self.check("restart_fresh_out_claim_refused",
                   code == 2 and payload.get("code") == "attempt_already_claimed", code=code)
        self.check("restart_fresh_out_no_children", not (fresh / "cpu-receipts").exists())
        self.check("restart_still_one_claim", len(self.claim_files(case)) == 1)
        alt_spec = json.loads(case["spec"].read_text(encoding="utf-8"))
        alt_spec["benchmark_id"] = "dress-refreeze-alias"
        alt_spec["dataset"] = "SYNTHETIC"
        alt_spec["scene"] = "DEV-OBJECT-001"
        alt_spec_path = case["case"] / "spec-alias.json"
        write_json(alt_spec_path, alt_spec)
        alt = {"case": case["case"], "spec": alt_spec_path,
               "lock": case["case"] / "alias.lock.json",
               "store": case["store"], "out": case["case"] / "alias-out"}
        code, payload = self.workflow("freeze", alt)
        self.check("refreeze_freeze", code == 0, code=code)
        code, payload = self.workflow("run", alt)
        self.check("restart_refreeze_claim_refused",
                   code == 2 and payload.get("code") == "attempt_already_claimed", code=code)
        self.check("restart_refreeze_no_children", not (alt["out"] / "cpu-receipts").exists())
        self.details["restart"] = {"same_out": "already_started",
                                   "fresh_out": "attempt_already_claimed",
                                   "refreeze": "attempt_already_claimed"}

    def run_concurrent(self) -> None:
        case = self.write_case("concurrent")
        code, _ = self.workflow("freeze", case)
        self.check("concurrent_freeze", code == 0)
        outs = [case["case"] / "out-a", case["case"] / "out-b"]
        processes = []
        for out in outs:
            args = [sys.executable, str(TOOLS / "benchmark_workflow.py"), "run",
                    "--spec", str(case["spec"]), "--lock", str(case["lock"]),
                    "--out", str(out), "--registry", str(workflow.DEFAULT_REGISTRY),
                    "--claim-store", str(case["store"])]
            processes.append(subprocess.Popen(args, cwd=str(ROOT), text=True,
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE))
        results = []
        for process, out in zip(processes, outs):
            stdout, stderr = process.communicate(timeout=300)
            payload = json.loads(stdout.strip()) if stdout.strip() else {}
            results.append((process.returncode, payload, out, stderr))
            (case["case"] / f"concurrent-{out.name}.json").write_text(stdout, encoding="utf-8")
        completed = [item for item in results if item[0] == 0]
        refused = [item for item in results
                   if item[0] == 2 and item[1].get("code") in
                   ("attempt_already_claimed", "attempt_claim_incomplete")]
        self.check("concurrent_one_winner", len(completed) == 1 and len(refused) == 1,
                   results=[(item[0], item[1].get("code")) for item in results])
        self.check("concurrent_one_claim", len(self.claim_files(case)) == 1)
        winner_out = completed[0][2] if completed else None
        if winner_out is not None:
            self.check("concurrent_winner_dense",
                       sum(1 for line in self.calls(winner_out) if line.startswith("dense:")) == 4)
        loser_out = refused[0][2] if refused else None
        if loser_out is not None:
            self.check("concurrent_loser_no_children", not (loser_out / "cpu-receipts").exists())
        self.details["concurrent"] = {"result_codes": [item[1].get("code") for item in results],
                                      "claims": len(self.claim_files(case))}

    def run_dense_gate_negatives(self, happy: dict[str, Any]) -> None:
        case = happy["case"]
        out = case["out"]
        gate_path = out / "dense-gate-cpu.json"
        gate = read_json(gate_path)
        before_calls = self.calls(out)
        tampered = case["case"] / "tampered-dense-gate.json"
        document = json.loads(json.dumps(gate))
        document["arms"][0]["camera"]["report_sha256"] = "0" * 64
        document["gate_sha256"] = hashlib.sha256(
            workflow.canonical_json({key: value for key, value in document.items()
                                     if key != "gate_sha256"}).encode("utf-8")).hexdigest()
        write_json(tampered, document)
        commands = [
            ("tampered", tampered, case["case"] / "tampered-dense-receipts",
             "dense_gate_mismatch"),
            ("replayed", gate_path, case["case"] / "replay-dense-receipts",
             "dense_gate_replayed"),
        ]
        for name, receipt, receipt_dir, expected in commands:
            completed = subprocess.run([
                sys.executable, str(CPU_EXECUTOR), "run",
                "--profile", str(self.profiles["pass"]), "--stage", "cpu_dense",
                "--input-root", str(self.fixture["input"]),
                "--align", str(out / "arms" / "cpu" / "align"),
                "--dense", str(out / "arms" / "cpu" / "dense"),
                "--frames", str(self.fixture["frames"]),
                "--receipt-dir", str(receipt_dir),
                "--gate-receipt", str(receipt), "--timeout-seconds", "30", "--json",
            ], cwd=str(ROOT), capture_output=True, text=True, timeout=120)
            payload = parse_stdout(completed)
            self.check(f"dense_gate_{name}_refused",
                       completed.returncode == 2 and payload.get("code") == expected,
                       code=completed.returncode, payload=payload)
            self.check(f"dense_gate_{name}_no_child",
                       self.calls(out) == before_calls and
                       not list(receipt_dir.glob("*.receipt.json")) if receipt_dir.exists()
                       else self.calls(out) == before_calls)
        self.check("dense_gate_tamper_preserved_calls", self.calls(out) == before_calls)
        self.details["dense_gate_negatives"] = {
            "tampered": "dense_gate_mismatch", "replayed": "dense_gate_replayed",
            "calls_unchanged": self.calls(out) == before_calls,
        }

    def run_camera_failure(self, name: str, variant: str, native_model: Path | None) -> None:
        case = self.write_case(name, variant=variant, native_model=native_model)
        code, _ = self.workflow("freeze", case)
        self.check(f"{name}_freeze", code == 0)
        code, payload = self.workflow("run", case)
        self.check(f"{name}_refused", code == 2 and
                   payload.get("code") == "camera_admission_failed", code=code)
        out = case["out"]
        refusal = read_json(out / "refusal.json")
        self.check(f"{name}_phase", refusal["phase"] in ("camera:cpu", "camera:native"),
                   phase=refusal["phase"])
        self.check(f"{name}_no_cpu_dense", not (out / "cpu-receipts" / "dense").exists())
        self.check(f"{name}_no_native_dense_receipt",
                   not (out / "native-dense.receipt.json").exists())
        self.check(f"{name}_zero_dense_calls",
                   not any(line.startswith("dense:") for line in self.calls(out)),
                   calls=self.calls(out))
        self.check(f"{name}_claim_kept", len(self.claim_files(case)) == 1)
        self.check(f"{name}_state_refused",
                   read_json(out / "run_state.json")["status"] == "refused")
        code, verified = self.workflow("verify", case)
        self.check(f"{name}_verify_refused", code == 0 and verified.get("status") == "refused")
        self.details[name] = {"phase": refusal["phase"],
                              "failed_gates": refusal["details"].get("failed_gates"),
                              "failed_arms": refusal["details"].get("failed_arms")}

    def run_admission(self) -> None:
        denied = self.write_case("admission-denied", dataset="DTU", scene="scan_09")
        code, payload = self.workflow("freeze", denied)
        self.check("admission_denied_scene",
                   code == 2 and payload.get("code") == "non_eligible_scene", code=code)
        self.check("admission_denied_no_lock", not denied["lock"].exists())
        self.check("admission_denied_no_claim", self.claim_files(denied) == [])
        real_label = self.write_case("admission-real-label", mode="real")
        code, payload = self.workflow("freeze", real_label)
        self.check("admission_real_label_refused",
                   code == 2 and payload.get("code") == "identity_mode_mismatch", code=code)
        registry = json.loads(workflow.DEFAULT_REGISTRY.read_text(encoding="utf-8"))
        registry["datasets"]["synthetic"]["scenes"]["dev-object-001"]["kind"] = "real_measured"
        registry["datasets"]["synthetic"]["scenes"]["dev-object-001"]["source"] = {
            "provider": "synthetic-rehearsal-fixture",
            "masks_allowed_in_inference": False,
        }
        registry_path = self.root / "fixture" / "real-like-registry.json"
        write_json(registry_path, registry)
        real = self.write_case("admission-real-like", mode="real")
        write_json(real["spec"], real["spec_document"])
        code, payload = self.workflow("freeze", real, registry=registry_path)
        self.check("admission_real_like_freeze", code == 0, code=code, payload=payload if code else None)
        args = ["plan", "--spec", str(real["spec"]), "--lock", str(real["lock"]),
                "--out", str(real["out"]), "--claim-store", str(real["store"]),
                "--registry", str(registry_path)]
        completed = run_tool(TOOLS / "benchmark_workflow.py", args)
        payload = parse_stdout(completed)
        self.check("admission_real_alternate_store_refused",
                   completed.returncode == 2 and
                   payload.get("code") == "real_requires_authoritative_store",
                   code=completed.returncode)
        args = ["run", "--spec", str(real["spec"]), "--lock", str(real["lock"]),
                "--out", str(real["out"] / "authoritative-run"),
                "--claim-store", str(workflow.DEFAULT_CLAIM_STORE),
                "--registry", str(registry_path)]
        completed = run_tool(TOOLS / "benchmark_workflow.py", args)
        payload = parse_stdout(completed)
        self.check("admission_real_execution_plan_only",
                   completed.returncode == 2 and
                   payload.get("code") == "real_execution_plan_only",
                   code=completed.returncode)
        canonical = {"dataset": "synthetic", "scene": "dev-object-001"}
        key = workflow.claim_key(canonical)
        self.check("admission_real_no_claim",
                   not workflow.claim_path(workflow.DEFAULT_CLAIM_STORE, key).exists())
        self.details["admission"] = {
            "denied": "non_eligible_scene", "real_label": "identity_mode_mismatch",
            "alternate_store": "real_requires_authoritative_store",
            "real_run": "real_execution_plan_only",
        }

    def run_supervisor_negatives(self) -> None:
        base = self.root / "supervisor"
        base.mkdir(parents=True, exist_ok=True)
        probe = "--inert-output C:/inert/supervisor-proof"
        cases = {
            "happy": [],
            "assignment": ["--test-inject-assignment-failure"],
            "resume": ["--test-inject-resume-failure"],
            "fault": ["--fixture-arg", "--exit-code", "--fixture-arg", "7"],
            "timeout": ["--fixture-arg", "--sleep-ms", "--fixture-arg", "5000"],
        }
        receipts: dict[str, dict] = {}
        for name, extra in cases.items():
            directory = base / name
            directory.mkdir()
            timeout = "1" if name == "timeout" else "30"
            args = [
                str(SUPERVISOR), "--mode", "fixture", "--fixture-exe", str(FIXTURE),
                "--require-nested", "--fixture-arg", "--nested",
                "--fixture-arg", "--probe-arg", "--fixture-arg", probe,
                *extra, "--timeout-seconds", timeout,
                "--receipt", str(directory / "receipt.json"),
                "--log", str(directory / "launch.log"),
                "--fixture-evidence", str(directory / "fixture.json"),
            ]
            completed = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True,
                                       timeout=120)
            receipt = read_json(directory / "receipt.json")
            receipts[name] = receipt
            (directory / "stdout.json").write_text(completed.stdout, encoding="utf-8")
            if name == "happy":
                report = profiles.validate_supervisor_receipt(
                    receipt, mode="fixture", require_nested=True, expected_arguments=probe)
                self.check("supervisor_happy_valid", report["valid"])
            else:
                expected = {"assignment": "assignment_failure_injected",
                            "resume": "resume_failure_injected",
                            "fault": "workload_failed",
                            "timeout": "timeout"}[name]
                self.check(f"supervisor_{name}_refused",
                           receipt["decision"] == "refuse" and
                           receipt["failure_code"] == expected,
                           failure=receipt.get("failure_code"))
                try:
                    profiles.validate_supervisor_receipt(receipt, mode="fixture")
                    refused = False
                except profiles.Refusal as exc:
                    refused = exc.code == "supervisor_refused"
                self.check(f"supervisor_{name}_validator_refused", refused)
                self.check(f"supervisor_{name}_benchmark_disabled",
                           receipt["benchmark"]["real_execution_enabled"] is False)
        self.check("supervisor_assignment_seam",
                   receipts["assignment"]["test_seam"] is True)
        self.check("supervisor_resume_seam", receipts["resume"]["test_seam"] is True)
        self.check("supervisor_fault_no_seam", receipts["fault"]["test_seam"] is False)

        good = json.loads(json.dumps(receipts["happy"]))
        tamper_cases = [
            ("tamper_assignment", lambda item: item["job"].__setitem__(
                "assigned_before_resume", False), "supervisor_ownership_failed"),
            ("tamper_owned_zero", lambda item: (item["job"].__setitem__("owned_zero", False),
                                                item["job"].__setitem__(
                                                    "active_processes_after", 1)),
             "supervisor_owned_nonzero"),
            ("tamper_benchmark", lambda item: item.__setitem__(
                "benchmark", {"real_execution_enabled": True}),
             "supervisor_benchmark_enabled"),
            ("tamper_test_seam", lambda item: item.__setitem__("test_seam", True),
             "supervisor_test_seam"),
            ("tamper_exit", lambda item: item["launch"].__setitem__("exit_code", 1),
             "supervisor_launch_failed"),
            ("tamper_lease", lambda item: item["lease"].__setitem__("released", False),
             "supervisor_lease_failed"),
            ("tamper_fixture", lambda item: item["fixture"].__setitem__(
                "first_action_in_job", False), "supervisor_fixture_failed"),
            ("tamper_decide", lambda item: item.__setitem__("decision", "refuse"),
             "supervisor_refused"),
        ]
        for name, mutate, expected in tamper_cases:
            receipt = json.loads(json.dumps(good))
            mutate(receipt)
            try:
                profiles.validate_supervisor_receipt(receipt, mode="fixture")
                code = "accepted"
            except profiles.Refusal as exc:
                code = exc.code
            self.check(f"{name}_refused", code == expected, code=code)
        try:
            profiles.validate_supervisor_receipt(good, mode="monitor")
            code = "accepted"
        except profiles.Refusal as exc:
            code = exc.code
        self.check("fixture_not_live_monitor", code == "supervisor_monitor_failed", code=code)

        if RECORDED_MONITOR.is_file():
            recorded = read_json(RECORDED_MONITOR)
            profile, profile_base = profiles.load_profile(
                TOOLS / "benchmark_profiles" / "cpu-native-supervisor-v1.json")
            try:
                report = profiles.validate_supervisor_receipt(
                    recorded, profile, mode="monitor", expected_workload="reconstruct",
                    expected_timeout=120, base=profile_base)
                self.check("recorded_monitor_receipt_valid", report["valid"])
            except profiles.Refusal as exc:
                self.check("recorded_monitor_receipt_valid", False,
                           code=exc.code, reason=exc.reason)
            negative_root = Path("D:/ARCMesh/W4-supervisor-20261208/evidence")
            for name, relative in (
                    ("stale", "run-root-stale/receipt.json"),
                    ("monitor_timeout", "monitor-timeout/receipt.json"),
                    ("no_workload", "monitor-no-workload/receipt.json")):
                path = negative_root / relative
                if not path.is_file():
                    continue
                try:
                    profiles.validate_supervisor_receipt(
                        read_json(path), mode="monitor")
                    code = "accepted"
                except profiles.Refusal as exc:
                    code = exc.code
                self.check(f"recorded_{name}_refused", code == "supervisor_refused", code=code)
        else:
            self.check("recorded_monitor_receipt_valid", False, reason="recorded receipt missing")

    def run_surface(self) -> None:
        report = surface_score.surface_self_check(self.root / "surface-selftest.json")
        self.check("surface_known_physical_surfaces", report["all_checks_pass"],
                   checks=report["checks"])
        self.details["surface"] = report

    def run(self) -> dict[str, Any]:
        self.run_surface()
        happy = self.run_happy()
        self.run_restart(happy)
        self.run_dense_gate_negatives(happy)
        self.run_concurrent()
        self.run_camera_failure("camera-cpu-lowreg", "low-registration", None)
        self.run_camera_failure("camera-cpu-permute", "permute", None)
        self.run_camera_failure("camera-native-lowreg", "pass", self.fixture["model_lowreg"])
        self.run_camera_failure("camera-native-permute", "pass", self.fixture["model_shift"])
        self.run_admission()
        self.run_supervisor_negatives()
        passed = all(item["ok"] for item in self.checks)
        result = {
            "schema": SCHEMA_RESULTS,
            "decision": "pass" if passed else "fail",
            "real_execution_enabled": False,
            "gpu_workloads": 0,
            "checks": self.checks,
            "check_count": len(self.checks),
            "failed_checks": [item["name"] for item in self.checks if not item["ok"]],
            "details": self.details,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "root": str(self.root),
            "note": "Inert CPU dress rehearsal: no real capture, no GPU workload, no live "
                    "benchmark claim and no real execution.",
        }
        write_json(self.root / "rehearsal-results.json", result)
        self.write_report(result)
        self.write_sums()
        return result

    def write_report(self, result: dict[str, Any]) -> None:
        lines = [
            "# Benchmark CPU/native dress rehearsal",
            "",
            f"Decision: **{result['decision']}** ({result['check_count']} checks, "
            f"{len(result['failed_checks'])} failed)",
            "",
            "Inert end-to-end exercise of the real CPU executor, verified Windows "
            "supervisor fixture receipts, independent surface gate and workflow "
            "claim/camera/restart contracts. Real execution stayed disabled; no GPU "
            "workload, real capture, hold-out data or live claim was used.",
            "",
            "## Checks",
            "",
            "| check | result |",
            "|---|---|",
        ]
        for item in self.checks:
            lines.append(f"| {item['name']} | {'pass' if item['ok'] else 'FAIL'} |")
        lines += [
            "",
            "## Key evidence",
            "",
            f"- happy run: `{self.details.get('happy', {}).get('out')}`",
            f"- surface gate: `{self.details.get('happy', {}).get('surface_gate')}`",
            f"- claims: {self.details.get('concurrent', {}).get('claims')} in the "
            "concurrent case; one in every completed case",
            f"- supervisor negatives: {', '.join(name for name in ('assignment', 'resume', 'fault', 'timeout'))}",
            "",
        ]
        (self.root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_sums(self) -> None:
        entries = []
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS.txt":
                entries.append(f"{sha256_file(path)}  {path.relative_to(self.root).as_posix()}")
        (self.root / "SHA256SUMS.txt").write_text("\n".join(entries) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the inert end-to-end rehearsal")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    for path, what in ((SUPERVISOR, "supervisor"), (FIXTURE, "fixture")):
        if not path.is_file():
            print(json.dumps({"decision": "refuse", "code": "tool_missing",
                              "reason": f"{what} executable is missing: {path}"}))
            return 2
    try:
        result = Rehearsal(args.root).run()
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        print(json.dumps({"decision": "fail", "code": "rehearsal_error",
                          "reason": str(exc)}, indent=2))
        return 1
    print(json.dumps({"decision": result["decision"], "checks": result["check_count"],
                      "failed": result["failed_checks"],
                      "results": str(args.root.resolve() / "rehearsal-results.json")},
                     indent=2, sort_keys=True))
    return 0 if result["decision"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
