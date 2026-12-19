#!/usr/bin/env python3
"""Focused tests for the two-arm benchmark workflow.

The tests are inert: synthetic text images, a synthetic reference frame, text
meshes and a fake arm tool.  No dataset, consumed W5 file, GPU or download is
touched.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
FAKE = Path(__file__).resolve().parent / "fake_benchmark_tool.py"
LAUNCHER = TOOLS / "admitted_trial.py"
sys.path.insert(0, str(TOOLS))

import benchmark_workflow as workflow  # noqa: E402
import dataset_admission as admission  # noqa: E402


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class Fixture:
    def __init__(self, dataset: str = "synthetic", scene: str = "dev-object-001",
                 native: str = "pass", cpu: str = "pass", tool_copy: bool = False,
                 mode: str = "synthetic", registry: Path | None = None) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-benchmark-"))
        self.mode = mode
        self.registry = registry or workflow.DEFAULT_REGISTRY
        self.claim_store = self.tmp / "claim-store"
        self.claim_store.mkdir()
        self.input_dir = self.tmp / "input"
        self.images = self.input_dir / "images"
        self.images.mkdir(parents=True)
        self.frames = [f"frame-{index:03d}.png" for index in range(1, 25)]
        for index, name in enumerate(self.frames):
            write_text(self.images / name, f"synthetic frame {index + 1}\n")
        self.config = self.input_dir / "align.json"
        write_json(self.config, {"schema": "synthetic-align-config-v1", "planes": 8})
        self.eval_dir = self.tmp / "evaluation"
        self.reference = self.eval_dir / "reference-cameras.json"
        write_json(
            self.reference,
            {
                "schema": "synthetic-reference-frame-v1",
                "selected_frames": self.frames,
                "reference_focal_px": 1000.0,
                "camera_centers_mm": [[1000.0 + index, 500.0, 0.0] for index in range(24)],
                "camera_rotation_camera_to_world": [
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                    for _ in range(24)
                ],
            },
        )
        self.truth = self.eval_dir / "truth.ply"
        write_text(self.truth, "ply\nformat ascii 1.0\nend_header\n")
        if tool_copy:
            tool_dir = self.tmp / "tool"
            tool_dir.mkdir()
            self.tool = tool_dir / "fake_benchmark_tool.py"
            shutil.copyfile(FAKE, self.tool)
        else:
            self.tool = FAKE
        self.spec_path = self.tmp / "spec.json"
        self.lock = self.tmp / "benchmark.lock.json"
        self.out = self.tmp / "run"
        self.dataset = dataset
        self.scene = scene
        self.native = native
        self.cpu = cpu
        self.spec = self._spec()
        self.write_spec()

    def _arm(self, name: str, device: str, scenario: str) -> dict:
        common = [
            "{python}", "{tool.fake}", "align", "--inference", "{input}", "--config", "{config}",
            "--out", "{align}", "--arm", "{arm.name}", "--scenario", "{param.scenario}",
        ]
        return {
            "name": name,
            "device": device,
            "align_command": common,
            "camera_evaluator_command": [
                "{python}", "{tool.fake}", "camera", "--align", "{align}", "--reference",
                "{reference}", "--out", "{camera_report}", "--arm", "{arm.name}", "--scenario",
                "{param.scenario}",
            ],
            "align_receipt": "receipt.json",
            "dense_command": [
                "{python}", "{tool.fake}", "dense", "--align", "{align}", "--out", "{dense}",
                "--arm", "{arm.name}", "--scenario", "{param.scenario}", "--run", "{run}",
            ],
            "dense_artifact": "mesh.ply",
            "params": {"scenario": scenario},
        }

    def _spec(self) -> dict:
        return {
            "schema": workflow.SCHEMA_SPEC,
            "benchmark_id": "synthetic-two-arm",
            "mode": self.mode,
            "dataset": self.dataset,
            "scene": self.scene,
            "input": {"root": "input", "images": "images", "config": "align.json"},
            "evaluation": {"root": "evaluation", "reference": "reference-cameras.json",
                           "truth": "truth.ply"},
            "tools": [{"name": "fake", "path": str(self.tool)}],
            "camera_admission": {
                "expected_image_count": 24,
                "reference_focal_px": 1000.0,
                "evaluator": str(self.tool),
                "gates": {
                    "registered_images_min": 24,
                    "focal_error_pct_max": 10.0,
                    "principal_point_error_px_max": 80.0,
                    "center_rms_mm_max": 5.0,
                    "rotation_p90_deg_max": 2.0,
                },
            },
            "arms": [
                self._arm("native", "cpu", self.native),
                self._arm("cpu", "cpu", self.cpu),
            ],
            "comparison": {
                "evaluator": str(self.tool),
                "command": [
                    "{python}", "{tool.fake}", "compare", "--input", "{comparison_input}",
                    "--out", "{comparison_output}",
                ],
                "artifact": "comparison.json",
            },
            "limits": {"timeout_seconds": 60},
        }

    def write_spec(self) -> None:
        write_json(self.spec_path, self.spec)

    def freeze(self) -> dict:
        return workflow.freeze(self.spec_path, self.lock, self.registry)

    def plan(self) -> dict:
        return workflow.plan(self.spec_path, self.lock, self.out, self.registry,
                             claim_store=self.claim_store)

    def run(self, dry_run: bool = False) -> dict:
        return workflow.run(self.spec_path, self.lock, self.out, self.registry,
                            dry_run=dry_run, claim_store=self.claim_store)

    def verify(self) -> dict:
        return workflow.verify(self.spec_path, self.lock, self.out, self.registry,
                               claim_store=self.claim_store)

    def use_real_like_registry(self) -> Path:
        data = json.loads(workflow.DEFAULT_REGISTRY.read_text(encoding="utf-8"))
        scene = data["datasets"]["synthetic"]["scenes"]["dev-object-001"]
        scene["kind"] = "real_measured"
        scene["source"] = {"provider": "synthetic-test-fixture",
                           "masks_allowed_in_inference": False}
        self.registry = self.tmp / "real-like-registry.json"
        write_json(self.registry, data)
        return self.registry

    def claim_files(self) -> list[Path]:
        return sorted(self.claim_store.glob("claim-*.json"))

    def cli(self, command: str, *extra: str, registry: Path | None = None,
            claim_store: Path | None = None, out: Path | None = None) -> tuple[int, dict]:
        args = [command, "--spec", str(self.spec_path), "--lock", str(self.lock),
                "--registry", str(registry or self.registry)]
        if command in ("plan", "run", "verify"):
            args += ["--out", str(out or self.out)]
            args += ["--claim-store", str(claim_store or self.claim_store)]
        args += list(extra)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = workflow.main(args)
        text = buffer.getvalue().strip()
        payload = json.loads(text) if text else {}
        return code, payload

    def read_json(self, relative: str) -> dict:
        return json.loads((self.out / relative).read_text(encoding="utf-8"))

    def dense_calls(self) -> list[str]:
        path = self.out / "dense-calls.log"
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def cleanup(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


class WorkflowTests(unittest.TestCase):
    def make(self, **kwargs) -> Fixture:
        fixture = Fixture(**kwargs)
        self.addCleanup(fixture.cleanup)
        return fixture

    def assert_refusal(self, fixture: Fixture, code: str) -> workflow.Refusal:
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, code)
        self.assertFalse(fixture.lock.exists(), "a refused freeze must not write a lock")
        return caught.exception

    def test_successful_two_arm_workflow_and_verify(self):
        fixture = self.make()
        fixture.freeze()
        code, plan = fixture.cli("plan")
        self.assertEqual(code, 0)
        self.assertEqual(plan["decision"], "admit")
        self.assertFalse((fixture.out / "arms").exists(), "plan must not run a stage")
        self.assertFalse((fixture.out / "logs").exists(), "plan must not run a stage")
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["decision"], "complete")
        self.assertTrue((fixture.out / "arms" / "native" / "align" / "receipt.json").is_file())
        self.assertTrue((fixture.out / "arms" / "cpu" / "align" / "receipt.json").is_file())
        self.assertTrue((fixture.out / "arms" / "native" / "dense" / "mesh.ply").is_file())
        self.assertTrue((fixture.out / "arms" / "cpu" / "dense" / "mesh.ply").is_file())
        self.assertTrue((fixture.out / "evaluation" / "comparison.json").is_file())
        self.assertEqual(fixture.read_json("run_state.json")["status"], "completed")
        self.assertEqual(fixture.dense_calls(), ["native", "cpu"])
        claims = fixture.claim_files()
        self.assertEqual(len(claims), 1, "a successful run must have exactly one attempt claim")
        claim = json.loads(claims[0].read_text(encoding="utf-8"))
        self.assertEqual(claim["canonical"], {"dataset": "synthetic", "scene": "dev-object-001"})
        self.assertEqual(claim["status"], "claimed")
        self.assertEqual(result["attempt"]["file_sha256"],
                         hashlib.sha256(claims[0].read_bytes()).hexdigest())
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertTrue(verified["verified"])
        self.assertEqual(verified["status"], "completed")
        for arm in ("native", "cpu"):
            self.assertEqual(fixture.read_json("result.json")["arms"][arm]["camera"]["arm"], arm)

    def test_denied_scene_alias_refused_before_any_stage(self):
        fixture = self.make(dataset="DTU", scene="scan_09")
        exception = self.assert_refusal(fixture, "non_eligible_scene")
        self.assertEqual(exception.details["canonical"]["scene"], "9")
        self.assertFalse(fixture.out.exists(), "freeze must not create a run root")
        self.assertEqual(fixture.claim_files(), [], "a denied scene must not claim an attempt")

    def test_unknown_scene_refused(self):
        fixture = self.make(scene="not-a-scene")
        self.assert_refusal(fixture, "unknown_scene")
        self.assertEqual(fixture.claim_files(), [])

    def test_invalid_camera_blocks_dense(self):
        fixture = self.make(cpu="low-registration")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "camera_admission_failed")
        refusal = fixture.read_json("refusal.json")
        self.assertEqual(refusal["phase"], "camera:cpu")
        self.assertIn("registered_images", refusal["details"]["failed_gates"])
        self.assertEqual(refusal["details"]["metrics"]["registered_images"], 5)
        self.assertTrue((fixture.out / "arms" / "native" / "align").exists())
        self.assertTrue((fixture.out / "arms" / "cpu" / "align").exists())
        self.assertTrue((fixture.out / "arms" / "native" / "camera-report.json").is_file())
        self.assertTrue((fixture.out / "arms" / "cpu" / "camera-report.json").is_file())
        self.assertEqual(set(refusal["details"]["camera_results"]), {"native", "cpu"})
        self.assertTrue(refusal["details"]["camera_results"]["native"]["ok"])
        self.assertFalse(refusal["details"]["camera_results"]["cpu"]["ok"])
        self.assertFalse((fixture.out / "arms" / "native" / "dense").exists())
        self.assertFalse((fixture.out / "arms" / "cpu" / "dense").exists())
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(fixture.read_json("run_state.json")["status"], "refused")
        self.assertEqual(len(fixture.claim_files()), 1, "a camera refusal keeps the attempt claim")
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertEqual(verified["status"], "refused")

    def test_both_camera_gates_fail_without_dense(self):
        fixture = self.make(native="low-registration", cpu="high-center")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "camera_admission_failed")
        refusal = fixture.read_json("refusal.json")
        self.assertEqual(set(refusal["details"]["failed_arms"]), {"native", "cpu"})
        self.assertEqual(set(refusal["details"]["camera_results"]), {"native", "cpu"})
        self.assertFalse(refusal["details"]["camera_results"]["native"]["ok"])
        self.assertFalse(refusal["details"]["camera_results"]["cpu"]["ok"])
        self.assertFalse((fixture.out / "arms" / "native" / "dense").exists())
        self.assertFalse((fixture.out / "arms" / "cpu" / "dense").exists())
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(len(fixture.claim_files()), 1)

    def test_invalid_frame_blocks_dense(self):
        fixture = self.make(cpu="wrong-frame")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "camera_frame_mismatch")
        self.assertFalse((fixture.out / "arms" / "cpu" / "dense").exists())
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(len(fixture.claim_files()), 1)

    def test_high_center_fails_the_same_gate_as_the_drum_receipt(self):
        fixture = self.make(cpu="high-center")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "camera_admission_failed")
        refusal = fixture.read_json("refusal.json")
        self.assertIn("center_rms_mm", refusal["details"]["failed_gates"])
        self.assertGreater(refusal["details"]["metrics"]["center_rms_mm"], 5.0)
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(len(fixture.claim_files()), 1)

    def test_camera_evaluator_failure_is_persisted(self):
        fixture = self.make(cpu="explode")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 1, payload)
        self.assertEqual(payload["code"], "stage_failed")
        failure = fixture.read_json("failure.json")
        self.assertEqual(failure["phase"], "camera:cpu")
        self.assertEqual(failure["code"], "stage_failed")
        self.assertEqual(fixture.read_json("run_state.json")["status"], "failed")
        self.assertFalse((fixture.out / "arms" / "cpu" / "dense").exists())
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(len(fixture.claim_files()), 1,
                         "a failed launch keeps the attempt claim")
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "already_started")

    def test_plan_tamper_after_plan_refused(self):
        fixture = self.make()
        fixture.freeze()
        code, plan = fixture.cli("plan")
        self.assertEqual(code, 0, plan)
        plan["commands"]["arms"]["native"]["align"].append("tampered")
        write_json(fixture.out / "plan.json", plan)
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "plan_tampered")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_input_mutation_after_freeze_refused_before_align(self):
        fixture = self.make()
        fixture.freeze()
        write_text(fixture.images / "frame-001.png", "mutated after freeze\n")
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "frozen_input_changed")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.read_json("refusal.json")["code"], "frozen_input_changed")
        self.assertEqual(fixture.claim_files(), [], "a preflight refusal must not claim")

    def test_spec_mutation_after_freeze_refused(self):
        fixture = self.make()
        fixture.freeze()
        fixture.spec["camera_admission"]["gates"]["center_rms_mm_max"] = 50.0
        fixture.write_spec()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "frozen_spec_changed")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_registry_mutation_after_freeze_refused(self):
        fixture = self.make()
        fixture.freeze()
        registry = json.loads(workflow.DEFAULT_REGISTRY.read_text(encoding="utf-8"))
        registry["datasets"]["synthetic"]["scenes"]["dev-object-001"]["status"] = "consumed"
        changed = fixture.tmp / "changed-registry.json"
        write_json(changed, registry)
        code, payload = fixture.cli("run", registry=changed)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "registry_changed")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_tool_mutation_after_freeze_refused(self):
        fixture = self.make(tool_copy=True)
        fixture.freeze()
        with fixture.tool.open("a", encoding="utf-8") as stream:
            stream.write("\n# mutated after freeze\n")
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "frozen_tool_changed")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_replay_refused_and_dense_not_rerun(self):
        fixture = self.make()
        fixture.freeze()
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        first_calls = fixture.dense_calls()
        self.assertEqual(first_calls, ["native", "cpu"])
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "already_started")
        self.assertEqual(fixture.dense_calls(), first_calls, "replay must not launch dense")
        self.assertEqual(fixture.read_json("run_state.json")["status"], "completed")
        self.assertEqual(len(fixture.claim_files()), 1)

    def test_dry_run_writes_only_the_plan_then_real_run_succeeds(self):
        fixture = self.make()
        fixture.freeze()
        code, dry = fixture.cli("run", "--dry-run")
        self.assertEqual(code, 0, dry)
        self.assertEqual(dry["decision"], "dry_run")
        self.assertTrue((fixture.out / "dry-run.json").is_file())
        self.assertFalse((fixture.out / "arms").exists())
        self.assertFalse((fixture.out / "run_state.json").exists())
        self.assertEqual(fixture.claim_files(), [], "a dry run must not claim")
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["decision"], "complete")
        self.assertEqual(len(fixture.claim_files()), 1)

    def test_split_violation_refused(self):
        fixture = self.make()
        nested = fixture.input_dir / "evaluation"
        shutil.copytree(fixture.eval_dir, nested)
        fixture.eval_dir = nested
        fixture.reference = nested / "reference-cameras.json"
        fixture.truth = nested / "truth.ply"
        fixture.spec["evaluation"] = {"root": "input/evaluation",
                                      "reference": "reference-cameras.json", "truth": "truth.ply"}
        fixture.write_spec()
        self.assert_refusal(fixture, "split_violation")
        self.assertEqual(fixture.claim_files(), [])

    def test_evaluation_path_in_align_command_refused(self):
        fixture = self.make()
        fixture.spec["arms"][0]["align_command"].append(str(fixture.reference))
        fixture.write_spec()
        self.assert_refusal(fixture, "evaluator_path_in_inference_command")
        self.assertEqual(fixture.claim_files(), [])

    def test_admission_record_tamper_refused_on_verify(self):
        fixture = self.make()
        fixture.freeze()
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        record = fixture.read_json("admission.json")
        record["record_sha256"] = "0" * 64
        write_json(fixture.out / "admission.json", record)
        code, payload = fixture.cli("verify")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "admission_tampered")

    def test_dense_artifact_tamper_refused_on_verify(self):
        fixture = self.make()
        fixture.freeze()
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        write_text(fixture.out / "arms" / "cpu" / "dense" / "mesh.ply", "mutated mesh\n")
        code, payload = fixture.cli("verify")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "artifact_changed")


    def test_dense_gate_receipt_binds_both_arms(self):
        fixture = self.make()
        for arm in fixture.spec["arms"]:
            if arm["name"] == "cpu":
                arm["dense_gate_receipt"] = "dense-gate-cpu.json"
        fixture.write_spec()
        fixture.freeze()
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        gate = fixture.read_json("dense-gate-cpu.json")
        workflow.verify_seal(gate, "gate_sha256", "dense_gate_tampered")
        self.assertEqual(gate["schema"], workflow.SCHEMA_DENSE_GATE)
        self.assertEqual(gate["decision"], "pass")
        self.assertEqual([arm["name"] for arm in gate["arms"]], ["native", "cpu"])
        self.assertEqual(gate["target"]["arm"], "cpu")
        self.assertEqual(gate["target"]["dense"],
                         str((fixture.out / "arms" / "cpu" / "dense").resolve()))
        for arm in gate["arms"]:
            report_path = Path(arm["camera"]["report"])
            self.assertEqual(arm["camera"]["report_sha256"],
                             hashlib.sha256(report_path.read_bytes()).hexdigest())
        self.assertTrue(result["arms"]["cpu"]["dense_gate"]["path"].endswith(
            "dense-gate-cpu.json"))
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertTrue(verified["verified"])

    def test_surface_gate_refusal_preserves_dense_and_claim(self):
        fixture = self.make()
        fixture.spec["comparison"]["command"].extend(["--scenario", "gate-refuse"])
        fixture.write_spec()
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "surface_gate_failed")
        refusal = fixture.read_json("refusal.json")
        self.assertEqual(refusal["phase"], "compare")
        self.assertIn("native_recall_below_min", refusal["details"]["reasons"])
        for arm in ("native", "cpu"):
            self.assertTrue((fixture.out / "arms" / arm / "dense" / "mesh.ply").is_file())
        self.assertEqual(fixture.dense_calls(), ["native", "cpu"])
        self.assertEqual(len(fixture.claim_files()), 1)
        self.assertFalse((fixture.out / "result.json").exists())
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertEqual(verified["status"], "refused")

    def test_concurrent_claims_one_winner(self):
        store = Path(tempfile.mkdtemp(prefix="arcmesh-claim-race-"))
        self.addCleanup(lambda: shutil.rmtree(store, ignore_errors=True))
        canonical = {"dataset": "synthetic", "scene": "dev-object-001"}
        plan_doc = {"benchmark_id": "race", "spec_sha256": "a" * 64,
                    "lock_sha256": "b" * 64, "admission_record_sha256": "c" * 64}

        def attempt(index: int):
            try:
                record, path = workflow.claim_attempt(
                    store, canonical, plan_doc, store / f"out-{index}", "synthetic")
                return "ok", record, path
            except workflow.Refusal as exc:
                return "refused", exc.code, None

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(attempt, (0, 1)))
        winners = [item for item in results if item[0] == "ok"]
        losers = [item for item in results if item[0] == "refused"]
        self.assertEqual(len(winners), 1, results)
        self.assertEqual(len(losers), 1, results)
        self.assertIn(losers[0][1], {"attempt_already_claimed", "attempt_claim_incomplete"})
        claims = list(store.glob("claim-*.json"))
        self.assertEqual(len(claims), 1)
        record = json.loads(claims[0].read_text(encoding="utf-8"))
        self.assertEqual(record["canonical"], canonical)
        self.assertEqual(record["status"], "claimed")

    def test_alternate_out_and_refreeze_refused_by_claim(self):
        fixture = self.make()
        fixture.freeze()
        code, result = fixture.cli("run")
        self.assertEqual(code, 0, result)
        self.assertEqual(len(fixture.claim_files()), 1)
        first_out = str(fixture.out.resolve())
        alt_spec = copy.deepcopy(fixture.spec)
        alt_spec["benchmark_id"] = "synthetic-alias"
        alt_spec["dataset"] = "SYNTHETIC"
        alt_spec["scene"] = "DEV-OBJECT-001"
        alt_spec_path = fixture.tmp / "spec-alias.json"
        write_json(alt_spec_path, alt_spec)
        alt_lock = fixture.tmp / "alias.lock.json"
        workflow.freeze(alt_spec_path, alt_lock, workflow.DEFAULT_REGISTRY)
        alt_out = fixture.tmp / "run-alias"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = workflow.main([
                "run", "--spec", str(alt_spec_path), "--lock", str(alt_lock),
                "--out", str(alt_out), "--registry", str(workflow.DEFAULT_REGISTRY),
                "--claim-store", str(fixture.claim_store),
            ])
        payload = json.loads(buffer.getvalue().strip())
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "attempt_already_claimed")
        self.assertFalse((alt_out / "arms").exists())
        claim = json.loads(fixture.claim_files()[0].read_text(encoding="utf-8"))
        self.assertEqual(claim["out"], first_out)

    def test_interruption_keeps_claim_across_out(self):
        fixture = self.make(cpu="explode")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 1, payload)
        self.assertEqual(len(fixture.claim_files()), 1)
        self.assertTrue((fixture.out / "arms" / "native" / "align").exists())
        self.assertTrue((fixture.out / "failure.json").is_file())
        new_out = fixture.tmp / "run-after-failure"
        with self.assertRaises(workflow.Refusal) as caught:
            workflow.run(fixture.spec_path, fixture.lock, new_out, workflow.DEFAULT_REGISTRY,
                         claim_store=fixture.claim_store)
        self.assertEqual(caught.exception.code, "attempt_already_claimed")
        self.assertFalse((new_out / "arms").exists())
        self.assertEqual(len(fixture.claim_files()), 1)
        self.assertEqual(fixture.read_json("run_state.json")["status"], "failed")
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertEqual(verified["status"], "failed")

    def test_missing_supervisor_gpu_refused_before_claim(self):
        fixture = self.make()
        fixture.spec["arms"][0]["device"] = "gpu"
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "gpu_requires_monitored_supervisor")
        self.assertFalse(fixture.lock.exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_claim_store_unavailable_refused_before_plan(self):
        fixture = self.make()
        fixture.freeze()
        missing = fixture.tmp / "missing-claim-store"
        code, payload = fixture.cli("run", claim_store=missing)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "claim_store_unavailable")
        self.assertFalse((fixture.out / "plan.json").exists())
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_real_mode_requires_independent_camera_evaluator(self):
        fixture = self.make(mode="real")
        fixture.use_real_like_registry()
        fixture.spec["camera_admission"].pop("evaluator", None)
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "real_camera_evaluator_required")
        self.assertFalse(fixture.lock.exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_real_mode_requires_camera_command_per_arm(self):
        fixture = self.make(mode="real")
        fixture.use_real_like_registry()
        fixture.spec["arms"][0].pop("camera_evaluator_command", None)
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "real_camera_evaluator_required")
        self.assertEqual(fixture.claim_files(), [])

    def test_real_mode_rejects_unfrozen_camera_evaluator(self):
        fixture = self.make(mode="real")
        fixture.use_real_like_registry()
        other = fixture.tmp / "other_fake_tool.py"
        shutil.copyfile(FAKE, other)
        fixture.spec["tools"].append({"name": "other", "path": str(other)})
        command = list(fixture.spec["arms"][0]["camera_evaluator_command"])
        fixture.spec["arms"][0]["camera_evaluator_command"] = [
            "{tool.other}" if item == "{tool.fake}" else item for item in command
        ]
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "camera_evaluator_not_frozen")
        self.assertEqual(fixture.claim_files(), [])

    def test_real_mode_plan_only_and_authoritative_store(self):
        fixture = self.make(mode="real")
        fixture.use_real_like_registry()
        fixture.freeze()
        alt_out = fixture.tmp / "run-alt-store"
        code, payload = fixture.cli("plan", claim_store=fixture.claim_store, out=alt_out)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "real_requires_authoritative_store")
        code, plan = fixture.cli("plan", claim_store=workflow.DEFAULT_CLAIM_STORE)
        self.assertEqual(code, 0, plan)
        self.assertEqual(plan["decision"], "admit")
        key = workflow.claim_key(plan["canonical"])
        self.assertFalse(workflow.claim_path(workflow.DEFAULT_CLAIM_STORE, key).exists(),
                         "plan-only real execution must not claim")
        code, payload = fixture.cli("run", claim_store=workflow.DEFAULT_CLAIM_STORE)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "real_execution_plan_only")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertFalse(workflow.claim_path(workflow.DEFAULT_CLAIM_STORE, key).exists())

    def test_identity_mode_mismatch_real_label_on_synthetic(self):
        fixture = self.make(mode="real")
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "identity_mode_mismatch")
        self.assertFalse(fixture.lock.exists())
        self.assertEqual(fixture.claim_files(), [])
        probe_out = fixture.tmp / "probe-run"
        probe_store = fixture.tmp / "probe-store"
        probe_store.mkdir()
        code, payload = fixture.cli("run", out=probe_out, claim_store=probe_store)
        self.assertEqual(code, 2, payload)
        self.assertIn(payload["code"], {"lock_unavailable", "identity_mode_mismatch"})
        self.assertFalse((probe_out / "arms").exists())
        self.assertEqual(list(probe_store.glob("claim-*.json")), [])

    def test_real_like_run_alternate_store_refused(self):
        fixture = self.make(mode="real")
        fixture.use_real_like_registry()
        fixture.freeze()
        code, payload = fixture.cli("run", claim_store=fixture.claim_store)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "real_requires_authoritative_store")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_gpu_argv_with_cpu_device_refused(self):
        fixture = self.make()
        fixture.spec["arms"][0]["align_command"].extend(["--device", "gpu"])
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "gpu_argv_refused")
        self.assertFalse(fixture.lock.exists())
        self.assertEqual(fixture.claim_files(), [])

    def test_templated_gpu_argv_refused(self):
        fixture = self.make()
        fixture.spec["arms"][0]["params"]["device"] = "gpu"
        fixture.spec["arms"][0]["align_command"].extend(["--device", "{param.device}"])
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "gpu_argv_refused")
        self.assertEqual(fixture.claim_files(), [])

    def test_gpu_flag_refused(self):
        fixture = self.make()
        fixture.spec["arms"][0]["dense_command"].append("--use-gpu")
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "gpu_argv_refused")
        self.assertEqual(fixture.claim_files(), [])

    def test_gpu_named_executable_refused(self):
        fixture = self.make()
        fixture.spec["arms"][0]["align_command"][0] = "gpu-arm.exe"
        fixture.write_spec()
        with self.assertRaises(workflow.Refusal) as caught:
            fixture.freeze()
        self.assertEqual(caught.exception.code, "gpu_argv_refused")
        self.assertEqual(fixture.claim_files(), [])

    def test_claim_store_link_refused_before_resolution(self):
        fixture = self.make()
        fixture.freeze()
        target = fixture.tmp / "link-target"
        target.mkdir()
        link = fixture.tmp / "linked-claim-store"
        created = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                                 capture_output=True, text=True)
        if created.returncode != 0:
            self.skipTest(f"cannot create a junction: {created.stdout} {created.stderr}")
        with self.assertRaises(workflow.Refusal) as caught:
            workflow.check_claim_store(link)
        self.assertEqual(caught.exception.code, "claim_store_linked")
        code, payload = fixture.cli("run", claim_store=link)
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "claim_store_linked")
        self.assertFalse((fixture.out / "arms").exists())
        self.assertEqual(list(target.glob("claim-*.json")), [])

    def test_mutation_before_dense_blocks(self):
        fixture = self.make(cpu="mutate-align")
        fixture.freeze()
        code, payload = fixture.cli("run")
        self.assertEqual(code, 2, payload)
        self.assertEqual(payload["code"], "align_changed_after_camera")
        refusal = fixture.read_json("refusal.json")
        self.assertEqual(refusal["phase"], "camera_pre_dense")
        self.assertFalse((fixture.out / "arms" / "native" / "dense").exists())
        self.assertFalse((fixture.out / "arms" / "cpu" / "dense").exists())
        self.assertEqual(fixture.dense_calls(), [])
        self.assertEqual(len(fixture.claim_files()), 1)
        self.assertTrue((fixture.out / "arms" / "cpu" / "align" /
                         "post-camera-mutation.txt").is_file())
        code, verified = fixture.cli("verify")
        self.assertEqual(code, 0, verified)
        self.assertEqual(verified["status"], "refused")

    def test_admission_launcher_refuses_before_child_side_effect(self):
        fixture = self.make()
        registry = admission.load_registry(admission.DEFAULT_REGISTRY)
        result = admission.check(
            {"dataset": "synthetic", "scene": "dev-object-001", "path": "", "requested_bytes": 0},
            registry,
            registry_path=str(admission.DEFAULT_REGISTRY),
        )
        self.assertEqual(result["decision"], "admit")
        record_path = fixture.tmp / "admission.json"
        admission.write_record(result, record_path)
        sentinel = fixture.tmp / "child-ran.txt"
        command = [
            sys.executable, str(LAUNCHER), "--admission", str(record_path),
            "--registry", str(admission.DEFAULT_REGISTRY),
            "--dataset", "dtu", "--scene", "9", "--kind", "download",
            "--", sys.executable, "-c",
            f"from pathlib import Path; Path(r'{sentinel}').write_text('ran')",
        ]
        completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 2, completed.stdout + completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["code"], "admission_scope_mismatch")
        self.assertFalse(sentinel.exists(), "a refused launcher must not spawn the child")

    def test_admission_launcher_spawns_after_verified_record(self):
        fixture = self.make()
        registry = admission.load_registry(admission.DEFAULT_REGISTRY)
        result = admission.check(
            {"dataset": "synthetic", "scene": "dev-object-001", "path": "", "requested_bytes": 0},
            registry,
            registry_path=str(admission.DEFAULT_REGISTRY),
        )
        record_path = fixture.tmp / "admission.json"
        admission.write_record(result, record_path)
        sentinel = fixture.tmp / "child-ran.txt"
        command = [
            sys.executable, str(LAUNCHER), "--admission", str(record_path),
            "--registry", str(admission.DEFAULT_REGISTRY),
            "--dataset", "synthetic", "--scene", "dev-object-001", "--kind", "download",
            "--", sys.executable, "-c",
            f"from pathlib import Path; Path(r'{sentinel}').write_text('ran')",
        ]
        completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertTrue(sentinel.is_file())
        receipt = json.loads(completed.stdout)
        self.assertEqual(receipt["decision"], "admit")
        self.assertEqual(receipt["canonical"]["scene"], "dev-object-001")


if __name__ == "__main__":
    unittest.main(verbosity=2)
