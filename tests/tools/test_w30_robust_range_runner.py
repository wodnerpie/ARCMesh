import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import w30_robust_range_runner as runner  # noqa: E402


def _control(tmp_path: Path, kind: str = "synthetic_closed_path_control",
             frames: int = 2) -> dict:
    input_root = tmp_path / "input"
    input_root.mkdir()
    names = [f"view-{index + 1:03d}.png" for index in range(frames)]
    (input_root / "frames.json").write_text(json.dumps(names), encoding="utf-8")
    (input_root / "images").mkdir()
    for name in names:
        (input_root / "images" / name).write_bytes(b"x")
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "reference-cameras.json").write_text(
        json.dumps({
            "selected_frames": names,
            "reference_focal_px": 480.0,
            "reference_principal_point_px": [255.5, 255.5],
            "camera_centers_mm": [[0.0, 0.0, 0.0] for _ in names],
            "camera_rotation_camera_to_world": [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                for _ in names
            ],
            "units": "millimetres",
        }), encoding="utf-8")
    return {
        "path": tmp_path / "control.json",
        "root": tmp_path,
        "document": {"kind": kind, "expected": "positive"},
        "expected": "positive",
        "input_root": input_root,
        "images": input_root / "images",
        "frames_path": input_root / "frames.json",
        "frames": names,
        "reference": evaluation / "reference-cameras.json",
        "truth": None,
        "input_tree_sha256": "x",
        "control_sha256": "y",
        "control_file_sha256": "z",
    }


def _range_document(frames: int, weak: bool = False,
                    global_min: float = 6.0, global_max: float = 8.0,
                    samples: int = 100, used: int = 95,
                    source: str = "view-global") -> dict:
    return {
        "policy": "robust-v1",
        "consensus": {
            "weak": weak,
            "views_with_samples": frames,
            "admitted_views": frames,
            "global": [global_min, global_max],
        },
        "views": [
            {
                "view": index + 1,
                "samples": samples,
                "used": used,
                "summary": {"q50": 7.0},
                "range": [global_min, global_max],
                "source": source,
            }
            for index in range(frames)
        ],
    }


def test_dense_argv_is_the_frozen_candidate_command(tmp_path):
    control = _control(tmp_path, frames=2)
    argv = runner.native_dense_argv(tmp_path, control)
    assert "--scale" in argv and argv[argv.index("--scale") + 1] == "auto"
    assert "--depth-range" in argv
    assert argv[argv.index("--depth-range") + 1] == "robust"
    assert "--extract-component-support" in argv
    assert argv[argv.index("--consistency") + 1] == "3"


def test_range_gate_accepts_strong_consensus(tmp_path):
    control = _control(tmp_path)
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "depth-range.json").write_text(
        json.dumps(_range_document(2)), encoding="utf-8")
    gate = runner.range_gate(control, dense)
    assert gate["pass"], gate["failures"]
    assert gate["overall_coverage"] == pytest.approx(0.95)


def test_range_gate_refuses_weak_or_missing_views(tmp_path):
    control = _control(tmp_path)
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "depth-range.json").write_text(
        json.dumps(_range_document(2, weak=True)), encoding="utf-8")
    gate = runner.range_gate(control, dense)
    assert not gate["pass"]
    assert "weak_consensus" in gate["failures"]

    (dense / "depth-range.json").write_text(
        json.dumps(_range_document(3)), encoding="utf-8")
    gate = runner.range_gate(control, dense)
    assert not gate["pass"]
    assert "view_range_count_mismatch" in gate["failures"]


def test_range_gate_refuses_far_tail_and_over_pruning(tmp_path):
    control = _control(tmp_path)
    control["document"]["range_expectation"] = {
        "truth_depth_extent": {
            "samples": 100, "min": 6.0, "max": 8.0, "q02": 6.2,
            "q50": 7.0, "q98": 7.8,
        }
    }
    dense = tmp_path / "dense"
    dense.mkdir()
    (dense / "depth-range.json").write_text(
        json.dumps(_range_document(2, global_min=6.0, global_max=3000.0)),
        encoding="utf-8")
    gate = runner.range_gate(control, dense)
    assert not gate["pass"]
    assert "range_too_wide_far" in gate["failures"]

    (dense / "depth-range.json").write_text(
        json.dumps(_range_document(2, global_min=6.0, global_max=7.6)),
        encoding="utf-8")
    assert runner.range_gate(control, dense)["pass"]


def test_range_gate_requires_depth_range_json(tmp_path):
    control = _control(tmp_path)
    dense = tmp_path / "dense"
    dense.mkdir()
    gate = runner.range_gate(control, dense)
    assert not gate["pass"]
    assert gate["failures"] == ["depth_range_missing"]


def test_surface_gate_is_a_floor_not_a_threshold_sweep(tmp_path):
    control = _control(tmp_path)
    topo = {"vertices": 100, "faces": 200, "repeated_index_triangles": 0}
    score = {"f5": 0.98, "recall": 0.995, "accuracy_p90_mm": 2.0}
    assert runner.surface_gate(control, score, topo)["pass"]
    score["f5"] = 0.90
    gate = runner.surface_gate(control, score, topo)
    assert not gate["pass"]
    assert "f5_below_floor" in gate["failures"]
