#!/usr/bin/env python3
"""Unit tests for tools/photos_workflow_acceptance.py --only split.

The capture renderer and the `arcmesh photos` invocation are faked: the
fake positive run writes a complete published run/ tree whose hashes are
bound into its report, and the fake negative run refuses at the envelope.
This proves --only positive / --only negative / default-all execute exactly
the intended subcase(s) with the original checks (no native workload).

Run:  python tests/tool/photos_acceptance_tests.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "photos_workflow_acceptance", REPO / "tools" / "photos_workflow_acceptance.py")
pw = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = pw
_spec.loader.exec_module(pw)

CALLS = []


def fake_render(out_dir, seed, views, elevations, **kw):
    CALLS.append(("render", seed, views))
    os.makedirs(out_dir, exist_ok=True)
    for i in range(views):
        Path(out_dir, f"img{i:03d}.png").write_bytes(b"fake-png")
    return out_dir


def fake_run_photos(exe, images, out):
    CALLS.append(("run_photos", images))
    proc = types.SimpleNamespace(stderr="")
    positive = "photos-positive-" in images
    if not positive:
        report = {"ok": False, "failed_stage": "capture-envelope",
                  "reason": "outside envelope",
                  "capture_envelope": {"covering_radius_deg": 67.19}}
        return 1, report, proc
    run = Path(out) / "run"
    run.mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps(
        {"run": {"directory": str(run)}}), encoding="utf-8")
    (run / "run-provenance.json").write_text(json.dumps(
        {"run": str(run)}), encoding="utf-8")
    (run / "extract-debris.json").write_text(json.dumps(
        {"policy": {"keep_largest_only": False}}), encoding="utf-8")
    (run / "audit.json").write_text(json.dumps(
        {"components": 1, "largest_component_face_fraction": 0.99,
         "triangles": 2000}), encoding="utf-8")
    (run / "export.json").write_text(json.dumps(
        {"policy": "preserve", "inferred_faces": 0}), encoding="utf-8")
    (run / "mesh.ply").write_bytes(b"ply")
    (run / "model.glb").write_bytes(b"glb")
    manifest_file = Path(out) / "photometric-source.json"
    manifest_file.write_text("{}", encoding="utf-8")
    artifacts = {name: {"sha256": pw.sha256_file(str(run / name))}
                 for name in ("mesh.ply", "model.glb", "export.json",
                              "audit.json", "extract-debris.json")}
    report = {
        "ok": True,
        "align": {"registered": 48},
        "capture_envelope": {"passed": True,
                             "nearest_neighbor_max_deg": 22.5,
                             "covering_radius_deg": 20.0},
        "reconstruct": {"depth_range": "cloud-v1", "debris_cleanup": "debris-v1",
                        "keep_largest_component": False,
                        "export_policy": "preserve", "refine_occ": True,
                        "extract_min_weight": 0.1, "voxel_scale": 1.75},
        "policy": "photos-v6", "publication_policy": "surface-quality-v1",
        "feature_contrast": True, "feature_contrast_applied": True,
        "feature_contrast_threshold": 99999, "rank_reproj": True,
        "subject_mode": "off", "subject_handoff_used": False,
        "two_view_min_inliers": 12, "pnp_min_inliers": 8,
        "photometric_normalization": {"enabled": True, "applied": True,
                                      "source_manifest": str(manifest_file)},
        "surface_quality": {"passed": True},
        "artifacts": artifacts,
    }
    return 0, report, proc


class TestOnlySplit(unittest.TestCase):
    def run_main(self, extra):
        CALLS.clear()
        work = tempfile.mkdtemp(prefix="photos-acceptance-unit-")
        argv = ["photos_workflow_acceptance.py", "--exe", "fake-arcmesh.exe",
                "--work", work, *extra]
        out = io.StringIO()
        orig_render, orig_run = pw.render_sphere, pw.run_photos
        pw.render_sphere, pw.run_photos = fake_render, fake_run_photos
        old_argv = sys.argv
        try:
            sys.argv = argv
            with contextlib.redirect_stdout(out):
                rc = pw.main()
        finally:
            pw.render_sphere, pw.run_photos = orig_render, orig_run
            sys.argv = old_argv
        return rc, out.getvalue()

    def test_positive_only(self):
        rc, text = self.run_main(["--only", "positive"])
        self.assertEqual(rc, 0, text)
        self.assertIn(("render", 8801, 48), CALLS)
        self.assertNotIn(("render", 8802, 24), CALLS)
        self.assertIn("positive command exits 0", text)
        self.assertNotIn("negative command refuses", text)
        self.assertTrue(text.rstrip().endswith("photos acceptance: 0 failure(s)"))

    def test_negative_only(self):
        rc, text = self.run_main(["--only", "negative"])
        self.assertEqual(rc, 0, text)
        self.assertIn(("render", 8802, 24), CALLS)
        self.assertNotIn(("render", 8801, 48), CALLS)
        self.assertIn("negative command refuses", text)
        self.assertNotIn("positive command exits 0", text)

    def test_default_all_runs_both_in_order(self):
        rc, text = self.run_main([])
        self.assertEqual(rc, 0, text)
        renders = [c for c in CALLS if c[0] == "render"]
        self.assertEqual(renders, [("render", 8801, 48), ("render", 8802, 24)])
        self.assertIn("positive command exits 0", text)
        self.assertIn("negative command refuses", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
