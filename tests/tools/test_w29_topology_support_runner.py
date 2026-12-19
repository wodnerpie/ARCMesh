#!/usr/bin/env python3
"""Focused tests for the W29 support-aware topology policy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import w29_topology_support_runner as runner  # noqa: E402


class DensePolicyTests(unittest.TestCase):
    def test_dense_command_adds_component_support(self):
        argv = runner.native_dense_argv(Path("R"), {"images": Path("I")})
        self.assertEqual(argv[0], str(runner.NATIVE_CLI))
        self.assertEqual(argv[1], "reconstruct")
        self.assertEqual(argv[argv.index("--scale") + 1], "auto")
        self.assertEqual(argv[argv.index("--extract-min-weight") + 1], "1.1")
        self.assertIn("--extract-component-support", argv)
        self.assertIn("--consistency", argv)
        self.assertIn("--geometry-only", argv)

    def test_camera_policy_is_unchanged(self):
        self.assertEqual(runner.NATIVE_ALIGN_FLAGS, [
            "--device", "cpu",
            "--extractor", "opencv",
            "--verifier", "native",
            "--native-pose-refine",
            "--pnp-local",
            "--calibrated-essential-refit",
            "--rank-common",
            "--camera-qualification-guard",
            "--island-bridge",
        ])
        self.assertEqual(runner.ALLOWED_VIEW_COUNTS, (24, 32))
        for schema in ("arcmesh-w27-closed-path-control-v1",
                       "arcmesh-measured-like-control-v1",
                       "arcmesh-w20-negative-control-v1"):
            self.assertIn(schema, runner.ALLOWED_CONTROL_SCHEMAS)

    def test_candidate_binary_is_pinned(self):
        self.assertEqual(len(runner.CANDIDATE_BINARY_SHA256), 64)
        self.assertTrue(all(character in "0123456789abcdef"
                            for character in runner.CANDIDATE_BINARY_SHA256))
        if runner.NATIVE_CLI.is_file():
            self.assertEqual(runner._sha256(runner.NATIVE_CLI),
                             runner.CANDIDATE_BINARY_SHA256)

    def test_modes_include_positive_and_full(self):
        # The positive mode is the control path that checks the topology gate
        # without running a CPU comparison; full remains the reserved path.
        source = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertIn('choices=("camera", "positive", "full")', source)
        self.assertIn("--extract-component-support", source)
        self.assertIn("gap_bridged", source)
        self.assertEqual(runner.PREDECESSOR_TOPOLOGY["components_max"], 51)
        self.assertEqual(runner.PREDECESSOR_TOPOLOGY["boundary_edges_max"], 364)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
