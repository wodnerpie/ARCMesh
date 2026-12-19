#!/usr/bin/env python3
"""Focused tests for the W28 supported-resolution dense policy."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import w28_supported_resolution_runner as runner  # noqa: E402


class DensePolicyTests(unittest.TestCase):
    def test_dense_command_uses_supported_resolution_only(self):
        argv = runner.native_dense_argv(Path("R"), {"images": Path("I")})
        self.assertEqual(argv[0], str(runner.NATIVE_CLI))
        self.assertEqual(argv[1], "reconstruct")
        self.assertIn("--scale", argv)
        index = argv.index("--scale")
        self.assertEqual(argv[index + 1], "auto")
        self.assertNotIn("0.25", argv)
        self.assertIn("--refine", argv)
        self.assertIn("--consistency", argv)
        self.assertIn("--geometry-only", argv)
        self.assertEqual(argv[argv.index("--extract-min-weight") + 1], "1.1")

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
        self.assertIn("arcmesh-w27-closed-path-control-v1",
                      runner.ALLOWED_CONTROL_SCHEMAS)
        self.assertIn("arcmesh-measured-like-control-v1",
                      runner.ALLOWED_CONTROL_SCHEMAS)
        self.assertIn("arcmesh-w20-negative-control-v1",
                      runner.ALLOWED_CONTROL_SCHEMAS)

    def test_candidate_binary_is_pinned(self):
        self.assertEqual(len(runner.CANDIDATE_BINARY_SHA256), 64)
        self.assertTrue(all(character in "0123456789abcdef"
                            for character in runner.CANDIDATE_BINARY_SHA256))
        if runner.NATIVE_CLI.is_file():
            self.assertEqual(runner._sha256(runner.NATIVE_CLI),
                             runner.CANDIDATE_BINARY_SHA256)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
