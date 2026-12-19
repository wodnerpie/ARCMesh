#!/usr/bin/env python3
"""Fail-closed tests for the explicitly synthetic CPU qualification entry."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import cpu_qualification as qualification  # noqa: E402


def sealed(document: dict) -> dict:
    document["definition_sha256"] = hashlib.sha256(
        qualification.canonical_json(document).encode("utf-8")).hexdigest()
    return document


class QualificationTests(unittest.TestCase):
    def test_real_fixture_refused(self):
        document = sealed({
            "schema": qualification.SCHEMA_FIXTURE,
            "kind": "real", "real_execution_enabled": False,
            "fixture_id": "hull-real", "predeclared_utc": "2026-12-08T00:00:00Z",
        })
        path = Path(tempfile.mkdtemp(prefix="arcmesh-qual-")) / "fixture.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(qualification.profiles.Refusal) as caught:
            qualification.load_fixture(path)
        self.assertEqual(caught.exception.code, "fixture_not_synthetic")

    def test_tampered_fixture_refused(self):
        document = sealed({
            "schema": qualification.SCHEMA_FIXTURE,
            "kind": "synthetic", "real_execution_enabled": False,
            "fixture_id": "hull-tampered", "predeclared_utc": "2026-12-08T00:00:00Z",
        })
        document["fixture_id"] = "hull-changed-after-seal"
        path = Path(tempfile.mkdtemp(prefix="arcmesh-qual-")) / "fixture.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaises(qualification.profiles.Refusal) as caught:
            qualification.load_fixture(path)
        self.assertEqual(caught.exception.code, "fixture_tampered")

    def test_missing_fixture_refused_by_cli(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = qualification.main([
                "run", "--fixture", "Z:/does-not-exist/fixture.json",
                "--root", str(Path(tempfile.mkdtemp(prefix="arcmesh-qual-")) / "run"),
                "--dry-run",
            ])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(buffer.getvalue())["code"], "fixture_unavailable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
