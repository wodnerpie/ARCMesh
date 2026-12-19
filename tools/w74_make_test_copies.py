#!/usr/bin/env python3
"""W74 build-generated copies of repo tests with cleanup disabled.

Copies the whole <repo>/tests tree into <out>/tests, then replaces ONLY
lines that are cleanup calls (std::filesystem::remove / remove_all,
DeleteFileW/::DeleteFile) in the listed test sources with a comment recording
the original line. Everything else is byte-identical. Writes a unified diff
log next to the copies. Nothing is deleted by this script; <out> must be
fresh (absent or empty) so preserved test evidence stays isolated.

Usage:
  python tools/w74_make_test_copies.py --repo <repo> --out <dir> --log <file>
"""
import argparse
import difflib
import pathlib
import re
import shutil
import sys

TEST_FILES = [
    "geometry/camera_tests.cpp",
    "geometry/raster_tests.cpp",
    "geometry/bake_tests.cpp",
    "geometry/atlas_tests.cpp",
    "geometry/glb_tests.cpp",
    "colmap/model_tests.cpp",
]

CLEANUP_RE = re.compile(
    r"(std::filesystem::remove\b|std::filesystem::remove_all\b|"
    r"::DeleteFileW?\b|\bDeleteFileW?\b)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    repo = pathlib.Path(a.repo)
    out = pathlib.Path(a.out)
    if out.exists() and any(out.iterdir()):
        print(f"ERROR: output dir must be fresh: {out}")
        return 1
    src_tests = repo / "tests"
    if not src_tests.is_dir():
        print(f"missing tests tree: {src_tests}")
        return 1
    dst_tests = out / "tests"
    dst_tests.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_tests, dst_tests)
    log_lines = []
    total_disabled = 0
    total_expected = 0
    for rel in TEST_FILES:
        src = repo / "tests" / pathlib.Path(rel)
        if not src.is_file():
            print(f"missing test source: {src}")
            return 1
        original = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        expected = sum(1 for line in original
                       if CLEANUP_RE.search(line) and not line.lstrip().startswith("//"))
        total_expected += expected
        rewritten = []
        disabled = 0
        for line in original:
            if CLEANUP_RE.search(line) and not line.lstrip().startswith("//"):
                indent = line[:len(line) - len(line.lstrip())]
                rewritten.append(f"{indent}// W74-CLEANUP-DISABLED: {line.strip()}\n")
                disabled += 1
            else:
                rewritten.append(line)
        if disabled != expected:
            print(f"ERROR: {rel}: disabled {disabled}, expected {expected}")
            return 1
        total_disabled += disabled
        dest = dst_tests / rel
        dest.write_bytes("".join(rewritten).encode("utf-8"))
        log_lines.append(f"# {rel}: {disabled} cleanup line(s) disabled")
        log_lines.append(f"# source: {src}")
        log_lines.append(f"# copy:   {dest}")
        diff = difflib.unified_diff(original, rewritten,
                                     fromfile=f"a/tests/{rel}",
                                     tofile=f"b/generated-tests/{rel}")
        log_lines.extend(l.rstrip("\n") for l in diff)
        print(f"w74_make_test_copies: {rel} disabled={disabled} -> {dest}")
    log_lines.append(f"# TOTAL cleanup lines disabled: {total_disabled} (expected {total_expected})")
    log = pathlib.Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(("\n".join(log_lines) + "\n").encode("utf-8", errors="replace"))
    print(f"w74_make_test_copies: total_disabled={total_disabled} log={log}")
    if total_disabled != total_expected:
        print("ERROR: cleanup disable count mismatch")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
