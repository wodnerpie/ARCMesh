#!/usr/bin/env python3
"""W65 build-generated copies of repo geometry tests with cleanup disabled.

Copies each listed test source from <repo>/tests/geometry into the CMake
binary dir, replacing ONLY lines that are cleanup calls
(std::filesystem::remove / remove_all, DeleteFileW/::DeleteFile) with a
comment recording the original line. Everything else is byte-identical.
Writes a unified diff log next to the copies. Nothing is deleted by this
script, and the generated tests must be run with TEMP/TMP pointing at a
unique fresh directory so their (now preserved) outputs stay isolated.

Usage:
  python tools/w65_make_test_copies.py --repo <repo> --out <dir> --log <file>
"""
import argparse
import difflib
import pathlib
import re
import sys

TESTS = ["marching_cubes_tests.cpp", "mesh_orient_tests.cpp",
         "atlas_tests.cpp", "bake_tests.cpp", "glb_tests.cpp", "raster_tests.cpp"]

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
    out.mkdir(parents=True, exist_ok=True)
    log_lines = []
    total_disabled = 0
    for name in TESTS:
        src = repo / "tests" / "geometry" / name
        if not src.is_file():
            print(f"missing test source: {src}")
            return 1
        original = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        rewritten = []
        disabled = 0
        for line in original:
            if CLEANUP_RE.search(line) and not line.lstrip().startswith("//"):
                indent = line[:len(line) - len(line.lstrip())]
                rewritten.append(f"{indent}// W65-CLEANUP-DISABLED: {line.strip()}\n")
                disabled += 1
            else:
                rewritten.append(line)
        total_disabled += disabled
        dest = out / name
        dest.write_bytes("".join(rewritten).encode("utf-8"))
        log_lines.append(f"# {name}: {disabled} cleanup line(s) disabled")
        log_lines.append(f"# source: {src}")
        log_lines.append(f"# copy:   {dest}")
        diff = difflib.unified_diff(original, rewritten,
                                    fromfile=f"a/tests/geometry/{name}",
                                    tofile=f"b/generated-tests/{name}")
        log_lines.extend(l.rstrip("\n") for l in diff)
        print(f"w65_make_test_copies: {name} disabled={disabled} -> {dest}")
    log_lines.append(f"# TOTAL cleanup lines disabled: {total_disabled}")
    log = pathlib.Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(("\n".join(log_lines) + "\n").encode("utf-8", errors="replace"))
    print(f"w65_make_test_copies: total_disabled={total_disabled} log={log}")
    # marching_cubes_tests.cpp is known to contain cleanup calls; the copy
    # step must actually have disabled them (guards against silent drift).
    mc = repo / "tests" / "geometry" / "marching_cubes_tests.cpp"
    mc_disabled = sum(1 for l in mc.read_text(encoding="utf-8", errors="replace").splitlines()
                      if CLEANUP_RE.search(l) and not l.lstrip().startswith("//"))
    if total_disabled < mc_disabled or mc_disabled == 0:
        print("ERROR: expected cleanup lines in marching_cubes_tests.cpp were not all disabled")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
