#!/usr/bin/env python3
"""Launch the qualified ARC Mesh workbench + photos CLI on a normal Windows
desktop, without a oneAPI shell and without touching the system/user PATH.

Why this exists
---------------
Both qualified binaries are linked against Intel runtime DLLs that only ship
inside the oneAPI toolkit (pinned here to 2026.1, the toolkit both builds
used). On an ordinary desktop PATH none of those DLLs resolve, so Windows
refuses to even start the process image:

    arcmesh_workbench.exe  -> exit 0xC0000135 (STATUS_DLL_NOT_FOUND)
    arcmesh.exe            -> exit 0xC0000135 (STATUS_DLL_NOT_FOUND)

Static import closure (computed by `check`, see README):

    arcmesh_workbench.exe : libmmd.dll                                  (Intel)
    arcmesh.exe           : sycl9.dll, svml_dispmd.dll, libmmd.dll      (Intel)
                            opencv_world4100.dll                        (beside CLI)
    sycl9.dll             : ur_win_proxy_loader.dll, libmmd.dll         (Intel)
    everything else       : Windows system / MSVC CRT in System32

All four Intel DLLs live in one directory of the pinned toolkit,
``C:\\Program Files (x86)\\Intel\\oneAPI\\2026.1\\bin``. The workbench helps
its *child* CLI load them (``ensureCliRuntimeOnPath()`` in
src/workbench/main.cpp prepends that dir for children), but the workbench
itself needs libmmd.dll before main() ever runs -- so the fix must be in
place before the workbench process is created. That is exactly what this
launcher does: it verifies the pinned binaries and runtime directory, then
spawns the target with a child-only PATH. No global PATH/system changes.

Safety model
------------
* Both executables are pinned by full SHA-256. A mismatch (or a missing
  file) refuses to launch instead of silently running something else.
  Deliberate dev override: ``--allow-unpinned-hash`` (recorded in output).
* The Intel runtime directory must contain all four required DLLs.
  ``--strict-runtime`` additionally pins their SHA-256 to the values
  observed from the qualified 2026.1 install.
* ``check`` recomputes the real PE import closure of both executables and
  resolves every DLL against [exe dir, Intel bin, OpenCV bin, System32],
  so a future dependency change shows up as a named failure, not a bare
  0xC0000135.
* Nothing here installs, downloads, copies, or modifies anything outside
  the child process environment. Overrides are per-invocation flags or
  ARCMESH_* environment variables read at startup.

Typical use
-----------
    :: GUI workbench (double-click LaunchWorkbench.cmd, or):
    py -3 arcmesh_launch.py gui

    :: Qualified CLI (forwards everything after --):
    py -3 arcmesh_launch.py cli -- photos --images DIR --output DIR --device cpu

    :: Explicit candidate preview (corrected integrated build; qualified stays default):
    py -3 arcmesh_launch.py --preset candidate gui
    py -3 arcmesh_launch.py --preset candidate cli -- --help

    :: Dependency report:
    py -3 arcmesh_launch.py check

Exit codes: 0 = success / child succeeded; 2 = launcher refusal (config,
hash, or dependency problem -- diagnostics on stderr); otherwise the
child's own exit code is propagated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Pinned artifacts (qualified builds; do not "fix" paths by guessing others)
# --------------------------------------------------------------------------

DEFAULT_WORKBENCH = Path(
    r"D:/ARCMesh/workbench-photos-success-20261217/build/arcmesh_workbench.exe"
)
DEFAULT_CLI = Path(
    r"D:/ARCMesh/photos-lighting-20261216-v1/build-final/arcmesh.exe"
)

EXPECTED_SHA256 = {
    "arcmesh_workbench.exe":
        "7abe75148a4beabe84537e9472d3aa3628aff434df2cc876769700757b298159",
    "arcmesh.exe":
        "5323b6c8cc90ba3752290287c5a3602e0b681f3c0d4fe1e6ab41ffe16bd401b3",
}

# Selectable CLI presets. The qualified build stays the default everywhere;
# `candidate` is an explicitly opted-in preview: the corrected CPU build
# integrated into the live tree (411 source pins, exact binary identity and
# 44/44 CPU tests verified by its owner; see
# Docs/07_validation/cpu-acceleration/RESULT.md). This replaces the earlier
# acc17 experimental selection (same preset name, new pinned binary).
# The workbench binary is the same qualified build in both presets -- only
# the CLI role changes, and its pin is by preset+role, so confusing the two
# CLIs is a hard refusal, never a silent fallback.
# NOTE: the immutable candidate dir contains ONLY arcmesh.exe (no adjacent
# OpenCV DLL). opencv_world4100.dll is resolved from the pinned OpenCV bin
# (DEFAULT_OPENCV_BIN, hash-identical e6e31e55...0198), which the launcher
# already prepends to the child PATH and includes in its closure search.
CANDIDATE_CLI = Path(
    r"D:/ARCMesh/cpu-accel-integration-20261217-v1/immutable/arcmesh.exe")
CANDIDATE_CLI_SHA256 = "bb6b53704ec8a596bd28feaff56e4d78b65ec9555ffad7750f706aab48f4be77"
CANDIDATE_PUBLISHED_RUN = Path(
    r"D:/ARCMesh/cpu-accel-integration-20261217-v1/out-success-integrated/run")

PRESETS = {
    "qualified": {
        "cli": DEFAULT_CLI,
        "cli_sha256": EXPECTED_SHA256["arcmesh.exe"],
        "note": "qualified default (unchanged behavior)",
    },
    "candidate": {
        "cli": CANDIDATE_CLI,
        "cli_sha256": CANDIDATE_CLI_SHA256,
        "note": "explicit preview of the corrected integrated CPU build "
                "(immutable copy; OpenCV resolved from pinned bin); "
                "workbench unchanged, same strict runtime validation",
    },
}
DEFAULT_PRESET = "qualified"

# Intel runtime DLLs both binaries need, with SHA-256 observed from the
# pinned oneAPI 2026.1 install (used only under --strict-runtime).
REQUIRED_INTEL_DLLS = {
    "libmmd.dll": "1529f6b0066827fb01137cc37af1f6f5dea0aa203b5491770bbc05e85a61b794",
    "sycl9.dll": "3a498099c4fdaacb460df5a6a60c529c12d68e3b530c4885be053ee21b0d7edb",
    "svml_dispmd.dll": "fa4996dd2e161941624386b77cde70b414ffe9d3e7f2009cdc8f6833cea45fbe",
    "ur_win_proxy_loader.dll": "55c47c18c3b40c532f870a9f326d7ba776617dbd111927ba8289ed4e235e5a36",
}

# Resolution order for the Intel runtime dir. The first entry is the exact
# layout both CMake caches record (CMAKE_CXX_COMPILER under 2026.1\bin);
# the compiler\ layouts carry byte-identical copies on this install and
# are accepted as fallbacks, still subject to the presence check below.
ONEAPI_CANDIDATES = [
    Path(r"C:/Program Files (x86)/Intel/oneAPI/2026.1/bin"),
    Path(r"C:/Program Files (x86)/Intel/oneAPI/compiler/2026.1/bin"),
    Path(r"C:/Program Files (x86)/Intel/oneAPI/compiler/latest/bin"),
]

# Pinned OpenCV runtime dir (the CLI build dir already carries the same
# opencv_world4100.dll beside arcmesh.exe; this is a belt-and-braces entry
# so a copied CLI still resolves). Hash-verified against the CLI-side copy.
DEFAULT_OPENCV_BIN = Path(
    r"E:/AI/ARCMesh/.tools/opencv-4.10.0/opencv/build/x64/vc16/bin"
)
OPENCV_DLL = "opencv_world4100.dll"
OPENCV_DLL_SHA256 = "e6e31e55b9b377b775782c4b27a80b2460dffe3dbee7898e034d25729dca0198"

DLL_NOT_FOUND = 0xC0000135  # STATUS_DLL_NOT_FOUND


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pe_import_names(path: Path) -> list[str]:
    """Static + delay-load DLL names from a PE32/PE32+ image (stdlib only)."""
    data = Path(path).read_bytes()
    if data[:2] != b"MZ":
        raise ValueError(f"{path}: not a PE image")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\x00\x00":
        raise ValueError(f"{path}: missing PE signature")
    coff = pe_off + 4
    n_sections = struct.unpack_from("<H", data, coff + 2)[0]
    opt_size = struct.unpack_from("<H", data, coff + 16)[0]
    opt = coff + 20
    magic = struct.unpack_from("<H", data, opt)[0]
    dd_base = opt + (96 if magic == 0x10B else 112)
    sections = []
    sec_off = opt + opt_size
    for i in range(n_sections):
        base = sec_off + i * 40
        vsize = struct.unpack_from("<I", data, base + 8)[0]
        vaddr = struct.unpack_from("<I", data, base + 12)[0]
        rsize = struct.unpack_from("<I", data, base + 16)[0]
        rptr = struct.unpack_from("<I", data, base + 20)[0]
        sections.append((vaddr, vsize, rptr, rsize))

    def rva_to_off(rva: int) -> int:
        for vaddr, vsize, rptr, rsize in sections:
            if vaddr <= rva < vaddr + max(vsize, rsize):
                return rptr + (rva - vaddr)
        return rva

    def read_dir(dir_index: int, entry_size: int, name_field: int) -> list[str]:
        rva = struct.unpack_from("<I", data, dd_base + dir_index * 8)[0]
        if not rva:
            return []
        off = rva_to_off(rva)
        names: list[str] = []
        while True:
            fields = struct.unpack_from("<" + "I" * (entry_size // 4), data, off)
            name_rva = fields[name_field]
            if name_rva == 0:
                break
            noff = rva_to_off(name_rva)
            end = data.find(b"\x00", noff)
            names.append(data[noff:end].decode("ascii", "replace"))
            off += entry_size
        return names

    # imports: name RVA is field 3. delay-load: name RVA is field 1.
    return read_dir(1, 20, 3) + read_dir(13, 32, 1)


def system32_dir() -> Path:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return Path(root) / "System32"


def minimal_system_path() -> list[str]:
    root = os.environ.get("SystemRoot") or r"C:\Windows"
    return [
        str(Path(root) / "System32"),
        root,
        str(Path(root) / "System32" / "Wbem"),
        str(Path(root) / "System32" / "WindowsPowerShell" / "v1.0"),
    ]


def dedupe_dirs(dirs: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        if not d:
            continue
        key = d.rstrip("\\/").lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(d.rstrip(";"))
    return out


# --------------------------------------------------------------------------
# Dependency resolution
# --------------------------------------------------------------------------

class LaunchConfig:
    def __init__(self, args: argparse.Namespace) -> None:
        preset_name = (getattr(args, "preset", None)
                       or os.environ.get("ARCMESH_PRESET") or DEFAULT_PRESET)
        if preset_name not in PRESETS:
            raise SystemExit(
                f"arcmesh_launch: unknown preset {preset_name!r} "
                f"(choose: {', '.join(sorted(PRESETS))})")
        self.preset = preset_name
        self.preset_info = PRESETS[preset_name]
        self.workbench = Path(
            args.workbench or os.environ.get("ARCMESH_WORKBENCH_EXE") or DEFAULT_WORKBENCH
        )
        # Explicit --cli / ARCMESH_CLI_EXE overrides the preset's path, but
        # the preset's hash pin still applies: a candidate binary under the
        # qualified preset (or vice versa) refuses instead of swapping.
        self.cli = Path(args.cli or os.environ.get("ARCMESH_CLI_EXE")
                        or self.preset_info["cli"])
        override = args.oneapi_bin or os.environ.get("ARCMESH_ONEAPI_BIN")
        self.oneapi_override = Path(override) if override else None
        ocv = args.opencv_bin or os.environ.get("ARCMESH_OPENCV_BIN")
        self.opencv_bin = Path(ocv) if ocv else DEFAULT_OPENCV_BIN
        self.strict_runtime: bool = args.strict_runtime
        self.allow_unpinned: bool = args.allow_unpinned_hash
        self.clean: bool = args.clean
        self.self_affinity: int = args.self_affinity

    # -- runtime dir -------------------------------------------------------
    def resolve_oneapi_bin(self) -> tuple[Path | None, list[dict]]:
        """Pick the runtime dir. An explicit override (flag/env) is
        authoritative -- silently falling back to a different toolkit dir
        than the user named would hide exactly the misconfiguration this
        launcher exists to diagnose."""
        candidates = (
            [self.oneapi_override] if self.oneapi_override else list(ONEAPI_CANDIDATES)
        )
        tried: list[dict] = []
        for cand in candidates:
            present = {name: (cand / name).is_file() for name in REQUIRED_INTEL_DLLS}
            tried.append({
                "dir": str(cand),
                "exists": cand.is_dir(),
                "dlls_present": present,
                "complete": all(present.values()),
            })
            if cand.is_dir() and all(present.values()):
                return cand, tried
        return None, tried

    def search_dirs(self, oneapi_bin: Path | None) -> list[Path]:
        dirs: list[Path] = []
        for p in (self.workbench.parent, self.cli.parent, oneapi_bin,
                  self.opencv_bin, system32_dir()):
            if p is not None and Path(p).is_dir() and Path(p) not in dirs:
                dirs.append(Path(p))
        return dirs

    # -- closure -----------------------------------------------------------
    def dependency_closure(self, exe: Path, oneapi_bin: Path | None) -> dict:
        """BFS over PE imports, resolving each DLL in the launcher search dirs.

        Mirrors the Windows loader order that matters here: application
        directory first, then PATH (our prepended dirs), then System32.
        """
        dirs = self.search_dirs(oneapi_bin)
        lower_map: dict[str, Path] = {}
        for d in dirs:
            for f in d.iterdir():
                if f.suffix.lower() == ".dll":
                    lower_map.setdefault(f.name.lower(), f)
        import re

        dll_name_re = re.compile(r"^[A-Za-z0-9_.\-]+\.dll$", re.I)
        sys32 = str(system32_dir()).lower()
        resolved: dict[str, str] = {}
        missing: list[str] = []
        api_set: list[str] = []
        queue = [n for n in pe_import_names(exe) if dll_name_re.match(n)]
        seen: set[str] = set()
        while queue:
            name = queue.pop(0)
            key = name.lower()
            if key in seen:
                continue
            seen.add(key)
            # Windows API-set contracts (api-ms-win-crt-*, ...) have no
            # physical DLL on current Windows; the loader resolves them
            # through the OS API-set schema (e.g. to ucrtbase.dll). They
            # are satisfied by the OS, never by PATH -- record, don't fail.
            if key.startswith("api-ms-"):
                api_set.append(name)
                continue
            hit = lower_map.get(key)
            if hit is None:
                missing.append(name)
                continue
            resolved[name] = str(hit)
            # Do not recurse into OS DLLs: System32 presence is the loader's
            # contract (api-ms-* stubs would otherwise explode the closure).
            # Only first-party/OpenCV/Intel DLLs can pull in new requirements
            # this launcher is responsible for satisfying.
            if str(hit.parent).lower() == sys32:
                continue
            try:
                queue.extend(n for n in pe_import_names(hit) if dll_name_re.match(n))
            except Exception:
                pass  # non-PE or unreadable: imports unknown, record only
        return {
            "exe": str(exe),
            "search_dirs": [str(d) for d in dirs],
            "resolved": dict(sorted(resolved.items(), key=lambda kv: kv[0].lower())),
            "api_set_os_resolved": sorted(api_set),
            "missing": sorted(missing),
        }

    # -- preflight ---------------------------------------------------------
    def preflight(self) -> dict:
        problems: list[str] = []
        notes: list[str] = []
        report: dict = {
            "preset": self.preset,
            "preset_note": self.preset_info["note"],
            "workbench": str(self.workbench),
            "cli": str(self.cli),
            "strict_runtime": self.strict_runtime,
            "allow_unpinned_hash": self.allow_unpinned,
            "clean_env": self.clean,
        }

        oneapi_bin, tried = self.resolve_oneapi_bin()
        report["oneapi_candidates_tried"] = tried
        report["oneapi_bin"] = str(oneapi_bin) if oneapi_bin else None

        for label, exe in (("workbench", self.workbench), ("cli", self.cli)):
            if not exe.is_file():
                var = "ARCMESH_WORKBENCH_EXE" if label == "workbench" else "ARCMESH_CLI_EXE"
                problems.append(
                    f"{label} executable not found: {exe}\n"
                    f"  fix: point --{label} at the qualified build, or set {var}."
                )
                report[f"{label}_sha256"] = None
                continue
            digest = sha256_file(exe)
            report[f"{label}_sha256"] = digest
            # Pins are by ROLE (+preset for the CLI), not filename: pointing
            # --workbench at a CLI, or the qualified CLI at the candidate
            # preset, must still mismatch.
            expected = (EXPECTED_SHA256["arcmesh_workbench.exe"]
                        if label == "workbench" else self.preset_info["cli_sha256"])
            report[f"{label}_expected_sha256"] = expected
            if expected and digest != expected and not self.allow_unpinned:
                hint = ("use the qualified build, or pass --allow-unpinned-hash "
                        "if you deliberately mean a different build.")
                if label == "cli":
                    other = ("candidate" if self.preset == "qualified" else "qualified")
                    if digest == PRESETS[other]["cli_sha256"]:
                        hint = (f"this is the {other} preset's CLI; select it "
                                f"explicitly with --preset {other} (no silent fallback), "
                                f"or pass --allow-unpinned-hash if deliberate.")
                problems.append(
                    f"{label} SHA-256 mismatch (refusing to launch an unqualified binary):\n"
                    f"  preset:   {self.preset}\n"
                    f"  file:     {exe}\n"
                    f"  actual:   {digest}\n"
                    f"  expected: {expected}\n"
                    f"  fix: {hint}"
                )
            elif expected and digest != expected:
                notes.append(f"{label}: hash differs from qualified pin; "
                             f"--allow-unpinned-hash in effect")

        if oneapi_bin is None:
            searched = "\n".join(f"    - {t['dir']}" for t in tried)
            problems.append(
                "Intel oneAPI runtime directory not usable (required DLLs missing).\n"
                f"  searched:\n{searched}\n"
                f"  required DLLs: {', '.join(sorted(REQUIRED_INTEL_DLLS))}\n"
                f"  fix: install the pinned Intel oneAPI 2026.1 toolkit (the "
                f"compiler/basekit that provides icx + SYCL runtime), "
                f"or set ARCMESH_ONEAPI_BIN / --oneapi-bin to a bin directory "
                f"containing those DLLs, or run Intel's setvars.bat in your "
                f"shell before launching (this launcher then finds the same "
                f"dlls without you). No PATH above was modified."
            )
            report["runtime_dlls"] = {}
        else:
            runtime: dict[str, dict] = {}
            for name, pinned in REQUIRED_INTEL_DLLS.items():
                p = oneapi_bin / name
                digest = sha256_file(p)
                entry = {"path": str(p), "sha256": digest,
                         "matches_observed_pin": digest == pinned}
                runtime[name] = entry
                if self.strict_runtime and digest != pinned:
                    problems.append(
                        f"runtime DLL {name} hash differs from observed 2026.1 pin "
                        f"(--strict-runtime):\n  file:     {p}\n  actual:   {digest}\n"
                        f"  expected: {pinned}")
                elif digest != pinned:
                    notes.append(f"{name}: hash differs from observed 2026.1 pin "
                                 f"(not strict; recorded in report)")
            report["runtime_dlls"] = runtime

        if oneapi_bin is not None:
            for label, exe in (("workbench", self.workbench), ("cli", self.cli)):
                if exe.is_file():
                    closure = self.dependency_closure(exe, oneapi_bin)
                    report[f"{label}_closure"] = closure
                    if closure["missing"]:
                        problems.append(
                            f"{label} DLL closure incomplete; Windows would fail "
                            f"with 0xC0000135. Unresolved: "
                            f"{', '.join(closure['missing'])}\n"
                            f"  searched: {'; '.join(closure['search_dirs'])}\n"
                            f"  fix: ensure the pinned oneAPI bin (and, for the CLI, "
                            f"opencv_world4100.dll beside arcmesh.exe) are present; "
                            f"see tools/workbench_launch/README.md.")

        report["problems"] = problems
        report["notes"] = notes
        report["ok"] = not problems
        report["opencv_bin"] = str(self.opencv_bin)
        report["opencv_bin_exists"] = self.opencv_bin.is_dir()
        report["opencv_dll_beside_cli"] = (self.cli.parent / OPENCV_DLL).is_file()
        return report

    # -- child environment ---------------------------------------------------
    def build_child_env(self, oneapi_bin: Path) -> dict[str, str]:
        front = [str(oneapi_bin), str(self.workbench.parent), str(self.cli.parent)]
        if self.opencv_bin.is_dir():
            front.append(str(self.opencv_bin))
        if self.clean:
            # Reproducible verification environment: pinned dirs + stock
            # Windows only. Host PATH pollution (a stray oneAPI from some
            # other setup, GNU tools, ...) cannot leak in.
            path_dirs = dedupe_dirs(front + minimal_system_path())
            env: dict[str, str] = {
                "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
                "windir": os.environ.get("windir", r"C:\Windows"),
                "PATH": os.pathsep.join(path_dirs),
            }
            for keep in ("TEMP", "TMP", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
                         "NUMBER_OF_PROCESSORS"):
                if os.environ.get(keep):
                    env[keep] = os.environ[keep]
            if "TEMP" not in env:
                env["TEMP"] = env["TMP"] = r"C:\Windows\Temp"
            return env
        inherited = os.environ.get("PATH", "")
        path_dirs = dedupe_dirs(front + inherited.split(os.pathsep))
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(path_dirs)
        return env


def print_preflight_failures(report: dict) -> None:
    print("arcmesh_launch: refusing to launch; dependency preflight failed:",
          file=sys.stderr)
    for p in report["problems"]:
        print(f"\n{p}", file=sys.stderr)
    print("\nDiagnostics: run `arcmesh_launch.py check` for the full report.",
          file=sys.stderr)


def set_self_affinity(mask: int) -> bool:
    """Best-effort: pin this process (children inherit the mask on Windows)."""
    if mask <= 0 or os.name != "nt":
        return False
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.GetCurrentProcess()
        return bool(kernel32.SetProcessAffinityMask(handle, mask))
    except Exception:
        return False


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------

def cmd_check(cfg: LaunchConfig, as_json: bool) -> int:
    report = cfg.preflight()
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"preset    : {cfg.preset} ({cfg.preset_info['note']})")
        print(f"workbench : {cfg.workbench}")
        print(f"  sha256  : {report.get('workbench_sha256')} "
              f"(pin match: {report.get('workbench_sha256') == report.get('workbench_expected_sha256')})")
        print(f"cli       : {cfg.cli}")
        print(f"  sha256  : {report.get('cli_sha256')} "
              f"(pin match: {report.get('cli_sha256') == report.get('cli_expected_sha256')})")
        print(f"oneAPI bin: {report['oneapi_bin']}")
        for name, info in (report.get("runtime_dlls") or {}).items():
            print(f"  {name:<24} sha256={info['sha256'][:16]}... pin={info['matches_observed_pin']}")
        for label in ("workbench", "cli"):
            closure = report.get(f"{label}_closure")
            if closure:
                print(f"{label} DLL closure: {len(closure['resolved'])} resolved, "
                      f"missing={closure['missing']}")
        for n in report["notes"]:
            print(f"note: {n}")
        if report["ok"]:
            print("check: OK -- both binaries can load from a normal desktop PATH")
        else:
            print_preflight_failures(report)
    return 0 if report["ok"] else 2


def spawn(cfg: LaunchConfig, argv: list[str], dry_run: bool) -> int:
    report = cfg.preflight()
    if not report["ok"]:
        print_preflight_failures(report)
        return 2
    oneapi_bin = Path(report["oneapi_bin"])
    env = cfg.build_child_env(oneapi_bin)
    if dry_run:
        print(json.dumps({
            "mode": "dry-run (nothing spawned)",
            "preset": cfg.preset,
            "argv": argv,
            "cwd": os.getcwd(),
            "path_dirs_prepended": [str(oneapi_bin), str(cfg.workbench.parent),
                                    str(cfg.cli.parent)],
            "child_PATH": env["PATH"],
            "clean_env": cfg.clean,
            "self_affinity_applied": cfg.self_affinity,
        }, indent=2))
        return 0
    if cfg.self_affinity:
        set_self_affinity(cfg.self_affinity)
    try:
        proc = subprocess.run(argv, env=env)
        rc = proc.returncode
    except OSError as exc:
        print(f"arcmesh_launch: failed to start {argv[0]}: {exc}", file=sys.stderr)
        return 2
    if rc in (DLL_NOT_FOUND, -(2**31) + DLL_NOT_FOUND) or rc == -1073741515:
        print(
            "arcmesh_launch: child exited 0xC0000135 (STATUS_DLL_NOT_FOUND) despite "
            "preflight -- a DLL is likely loaded dynamically from a directory not "
            "covered above, or the pinned runtime changed. Re-run `check` and "
            "compare the closure; see tools/workbench_launch/README.md.",
            file=sys.stderr)
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="arcmesh_launch.py",
        description="Launch the qualified ARC Mesh workbench/photos CLI "
                    "from a normal desktop (no oneAPI shell needed).")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="CLI preset: qualified (default, unchanged) or candidate "
                        "(explicit corrected-build preview; env ARCMESH_PRESET). "
                        "The workbench and strict runtime validation are identical.")
    p.add_argument("--workbench", help="workbench exe (default: qualified build; "
                                       "env ARCMESH_WORKBENCH_EXE)")
    p.add_argument("--cli", help="arcmesh.exe CLI (default: the selected preset's "
                                 "pinned CLI; env ARCMESH_CLI_EXE)")
    p.add_argument("--oneapi-bin", help="Intel runtime bin dir (default: first "
                                        "complete 2026.1 candidate; env ARCMESH_ONEAPI_BIN)")
    p.add_argument("--opencv-bin", help="extra OpenCV bin dir for PATH "
                                        "(env ARCMESH_OPENCV_BIN)")
    p.add_argument("--clean", action="store_true",
                   help="spawn with a minimal reproducible environment "
                        "(pinned dirs + stock Windows PATH only)")
    p.add_argument("--strict-runtime", action="store_true",
                   help="fail if Intel DLL hashes differ from the observed "
                        "2026.1 pins")
    p.add_argument("--allow-unpinned-hash", action="store_true",
                   help="allow workbench/CLI hashes differing from the qualified pins")
    p.add_argument("--self-affinity", type=lambda s: int(s, 0), default=0,
                   metavar="MASK",
                   help="pin this launcher (and thus children) to an affinity "
                        "mask, e.g. 0x3 for two logical CPUs (default: unset)")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="dependency + pin report, launches nothing")
    c.add_argument("--json", action="store_true", help="machine-readable report")

    e = sub.add_parser("env", help="print the child environment that would be used")
    e.add_argument("--json", action="store_true")

    for name, help_text in (
        ("gui", "launch the workbench GUI with the selected preset's CLI wired in"),
        ("wb", "launch the workbench with arbitrary arguments"),
        ("cli", "launch the selected preset's arcmesh.exe CLI"),
    ):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--dry-run", action="store_true",
                        help="print argv/env instead of spawning")
        sp.add_argument("rest", nargs=argparse.REMAINDER,
                        help="arguments for the target, after `--`")
    return p


def main(argv: list[str] | None = None) -> int:
    try:  # desktop consoles may be cp1252; never crash printing diagnostics
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    args = build_parser().parse_args(argv)
    cfg = LaunchConfig(args)

    if args.command == "check":
        return cmd_check(cfg, args.json)

    if args.command == "env":
        report = cfg.preflight()
        if not report["ok"]:
            print_preflight_failures(report)
            return 2
        env = cfg.build_child_env(Path(report["oneapi_bin"]))
        if args.json:
            print(json.dumps({"PATH": env["PATH"],
                              "path_dirs": env["PATH"].split(os.pathsep),
                              "clean_env": cfg.clean}, indent=2))
        else:
            print(env["PATH"])
        return 0

    rest = list(args.rest or [])
    if rest and rest[0] == "--":
        rest = rest[1:]

    if args.command == "gui":
        cmd = [str(cfg.workbench)]
        if "--cli" not in rest:  # user override wins
            cmd += ["--cli", str(cfg.cli)]
        cmd += rest
        return spawn(cfg, cmd, args.dry_run)

    if args.command == "wb":
        return spawn(cfg, [str(cfg.workbench), *rest], args.dry_run)

    if args.command == "cli":
        return spawn(cfg, [str(cfg.cli), *rest], args.dry_run)

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
