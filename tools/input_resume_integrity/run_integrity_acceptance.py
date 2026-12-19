#!/usr/bin/env python3
"""Binary-level input/resume integrity acceptance for the shipped CPU path.

Drives the freshly built `arcmesh` executable (and, read-only, the retained
pre-sweep-fix binary from the cpu-reconstruction-usability evidence as the
simulated older build) through the failure modes of PLAN.md:

  * truncated / CRC-corrupt / short-stream PNGs and truncated JPEGs must
    refuse at decode, naming the file, and must not publish or damage
    outputs;
  * an image whose size disagrees with its camera must refuse in preflight;
  * a run directory recorded by the older build must rerun the stages whose
    algorithm revisions it cannot prove, and land byte-identical to a fresh
    run; an identical resume must still skip everything;
  * changed image bytes rerun the stages; a changed --voxel reruns the
    consistency stage whose tolerance derives from it.

All expectations are checked on files/exit codes/messages the binary
produces, never on its say-so alone (hashes are re-derived here).
Exit code is non-zero iff any integration gate fails.
"""

import argparse
import collections
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import zlib

REPO = pathlib.Path(__file__).resolve().parents[2]
BEFORE_EXE_DEFAULT = (
    pathlib.Path("D:/ARCMesh/cpu-reconstruction-usability-20261213/build-before/arcmesh.exe")
)
BEFORE_EXE_SHA256 = "ad58765e5cc01f5b0b508ccb10e2d22fcea25f0871a27ea12c4a3ae441167c5f"


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def make_png(width, height, colour_type, bit_depth, raw_scanlines, extra_chunks=(), interlace=0):
    ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, colour_type, 0, 0, interlace)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
    for kind, data in extra_chunks:
        out += chunk(kind, data)
    out += chunk(b"IDAT", zlib.compress(raw_scanlines)) + chunk(b"IEND", b"")
    return out


def adam7_raw(width, height, rows_full, bytes_per_pixel):
    """Interleave full-image rows (bytes per pixel row without filter) into Adam7 passes."""
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    out = b""
    for x0, y0, dx, dy in passes:
        pw = (width - x0 + dx - 1) // dx if width > x0 else 0
        ph = (height - y0 + dy - 1) // dy if height > y0 else 0
        for row in range(ph):
            y = y0 + row * dy
            line = b""
            src = rows_full[y]
            for col in range(pw):
                x = x0 + col * dx
                line += src[x * bytes_per_pixel:(x + 1) * bytes_per_pixel]
            out += b"\x00" + line
    return out


class Harness:
    def __init__(self, exe, out, oneapi_bin):
        self.exe = exe
        self.out = out
        self.env = dict(__import__("os").environ)
        self.env["PATH"] = oneapi_bin + __import__("os").pathsep + self.env.get("PATH", "")
        self.gates = []
        self.decisive = {}

    def gate(self, case, name, ok, detail="", kind="integration"):
        status = "PASS" if ok else "FAIL"
        self.gates.append(
            {"case": case, "name": name, "status": status, "kind": kind, "detail": detail}
        )
        print(f"[{status}] {case}: {name} {detail}", flush=True)

    def run(self, exe, args, timeout=900):
        proc = subprocess.run(
            [str(exe), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=self.env,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout, proc.stderr

    def run_json(self, exe, args, timeout=900):
        rc, so, se = self.run(exe, args, timeout)
        doc = None
        for line in reversed(so.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    doc = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
        return rc, doc, so, se

    def stage_status(self, doc, name):
        for stage in doc.get("stages", []):
            if stage.get("name") == name:
                return stage.get("status")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--before-exe", default=str(BEFORE_EXE_DEFAULT))
    ap.add_argument("--out", required=True)
    ap.add_argument("--oneapi-bin", default=r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin")
    args = ap.parse_args()

    exe = pathlib.Path(args.exe)
    before_exe = pathlib.Path(args.before_exe)
    out = pathlib.Path(args.out)
    if not exe.is_file():
        print(f"FAIL precondition: exe not found: {exe}", file=sys.stderr)
        return 2
    if out.exists() and any(out.iterdir()):
        print(f"FAIL precondition: --out is not empty (fresh evidence only): {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)
    h = Harness(exe, out, args.oneapi_bin)
    h.decisive["exe_sha256"] = sha256_file(exe)
    print(f"binary under test: {exe} sha256={h.decisive['exe_sha256']}")

    before_ok = before_exe.is_file() and sha256_file(before_exe) == BEFORE_EXE_SHA256
    h.gate(
        "precondition",
        "before_binary_hash",
        before_ok,
        f"path={before_exe} sha256={sha256_file(before_exe) if before_exe.is_file() else 'missing'}"
        f" expected={BEFORE_EXE_SHA256}",
    )
    if not before_ok:
        (out / "results.json").write_text(
            json.dumps({"gates": h.gates, "decisive": h.decisive}, indent=1), encoding="utf-8"
        )
        return 1

    # ---------------- synthetic capture (flagship geometry) ----------------
    cap = out / "cap"
    rc, doc, so, se = h.run_json(
        exe,
        ["synth-capture", "--out", str(cap), "--shape", "sphere", "--views", "8",
         "--width", "256", "--height", "256", "--resolution", "64", "--block", "8",
         "--cells-per-unit", "8", "--texture", "checker", "--json"],
    )
    h.gate("setup", "synth_capture", rc == 0 and doc is not None, f"rc={rc} err={se[:200]}")
    if rc != 0:
        (out / "results.json").write_text(
            json.dumps({"gates": h.gates, "decisive": h.decisive}, indent=1), encoding="utf-8"
        )
        return 1
    truth = json.loads((cap / "truth.json").read_text(encoding="utf-8"))
    bounds = truth["declared_depth_bounds"]
    depth_min, depth_max = repr(bounds["min"]), repr(bounds["max"])
    h.decisive["view1_png_sha256"] = sha256_file(cap / "images/view-001.png")
    h.decisive["view1_png_bytes"] = (cap / "images/view-001.png").stat().st_size

    def recon_args(run_dir, images_dir=None, resume=False, geometry_only=False, extra=()):
        argv = ["reconstruct", "--model", str(cap / "model"),
                "--images", str(images_dir or (cap / "images")),
                "--run", str(run_dir), "--device", "cpu",
                "--planes", "32", "--patch", "2", "--min-support", "1",
                "--sources-per-view", "2", "--scale", "0.25",
                "--depth-min", depth_min, "--depth-max", depth_max,
                "--atlas", "512", "--gutter", "2", "--json"]
        if geometry_only:
            argv.append("--geometry-only")
        if resume:
            argv.append("--resume")
        argv.extend(extra)
        return argv

    # ---------------- fresh full run + identical resume ----------------
    fresh = out / "run-fresh"
    rc, doc, so, se = h.run_json(exe, recon_args(fresh), timeout=1200)
    h.gate("fresh", "exit0_ok", rc == 0 and doc is not None and doc.get("ok") is True,
           f"rc={rc} err={se[:200]}")
    glb_fresh = fresh / "model.glb"
    glb_hash = sha256_file(glb_fresh) if glb_fresh.is_file() else ""
    h.decisive["fresh_glb_sha256"] = glb_hash
    h.decisive["fresh_glb_bytes"] = glb_fresh.stat().st_size if glb_fresh.is_file() else 0
    manifest = json.loads((fresh / "manifest.json").read_text(encoding="utf-8"))
    fps = {s["name"]: s.get("fingerprint", "") for s in manifest.get("stages", [])}
    h.gate("fresh", "fingerprints_bind_revisions",
           ";scorer=warped-fronto-v2" in fps.get("depth-1", "")
           and ";census-budget=" in fps.get("fuse", "")
           and ";overlap=positive-area-rejected-v1" in fps.get("atlas", "")
           and ";evaluator=zero-blend-geometric-v1" in fps.get("bake", ""),
           f"depth-1={fps.get('depth-1','')[-80:]}")
    if doc is not None:
        h.gate("fresh", "all_stages_ran", doc.get("totals", {}).get("ran") == 15,
               f"totals={doc.get('totals')}")

    rc, doc2, so, se = h.run_json(exe, recon_args(fresh, resume=True), timeout=600)
    h.gate("resume-identical", "skips_everything",
           rc == 0 and doc2 is not None and doc2.get("totals", {}).get("ran") == 0,
           f"rc={rc} totals={None if doc2 is None else doc2.get('totals')}")
    h.gate("resume-identical", "glb_byte_identical",
           glb_fresh.is_file() and sha256_file(glb_fresh) == glb_hash)

    # ---------------- upgrade resume from the older build ----------------
    geo_args = lambda run_dir, resume=False: recon_args(run_dir, resume=resume, geometry_only=True)
    # flagship sweep parameters for the depth comparison (planes 64 via extra override)
    def geo64(run_dir, resume=False):
        argv = geo_args(run_dir, resume)
        argv[argv.index("--planes") + 1] = "64"
        return argv

    old_run = out / "run-oldbuild"
    rc_o, doc_o, so_o, se_o = h.run_json(before_exe, geo64(old_run), timeout=1200)
    h.gate("upgrade", "before_binary_run_ok", rc_o == 0 and doc_o is not None and doc_o.get("ok"),
           f"rc={rc_o} err={se_o[:200]}")
    old_depth = (old_run / "depth/1.depth").read_bytes() if (old_run / "depth/1.depth").is_file() else b""
    old_manifest = json.loads((old_run / "manifest.json").read_text(encoding="utf-8"))
    old_fp = {s["name"]: s.get("fingerprint", "") for s in old_manifest.get("stages", [])}
    h.gate("upgrade", "before_fingerprint_has_no_scorer_token",
           "scorer=" not in old_fp.get("depth-1", ""), f"fp={old_fp.get('depth-1','')}")
    rc_u, doc_u, so_u, se_u = h.run_json(exe, geo64(old_run, resume=True), timeout=1200)
    h.gate("upgrade", "resume_ok", rc_u == 0 and doc_u is not None and doc_u.get("ok") is True,
           f"rc={rc_u} err={se_u[:200]}")
    if doc_u is not None:
        ran_depth = all(h.stage_status(doc_u, f"depth-{i}") == "succeeded" for i in range(1, 9))
        h.gate("upgrade", "all_depth_stages_reran", ran_depth,
               f"depth-1={h.stage_status(doc_u, 'depth-1')} totals={doc_u.get('totals')}")
        h.gate("upgrade", "load_model_skipped", h.stage_status(doc_u, "load-model") == "skipped")
    resumed_depth = (old_run / "depth/1.depth").read_bytes()
    fresh_geo = out / "run-fresh-geo64"
    rc_f, doc_f, so_f, se_f = h.run_json(exe, geo64(fresh_geo), timeout=1200)
    fresh_depth = (fresh_geo / "depth/1.depth").read_bytes() if (fresh_geo / "depth/1.depth").is_file() else b""
    h.gate("upgrade", "resumed_depth_equals_fresh_depth", resumed_depth == fresh_depth,
           f"resumed_sha={hashlib.sha256(resumed_depth).hexdigest()[:16]} "
           f"fresh_sha={hashlib.sha256(fresh_depth).hexdigest()[:16]}")
    h.gate("upgrade", "before_depth_differs_from_fresh",
           old_depth != fresh_depth and len(old_depth) > 0,
           f"before_sha={hashlib.sha256(old_depth).hexdigest()[:16]}", kind="prefix")
    rc_s, doc_s, so_s, se_s = h.run_json(exe, geo64(old_run, resume=True), timeout=600)
    h.gate("upgrade", "second_resume_skips_all",
           rc_s == 0 and doc_s is not None and doc_s.get("totals", {}).get("ran") == 0,
           f"totals={None if doc_s is None else doc_s.get('totals')}")

    # ---------------- truncated PNG: the lead failure ----------------
    probe = out / "probe"
    probe.mkdir()
    truncated = probe / "view-001.png"
    truncated.write_bytes((cap / "images/view-001.png").read_bytes()[:1000])
    rc, doc, so, se = h.run_json(exe, ["image", "--input", str(truncated), "--json"])
    err = (so + se)
    h.gate("png-truncated", "image_refuses", rc == 1 and "view-001.png" in err,
           f"rc={rc} err={err[:240]}")
    rc_b, doc_b, so_b, se_b = h.run_json(before_exe, ["image", "--input", str(truncated), "--json"])
    h.gate("png-truncated", "prefix_binary_accepted_it", rc_b == 0, f"rc={rc_b}", kind="prefix")

    import shutil
    bad_cap = out / "cap-corrupt-img"
    shutil.copytree(cap, bad_cap)
    (bad_cap / "images/view-001.png").write_bytes(
        (bad_cap / "images/view-001.png").read_bytes()[:1000]
    )
    sentinel = probe / "sentinel.glb"
    sentinel.write_bytes(b"SENTINEL-PRIOR-OUTPUT")
    sentinel_hash = sha256_file(sentinel)
    rc, so, se = h.run(
        exe,
        ["texture", "--model", str(bad_cap / "model"), "--images", str(bad_cap / "images"),
         "--reference", "1", "--sources", "2,3", "--planes", "16", "--scale", "0.5",
         "--depth-min", depth_min, "--depth-max", depth_max,
         "--output", str(sentinel), "--json"],
        timeout=600,
    )
    h.gate("png-truncated", "texture_refuses_and_preserves_prior_output",
           rc == 1 and "view-001.png" in (so + se) and sha256_file(sentinel) == sentinel_hash,
           f"rc={rc} err={(so + se)[:240]}")

    bad_run = out / "run-badpng"
    rc, so, se = h.run(exe, recon_args(bad_run, images_dir=bad_cap / "images"), timeout=600)
    h.gate("png-truncated", "reconstruct_preflight_refuses_no_run",
           rc == 1 and "view-001.png" in (so + se) and not (bad_run / "manifest.json").exists(),
           f"rc={rc} err={(so + se)[:240]}")

    fresh_copy = out / "run-fresh-copy"
    shutil.copytree(fresh, fresh_copy)
    glb_before = sha256_file(fresh_copy / "model.glb")
    mesh_before = sha256_file(fresh_copy / "mesh.ply")
    rc, so, se = h.run(
        exe, recon_args(fresh_copy, images_dir=bad_cap / "images", resume=True), timeout=600
    )
    h.gate("png-truncated", "resume_refusal_preserves_prior_outputs",
           rc == 1 and sha256_file(fresh_copy / "model.glb") == glb_before
           and sha256_file(fresh_copy / "mesh.ply") == mesh_before,
           f"rc={rc} err={(so + se)[:200]}")

    # ---------------- CRC flip, crafted short stream, exotic valids ----------------
    rgb_rows = [bytes([255, 0, 0] * 4), bytes([0, 255, 0] * 4)]
    valid_png = make_png(4, 2, 2, 8, b"".join(b"\x00" + r for r in rgb_rows))
    (probe / "valid-rgb8.png").write_bytes(valid_png)
    flipped = bytearray(valid_png)
    flipped[45] ^= 0xFF  # inside the first IDAT payload
    (probe / "crcflip.png").write_bytes(bytes(flipped))
    short_stream = zlib.compress(b"".join(b"\x00" + r for r in rgb_rows))[:8]
    ihdr4x2 = struct.pack(">IIBBBBB", 4, 2, 8, 2, 0, 0, 0)
    crafted = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr4x2)
               + chunk(b"IDAT", short_stream) + chunk(b"IEND", b""))
    (probe / "crafted-short-stream.png").write_bytes(crafted)
    # palette PNG (colour type 3)
    palette = bytes([255, 0, 0, 0, 255, 0]) + bytes(762 - 6)
    (probe / "valid-palette.png").write_bytes(
        make_png(4, 2, 3, 8, b"\x00\x00\x01\x01\x01" + b"\x00\x01\x00\x00\x00", [(b"PLTE", palette)])
    )
    # 16-bit greyscale
    (probe / "valid-gray16.png").write_bytes(
        make_png(3, 2, 0, 16, b"\x00" + b"\x00\x01" * 3 + b"\x00" + b"\xff\xff" * 3)
    )
    # interlaced RGB
    full_rows = [bytes([10, 20, 30] * 8), bytes([40, 50, 60] * 8)] * 4
    (probe / "valid-interlaced.png").write_bytes(
        make_png(8, 8, 2, 8, adam7_raw(8, 8, full_rows, 3), interlace=1)
    )

    def image_case(name, filename, expect_rc, must_contain=()):
        rc, doc, so, se = h.run_json(exe, ["image", "--input", str(probe / filename), "--json"])
        ok = rc == expect_rc and all(s in (so + se) for s in must_contain)
        h.gate("png-variants", name, ok, f"rc={rc} err={(so + se)[:200]}")
        return rc

    image_case("valid_rgb8_decodes", "valid-rgb8.png", 0)
    image_case("valid_palette_decodes", "valid-palette.png", 0)
    image_case("valid_gray16_decodes", "valid-gray16.png", 0)
    image_case("valid_interlaced_decodes", "valid-interlaced.png", 0)
    image_case("crc_flip_refused", "crcflip.png", 1, ("CRC",))
    image_case("crafted_short_stream_refused", "crafted-short-stream.png", 1, ("zlib",))

    # ---------------- truncated JPEG ----------------
    jpg = (REPO / "tests/images/orientation6.jpg").read_bytes()
    (probe / "valid.jpg").write_bytes(jpg)
    (probe / "truncated90.jpg").write_bytes(jpg[: len(jpg) * 9 // 10])
    image_case("valid_jpeg_decodes", "valid.jpg", 0)
    image_case("truncated_jpeg_refused", "truncated90.jpg", 1, ("JPEG",))
    rc_b, doc_b, so_b, se_b = h.run_json(before_exe, ["image", "--input", str(probe / "truncated90.jpg"), "--json"])
    h.gate("jpeg-truncated", "prefix_binary_accepted_it", rc_b == 0, f"rc={rc_b}", kind="prefix")

    # ---------------- dimension mismatch ----------------
    dim_cap = out / "cap-dimension"
    shutil.copytree(cap, dim_cap)
    wrong_size_png = make_png(128, 128, 2, 8, b"".join(b"\x00" + bytes([128, 64, 32] * 128) for _ in range(128)))
    (dim_cap / "images/view-001.png").write_bytes(wrong_size_png)
    dim_run = out / "run-dimension"
    rc, so, se = h.run(exe, recon_args(dim_run, images_dir=dim_cap / "images"), timeout=600)
    err = so + se
    h.gate("dimension", "reconstruct_preflight_refuses",
           rc == 1 and "dimensions mismatch" in err and "256x256" in err and "128x128" in err
           and not (dim_run / "manifest.json").exists(),
           f"rc={rc} err={err[:260]}")
    sentinel2 = probe / "sentinel2.glb"
    sentinel2.write_bytes(b"SENTINEL-PRIOR-OUTPUT-2")
    rc, so, se = h.run(
        exe,
        ["texture", "--model", str(dim_cap / "model"), "--images", str(dim_cap / "images"),
         "--reference", "1", "--sources", "2,3", "--planes", "16", "--scale", "0.5",
         "--depth-min", depth_min, "--depth-max", depth_max,
         "--output", str(sentinel2), "--json"],
        timeout=600,
    )
    h.gate("dimension", "texture_refuses_and_preserves_prior_output",
           rc == 1 and "dimensions mismatch" in (so + se)
           and sha256_file(sentinel2) == hashlib.sha256(b"SENTINEL-PRIOR-OUTPUT-2").hexdigest(),
           f"rc={rc} err={(so + se)[:240]}")

    # ---------------- changed-input resume ----------------
    changed_cap = out / "cap-changedimg"
    shutil.copytree(cap, changed_cap)
    (changed_cap / "images/view-002.png").write_bytes((changed_cap / "images/view-001.png").read_bytes())
    changed_run = out / "run-changedimg"
    shutil.copytree(fresh, changed_run)
    rc, doc, so, se = h.run_json(
        exe, recon_args(changed_run, images_dir=changed_cap / "images", resume=True), timeout=1200
    )
    h.gate("changed-input", "depth_and_downstream_rerun",
           rc == 0 and doc is not None and h.stage_status(doc, "depth-1") == "succeeded"
           and h.stage_status(doc, "fuse") == "succeeded",
           f"rc={rc} totals={None if doc is None else doc.get('totals')}")

    # ---------------- seeded stale atlas fingerprint ----------------
    atlas_run = out / "run-staleatlas"
    shutil.copytree(fresh, atlas_run)
    manifest_path = atlas_run / "manifest.json"
    mdoc = json.loads(manifest_path.read_text(encoding="utf-8"))
    for stage in mdoc.get("stages", []):
        if stage.get("name") == "atlas":
            stage["fingerprint"] = stage["fingerprint"].replace(";overlap=positive-area-rejected-v1", "")
    manifest_path.write_text(json.dumps(mdoc), encoding="utf-8")
    rc, doc, so, se = h.run_json(exe, recon_args(atlas_run, resume=True), timeout=1200)
    h.gate("stale-atlas", "atlas_bake_export_rerun_only",
           rc == 0 and doc is not None
           and h.stage_status(doc, "atlas") == "succeeded"
           and h.stage_status(doc, "bake") == "succeeded"
           and h.stage_status(doc, "export") == "succeeded"
           and h.stage_status(doc, "extract") == "skipped"
           and h.stage_status(doc, "depth-1") == "skipped",
           f"rc={rc} totals={None if doc is None else doc.get('totals')}")
    h.gate("stale-atlas", "glb_restored_to_fresh_hash",
           (atlas_run / "model.glb").is_file() and sha256_file(atlas_run / "model.glb") == glb_hash)

    # ---------------- consistency + voxel ----------------
    mini = out / "cap-mini"
    rc, doc, so, se = h.run_json(
        exe,
        ["synth-capture", "--out", str(mini), "--shape", "sphere", "--views", "8",
         "--width", "64", "--height", "64", "--resolution", "32", "--block", "8",
         "--cells-per-unit", "8", "--texture", "hash", "--json"],
    )
    h.gate("consistency", "mini_capture", rc == 0, f"rc={rc}")
    mini_truth = json.loads((mini / "truth.json").read_text(encoding="utf-8"))
    mb = mini_truth["declared_depth_bounds"]

    def mini_args(run_dir, voxel, resume=False):
        argv = ["reconstruct", "--model", str(mini / "model"), "--images", str(mini / "images"),
                "--run", str(run_dir), "--device", "cpu", "--planes", "8", "--patch", "1",
                "--min-support", "1", "--sources-per-view", "1", "--scale", "1",
                "--depth-min", repr(mb["min"]), "--depth-max", repr(mb["max"]),
                "--geometry-only", "--voxel", voxel, "--consistency", "1", "--json"]
        if resume:
            argv.append("--resume")
        return argv

    cons_run = out / "run-consistency"
    rc, doc, so, se = h.run_json(exe, mini_args(cons_run, "0.2"), timeout=900)
    h.gate("consistency", "source_run_ok", rc == 0 and doc is not None and doc.get("ok") is True,
           f"rc={rc} err={se[:200]}")
    rc, doc, so, se = h.run_json(exe, mini_args(cons_run, "0.3", resume=True), timeout=900)
    h.gate("consistency", "voxel_change_reruns_consistency",
           rc == 0 and doc is not None
           and h.stage_status(doc, "consistency") == "succeeded"
           and h.stage_status(doc, "depth-1") == "skipped",
           f"rc={rc} consistency={None if doc is None else h.stage_status(doc, 'consistency')}")

    # ---------------- summary ----------------
    counts = collections.Counter((g["kind"], g["status"]) for g in h.gates)
    summary = {
        "binary": str(exe),
        "binary_sha256": h.decisive["exe_sha256"],
        "before_binary": str(before_exe),
        "before_binary_sha256": sha256_file(before_exe) if before_exe.is_file() else None,
        "gate_counts": {f"{k[0]}/{k[1]}": v for k, v in sorted(counts.items())},
        "decisive": h.decisive,
        "gates": h.gates,
    }
    (out / "results.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    failed = [g for g in h.gates if g["status"] == "FAIL" and g["kind"] == "integration"]
    print(f"\nSUMMARY integration failures: {len(failed)} "
          f"(prefix-class records: {counts.get(('prefix', 'PASS'), 0)} pass / "
          f"{counts.get(('prefix', 'FAIL'), 0)} fail)")
    for g in failed:
        print(f"  FAIL {g['case']}: {g['name']} {g['detail']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
