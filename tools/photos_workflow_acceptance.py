#!/usr/bin/env python3
"""Binary acceptance for the photos-only CPU workflow (`arcmesh photos`, photos-v5).

Generates fresh synthetic captures (no truth file, no cameras, no order cues):
  A. a well-covered 36-view three-elevation ring capture; the command must
     register every view, pass the measured capture envelope, reconstruct, and
     publish a mesh/GLB whose audit has one dominant component and no inferred
     fill; the photos.json artifact hashes must match the published bytes.
  B. a 24-view two-elevation ring capture that leaves the bottom cap unseen;
     the command must refuse before reconstructing (capture-envelope), or at
     partial registration if alignment itself is incomplete. A refusal is the
     contract; a published mesh would be a failure.

Only the command's own output is inspected. The script never reads a vault.
Exit code 0 iff every check passes. `--only positive|negative` runs one
subcase (same checks, same order within the subcase); the default `all`
runs both sequentially exactly as before. CTest registers the subcases as
separate tests so a suite scheduler can overlap them; the subcases share
no state (separate fresh captures and output directories).
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

IMG_EXT = {".png"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def texture_terms(rng):
    terms = []
    for freq in (1.0, 2.3, 4.7, 9.1):
        for channel in range(3):
            weight = rng.normal(size=3)
            weight = weight / (np.linalg.norm(weight) + 1e-12) * freq
            terms.append((channel, weight, rng.uniform(0, 2 * math.pi),
                          0.55 / 1.6 ** (len(terms) // 3)))
    return terms


def render_sphere(out_dir, seed, views, elevations, size=224, focal_factor=1.15,
                  distance=3.2, speckle=24.0):
    rng = np.random.default_rng(seed)
    terms = texture_terms(rng)
    per_ring = views // len(elevations)
    if per_ring * len(elevations) != views:
        raise SystemExit("views must divide evenly across elevations")
    directions = []
    offsets = [0.0, 15.0, 0.0, 10.0, 20.0]
    for ring, elevation in enumerate(elevations):
        elevation = math.radians(elevation)
        for step in range(per_ring):
            azimuth = math.radians(offsets[ring % len(offsets)] +
                                   360.0 * step / per_ring)
            directions.append([math.cos(elevation) * math.cos(azimuth),
                               math.sin(elevation),
                               math.cos(elevation) * math.sin(azimuth)])
    directions = np.array(directions)
    directions += rng.normal(scale=math.radians(1.5), size=directions.shape)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    names = [hashlib.sha256(f"{seed}:{index}".encode()).hexdigest()[:16] + ".png"
             for index in range(views)]
    os.makedirs(out_dir, exist_ok=True)
    focal = focal_factor * size
    cx = cy = (size - 1) / 2.0
    us, vs = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    dc = np.stack([(us.ravel() - cx) / focal, (vs.ravel() - cy) / focal,
                   np.ones(size * size)], axis=1)
    dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    order = rng.permutation(views)
    for index in range(views):
        distance_here = distance * (1 + rng.uniform(-0.04, 0.04))
        centre = directions[index] * distance_here
        forward = -centre / np.linalg.norm(centre)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = np.stack([right, -up, forward], axis=0)
        world = dc @ rotation
        projection = world @ centre
        constant = float(centre @ centre) - 1.0
        disc = projection * projection - constant
        hit = disc > 0
        distance_ray = np.where(hit, -projection - np.sqrt(np.maximum(disc, 0)), np.inf)
        distance_ray = np.where(distance_ray > 0, distance_ray, np.inf)
        image = np.zeros((size * size, 3))
        visible = np.isfinite(distance_ray)
        if visible.any():
            points = centre + world[visible] * distance_ray[visible, None]
            albedo = np.zeros((len(points), 3))
            scaled = points * speckle
            for channel, weight, phase, amplitude in terms:
                albedo[:, channel] += amplitude * np.cos(scaled @ weight + phase)
            image[visible] = np.clip(0.35 + 0.65 * albedo, 0.02, 0.98)
        image = np.clip(image.reshape(size, size, 3) +
                        rng.normal(scale=0.004, size=(size, size, 3)), 0, 1)
        Image.fromarray((image * 255).round().astype(np.uint8)).save(
            os.path.join(out_dir, names[int(order[index])]))
    return out_dir


def run_photos(exe, images, out):
    if os.path.exists(out):
        raise SystemExit(f"refusing existing output {out}")
    env = dict(os.environ)
    intel = r"C:\Program Files (x86)\Intel\oneAPI\2026.1\bin"
    if os.path.isdir(intel):
        env["PATH"] = intel + os.pathsep + env.get("PATH", "")
    proc = subprocess.run([exe, "photos", "--images", images, "--output", out,
                           "--device", "cpu", "--json"],
                          capture_output=True, text=True, env=env, timeout=2400)
    report = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            report = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    return proc.returncode, report, proc


def check(name, condition, detail):
    print(f"{'PASS' if condition else 'FAIL'}  {name}: {detail}")
    return bool(condition)


def _positive(exe, work):
    """Positive capture checks; returns failure count (unchanged checks)."""
    failures = 0
    # Positive: 48 views, three elevation bands, full coverage. Sixteen views
    # per band keep the nearest-neighbour spacing at 22.5 degrees, which gives
    # the acceptance fixture enough match support at a modest 224 px.
    positive_root = tempfile.mkdtemp(prefix="photos-positive-", dir=work)
    images = render_sphere(os.path.join(positive_root, "images"), seed=8801,
                           views=48, elevations=(-55.0, 0.0, 55.0))
    files = sorted(name for name in os.listdir(images)
                   if os.path.splitext(name)[1].lower() in IMG_EXT)
    rc, report, proc = run_photos(exe, images, os.path.join(positive_root, "out"))
    failures += not check("positive command exits 0", rc == 0,
                          f"rc={rc} stderr={proc.stderr.strip()[-400:]}")
    failures += not check("positive JSON is present", report is not None,
                          "photos.json report parsed")
    if report is not None:
        failures += not check("positive ok", report.get("ok") is True,
                              f"ok={report.get('ok')} reason={report.get('reason')}")
        failures += not check("positive registered every view",
                              report.get("align", {}).get("registered") == len(files),
                              f"{report.get('align', {}).get('registered')}/{len(files)}")
        envelope = report.get("capture_envelope", {})
        failures += not check("positive envelope passes", envelope.get("passed") is True,
                              f"nn={envelope.get('nearest_neighbor_max_deg')} "
                              f"cover={envelope.get('covering_radius_deg')}")
        reconstruct_info = report.get("reconstruct", {})
        failures += not check(
            "positive measured policy is recorded",
            reconstruct_info.get("depth_range") == "cloud-v1" and
            reconstruct_info.get("debris_cleanup") == "debris-v1" and
            reconstruct_info.get("keep_largest_component") is False and
            reconstruct_info.get("export_policy") == "preserve" and
            reconstruct_info.get("refine_occ") is True and
            reconstruct_info.get("extract_min_weight") == 0.1 and
            reconstruct_info.get("voxel_scale") == 1.75,
            f"depth_range={reconstruct_info.get('depth_range')} "
            f"debris={reconstruct_info.get('debris_cleanup')} "
            f"keep_largest={reconstruct_info.get('keep_largest_component')} "
            f"export={reconstruct_info.get('export_policy')} "
            f"refine_occ={reconstruct_info.get('refine_occ')} "
            f"min_weight={reconstruct_info.get('extract_min_weight')} "
            f"voxel_scale={reconstruct_info.get('voxel_scale')}")
        pn = report.get("photometric_normalization", {})
        failures += not check(
            "positive photos-v6 alignment, photometric and surface policy are recorded",
            report.get("policy") == "photos-v6" and
            report.get("publication_policy") == "surface-quality-v1" and
            report.get("feature_contrast") is True and
            report.get("feature_contrast_applied") is True and
            report.get("feature_contrast_threshold") == 99999 and
            report.get("rank_reproj") is True and
            report.get("subject_mode") == "off" and
            report.get("subject_handoff_used") is False and
            report.get("two_view_min_inliers") == 12 and
            report.get("pnp_min_inliers") == 8 and
            isinstance(pn, dict) and pn.get("enabled") is True and
            pn.get("applied") is True and
            isinstance(pn.get("source_manifest"), str) and
            os.path.isfile(pn.get("source_manifest", "")) and
            isinstance(report.get("surface_quality"), dict) and
            report.get("surface_quality", {}).get("passed") is True,
            f"policy={report.get('policy')} fc={report.get('feature_contrast')} "
            f"applied={report.get('feature_contrast_applied')} "
            f"threshold={report.get('feature_contrast_threshold')} "
            f"rank_reproj={report.get('rank_reproj')} "
            f"subject={report.get('subject_mode')} "
            f"two_view_min={report.get('two_view_min_inliers')} "
            f"pnp_min={report.get('pnp_min_inliers')} "
            f"photometric={pn} surface={report.get('surface_quality')}")
        run = os.path.join(positive_root, "out", "run")
        if os.path.isdir(run):
            with open(os.path.join(run, "manifest.json")) as f:
                manifest = json.load(f)
            with open(os.path.join(run, "run-provenance.json")) as f:
                provenance = json.load(f)
            with open(os.path.join(run, "extract-debris.json")) as f:
                debris = json.load(f)
            failures += not check("published run identity and debris policy",
                                  os.path.samefile(manifest["run"]["directory"], run) and
                                  os.path.samefile(provenance["run"], run) and
                                  debris["policy"]["keep_largest_only"] is False,
                                  f"manifest={manifest['run']['directory']} provenance={provenance['run']}")
        audit_path = os.path.join(run, "audit.json")
        glb_path = os.path.join(run, "model.glb")
        mesh_path = os.path.join(run, "mesh.ply")
        failures += not check("positive published mesh and GLB",
                              os.path.isfile(mesh_path) and os.path.isfile(glb_path),
                              f"mesh={os.path.isfile(mesh_path)} glb={os.path.isfile(glb_path)}")
        if os.path.isfile(audit_path):
            audit = json.load(open(audit_path))
            failures += not check("positive audit has one dominant component",
                                  audit.get("components", 999) <= 20 and
                                  audit.get("largest_component_face_fraction", 0) >= 0.90,
                                  f"components={audit.get('components')} "
                                  f"largest={audit.get('largest_component_face_fraction')}")
            failures += not check("positive audit publishes triangles",
                                  audit.get("triangles", 0) > 1000,
                                  f"triangles={audit.get('triangles')}")
        export = report.get("artifacts", {}).get("export.json", {})
        if os.path.isfile(os.path.join(run, "export.json")):
            sidecar = json.load(open(os.path.join(run, "export.json")))
            failures += not check("positive export is preserve with no inferred fill",
                                  sidecar.get("policy") == "preserve" and
                                  sidecar.get("inferred_faces") == 0,
                                  f"policy={sidecar.get('policy')} "
                                  f"inferred={sidecar.get('inferred_faces')}")
        for name in ("mesh.ply", "model.glb", "export.json", "audit.json", "extract-debris.json"):
            record = report.get("artifacts", {}).get(name, {})
            path = os.path.join(run, name)
            failures += not check(f"positive {name} exists", os.path.isfile(path), path)
            if os.path.isfile(path):
                actual = sha256_file(path)
                failures += not check(f"positive {name} hash is bound",
                                      record.get("sha256") == actual,
                                      f"recorded={record.get('sha256')} actual={actual}")
        failures += not check("positive debris record exists",
                              os.path.isfile(os.path.join(run, "extract-debris.json")),
                              "extract-debris.json")


    return failures


def _negative(exe, work):
    """Negative capture checks; returns failure count (unchanged checks)."""
    failures = 0
    # Negative: two elevation bands leave the bottom cap unseen.
    negative_root = tempfile.mkdtemp(prefix="photos-negative-", dir=work)
    negative_images = render_sphere(os.path.join(negative_root, "images"), seed=8802,
                                    views=24, elevations=(-18.0, 28.0))
    rc2, report2, proc2 = run_photos(exe, negative_images,
                                     os.path.join(negative_root, "out"))
    failures += not check("negative command refuses", rc2 != 0, f"rc={rc2}")
    if report2 is not None:
        stage = report2.get("failed_stage")
        failures += not check("negative refusal is named",
                              stage in ("capture-envelope", "align"),
                              f"failed_stage={stage} reason={report2.get('reason')}")
        if stage == "capture-envelope":
            envelope = report2.get("capture_envelope", {})
            failures += not check("negative covering radius is measured over the bound",
                                  envelope.get("covering_radius_deg", 0) > 35.0,
                                  f"cover={envelope.get('covering_radius_deg')}")
    failures += not check("negative publishes no mesh",
                          not os.path.isfile(os.path.join(negative_root, "out", "run",
                                                         "mesh.ply")),
                          "no run/mesh.ply")


    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", required=True)
    parser.add_argument("--work", required=True)
    parser.add_argument("--only", choices=["all", "positive", "negative"], default="all",
                        help="run one subcase only (default all: both, in order, "
                             "exactly as before; CTest registers the subcases as "
                             "separate tests so they can be scheduled in parallel)")
    args = parser.parse_args()
    exe = os.path.abspath(args.exe)
    os.makedirs(args.work, exist_ok=True)
    failures = 0
    if args.only in ("all", "positive"):
        failures += _positive(exe, args.work)
    if args.only in ("all", "negative"):
        failures += _negative(exe, args.work)
    print(f"photos acceptance: {failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
