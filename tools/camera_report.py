#!/usr/bin/env python3
"""Camera-only admission report for a COLMAP text model.

This is the offline adapter for the fixed benchmark profile.  It reuses the
camera math of the accepted development evaluator
(`dataset-admission-recovery-.../tools/evaluate_cpu_admission.py`) but stops at
the camera gate: no mesh, topology or object crop is read.  The workflow's
camera report schema is written after checking the frozen reference, the
ordered frame set and the align receipt.

The tool never reads an image or a scanner/truth mesh.  It reads cameras.txt,
images.txt, the reference JSON and a receipt file.

Camera models and parameter layouts follow `src/colmap/model.cpp` and the
exporter in `src/sfm/model.cpp`:

  SIMPLE_PINHOLE  f, cx, cy
  PINHOLE         fx, fy, cx, cy
  SIMPLE_RADIAL   f, cx, cy, k1
  RADIAL          f, cx, cy, k1, k2
  OPENCV          fx, fy, cx, cy, k1, k2, p1, p2

Intrinsics are bound to each registered image through its CAMERA_ID; the
report keeps the frozen schema and metrics.  Blank POINTS2D rows are part of
the COLMAP two-line image record (the exporter writes one when an image has no
tracked features) and are preserved, not discarded.  Malformed or degenerate
models and references fail closed before a report is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "arcmesh-camera-admission-report-v1"

# Parameter names and exact counts from src/colmap/model.cpp mapCamera().
CAMERA_MODELS: dict[str, tuple[str, ...]] = {
    "SIMPLE_PINHOLE": ("f", "cx", "cy"),
    "PINHOLE": ("fx", "fy", "cx", "cy"),
    "SIMPLE_RADIAL": ("f", "cx", "cy", "k1"),
    "RADIAL": ("f", "cx", "cy", "k1", "k2"),
    "OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"),
}


class ReportError(RuntimeError):
    """Refusal produced before a camera report is written."""


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
    except OSError as error:
        raise ReportError(f"cannot read {path}: {error}") from error
    return digest.hexdigest()


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ReportError(f"{label} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label} must be a number") from error
    if not math.isfinite(result):
        raise ReportError(f"{label} must be finite")
    return result


def _int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise ReportError(f"{label} must be an integer")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ReportError(f"{label} must be an integer") from error
    if not math.isfinite(result) or result != int(result):
        raise ReportError(f"{label} must be an integer")
    return int(result)


def _read_lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as error:
        raise ReportError(f"cannot read {path}: {error}") from error


def parse_cameras(path: Path) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for number, line in enumerate(_read_lines(path), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) < 5:
            raise ReportError(f"cameras.txt:{number}: malformed camera header")
        camera_id = _int(parts[0], f"cameras.txt:{number}: CAMERA_ID")
        if camera_id <= 0:
            raise ReportError(f"cameras.txt:{number}: CAMERA_ID must be positive")
        model = parts[1]
        if model not in CAMERA_MODELS:
            raise ReportError(
                f"cameras.txt:{number}: unsupported camera model {model!r}; "
                f"supported models are {', '.join(sorted(CAMERA_MODELS))}"
            )
        width = _int(parts[2], f"cameras.txt:{number}: width")
        height = _int(parts[3], f"cameras.txt:{number}: height")
        if width <= 0 or height <= 0:
            raise ReportError(f"cameras.txt:{number}: camera dimensions must be positive")
        expected = CAMERA_MODELS[model]
        params = [_finite(item, f"cameras.txt:{number}: parameter") for item in parts[4:]]
        if len(params) != len(expected):
            raise ReportError(
                f"cameras.txt:{number}: {model} expects {len(expected)} parameters "
                f"({', '.join(expected)}), got {len(params)}"
            )
        focal_components = [
            params[index] for index, name in enumerate(expected) if name in ("f", "fx", "fy")
        ]
        if any(value <= 0.0 for value in focal_components):
            raise ReportError(f"cameras.txt:{number}: focal length must be positive")
        if camera_id in out:
            raise ReportError(f"cameras.txt:{number}: duplicate CAMERA_ID {camera_id}")
        out[camera_id] = {
            "model": model,
            "width": width,
            "height": height,
            "params": params,
        }
    if not out:
        raise ReportError("cameras.txt: no cameras were loaded")
    return out


def parse_images(path: Path) -> dict[str, dict]:
    # Comment lines are not records.  Blank lines inside an image record are the
    # POINTS2D row of an image with no tracked features and MUST stay in place so
    # the two-line record alignment is preserved.
    body = [
        line
        for line in _read_lines(path)
        if not line.lstrip().startswith("#")
    ]
    if len(body) % 2 != 0:
        raise ReportError("images.txt: truncated two-line image record")
    out: dict[str, dict] = {}
    ids: set[int] = set()
    for index in range(0, len(body), 2):
        header = body[index]
        observations = body[index + 1]
        number = index + 1
        if not header.strip():
            raise ReportError(f"images.txt:{number}: blank image header")
        parts = header.split(maxsplit=9)
        if len(parts) < 10:
            raise ReportError(f"images.txt:{number}: malformed image header")
        image_id = _int(parts[0], f"images.txt:{number}: IMAGE_ID")
        if image_id <= 0:
            raise ReportError(f"images.txt:{number}: IMAGE_ID must be positive")
        if image_id in ids:
            raise ReportError(f"images.txt:{number}: duplicate IMAGE_ID {image_id}")
        ids.add(image_id)
        q = [_finite(item, f"images.txt:{number}: quaternion") for item in parts[1:5]]
        t = [_finite(item, f"images.txt:{number}: translation") for item in parts[5:8]]
        camera_id = _int(parts[8], f"images.txt:{number}: CAMERA_ID")
        if camera_id <= 0:
            raise ReportError(f"images.txt:{number}: CAMERA_ID must be positive")
        name = parts[9].strip()
        if not name:
            raise ReportError(f"images.txt:{number}: image name is empty")
        if name in out:
            raise ReportError(f"images.txt:{number}: duplicate image name {name!r}")
        norm = math.sqrt(sum(value * value for value in q))
        if norm < 1e-12:
            raise ReportError(f"images.txt:{number}: image quaternion has zero norm")
        q = [value / norm for value in q]
        # scipy uses (x, y, z, w); COLMAP stores (w, x, y, z).
        try:
            r_wc = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        except ValueError as error:
            raise ReportError(f"images.txt:{number}: invalid quaternion: {error}") from error
        if not np.all(np.isfinite(r_wc)):
            raise ReportError(f"images.txt:{number}: non-finite camera rotation")
        # Validate the POINTS2D row even though camera admission does not use
        # observations.  A blank row is valid; non-blank rows are (X, Y, ID) triplets.
        if observations.strip():
            tokens = observations.split()
            if len(tokens) % 3 != 0:
                raise ReportError(f"images.txt:{number + 1}: malformed POINTS2D triplets")
            for offset in range(0, len(tokens), 3):
                _finite(tokens[offset], f"images.txt:{number + 1}: POINTS2D x")
                _finite(tokens[offset + 1], f"images.txt:{number + 1}: POINTS2D y")
                point_id = _int(tokens[offset + 2], f"images.txt:{number + 1}: POINT3D_ID")
                if point_id < -1:
                    raise ReportError(
                        f"images.txt:{number + 1}: POINT3D_ID must be -1 or positive"
                    )
        out[name] = {
            "image_id": image_id,
            "camera_id": camera_id,
            "R_wc": r_wc,
            "center": -r_wc.T @ np.array(t, dtype=float),
        }
    if not out:
        raise ReportError("images.txt: no images were loaded")
    return out


def load_reference(path: Path) -> dict:
    try:
        reference = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReportError(f"cannot read reference {path}: {error}") from error
    if not isinstance(reference, dict):
        raise ReportError("reference must be a JSON object")
    frames = reference.get("selected_frames")
    if not isinstance(frames, list) or not frames:
        raise ReportError("reference.selected_frames must be a non-empty list")
    if any(not isinstance(name, str) or not name for name in frames):
        raise ReportError("reference.selected_frames must contain non-empty strings")
    if len(set(frames)) != len(frames):
        raise ReportError("reference.selected_frames contains duplicates")
    count = len(frames)
    focal = _finite(reference.get("reference_focal_px"), "reference.reference_focal_px")
    if focal <= 0.0:
        raise ReportError("reference.reference_focal_px must be positive")
    principal = reference.get("reference_principal_point_px")
    if not isinstance(principal, list) or len(principal) != 2:
        raise ReportError("reference.reference_principal_point_px must be [x, y]")
    principal_values = [
        _finite(principal[0], "reference.reference_principal_point_px[0]"),
        _finite(principal[1], "reference.reference_principal_point_px[1]"),
    ]
    centers = reference.get("camera_centers_mm")
    if not isinstance(centers, list) or len(centers) != count:
        raise ReportError(
            "reference.camera_centers_mm length must match reference.selected_frames"
        )
    center_values = np.zeros((count, 3), dtype=float)
    for index, row in enumerate(centers):
        if not isinstance(row, list) or len(row) != 3:
            raise ReportError(f"reference.camera_centers_mm[{index}] must have 3 values")
        center_values[index] = [
            _finite(row[0], f"reference.camera_centers_mm[{index}][0]"),
            _finite(row[1], f"reference.camera_centers_mm[{index}][1]"),
            _finite(row[2], f"reference.camera_centers_mm[{index}][2]"),
        ]
    rotations = reference.get("camera_rotation_camera_to_world")
    if not isinstance(rotations, list) or len(rotations) != count:
        raise ReportError(
            "reference.camera_rotation_camera_to_world length must match "
            "reference.selected_frames"
        )
    rotation_values = np.zeros((count, 3, 3), dtype=float)
    for index, row in enumerate(rotations):
        if not isinstance(row, list) or len(row) != 3:
            raise ReportError(
                f"reference.camera_rotation_camera_to_world[{index}] must be 3x3"
            )
        for r in range(3):
            if not isinstance(row[r], list) or len(row[r]) != 3:
                raise ReportError(
                    f"reference.camera_rotation_camera_to_world[{index}] must be 3x3"
                )
            for c in range(3):
                rotation_values[index, r, c] = _finite(
                    row[r][c],
                    f"reference.camera_rotation_camera_to_world[{index}][{r}][{c}]",
                )
        matrix = rotation_values[index]
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-6) or not (
            abs(np.linalg.det(matrix) - 1.0) <= 1e-6
        ):
            raise ReportError(
                f"reference.camera_rotation_camera_to_world[{index}] is not a rotation"
            )
    return {
        "frames": frames,
        "focal": focal,
        "principal": principal_values,
        "centers": center_values,
        "rotations": rotation_values,
    }


def camera_values(camera: dict) -> tuple[float, float, float, float]:
    """Return (fx, fy, cx, cy) for one supported COLMAP camera record."""
    model = camera["model"]
    params = camera["params"]
    expected = CAMERA_MODELS[model]
    if len(params) != len(expected):
        raise ReportError(f"camera {model}: parameter count changed after parsing")
    values = dict(zip(expected, params))
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = values["f"]
    else:
        fx = values["fx"]
        fy = values["fy"]
    return fx, fy, values["cx"], values["cy"]


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    r = u @ np.diag(d) @ vt
    variance = float((src_c**2).sum() / len(src))
    if not math.isfinite(variance) or variance <= 0.0:
        raise ReportError("model camera centers are degenerate")
    scale = float((s * d).sum() / variance)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ReportError("alignment scale is not finite and positive")
    t = mu_dst - scale * r @ mu_src
    return scale, r, t


def rotation_angle_deg(left: np.ndarray, right: np.ndarray) -> float:
    value = (np.trace(left @ right.T) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(value)))))


def build_report(model_dir: Path, reference_path: Path, arm: str, receipt: Path) -> dict:
    reference = load_reference(reference_path)
    frames = reference["frames"]
    images = parse_images(model_dir / "images.txt")
    cameras = parse_cameras(model_dir / "cameras.txt")

    unknown_images = sorted(set(images) - set(frames))
    if unknown_images:
        raise ReportError(
            "model contains images outside the reference frame set: "
            + ", ".join(unknown_images[:8])
            + ("..." if len(unknown_images) > 8 else "")
        )
    for name, image in images.items():
        if image["camera_id"] not in cameras:
            raise ReportError(f"images.txt: image {name!r} references unknown CAMERA_ID")
    missing = [name for name in frames if name not in images]
    present = [name for name in frames if name in images]
    registered = len(present)

    # Bind intrinsics to each registered image's own camera.  Admission uses the
    # worst registered camera so a mixed or per-view camera file cannot hide a
    # bad camera behind the first record.  With no registered image the worst
    # camera is reported so a zero-registration model still fails closed.
    evaluated_names = present if present else list(images)
    focal_errors: list[float] = []
    principal_errors: list[float] = []
    used_cameras: list[dict] = []
    used_models: set[str] = set()
    for name in evaluated_names:
        camera = cameras[images[name]["camera_id"]]
        fx, fy, cx, cy = camera_values(camera)
        focal_errors.append(
            100.0 * max(abs(fx - reference["focal"]), abs(fy - reference["focal"]))
            / reference["focal"]
        )
        principal_errors.append(
            math.hypot(cx - reference["principal"][0], cy - reference["principal"][1])
        )
        used_cameras.append(camera)
        used_models.add(camera["model"])
    focal_error = max(focal_errors)
    principal_error = max(principal_errors)
    if not all(math.isfinite(value) for value in (focal_error, principal_error)):
        raise ReportError("camera metrics are not finite")

    if registered >= 3:
        src = np.array([images[name]["center"] for name in present], dtype=float)
        dst = np.array(
            [reference["centers"][frames.index(name)] for name in present], dtype=float
        )
        scale, r_sim, t_sim = umeyama(src, dst)
        aligned = (scale * (r_sim @ src.T)).T + t_sim
        center_rms = float(np.sqrt(np.mean(np.linalg.norm(aligned - dst, axis=1) ** 2)))
        rotations = []
        for name in present:
            index = frames.index(name)
            ref_r_cw = reference["rotations"][index]
            r_cw = images[name]["R_wc"].T
            rotations.append(rotation_angle_deg(r_sim @ r_cw, ref_r_cw))
        rotation_p90 = float(np.percentile(rotations, 90))
    else:
        center_rms = 1.0e9
        rotation_p90 = 1.0e9
    if not all(math.isfinite(value) for value in (center_rms, rotation_p90)):
        raise ReportError("alignment metrics are not finite")

    widths = {camera["width"] for camera in used_cameras}
    heights = {camera["height"] for camera in used_cameras}
    report = {
        "schema": SCHEMA,
        "arm": arm,
        "frame": {
            "image_count": len(frames),
            "image_names_sha256": hashlib.sha256(
                canonical_json(frames).encode("utf-8")
            ).hexdigest(),
            "reference_sha256": sha256_file(reference_path),
        },
        "registered_images": registered,
        "reference_images": len(frames),
        "focal_error_pct": focal_error,
        "principal_point_error_px": principal_error,
        "center_rms_mm": center_rms,
        "rotation_p90_deg": rotation_p90,
        "align_receipt_sha256": sha256_file(receipt),
        "align_image_count": len(images),
        "missing_frames": missing,
        "camera_model": (
            next(iter(used_models)) if len(used_models) == 1 else "MIXED"
        ),
        "width": next(iter(widths)) if len(widths) == 1 else max(widths),
        "height": next(iter(heights)) if len(heights) == 1 else max(heights),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = build_report(
            args.model.resolve(), args.reference.resolve(), args.arm, args.receipt.resolve()
        )
    except ReportError as error:
        print(f"camera_report refused: {error}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
