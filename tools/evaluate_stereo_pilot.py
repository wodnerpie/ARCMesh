"""Offline ETH3D evaluation adapter for the T032 stereo pilot.

The native pilot (`tools/stereo_pilot.cpp`) writes its coarse camera-z grid as
`depth.csv` with the fixed header `x,y,baseline_z,refined_z,valid`. This adapter
turns such a grid into disparity errors against the published ETH3D ground truth
of the same scene, at the *original* image resolution, for both the baseline and
the refined depth. It is an offline analysis tool: it never calls the native
tool, never trains anything, never feeds ground truth into a prediction path, and
makes no official benchmark claim. The labels under
`data/t032-eth3d-eval/labels_eval_only` are an evaluation-only pair of scenes.

Transformations, in order:

1. Grid. The CSV must be complete: every (x, y) of a width x height grid exactly
   once, with integer coordinates and no duplicates. A row-major file and any
   coordinate-ordered file are both accepted; the layout is reported, not
   assumed.
2. Reference position. A coarse cell is a box average over the working scale, so
   its centre in original pixel-centre coordinates is
       px = (x + 0.5) / scale - 0.5,   py = (y + 0.5) / scale - 0.5
   with one scalar scale for both axes, which is what the ARC Mesh dense pipeline
   uses: it scales the camera intrinsics by the level fraction, so x and y share
   it. The exact fraction is grid_width / image_width, because pyramid level
   widths round up, so --scale is accepted when it agrees with that to within one
   original pixel. Pass the prediction summary's exact level scale rather than a
   nominal 0.25.
3. Ground-truth disparity. `disp0GT.pfm` is a grayscale PFM: the sign of its
   scale factor selects the byte order (the published ETH3D inputs carry -1,
   little endian) and its rows are stored bottom-up, so they are flipped once on
   read. +inf marks an invalid pixel. `mask0nocc.png` marks a pixel with 255 when
   its correspondence is not occluded. A grid centre is *GT-eligible* when every
   contributing original pixel (weight > 0, so a half-pixel position needs four)
   is inside the image, marked 255 and holds a finite non-negative disparity;
   the ground truth is then sampled bilinearly there. Otherwise the centre is
   skipped and counted: no weight is renormalised, no value is clamped and
   nothing is filled in. Eligibility is decided for every centre whatever the
   prediction says, so it is a denominator, not a filter on the scored set.
4. Prediction. Both depth columns are camera-z metres, and the published
   calibration turns them into an original-resolution disparity:
       d = focal_x * (baseline_mm * 1e-3) / Z_m - doffs
   The same focal length, baseline and principal-point offset the ground truth
   was captured with.
5. Comparison. A GT-eligible centre is *scored* when its row is valid, so both
   methods are scored on exactly the same cells, reported as
   coverage_of_gt_eligible = scored / gt_eligible. The error is
   |d_predicted - d_ground_truth| in original pixels, and it is never clipped,
   filtered by magnitude or masked out, so the maximum and the count above one
   pixel are reported next to the mean and the median.

A single JSON document goes to stdout; diagnostics go to stderr and a validation
failure exits with status 2. Only the Python standard library and Pillow are
used.
"""

import argparse
import json
import math
import statistics
import struct
import sys
from pathlib import Path

from PIL import Image

GRID_HEADER = "x,y,baseline_z,refined_z,valid"
NOCC_VALUE = 255
INVALID_GT_MARKER = "non-finite (+inf marks an invalid ETH3D pixel) or negative"
# Fixed by the evaluation contract, not tuned against these scenes.
LARGE_ERROR_PX = 1.0
# Pyramid level widths round up, so an exact level scale still differs from the
# nominal one by less than one original pixel.
SCALE_TOLERANCE_PX = 1.0


class EvaluationError(Exception):
    """A validation failure: no JSON is printed and the tool exits with status 2."""


def require(condition, message):
    if not condition:
        raise EvaluationError(message)


def ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def parse_index(text, path, number, name):
    token = text.strip()
    require(token.isdigit(), f"{path}:{number}: {name} must be a non-negative integer, got '{token}'.")
    return int(token)


def parse_number(text, path, number, name):
    token = text.strip()
    try:
        return float(token)
    except ValueError:
        raise EvaluationError(f"{path}:{number}: {name} must be a number, got '{token}'.") from None


def parse_grid(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        lines = stream.read().splitlines()
    require(lines, f"{path}: the grid file is empty.")
    header = lines[0].strip()
    require(header == GRID_HEADER,
            f"{path}: header must be exactly '{GRID_HEADER}', got '{header}'.")
    rows = []
    seen = set()
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = line.split(",")
        require(len(fields) == 5, f"{path}:{number}: expected 5 fields, got {len(fields)}.")
        x = parse_index(fields[0], path, number, "x")
        y = parse_index(fields[1], path, number, "y")
        baseline_z = parse_number(fields[2], path, number, "baseline_z")
        refined_z = parse_number(fields[3], path, number, "refined_z")
        valid = parse_index(fields[4], path, number, "valid")
        require(valid in (0, 1), f"{path}:{number}: valid must be 0 or 1, got {valid}.")
        require((x, y) not in seen, f"{path}:{number}: duplicate coordinate ({x}, {y}).")
        seen.add((x, y))
        if valid == 1:
            for name, depth in (("baseline_z", baseline_z), ("refined_z", refined_z)):
                require(math.isfinite(depth) and depth > 0.0,
                        f"{path}:{number}: {name} must be finite and positive for a valid cell, "
                        f"got {fields[2] if name == 'baseline_z' else fields[3]}.")
        rows.append((x, y, baseline_z, refined_z, valid))
    require(rows, f"{path}: the grid has no rows.")
    width = max(row[0] for row in rows) + 1
    height = max(row[1] for row in rows) + 1
    require(len(rows) == width * height,
            f"{path}: {len(rows)} rows for a complete {width}x{height} grid "
            f"({width * height} cells); every cell must appear exactly once.")
    layout = "row-major"
    position = 0
    for y in range(height):
        for x in range(width):
            if rows[position][0] != x or rows[position][1] != y:
                layout = "coordinate-indexed"
                break
            position += 1
        if layout != "row-major":
            break
    return {"width": width, "height": height, "entries": len(rows), "layout": layout,
            "rows": rows, "valid_cells": sum(1 for row in rows if row[4] == 1)}


def parse_camera(raw, path, number, name):
    require(raw.startswith("[") and raw.endswith("]"),
            f"{path}:{number}: {name} must be a bracketed 3x3 matrix, got '{raw}'.")
    rows = [row.split() for row in raw[1:-1].split(";")]
    require(len(rows) == 3 and all(len(row) == 3 for row in rows),
            f"{path}:{number}: {name} must be a 3x3 matrix, got '{raw}'.")
    matrix = [[parse_number(token, path, number, name) for token in row] for row in rows]
    for row in matrix:
        for value in row:
            require(math.isfinite(value), f"{path}:{number}: {name} has a non-finite entry.")
    return matrix


def parse_calibration(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        lines = stream.read().splitlines()
    entries = {}
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        key, separator, raw = stripped.partition("=")
        require(separator == "=", f"{path}:{number}: expected key=value, got '{stripped}'.")
        key = key.strip()
        require(key not in entries, f"{path}:{number}: duplicate key '{key}'.")
        if key in ("cam0", "cam1"):
            entries[key] = parse_camera(raw.strip(), path, number, key)
        else:
            entries[key] = parse_number(raw, path, number, key)
    for name in ("cam0", "baseline", "doffs"):
        require(name in entries, f"{path}: missing the '{name}' entry.")
    focal_x = entries["cam0"][0][0]
    baseline_mm = entries["baseline"]
    doffs = entries["doffs"]
    require(math.isfinite(focal_x) and focal_x > 0.0,
            f"{path}: cam0 focal length must be finite and positive, got {focal_x}.")
    require(math.isfinite(baseline_mm) and baseline_mm > 0.0,
            f"{path}: baseline must be finite and positive millimetres, got {baseline_mm}.")
    require(math.isfinite(doffs), f"{path}: doffs must be finite, got {doffs}.")
    calibration = {
        "focal_x_px": focal_x,
        "baseline_mm": baseline_mm,
        "baseline_m": baseline_mm * 1e-3,
        "doffs_px": doffs,
    }
    for name in ("width", "height"):
        if name in entries:
            value = entries[name]
            require(math.isfinite(value) and value > 0.0 and value == int(value),
                    f"{path}: {name} must be a positive integer, got {value}.")
            calibration[f"{name}_px"] = int(value)
    return calibration


def read_pfm(path):
    with path.open("rb") as stream:
        identifier = stream.readline().rstrip(b"\r\n")
        require(identifier == b"Pf",
                f"{path}: expected the grayscale PFM header 'Pf', got {identifier!r}.")
        dimensions = stream.readline().split()
        require(len(dimensions) == 2,
                f"{path}: expected '<width> <height>' after the header, got {dimensions!r}.")
        try:
            width, height = int(dimensions[0]), int(dimensions[1])
        except ValueError:
            raise EvaluationError(
                f"{path}: width and height must be integers, got {dimensions!r}.") from None
        require(width > 0 and height > 0,
                f"{path}: width and height must be positive, got {width}x{height}.")
        scale_text = stream.readline().strip()
        try:
            scale = float(scale_text)
        except ValueError:
            raise EvaluationError(
                f"{path}: the scale line must be a number, got {scale_text!r}.") from None
        require(math.isfinite(scale) and scale != 0.0,
                f"{path}: the scale must be finite and non-zero, got {scale}.")
        # The sign of the scale is the byte-order flag: negative means little endian.
        order = "<" if scale < 0.0 else ">"
        payload = stream.read()
        count = width * height
        require(len(payload) == 4 * count,
                f"{path}: expected {4 * count} data bytes for {count} samples, got {len(payload)}.")
        values = struct.unpack(order + str(count) + "f", payload)
    # PFM rows are bottom-up; flip once into top-down row-major order.
    pixels = []
    for row in range(height - 1, -1, -1):
        start = row * width
        pixels.extend(values[start:start + width])
    return {"width": width, "height": height, "scale": scale,
            "byte_order": "little" if order == "<" else "big", "pixels": pixels}


def read_mask(path, width, height):
    try:
        with Image.open(path) as image:
            image.load()
            converted = image.convert("L")
            mask_width, mask_height = converted.size
            pixels = converted.tobytes()
    except OSError as error:
        raise EvaluationError(f"{path}: cannot read the PNG mask ({error}).") from None
    require((mask_width, mask_height) == (width, height),
            f"{path}: mask is {mask_width}x{mask_height}, ground truth is {width}x{height}.")
    return {"width": mask_width, "height": mask_height, "pixels": pixels}


def sample_disparity(truth, mask, px, py):
    """Bilinear ground-truth disparity at (px, py), or why it is unavailable.

    Returns (value, status) with status "ok", "outside", "masked" or "invalid".
    Only contributing neighbours (weight > 0) are required, so a sample that
    lands exactly on an integer row or column needs two pixels, not four.
    """
    width = truth["width"]
    height = truth["height"]
    x0 = math.floor(px)
    y0 = math.floor(py)
    fraction_x = px - x0
    fraction_y = py - y0
    total = 0.0
    for offset_y, weight_y in ((0, 1.0 - fraction_y), (1, fraction_y)):
        for offset_x, weight_x in ((0, 1.0 - fraction_x), (1, fraction_x)):
            weight = weight_x * weight_y
            if weight <= 0.0:
                continue
            x = x0 + offset_x
            y = y0 + offset_y
            if x < 0 or y < 0 or x >= width or y >= height:
                return None, "outside"
            index = y * width + x
            if mask["pixels"][index] != NOCC_VALUE:
                return None, "masked"
            value = truth["pixels"][index]
            if not math.isfinite(value) or value < 0.0:
                return None, "invalid"
            total += weight * value
    return total, "ok"


def summarize(errors):
    if not errors:
        return {"evaluated": 0, "mae_px": None, "median_abs_error_px": None,
                "abs_error_gt_1px": 0, "fraction_abs_error_gt_1px": None,
                "max_abs_error_px": None}
    large = sum(1 for error in errors if error > LARGE_ERROR_PX)
    return {
        "evaluated": len(errors),
        "mae_px": sum(errors) / len(errors),
        "median_abs_error_px": statistics.median(errors),
        "abs_error_gt_1px": large,
        "fraction_abs_error_gt_1px": large / len(errors),
        "max_abs_error_px": max(errors),
    }


def evaluate(args):
    require(math.isfinite(args.scale) and args.scale > 0.0,
            f"--scale must be finite and positive, got {args.scale}.")
    grid = parse_grid(args.grid)
    calibration = parse_calibration(args.calib)
    truth = read_pfm(args.gt)
    mask = read_mask(args.mask, truth["width"], truth["height"])
    for key in ("width_px", "height_px"):
        if key in calibration:
            dimension = key[:-3]
            require(calibration[key] == truth[dimension],
                    f"{args.calib}: {dimension} {calibration[key]} does not match the "
                    f"ground truth {truth[dimension]}.")

    scale = args.scale
    # Pyramid level widths round up, so the exact sampling fraction is the grid width
    # over the full width; the nominal scale is accepted when it is within one original
    # pixel of it and rejected otherwise, which is what catches a grid paired with the
    # wrong level.
    implied_scale = grid["width"] / truth["width"]
    require(abs(scale - implied_scale) * truth["width"] <= SCALE_TOLERANCE_PX,
            f"--scale {scale}: a {grid['width']}-cell grid over {truth['width']} pixels "
            f"implies level scale {implied_scale:.6f}; the difference exceeds one original "
            f"pixel.")
    focal_x = calibration["focal_x_px"]
    baseline_m = calibration["baseline_m"]
    doffs = calibration["doffs_px"]
    skip_reason = {"outside": "outside_gt", "masked": "masked", "invalid": "invalid_gt_disparity"}
    skipped = {"outside_gt": 0, "masked": 0, "invalid_gt_disparity": 0, "prediction_invalid": 0}
    baseline_errors = []
    refined_errors = []
    gt_eligible = 0
    for (x, y, baseline_z, refined_z, valid) in grid["rows"]:
        px = (x + 0.5) / scale - 0.5
        py = (y + 0.5) / scale - 0.5
        value, status = sample_disparity(truth, mask, px, py)
        if status != "ok":
            skipped[skip_reason[status]] += 1
            continue
        # GT-eligible whatever the prediction says: this is the coverage denominator.
        gt_eligible += 1
        if valid == 0:
            skipped["prediction_invalid"] += 1
            continue
        baseline_errors.append(abs(focal_x * baseline_m / baseline_z - doffs - value))
        refined_errors.append(abs(focal_x * baseline_m / refined_z - doffs - value))

    scored = len(baseline_errors)
    require(len(refined_errors) == scored,
            "the two methods were not scored on the same cells.")
    return {
        "schema": "t032-eth3d-offline-eval/1",
        "tool": "tools/evaluate_stereo_pilot.py",
        "evaluation_only": True,
        "official_benchmark_claim": False,
        "inputs": {"grid": str(args.grid), "calib": str(args.calib), "gt": str(args.gt),
                   "mask": str(args.mask), "scale": scale},
        "grid": {"width": grid["width"], "height": grid["height"],
                 "layout": grid["layout"], "implied_scale": implied_scale},
        "calibration": calibration,
        "ground_truth": {"width": truth["width"], "height": truth["height"],
                         "pfm_scale": truth["scale"], "pfm_byte_order": truth["byte_order"],
                         "row_order": "bottom-up (flipped to top-down on read)",
                         "invalid_marker": INVALID_GT_MARKER},
        "mask": {"width": mask["width"], "height": mask["height"], "valid_value": NOCC_VALUE},
        "counts": {
            "grid_entries": grid["entries"],
            "valid_cells": grid["valid_cells"],
            "gt_eligible": gt_eligible,
            "scored": scored,
            "coverage_of_gt_eligible": ratio(scored, gt_eligible),
            "coverage_of_grid": ratio(scored, grid["entries"]),
            "skipped": skipped,
        },
        "methods": {"baseline": summarize(baseline_errors),
                    "refined": summarize(refined_errors)},
        "notes": [
            "Offline evaluation only: the labels are an evaluation-only pair of scenes and "
            "no official ETH3D or leaderboard number is claimed.",
            "Cell centres map as (i + 0.5) / scale - 0.5 with one scalar scale for both "
            "axes, which is the ARC Mesh dense pipeline's camera/intrinsics scale.",
            "gt_eligible counts every grid centre with nocc (255) and finite non-negative "
            "ground truth, whatever the prediction says; scored = gt_eligible and a valid "
            "prediction, so coverage_of_gt_eligible = scored / gt_eligible.",
            "Predictions use d = focal_x * (baseline_mm * 1e-3) / Z_m - doffs; both methods "
            "are scored on the identical set, errors are not clipped or filtered, and no "
            "threshold here was tuned against these scenes.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate a T032 pilot camera-z grid against ETH3D ground truth.")
    parser.add_argument("--grid", type=Path, required=True,
                        help=f"native pilot depth.csv ('{GRID_HEADER}')")
    parser.add_argument("--calib", type=Path, required=True, help="ETH3D calib.txt of the scene")
    parser.add_argument("--gt", type=Path, required=True,
                        help="disp0GT.pfm (grayscale, evaluation-only labels)")
    parser.add_argument("--mask", type=Path, required=True,
                        help="mask0nocc.png (255 marks a non-occluded pixel)")
    parser.add_argument("--scale", type=float, required=True,
                        help="exact level scale, grid width / full width (nominal 0.25 is "
                             "accepted within one original pixel)")
    args = parser.parse_args(argv)
    try:
        result = evaluate(args)
    except EvaluationError as error:
        print(f"evaluate_stereo_pilot: {error}", file=sys.stderr)
        return 2
    except OSError as error:
        print(f"evaluate_stereo_pilot: cannot read an input ({error})", file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
