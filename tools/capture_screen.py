#!/usr/bin/env python3
"""Bounded CPU RGB-only capture matchability screen.

This is a pre-claim admission screen, not dense readiness and not a camera
solver.  It decodes the exact frozen RGB frames, extracts CPU SIFT features,
matches a bounded set of every unordered pair with the same ratio and
mutual-best rule as the native matcher reference, and measures 2D pair
consistency, connected support, texture, overlap and ambiguity.  It never runs
COLMAP, the native mapper, a mapper of any kind, a GPU workload, dense
readiness, a camera solve, triangulation or geometry.  It never reads a mask,
camera reference, truth mesh or evaluation tree and it produces no feedback
into the alignment algorithm.

The ratio/mutual rule is the audited native reference contract in
``src/sfm/matching.h``: ``ratioThreshold = 0.8`` on squared descriptor distance,
``requireMutualBest = true``, and an exhaustive unordered pair graph whose cap is
64 images.  The screen does not call the native matcher; it applies the same
agreed rule with OpenCV CPU SIFT and adds a bounded 2D homography/fundamental
RANSAC consistency check at the pair level.

Decision contract (``arcmesh-capture-screen-v1``):

``matchable``
    Every gate passes with a relative margin of at least ``MARGIN_BAND``.
    This adds no gate relaxation; it only means the screen did not refuse.

``refuse``
    At least one gate fails by more than ``MARGIN_BAND``.  ``reason`` names the
    failing evidence class: ``texture_poor``, ``insufficient_overlap`` or
    ``ambiguous``.

``abstain``
    At least one gate sits inside the margin band and none fails clearly.
    The caller must treat abstention as a pre-claim refusal, not as a pass.

Exit codes: 0 matchable, 1 refuse, 2 abstain, 3 error, 4 budget exceeded.

The screen is deliberately separate from ``arcmesh readiness``: it does not
sample depth observability from a solved model and says nothing about dense
reconstruction quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SCHEMA = "arcmesh-capture-screen-v1"
SCHEMA_V2 = "arcmesh-capture-screen-v2"
SCOPE = "cpu_rgb_only_capture_matchability"
POLICY_V1 = "canonical-640-v1"
POLICY_V2 = "source-multiscale-v2"

MAX_IMAGES = 64
MAX_LONG_SIDE = 640
MAX_FEATURES = 1000
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
MAX_PAIRS = MAX_IMAGES * (MAX_IMAGES - 1) // 2
DEFAULT_BUDGET_SECONDS = 300.0
MARGIN_BAND = 0.25

# Versioned v2 policy.  These values are frozen prospectively; a change needs a
# new schema/policy version and fresh synthetic controls, never a post-candidate
# edit.  The source frame is bounded, never cropped.  The feature budget follows
# the source area above the v1 calibration size and is capped so the exhaustive
# pair sweep stays bounded.  The canonical 640 copy is used only for the
# ambiguity floor; every other decision is made at source scale.
V2_MAX_LONG_SIDE = 3200
V2_MAX_PIXELS = 6_000_000
V2_BASE_PIXELS = 480 * 360
V2_BASE_FEATURES = 1000
V2_HARD_MAX_FEATURES = 4000
V2_WORK_BUDGET = 8_000_000_000
V2_CANONICAL_LONG_SIDE = 640
V2_STRONG_PAIR_MIN_INLIERS = 25

RATIO_THRESHOLD = 0.80
MUTUAL_BEST = True
RANSAC_MIN_MATCHES = 8
PAIR_MIN_INLIERS = 10
PAIR_MIN_INLIER_FRACTION = 0.30
HOMOGRAPHY_REPROJ_PX = 3.0
FUNDAMENTAL_REPROJ_PX = 2.0
RANSAC_MAX_ITERS = 2000
RANSAC_CONFIDENCE = 0.995

DEFAULT_GATES: dict[str, dict[str, Any]] = {
    "texture.keypoints_median": {
        "metric": "keypoints_median", "bound": "lower", "threshold": 180.0,
        "reason": "texture_poor",
    },
    "support.degree_min": {
        "metric": "degree_min", "bound": "lower", "threshold": 2.0,
        "reason": "insufficient_overlap",
    },
    "support.verified_pairs": {
        "metric": "verified_pairs", "bound": "lower", "threshold": None,
        "reason": "insufficient_overlap",
    },
    "overlap.inliers_median": {
        "metric": "inliers_median", "bound": "lower", "threshold": 25.0,
        "reason": "insufficient_overlap",
    },
    "overlap.inlier_fraction_median": {
        "metric": "inlier_fraction_median", "bound": "lower", "threshold": 0.35,
        "reason": "insufficient_overlap",
    },
    "overlap.matched_coverage_median": {
        "metric": "matched_coverage_median", "bound": "lower", "threshold": 0.10,
        "reason": "insufficient_overlap",
    },
    "ambiguity.second_support_median": {
        "metric": "second_support_median", "bound": "upper", "threshold": 0.25,
        "reason": "ambiguous",
    },
}

# The v2 policy keeps every v1 gate and adds two overlap floors that the v1
# controls did not need: a strong-edge connectivity floor (a pair needs the same
# 25 inliers as the overlap median floor to join the connected support) and a
# fundamental-model support floor (homography-only support is rotation-like and
# cannot bootstrap a 3D model).  The 0.79 component threshold is the value at
# which a fully connected set passes with the frozen 0.25 margin band, while any
# missing view falls inside or below the band and therefore blocks.
V2_ADDED_GATES: dict[str, dict[str, Any]] = {
    "support.strong_largest_component_fraction": {
        "metric": "strong_largest_component_fraction", "bound": "lower",
        "threshold": 0.79, "reason": "insufficient_overlap",
    },
    "support.fundamental_fraction": {
        "metric": "fundamental_fraction", "bound": "lower",
        "threshold": 0.70, "reason": "insufficient_overlap",
    },
}
V2_GATES: dict[str, dict[str, Any]] = {
    **DEFAULT_GATES,
    **V2_ADDED_GATES,
}


class ScreenError(Exception):
    """A fail-closed error that leaves no decision."""

    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


class ScreenBudgetExceeded(ScreenError):
    def __init__(self, elapsed: float, budget: float, stage: str) -> None:
        super().__init__("budget_exceeded",
                         f"the capture screen exceeded {budget:g} s during {stage}",
                         elapsed_seconds=round(elapsed, 3),
                         budget_seconds=budget, stage=stage)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=True)


def _round(value: Any, digits: int = 6) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScreenError("non_finite_metric", "a metric is not finite",
                              value=repr(value))
        return round(value, digits)
    if isinstance(value, dict):
        return {key: _round(item, digits) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_round(item, digits) for item in value]
    return value


def _normalise_descriptors(descriptors: np.ndarray) -> np.ndarray:
    descriptors = np.asarray(descriptors, dtype=np.float32)
    if descriptors.size == 0:
        return descriptors.reshape(0, 128)
    norms = np.linalg.norm(descriptors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return descriptors / norms


def _top_two(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return best index, best score and second score for every row."""
    if scores.shape[1] == 0:
        raise ValueError("cannot score an empty descriptor set")
    if scores.shape[1] == 1:
        best = scores[:, 0]
        return np.zeros(scores.shape[0], dtype=np.int32), best, best.copy()
    indices = np.argpartition(-scores, kth=1, axis=1)[:, :2]
    values = np.take_along_axis(scores, indices, axis=1)
    swap = values[:, 1] > values[:, 0]
    if np.any(swap):
        indices[swap] = indices[swap][:, ::-1]
        values[swap] = values[swap][:, ::-1]
    return indices[:, 0].astype(np.int32), values[:, 0], values[:, 1]


def _ratio_mutual_matches(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Native-reference ratio + mutual-best match set, as index pairs."""
    first = _normalise_descriptors(first)
    second = _normalise_descriptors(second)
    if first.shape[0] == 0 or second.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.int32)
    forward = first @ second.T
    backward = second @ first.T
    best_forward, score_best, score_second = _top_two(forward)
    best_backward, _, _ = _top_two(backward)
    paired = best_backward[best_forward] == np.arange(first.shape[0])
    if second.shape[0] > 1:
        best_distance = np.maximum(0.0, 2.0 - 2.0 * score_best)
        second_distance = np.maximum(0.0, 2.0 - 2.0 * score_second)
        ratio_ok = best_distance < (RATIO_THRESHOLD ** 2) * second_distance
    else:
        ratio_ok = np.ones(first.shape[0], dtype=bool)
    keep = paired & ratio_ok
    if MUTUAL_BEST is False:
        keep = ratio_ok
    queries = np.nonzero(keep)[0]
    return np.column_stack([queries, best_forward[queries]]).astype(np.int32)


def _model_inlier_mask(points_a: np.ndarray, points_b: np.ndarray,
                       model: str) -> np.ndarray | None:
    if points_a.shape[0] < RANSAC_MIN_MATCHES:
        return None
    try:
        cv2.setRNGSeed(0)
        if model == "H":
            _, mask = cv2.findHomography(
                points_a, points_b, cv2.RANSAC, HOMOGRAPHY_REPROJ_PX,
                maxIters=RANSAC_MAX_ITERS, confidence=RANSAC_CONFIDENCE)
        else:
            _, mask = cv2.findFundamentalMat(
                points_a, points_b, cv2.FM_RANSAC, FUNDAMENTAL_REPROJ_PX,
                RANSAC_CONFIDENCE, maxIters=RANSAC_MAX_ITERS)
    except cv2.error:
        return None
    if mask is None:
        return None
    mask = np.asarray(mask).reshape(-1)
    if mask.shape[0] != points_a.shape[0]:
        return None
    return mask.astype(bool)


def _pair_evidence(points_a: np.ndarray, points_b: np.ndarray,
                   descriptors_a: np.ndarray, descriptors_b: np.ndarray) -> dict[str, Any]:
    matches = _ratio_mutual_matches(descriptors_a, descriptors_b)
    entry: dict[str, Any] = {
        "matches": int(matches.shape[0]),
        "best_model": None,
        "inliers": 0,
        "inlier_fraction": 0.0,
        "second_inliers": 0,
        "second_support_ratio": 0.0,
        "verified": False,
        "matched_indices": matches,
        "inlier_indices": np.zeros((0, 2), dtype=np.int32),
    }
    if matches.shape[0] < RANSAC_MIN_MATCHES:
        return entry
    source = points_a[matches[:, 0]]
    target = points_b[matches[:, 1]]
    homography = _model_inlier_mask(source, target, "H")
    fundamental = _model_inlier_mask(source, target, "F")
    homography_count = int(homography.sum()) if homography is not None else 0
    fundamental_count = int(fundamental.sum()) if fundamental is not None else 0
    if homography_count == 0 and fundamental_count == 0:
        return entry
    if homography_count >= fundamental_count:
        model, mask, count = "H", homography, homography_count
    else:
        model, mask, count = "F", fundamental, fundamental_count
    entry["best_model"] = model
    entry["inliers"] = count
    entry["inlier_fraction"] = count / float(matches.shape[0])
    entry["inlier_indices"] = matches[mask]
    if count >= RANSAC_MIN_MATCHES:
        remaining = ~mask
        remaining_count = int(remaining.sum())
        second = None
        if remaining_count >= RANSAC_MIN_MATCHES:
            second = _model_inlier_mask(source[remaining], target[remaining], model)
        second_count = int(second.sum()) if second is not None else 0
        entry["second_inliers"] = second_count
        entry["second_support_ratio"] = (second_count / float(count)) if count else 0.0
    entry["verified"] = bool(
        entry["inliers"] >= PAIR_MIN_INLIERS and
        entry["inlier_fraction"] >= PAIR_MIN_INLIER_FRACTION and
        entry["matches"] > 0)
    return entry


def _load_frames(frames_path: Path) -> list[str]:
    try:
        value = json.loads(frames_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ScreenError("frames_invalid", f"cannot read the frame list: {exc}",
                          path=str(frames_path)) from exc
    if not isinstance(value, list) or not value:
        raise ScreenError("frames_invalid", "the frame list must be a non-empty list",
                          path=str(frames_path))
    names: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item or "/" in item or "\\" in item or \
                item in (".", ".."):
            raise ScreenError("frames_invalid", "frame names must be simple file names",
                              value=repr(item))
        names.append(item)
    if len(set(names)) != len(names):
        raise ScreenError("frames_invalid", "frame names are not unique")
    return names


def _check_image_directory(images: Path, frames: list[str]) -> None:
    if not images.is_dir():
        raise ScreenError("images_missing", "the image directory does not exist",
                          path=str(images))
    present = sorted(item.name for item in images.iterdir() if item.is_file())
    if present != sorted(frames):
        missing = sorted(set(frames) - set(present))
        extra = sorted(set(present) - set(frames))
        raise ScreenError("image_set_mismatch",
                          "the image directory does not exactly match the frozen frame list",
                          missing=missing, extra=extra)


def _decode(path: Path, long_side: int) -> tuple[np.ndarray, str, list[int], list[int]]:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ScreenError("image_unreadable", f"cannot stat {path.name}: {exc}") from exc
    if size > MAX_IMAGE_BYTES:
        raise ScreenError("image_too_large",
                          f"{path.name} exceeds the per-image byte bound",
                          bytes=size, max_image_bytes=MAX_IMAGE_BYTES)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ScreenError("image_unreadable", f"cannot read {path.name}: {exc}") from exc
    encoded = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ScreenError("image_decode_failed", f"cannot decode {path.name}")
    height, width = image.shape[:2]
    screened = image
    if max(width, height) > long_side:
        scale = long_side / float(max(width, height))
        screened = cv2.resize(image, (max(1, int(round(width * scale))),
                                      max(1, int(round(height * scale)))),
                              interpolation=cv2.INTER_AREA)
    return screened, _sha256_bytes(payload), [int(width), int(height)], \
        [int(screened.shape[1]), int(screened.shape[0])]


def _components(node_count: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    adjacency: list[list[int]] = [[] for _ in range(node_count)]
    for left, right in edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    seen = [False] * node_count
    components: list[list[int]] = []
    for start in range(node_count):
        if seen[start]:
            continue
        stack = [start]
        seen[start] = True
        component: list[int] = []
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in adjacency[node]:
                if not seen[neighbour]:
                    seen[neighbour] = True
                    stack.append(neighbour)
        components.append(sorted(component))
    return components


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.median(np.asarray(values, dtype=np.float64)))


def _decide(metrics: dict[str, Any], gates: dict[str, dict[str, Any]],
            image_count: int) -> tuple[str, str | None, float, list[dict[str, Any]],
                                        dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    states: list[str] = []
    for name, gate in gates.items():
        metric = gate["metric"]
        threshold = gate["threshold"]
        if threshold is None:
            threshold = float(max(4, math.ceil(0.5 * image_count)))
        value = float(metrics.get(metric, 0.0))
        if gate["bound"] == "lower":
            margin = (value - threshold) / threshold if threshold else 0.0
        else:
            margin = (threshold - value) / threshold if threshold else 0.0
        if margin >= MARGIN_BAND:
            state = "pass"
        elif margin <= -MARGIN_BAND:
            state = "fail"
        else:
            state = "near"
        resolved.append({
            "name": name,
            "metric": metric,
            "value": round(value, 6),
            "bound": gate["bound"],
            "threshold": round(float(threshold), 6),
            "margin": round(margin, 6),
            "state": state,
            "reason": gate["reason"],
        })
        states.append(state)
    # A refusal names the most fundamental failing evidence class, not whichever
    # gate happened to be serialized first.
    priority = {"texture_poor": 0, "insufficient_overlap": 1, "ambiguous": 2}
    if "fail" in states:
        decision = "refuse"
        failing = [item for item in resolved if item["state"] == "fail"]
        reason = min(failing, key=lambda item: (priority.get(item["reason"], 9),
                                                abs(float(item["margin"]))))["reason"]
        group = [item for item in failing if item["reason"] == reason]
        confidence = min(1.0, min(abs(float(item["margin"])) for item in group))
        deciding = min(group, key=lambda item: abs(float(item["margin"])))
    elif "near" in states:
        decision = "abstain"
        reason = "inconclusive"
        near = [item for item in resolved if item["state"] == "near"]
        confidence = min(1.0, 1.0 - (max(abs(float(item["margin"]))
                                          for item in near) / MARGIN_BAND))
        deciding = max(near, key=lambda item: abs(float(item["margin"])))
    else:
        decision = "matchable"
        reason = None
        confidence = min(1.0, min(float(item["margin"]) for item in resolved)) \
            if resolved else 0.0
        deciding = min(resolved, key=lambda item: float(item["margin"]))
    basis = dict(deciding)
    basis["confidence"] = round(confidence, 6)
    basis["deciding_state"] = basis.get("state")
    return decision, reason, confidence, resolved, basis


def screen_capture(images_root: Path, frames: list[str], *,
                   budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                   max_images: int = MAX_IMAGES,
                   max_long_side: int = MAX_LONG_SIDE,
                   max_features: int = MAX_FEATURES,
                   gates: dict[str, dict[str, Any]] | None = None,
                   ) -> dict[str, Any]:
    """Screen one exact frame list and return a sealed-report-ready document."""
    started = time.monotonic()
    images_root = Path(images_root)
    if not isinstance(frames, list) or not frames:
        raise ScreenError("frames_invalid", "the frame list must be a non-empty list")
    if len(frames) > max_images:
        raise ScreenError("too_many_images",
                          f"the screen is bounded to {max_images} images",
                          image_count=len(frames), max_images=max_images)
    if len(frames) < 2:
        raise ScreenError("too_few_images", "at least two images are required")
    if budget_seconds <= 0:
        raise ScreenError("budget_invalid", "the budget must be positive")
    _check_image_directory(images_root, frames)
    active_gates = {name: dict(gate) for name, gate in (gates or DEFAULT_GATES).items()}
    deadline = started + float(budget_seconds)
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        images: list[dict[str, Any]] = []
        grey: list[np.ndarray] = []
        points: list[np.ndarray] = []
        descriptors: list[np.ndarray] = []
        keypoint_counts: list[int] = []
        total_bytes = 0
        sift = cv2.SIFT_create(nfeatures=max_features)
        for index, name in enumerate(frames):
            if time.monotonic() > deadline:
                raise ScreenBudgetExceeded(time.monotonic() - started,
                                           float(budget_seconds), f"decode/{name}")
            try:
                file_size = (images_root / name).stat().st_size
            except OSError as exc:
                raise ScreenError("image_unreadable",
                                  f"cannot stat {name}: {exc}") from exc
            total_bytes += file_size
            if total_bytes > MAX_TOTAL_BYTES:
                raise ScreenError("images_too_large",
                                  "the frame set exceeds the total byte bound",
                                  bytes=total_bytes, max_total_bytes=MAX_TOTAL_BYTES)
            screened, file_sha, original_size, screened_size = _decode(
                images_root / name, max_long_side)
            keypoints, desc = sift.detectAndCompute(screened, None)
            if keypoints is None:
                keypoints = []
            if desc is None:
                desc = np.zeros((0, 128), dtype=np.float32)
            coordinates = np.asarray([item.pt for item in keypoints],
                                     dtype=np.float64).reshape(-1, 2)
            desc = _normalise_descriptors(desc)
            counts = len(keypoints)
            keypoint_counts.append(counts)
            grey.append(screened)
            points.append(coordinates)
            descriptors.append(desc)
            images.append({
                "name": name,
                "file_sha256": file_sha,
                "original_size": original_size,
                "screened_size": screened_size,
                "keypoints": counts,
            })
        del grey
        pair_total = len(frames) * (len(frames) - 1) // 2
        if pair_total > MAX_PAIRS:
            raise ScreenError("too_many_pairs",
                              f"the screen is bounded to {MAX_PAIRS} pairs",
                              pair_count=pair_total, max_pairs=MAX_PAIRS)
        edges: list[dict[str, Any]] = []
        verified_edges: list[tuple[int, int]] = []
        match_counts: list[int] = []
        inlier_values: list[int] = []
        inlier_fractions: list[float] = []
        second_support: list[float] = []
        covered: list[set[int]] = [set() for _ in frames]
        pair_index = 0
        for left in range(len(frames)):
            for right in range(left + 1, len(frames)):
                pair_index += 1
                if time.monotonic() > deadline:
                    raise ScreenBudgetExceeded(
                        time.monotonic() - started, float(budget_seconds),
                        f"pair {pair_index}/{pair_total}")
                evidence = _pair_evidence(points[left], points[right],
                                          descriptors[left], descriptors[right])
                matched = evidence.pop("matched_indices")
                inliers = evidence.pop("inlier_indices")
                match_counts.append(int(evidence["matches"]))
                if evidence["verified"]:
                    verified_edges.append((left, right))
                    inlier_values.append(int(evidence["inliers"]))
                    inlier_fractions.append(float(evidence["inlier_fraction"]))
                    second_support.append(float(evidence["second_support_ratio"]))
                    covered[left].update(int(item) for item in inliers[:, 0])
                    covered[right].update(int(item) for item in inliers[:, 1])
                edges.append({
                    "left": frames[left],
                    "right": frames[right],
                    **{key: round(value, 6) if isinstance(value, float) else value
                       for key, value in evidence.items()},
                })
        adjacency: list[list[int]] = [[] for _ in frames]
        for left, right in verified_edges:
            adjacency[left].append(right)
            adjacency[right].append(left)
        components = _components(len(frames), verified_edges)
        largest = max(components, key=len) if components else []
        degrees = [len(item) for item in adjacency]
        connected_degrees = [degree for degree in degrees if degree > 0]
        coverage = [
            (len(covered[index]) / float(keypoint_counts[index]))
            if keypoint_counts[index] else 0.0
            for index in range(len(frames))
        ]
        metrics: dict[str, Any] = {
            "image_count": len(frames),
            "keypoints": keypoint_counts,
            "keypoints_median": _median([float(item) for item in keypoint_counts]),
            "keypoints_min": min(keypoint_counts),
            "pairs_considered": pair_total,
            "pairs_matched": sum(1 for item in match_counts if item > 0),
            "matches_total": sum(match_counts),
            "matches_median": _median([float(item) for item in match_counts]),
            "verified_pairs": len(verified_edges),
            "largest_component": len(largest),
            "largest_component_fraction": (len(largest) / float(len(frames))
                                           if frames else 0.0),
            "components": components,
            "degrees": degrees,
            "degree_min": min(degrees) if degrees else 0,
            "degree_median": _median([float(item) for item in degrees]),
            "degree_min_connected": min(connected_degrees) if connected_degrees else 0,
            "degree_max": max(degrees) if degrees else 0,
            "inliers": inlier_values,
            "inliers_median": _median([float(item) for item in inlier_values]),
            "inliers_min": min(inlier_values) if inlier_values else 0,
            "inlier_fraction": [round(item, 6) for item in inlier_fractions],
            "inlier_fraction_median": _median(inlier_fractions),
            "matched_coverage": [round(item, 6) for item in coverage],
            "matched_coverage_median": _median(coverage),
            "second_support": [round(item, 6) for item in second_support],
            "second_support_median": _median(second_support),
        }
        decision, reason, confidence, resolved_gates, decision_basis = _decide(
            metrics, active_gates, len(frames))
        elapsed = time.monotonic() - started
        if elapsed > float(budget_seconds):
            raise ScreenBudgetExceeded(elapsed, float(budget_seconds), "finalise")
        measurement = _round({
            "schema": SCHEMA,
            "scope": SCOPE,
            "not_dense_readiness": True,
            "decision": decision,
            "reason": reason,
            "confidence": confidence,
            "decision_basis": decision_basis,
            "margin_band": MARGIN_BAND,
            "bounds": {
                "max_images": max_images,
                "max_long_side": max_long_side,
                "max_features": max_features,
                "max_image_bytes": MAX_IMAGE_BYTES,
                "max_total_bytes": MAX_TOTAL_BYTES,
                "max_pairs": MAX_PAIRS,
                "budget_seconds": float(budget_seconds),
                "ratio_threshold": RATIO_THRESHOLD,
                "mutual_best": MUTUAL_BEST,
                "ransac_min_matches": RANSAC_MIN_MATCHES,
                "pair_min_inliers": PAIR_MIN_INLIERS,
                "pair_min_inlier_fraction": PAIR_MIN_INLIER_FRACTION,
                "homography_reproj_px": HOMOGRAPHY_REPROJ_PX,
                "fundamental_reproj_px": FUNDAMENTAL_REPROJ_PX,
                "ransac_max_iters": RANSAC_MAX_ITERS,
            },
            "frames": frames,
            "images": images,
            "metrics": metrics,
            "gates": resolved_gates,
            "edges": edges,
        })
        measurement_sha = _sha256_bytes(_canonical_json(measurement).encode("utf-8"))
        report = {
            **measurement,
            "camera_solve": "none",
            "geometry": "none",
            "evaluation_inputs": "none",
            "algorithm_feedback": "none",
            "input": {
                "images_root": str(images_root.resolve()),
                "frame_count": len(frames),
                "frame_list_sha256": _sha256_bytes(
                    _canonical_json(frames).encode("utf-8")),
                "image_set_sha256": _sha256_bytes(_canonical_json(
                    [{"name": item["name"], "sha256": item["file_sha256"]}
                     for item in images]).encode("utf-8")),
            },
            "measurement_sha256": measurement_sha,
            "elapsed_seconds": round(elapsed, 3),
            "limits": [
                f"Bounded to {max_images} images, {max_features} features per image, "
                f"{max_long_side} px long side, {MAX_IMAGE_BYTES} bytes per image, "
                f"{MAX_TOTAL_BYTES} bytes total, {MAX_PAIRS} unordered pairs and "
                f"{budget_seconds:g} s elapsed.",
                "Pair models are 2D homography or fundamental-matrix RANSAC "
                "consistency checks. No intrinsics, pose, triangulation, 3D point, "
                "mesh or camera is produced or persisted.",
                "No COLMAP, native mapper, GPU, dense readiness, evaluation mask, "
                "evaluation camera, truth mesh or algorithm feedback is read or used.",
                "A 'matchable' decision adds no gate relaxation. Every camera, native, "
                "surface and publication gate is unchanged.",
                "Angular camera coverage is not inferred from RGB. The screen measures "
                "visual connectivity, which is necessary but not sufficient for "
                "reconstruction; a geometrically well-distributed but visually "
                "unmatchable set is refused on connectivity.",
                "The screen cannot prove that the native matcher will register every "
                "view. It only refuses sets whose pair-level visual evidence is clearly "
                "insufficient or ambiguous.",
            ],
        }
        return report
    finally:
        cv2.setNumThreads(previous_threads)


def _decode_source(path: Path, max_long_side: int,
                   max_pixels: int) -> tuple[np.ndarray, str, list[int]]:
    """Decode one source frame at native scale without cropping or resizing."""
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ScreenError("image_unreadable", f"cannot stat {path.name}: {exc}") from exc
    if size > MAX_IMAGE_BYTES:
        raise ScreenError("image_too_large",
                          f"{path.name} exceeds the per-image byte bound",
                          bytes=size, max_image_bytes=MAX_IMAGE_BYTES)
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ScreenError("image_unreadable", f"cannot read {path.name}: {exc}") from exc
    encoded = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ScreenError("image_decode_failed", f"cannot decode {path.name}")
    height, width = image.shape[:2]
    if max(width, height) > max_long_side or width * height > max_pixels:
        raise ScreenError(
            "source_exceeds_bound",
            f"{path.name} is {width}x{height}, above the bounded source scale",
            size=[int(width), int(height)], max_long_side=max_long_side,
            max_pixels=max_pixels)
    if width < 2 or height < 2:
        raise ScreenError("image_too_small", f"{path.name} is too small",
                          size=[int(width), int(height)])
    return image, _sha256_bytes(payload), [int(width), int(height)]


def _source_feature_budget(width: int, height: int, pair_count: int,
                           hard_max: int) -> int:
    """Area-scaled feature budget under a fixed pair-work bound."""
    area_scaled = int(round(V2_BASE_FEATURES * (width * height) / V2_BASE_PIXELS))
    work_cap = int(math.isqrt(V2_WORK_BUDGET // max(1, pair_count)))
    return max(V2_BASE_FEATURES, min(area_scaled, hard_max, work_cap))


def _source_keypoints(image: np.ndarray, sift: cv2.SIFT,
                      ) -> tuple[np.ndarray, np.ndarray, int]:
    keypoints, descriptions = sift.detectAndCompute(image, None)
    if keypoints is None:
        keypoints = []
    if descriptions is None:
        descriptions = np.zeros((0, 128), dtype=np.float32)
    coordinates = np.asarray([item.pt for item in keypoints],
                             dtype=np.float64).reshape(-1, 2)
    return coordinates, _normalise_descriptors(descriptions), len(keypoints)


def _source_graph(frames: list[str], points: list[np.ndarray],
                  descriptors: list[np.ndarray], keypoint_counts: list[int],
                  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """All pair evidence at source scale plus the v2 support metrics."""
    edges: list[dict[str, Any]] = []
    verified_edges: list[tuple[int, int]] = []
    strong_edges: list[tuple[int, int]] = []
    match_counts: list[int] = []
    inlier_values: list[int] = []
    inlier_fractions: list[float] = []
    second_support: list[float] = []
    covered: list[set[int]] = [set() for _ in frames]
    fundamental = 0
    for left in range(len(frames)):
        for right in range(left + 1, len(frames)):
            evidence = _pair_evidence(points[left], points[right],
                                      descriptors[left], descriptors[right])
            matched = evidence.pop("matched_indices")
            inliers = evidence.pop("inlier_indices")
            match_counts.append(int(evidence["matches"]))
            if evidence["verified"]:
                verified_edges.append((left, right))
                inlier_values.append(int(evidence["inliers"]))
                inlier_fractions.append(float(evidence["inlier_fraction"]))
                second_support.append(float(evidence["second_support_ratio"]))
                if evidence["best_model"] == "F":
                    fundamental += 1
                if evidence["inliers"] >= V2_STRONG_PAIR_MIN_INLIERS:
                    strong_edges.append((left, right))
                covered[left].update(int(item) for item in inliers[:, 0])
                covered[right].update(int(item) for item in inliers[:, 1])
            edges.append({
                "left": frames[left],
                "right": frames[right],
                **{key: round(value, 6) if isinstance(value, float) else value
                   for key, value in evidence.items()},
            })
    adjacency: list[list[int]] = [[] for _ in frames]
    for left, right in verified_edges:
        adjacency[left].append(right)
        adjacency[right].append(left)
    components = _components(len(frames), verified_edges)
    largest = max(components, key=len) if components else []
    strong_components = _components(len(frames), strong_edges)
    strong_largest = max(strong_components, key=len) if strong_components else []
    degrees = [len(item) for item in adjacency]
    connected_degrees = [degree for degree in degrees if degree > 0]
    coverage = [
        (len(covered[index]) / float(keypoint_counts[index]))
        if keypoint_counts[index] else 0.0
        for index in range(len(frames))
    ]
    metrics: dict[str, Any] = {
        "image_count": len(frames),
        "keypoints": keypoint_counts,
        "keypoints_median": _median([float(item) for item in keypoint_counts]),
        "keypoints_min": min(keypoint_counts),
        "pairs_considered": len(edges),
        "pairs_matched": sum(1 for item in match_counts if item > 0),
        "matches_total": sum(match_counts),
        "matches_median": _median([float(item) for item in match_counts]),
        "verified_pairs": len(verified_edges),
        "largest_component": len(largest),
        "largest_component_fraction": (len(largest) / float(len(frames))
                                       if frames else 0.0),
        "strong_largest_component": len(strong_largest),
        "strong_largest_component_fraction": (len(strong_largest) / float(len(frames))
                                              if frames else 0.0),
        "components": components,
        "strong_components": strong_components,
        "degrees": degrees,
        "degree_min": min(degrees) if degrees else 0,
        "degree_median": _median([float(item) for item in degrees]),
        "degree_min_connected": min(connected_degrees) if connected_degrees else 0,
        "degree_max": max(degrees) if degrees else 0,
        "inliers": inlier_values,
        "inliers_median": _median([float(item) for item in inlier_values]),
        "inliers_min": min(inlier_values) if inlier_values else 0,
        "inlier_fraction": [round(item, 6) for item in inlier_fractions],
        "inlier_fraction_median": _median(inlier_fractions),
        "matched_coverage": [round(item, 6) for item in coverage],
        "matched_coverage_median": _median(coverage),
        "second_support": [round(item, 6) for item in second_support],
        "source_second_support_median": _median(second_support),
        "second_support_median": _median(second_support),
        "fundamental_fraction": (fundamental / float(len(verified_edges))
                                 if verified_edges else 0.0),
        "strong_pair_min_inliers": V2_STRONG_PAIR_MIN_INLIERS,
    }
    return metrics, edges


def _canonical_ambiguity(frames: list[str], source: list[np.ndarray],
                         started: float, budget_seconds: float,
                         ) -> dict[str, Any]:
    """The v1 canonical-scale ambiguity evidence, used only as a floor."""
    sift = cv2.SIFT_create(nfeatures=MAX_FEATURES)
    points: list[np.ndarray] = []
    descriptors: list[np.ndarray] = []
    keypoint_counts: list[int] = []
    sizes: list[list[int]] = []
    for index, name in enumerate(frames):
        if time.monotonic() > started + float(budget_seconds):
            raise ScreenBudgetExceeded(time.monotonic() - started,
                                       float(budget_seconds),
                                       f"canonical/{name}")
        image = source[index]
        height, width = image.shape[:2]
        if max(width, height) > V2_CANONICAL_LONG_SIDE:
            scale = V2_CANONICAL_LONG_SIDE / float(max(width, height))
            image = cv2.resize(image, (max(1, int(round(width * scale))),
                                       max(1, int(round(height * scale)))),
                               interpolation=cv2.INTER_AREA)
        coordinates, description, count = _source_keypoints(image, sift)
        points.append(coordinates)
        descriptors.append(description)
        keypoint_counts.append(count)
        sizes.append([int(image.shape[1]), int(image.shape[0])])
    second_support: list[float] = []
    verified = 0
    for left in range(len(frames)):
        for right in range(left + 1, len(frames)):
            evidence = _pair_evidence(points[left], points[right],
                                      descriptors[left], descriptors[right])
            if evidence["verified"]:
                verified += 1
                second_support.append(float(evidence["second_support_ratio"]))
    return {
        "long_side": V2_CANONICAL_LONG_SIDE,
        "sizes": sizes,
        "keypoints": keypoint_counts,
        "keypoints_median": _median([float(item) for item in keypoint_counts]),
        "verified_pairs": verified,
        "second_support": [round(item, 6) for item in second_support],
        "second_support_median": _median(second_support),
    }


def v2_bounds(budget_seconds: float, max_images: int, max_long_side: int,
               max_pixels: int, max_features: int) -> dict[str, Any]:
    return {
        "policy_version": POLICY_V2,
        "max_images": max_images,
        "max_long_side": max_long_side,
        "max_pixels": max_pixels,
        "max_features": max_features,
        "max_image_bytes": MAX_IMAGE_BYTES,
        "max_total_bytes": MAX_TOTAL_BYTES,
        "max_pairs": MAX_PAIRS,
        "budget_seconds": float(budget_seconds),
        "ratio_threshold": RATIO_THRESHOLD,
        "mutual_best": MUTUAL_BEST,
        "ransac_min_matches": RANSAC_MIN_MATCHES,
        "pair_min_inliers": PAIR_MIN_INLIERS,
        "pair_min_inlier_fraction": PAIR_MIN_INLIER_FRACTION,
        "homography_reproj_px": HOMOGRAPHY_REPROJ_PX,
        "fundamental_reproj_px": FUNDAMENTAL_REPROJ_PX,
        "ransac_max_iters": RANSAC_MAX_ITERS,
        "base_pixels": V2_BASE_PIXELS,
        "base_features": V2_BASE_FEATURES,
        "work_budget_feature_pairs": V2_WORK_BUDGET,
        "canonical_long_side": V2_CANONICAL_LONG_SIDE,
        "strong_pair_min_inliers": V2_STRONG_PAIR_MIN_INLIERS,
    }


def screen_capture_v2(images_root: Path, frames: list[str], *,
                      budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                      max_images: int = MAX_IMAGES,
                      max_long_side: int = V2_MAX_LONG_SIDE,
                      max_pixels: int = V2_MAX_PIXELS,
                      max_features: int = V2_HARD_MAX_FEATURES,
                      gates: dict[str, dict[str, Any]] | None = None,
                      ) -> dict[str, Any]:
    """Screen one exact frame list at the bounded source scale (policy v2)."""
    started = time.monotonic()
    images_root = Path(images_root)
    if not isinstance(frames, list) or not frames:
        raise ScreenError("frames_invalid", "the frame list must be a non-empty list")
    if len(frames) > max_images:
        raise ScreenError("too_many_images",
                          f"the screen is bounded to {max_images} images",
                          image_count=len(frames), max_images=max_images)
    if len(frames) < 2:
        raise ScreenError("too_few_images", "at least two images are required")
    if budget_seconds <= 0:
        raise ScreenError("budget_invalid", "the budget must be positive")
    if max_long_side <= 0 or max_pixels <= 0 or max_features < V2_BASE_FEATURES:
        raise ScreenError("bounds_invalid", "the source bounds are invalid")
    _check_image_directory(images_root, frames)
    active_gates = {name: dict(gate)
                    for name, gate in (gates or V2_GATES).items()}
    deadline = started + float(budget_seconds)
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        source: list[np.ndarray] = []
        images: list[dict[str, Any]] = []
        source_sha: list[str] = []
        original_sizes: list[list[int]] = []
        total_bytes = 0
        for name in frames:
            if time.monotonic() > deadline:
                raise ScreenBudgetExceeded(time.monotonic() - started,
                                           float(budget_seconds), f"decode/{name}")
            try:
                file_size = (images_root / name).stat().st_size
            except OSError as exc:
                raise ScreenError("image_unreadable",
                                  f"cannot stat {name}: {exc}") from exc
            total_bytes += file_size
            if total_bytes > MAX_TOTAL_BYTES:
                raise ScreenError("images_too_large",
                                  "the frame set exceeds the total byte bound",
                                  bytes=total_bytes, max_total_bytes=MAX_TOTAL_BYTES)
            image, file_sha, original_size = _decode_source(
                images_root / name, max_long_side, max_pixels)
            source.append(image)
            source_sha.append(file_sha)
            original_sizes.append(original_size)
        widths = {item[0] for item in original_sizes}
        heights = {item[1] for item in original_sizes}
        if len(widths) != 1 or len(heights) != 1:
            sizes = sorted({tuple(item) for item in original_sizes})
            raise ScreenError("source_size_mismatch",
                              "all source frames must share one image size",
                              sizes=[list(item) for item in sizes])
        width, height = original_sizes[0]
        pair_total = len(frames) * (len(frames) - 1) // 2
        if pair_total > MAX_PAIRS:
            raise ScreenError("too_many_pairs",
                              f"the screen is bounded to {MAX_PAIRS} pairs",
                              pair_count=pair_total, max_pairs=MAX_PAIRS)
        feature_budget = _source_feature_budget(width, height, pair_total,
                                                max_features)
        sift = cv2.SIFT_create(nfeatures=feature_budget)
        points: list[np.ndarray] = []
        descriptors: list[np.ndarray] = []
        keypoint_counts: list[int] = []
        for index, name in enumerate(frames):
            if time.monotonic() > deadline:
                raise ScreenBudgetExceeded(time.monotonic() - started,
                                           float(budget_seconds),
                                           f"extract/{name}")
            coordinates, description, count = _source_keypoints(source[index], sift)
            points.append(coordinates)
            descriptors.append(description)
            keypoint_counts.append(count)
            images.append({
                "name": name,
                "file_sha256": source_sha[index],
                "original_size": original_sizes[index],
                "screened_size": original_sizes[index],
                "feature_budget": feature_budget,
                "keypoints": count,
            })
        metrics, edges = _source_graph(frames, points, descriptors,
                                       keypoint_counts)
        canonical = _canonical_ambiguity(frames, source, started, budget_seconds)
        metrics["source_second_support_median"] = metrics["second_support_median"]
        metrics["canonical_second_support_median"] = \
            canonical["second_support_median"]
        metrics["second_support_median"] = max(
            float(metrics["source_second_support_median"]),
            float(canonical["second_support_median"]))
        decision, reason, confidence, resolved_gates, decision_basis = _decide(
            metrics, active_gates, len(frames))
        elapsed = time.monotonic() - started
        if elapsed > float(budget_seconds):
            raise ScreenBudgetExceeded(elapsed, float(budget_seconds), "finalise")
        bounds = v2_bounds(budget_seconds, max_images, max_long_side,
                            max_pixels, max_features)
        measurement = _round({
            "schema": SCHEMA_V2,
            "scope": SCOPE,
            "policy_version": POLICY_V2,
            "not_dense_readiness": True,
            "decision": decision,
            "reason": reason,
            "confidence": confidence,
            "decision_basis": decision_basis,
            "margin_band": MARGIN_BAND,
            "bounds": bounds,
            "frames": frames,
            "images": images,
            "feature_budget": feature_budget,
            "metrics": metrics,
            "canonical_scale": canonical,
            "gates": resolved_gates,
            "edges": edges,
        })
        measurement_sha = _sha256_bytes(_canonical_json(measurement).encode("utf-8"))
        report = {
            **measurement,
            "camera_solve": "none",
            "geometry": "none",
            "evaluation_inputs": "none",
            "algorithm_feedback": "none",
            "input": {
                "images_root": str(images_root.resolve()),
                "frame_count": len(frames),
                "frame_list_sha256": _sha256_bytes(
                    _canonical_json(frames).encode("utf-8")),
                "image_set_sha256": _sha256_bytes(_canonical_json(
                    [{"name": item["name"], "sha256": item["file_sha256"]}
                     for item in images]).encode("utf-8")),
            },
            "measurement_sha256": measurement_sha,
            "elapsed_seconds": round(elapsed, 3),
            "limits": [
                f"Bounded to {max_images} images, {feature_budget} features per image "
                f"at {width}x{height}, {max_long_side} px long side, {max_pixels} pixels, "
                f"{MAX_IMAGE_BYTES} bytes per image, {MAX_TOTAL_BYTES} bytes total, "
                f"{MAX_PAIRS} unordered pairs and {budget_seconds:g} s elapsed.",
                "The full source frame is decoded at its native scale and is never "
                "cropped, masked or silently sampled down. The v1 640 px cap is gone. "
                "A 640 px copy is used only for the retained ambiguity floor.",
                "Pair models are 2D homography or fundamental-matrix RANSAC "
                "consistency checks. No intrinsics, pose, triangulation, 3D point, "
                "mesh or camera is produced or persisted.",
                "No COLMAP, native mapper, GPU, dense readiness, evaluation mask, "
                "evaluation camera, truth mesh or algorithm feedback is read or used.",
                "A 'matchable' decision adds no gate relaxation. Every camera, native, "
                "surface and publication gate is unchanged.",
                "The source-scale texture floor remains 180 keypoints. The feature "
                "budget scales with source area above the v1 calibration size and is "
                "capped by a fixed pair-work bound; the numeric texture gate is not "
                "lowered.",
                "The strong-edge connectivity floor and the fundamental-model support "
                "floor are additional overlap/parallax gates; both use only 2D pair "
                "evidence. They are not a subject mask and do not segment object from "
                "background.",
                "Angular camera coverage is not inferred from RGB. The screen measures "
                "visual connectivity, which is necessary but not sufficient for "
                "reconstruction; a geometrically well-distributed but visually "
                "unmatchable set is refused on connectivity.",
                "The screen cannot prove that the native matcher will register every "
                "view. It only refuses sets whose pair-level visual evidence is clearly "
                "insufficient, disconnected or ambiguous.",
            ],
        }
        return report
    finally:
        cv2.setNumThreads(previous_threads)





def screen_frames_file(images_root: Path, frames_path: Path, *,
                       budget_seconds: float = DEFAULT_BUDGET_SECONDS,
                       policy: str = "v1",
                       **kwargs: Any) -> dict[str, Any]:
    frames = _load_frames(Path(frames_path))
    if policy == "v2":
        return screen_capture_v2(Path(images_root), frames,
                                 budget_seconds=budget_seconds, **kwargs)
    if policy != "v1":
        raise ScreenError("policy_invalid", f"unknown screen policy {policy!r}",
                          policy=policy)
    return screen_capture(Path(images_root), frames, budget_seconds=budget_seconds,
                          **kwargs)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True,
                        help="JSON list of exact frame names")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", choices=("v1", "v2"), default="v1",
                        help="v1 is the frozen canonical-640 screen; v2 is the "
                             "source-scale/multiscale policy")
    parser.add_argument("--budget-seconds", type=float, default=DEFAULT_BUDGET_SECONDS)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = screen_frames_file(args.images, args.frames,
                                    budget_seconds=args.budget_seconds,
                                    policy=args.policy)
    except ScreenError as exc:
        report = {
            "schema": SCHEMA_V2 if args.policy == "v2" else SCHEMA,
            "scope": SCOPE,
            "decision": "error",
            "reason": exc.code,
            "error": {"code": exc.code, "reason": exc.reason, **exc.details},
            "camera_solve": "none",
            "geometry": "none",
            "evaluation_inputs": "none",
            "algorithm_feedback": "none",
        }
        if args.policy == "v2":
            report["policy_version"] = POLICY_V2
        _write_json(args.out, report)
        if args.json:
            print(json.dumps(report, sort_keys=True))
        print(f"capture screen error: {exc.code}: {exc.reason}", file=sys.stderr)
        return 4 if exc.code == "budget_exceeded" else 3
    _write_json(args.out, report)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"{report['decision']} ({report.get('reason') or 'all gates pass'}) "
              f"confidence={report['confidence']:.3f} "
              f"images={report['metrics']['image_count']} "
              f"verified_pairs={report['metrics']['verified_pairs']}/"
              f"{report['metrics']['pairs_considered']} "
              f"largest_component={report['metrics']['largest_component']}")
    return {"matchable": 0, "refuse": 1, "abstain": 2}.get(report["decision"], 3)


if __name__ == "__main__":
    raise SystemExit(main())
