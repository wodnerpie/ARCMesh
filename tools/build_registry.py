#!/usr/bin/env python3
"""Build the immutable dataset-exclusion registry from provenance metadata.

The source file is deliberately small and auditable.  The generated registry is
what the admission preflight and the trial launcher consume.  The build is
deterministic: running it twice over the same source produces identical bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

SCHEMA_SOURCE = "arcmesh-dataset-registry-source-v1"
SCHEMA_REGISTRY = "arcmesh-dataset-exclusion-registry-v1"
ALLOWED_STATUS = {
    "eligible",
    "consumed",
    "closed_development",
    "locked",
    "held_out",
    "unavailable",
    "unknown",
}
REQUIRED_CONSUMED = {"2", "3", "4", "5", "9", "10", "24", "65", "83"}
REQUIRED_CLOSED_DEV = {"1", "6", "7"}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message: str) -> None:
    raise SystemExit(f"build_registry: {message}")


def normalize_scene_key(scene_id: str) -> str:
    if scene_id.isdigit():
        return str(int(scene_id))
    return scene_id.strip().casefold()


def validate_source(source: dict[str, Any]) -> None:
    if source.get("schema") != SCHEMA_SOURCE:
        fail(f"source schema must be {SCHEMA_SOURCE!r}")
    if not source.get("registry_id"):
        fail("registry_id is required")
    budget = source.get("budget") or {}
    cap = budget.get("cap_bytes")
    spent = budget.get("spent_bytes")
    remaining = budget.get("remaining_bytes")
    if not all(isinstance(value, int) and value >= 0 for value in (cap, spent, remaining)):
        fail("budget cap/spent/remaining must be non-negative integers")
    if spent + remaining != cap:
        fail("budget spent + remaining must equal cap")
    if not budget.get("spent_note"):
        fail("budget.spent_note is required")

    datasets = source.get("datasets")
    if not isinstance(datasets, list) or not datasets:
        fail("datasets must be a non-empty list")
    seen_datasets: set[str] = set()
    seen_aliases: dict[str, str] = {}
    eligible_total = 0
    for dataset in datasets:
        if not isinstance(dataset, dict):
            fail("each dataset must be an object")
        dataset_id = str(dataset.get("id", "")).strip()
        if not dataset_id or dataset_id in seen_datasets:
            fail(f"dataset id missing or duplicated: {dataset_id!r}")
        seen_datasets.add(dataset_id)
        if dataset.get("status", "active") not in {"active", "closed", "locked"}:
            fail(f"dataset {dataset_id}: invalid dataset status")
        if dataset.get("default_scene_status", "unknown") != "unknown":
            fail(f"dataset {dataset_id}: default_scene_status must be 'unknown' (fail closed)")
        aliases = dataset.get("aliases")
        if not isinstance(aliases, list) or not aliases:
            fail(f"dataset {dataset_id}: aliases are required")
        for alias in aliases:
            if not isinstance(alias, str) or not alias.strip():
                fail(f"dataset {dataset_id}: empty alias")
            key = " ".join(alias.casefold().replace("_", " ").replace("-", " ").split())
            if key in seen_aliases and seen_aliases[key] != dataset_id:
                fail(f"alias {alias!r} maps to both {seen_aliases[key]!r} and {dataset_id!r}")
            seen_aliases[key] = dataset_id
        scenes = dataset.get("scenes")
        if not isinstance(scenes, list) or not scenes:
            fail(f"dataset {dataset_id}: scenes must be a non-empty list")
        seen_scenes: set[str] = set()
        for scene in scenes:
            if not isinstance(scene, dict):
                fail(f"dataset {dataset_id}: each scene must be an object")
            scene_id = normalize_scene_key(str(scene.get("id", "")))
            if not scene_id or scene_id in seen_scenes:
                fail(f"dataset {dataset_id}: scene id missing or duplicated: {scene_id!r}")
            seen_scenes.add(scene_id)
            status = scene.get("status")
            if status not in ALLOWED_STATUS:
                fail(f"dataset {dataset_id} scene {scene_id}: invalid status {status!r}")
            if status == "eligible":
                eligible_total += 1
                for field in ("kind", "license", "license_evidence", "provenance"):
                    if not scene.get(field):
                        fail(f"dataset {dataset_id} scene {scene_id}: eligible scene needs {field}")
                requested_max = scene.get("requested_bytes_max")
                if requested_max is not None and (not isinstance(requested_max, int) or requested_max < 0):
                    fail(f"dataset {dataset_id} scene {scene_id}: invalid requested_bytes_max")
                if scene.get("kind") == "real_measured":
                    source = scene.get("source")
                    if not isinstance(source, dict) or not source.get("provider"):
                        fail(f"dataset {dataset_id} scene {scene_id}: real measured scene needs a source")
                    for field in (
                        "raw_archive_id",
                        "raw_archive_bytes",
                        "video_archive_id",
                        "video_archive_bytes",
                        "object_dir",
                        "truth_members",
                        "video_images_prefix",
                        "target_frames",
                    ):
                        if field not in source:
                            fail(f"dataset {dataset_id} scene {scene_id}: source missing {field}")
            else:
                if not scene.get("reason"):
                    fail(f"dataset {dataset_id} scene {scene_id}: non-eligible scene needs a reason")
        if dataset_id == "dtu":
            for scene_id in REQUIRED_CONSUMED:
                if scene_id not in seen_scenes:
                    fail(f"dtu: required consumed scene {scene_id} is missing")
            for scene_id in REQUIRED_CLOSED_DEV:
                if scene_id not in seen_scenes:
                    fail(f"dtu: required closed-development scene {scene_id} is missing")
            for scene in scenes:
                if scene.get("status") == "eligible":
                    fail(f"dtu scene {scene.get('id')}: DTU may not have an eligible scene")
    if eligible_total == 0:
        fail("at least one non-held-out eligible test fixture is required")


def validate_source_documents(source: dict[str, Any]) -> list[dict[str, Any]]:
    documents = source.get("source_documents") or []
    if not isinstance(documents, list):
        fail("source_documents must be a list")
    out: list[dict[str, Any]] = []
    for item in documents:
        if not isinstance(item, dict) or not item.get("path"):
            fail("each source document needs a path")
        path = Path(str(item["path"]))
        entry = {
            "path": str(path),
            "role": str(item.get("role", "")),
            "required": bool(item.get("required", False)),
            "exists": path.is_file(),
            "sha256": None,
            "bytes": None,
        }
        if path.is_file():
            entry["sha256"] = sha256_file(path)
            entry["bytes"] = path.stat().st_size
        elif entry["required"]:
            fail(f"required source document is missing: {path}")
        out.append(entry)
    return out


def build(source: dict[str, Any]) -> dict[str, Any]:
    validate_source(source)
    docs = validate_source_documents(source)
    datasets_out: dict[str, Any] = {}
    for dataset in source["datasets"]:
        scenes_out: dict[str, Any] = {}
        scenes = sorted(
            dataset["scenes"],
            key=lambda item: (
                0,
                int(item["id"]),
            )
            if str(item["id"]).isdigit()
            else (1, str(item["id"]).casefold()),
        )
        for scene in scenes:
            scene_id = normalize_scene_key(str(scene["id"]))
            scenes_out[scene_id] = {
                key: value
                for key, value in scene.items()
                if key not in {"id"}
            }
            scenes_out[scene_id]["canonical_id"] = scene_id
        datasets_out[str(dataset["id"])] = {
            "display_name": dataset.get("display_name", dataset["id"]),
            "status": dataset.get("status", "active"),
            "default_scene_status": "unknown",
            "aliases": [str(alias) for alias in dataset["aliases"]],
            "provenance": list(dataset.get("provenance", [])),
            "scenes": scenes_out,
        }
    budget = source["budget"]
    return {
        "schema": SCHEMA_REGISTRY,
        "registry_id": source["registry_id"],
        "created_utc": source["created_utc"],
        "generator": "tools/build_registry.py",
        "policy": {
            "unknown_dataset": "refuse",
            "unknown_scene": "refuse",
            "missing_or_ambiguous_identity": "refuse",
            "non_eligible_status": "refuse",
            "path_mismatch": "refuse",
            "budget_exceeded": "refuse",
            "launcher_requires_verified_admission": True,
        },
        "budget": {
            "cap_bytes": budget["cap_bytes"],
            "spent_bytes": budget["spent_bytes"],
            "remaining_bytes": budget["remaining_bytes"],
            "spent_note": budget["spent_note"],
        },
        "source_documents": docs,
        "datasets": datasets_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "admission" / "registry.source.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "admission" / "exclusions.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if --out does not already match a fresh deterministic build.",
    )
    args = parser.parse_args(argv)
    source = json.loads(args.source.read_text(encoding="utf-8"))
    registry = build(source)
    text = json.dumps(registry, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    data = text.encode("utf-8")
    if args.check:
        if not args.out.is_file():
            fail(f"registry output missing: {args.out}")
        if args.out.read_bytes() != data:
            fail(f"registry output is stale: {args.out}")
        print(f"registry OK {args.out} sha256={hashlib.sha256(data).hexdigest()}")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, args.out)
    print(f"wrote {args.out} sha256={hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
