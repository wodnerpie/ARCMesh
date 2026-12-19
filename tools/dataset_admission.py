#!/usr/bin/env python3
"""Fail-closed dataset/scene eligibility preflight.

This module is the only supported way to decide whether a dataset/scene may be
downloaded, reconstructed or scored in this workstream.  It refuses by default:
unknown datasets, unknown scenes, missing identity, ambiguous identity, path
mismatches, non-eligible statuses, stale/tampered admissions and budget
overruns all produce a refusal before any downloader or runner is spawned.

The registry is data, not a hand-copied allow list.  A trial launcher must
present an admission record produced here and verified here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_REGISTRY = "arcmesh-dataset-exclusion-registry-v1"
SCHEMA_ADMISSION = "arcmesh-dataset-admission-v1"
TOOL_NAME = "tools/dataset_admission.py"
TOOL_VERSION = "1.0.0"
DEFAULT_REGISTRY = Path(__file__).resolve().parent / "benchmark_registry.json"

SCAN_RE = re.compile(
    r"(?:^|[/\\\s])(?:scan|scans)[\s_\-/]*0*(\d{1,3})(?=$|[/\\\s._\-])",
    re.IGNORECASE,
)
OTHER_SCENE_RES = (
    re.compile(
        r"(?:^|[/\\\s])(?:stl|obsmask|plane)[\s_\-]*0*(\d{1,3})(?=$|[_.\-/\\\s])",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:^|[/\\\s])rect[\s_\-]*0*(\d{1,3})(?=$|[_.\-/\\\s])",
        re.IGNORECASE,
    ),
)
PURE_DIGITS_RE = re.compile(r"^\s*0*(\d{1,3})\s*$")
SIMPLE_SCENE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]*$")


class Refusal(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def registry_digest(registry: dict[str, Any]) -> str:
    return sha256_bytes(canonical_json(registry).encode("utf-8"))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_alias(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    for char in "_\\/.-":
        text = text.replace(char, " ")
    return " ".join(text.split())


def load_registry(path: Path) -> dict[str, Any]:
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise Refusal("registry_unavailable", f"cannot read registry: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise Refusal("registry_invalid", f"registry is not valid JSON: {exc}") from exc
    validate_registry(registry)
    return registry


def validate_registry(registry: dict[str, Any]) -> None:
    if not isinstance(registry, dict) or registry.get("schema") != SCHEMA_REGISTRY:
        raise Refusal("registry_invalid", f"registry schema must be {SCHEMA_REGISTRY!r}")
    if not registry.get("registry_id"):
        raise Refusal("registry_invalid", "registry_id is missing")
    budget = registry.get("budget")
    if not isinstance(budget, dict):
        raise Refusal("registry_invalid", "budget is missing")
    for field in ("cap_bytes", "spent_bytes", "remaining_bytes"):
        if not isinstance(budget.get(field), int) or budget[field] < 0:
            raise Refusal("registry_invalid", f"budget.{field} must be a non-negative integer")
    if budget["spent_bytes"] + budget["remaining_bytes"] != budget["cap_bytes"]:
        raise Refusal("registry_invalid", "budget does not balance")
    datasets = registry.get("datasets")
    if not isinstance(datasets, dict) or not datasets:
        raise Refusal("registry_invalid", "datasets are missing")
    for dataset_id, dataset in datasets.items():
        if not isinstance(dataset, dict):
            raise Refusal("registry_invalid", f"dataset {dataset_id!r} is not an object")
        if dataset.get("default_scene_status") != "unknown":
            raise Refusal("registry_invalid", f"dataset {dataset_id!r} must fail closed on unknown scenes")
        if not isinstance(dataset.get("scenes"), dict):
            raise Refusal("registry_invalid", f"dataset {dataset_id!r} has no scene map")
        aliases = dataset.get("aliases")
        if not isinstance(aliases, list) or not aliases:
            raise Refusal("registry_invalid", f"dataset {dataset_id!r} has no aliases")


def alias_map(registry: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for dataset_id, dataset in registry["datasets"].items():
        for alias in dataset["aliases"]:
            key = normalize_alias(alias)
            previous = mapping.get(key)
            if previous is not None and previous != dataset_id:
                raise Refusal(
                    "registry_invalid",
                    f"alias {alias!r} maps to both {previous!r} and {dataset_id!r}",
                )
            mapping[key] = dataset_id
    return mapping


def path_components(value: str) -> list[str]:
    return [part for part in re.split(r"[/\\]+", str(value)) if part]


def canonical_dataset(raw: Any, registry: dict[str, Any]) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise Refusal("missing_dataset", "dataset identity is missing")
    mapping = alias_map(registry)
    key = normalize_alias(raw)
    if key in mapping:
        return mapping[key]
    components = path_components(raw)
    matches = {mapping[normalize_alias(part)] for part in components if normalize_alias(part) in mapping}
    if len(matches) == 1:
        return next(iter(matches))
    if len(matches) > 1:
        raise Refusal("ambiguous_dataset", "dataset path matches more than one identity", matches=sorted(matches))
    raise Refusal("unknown_dataset", f"unknown dataset identity {raw!r}")


def extract_scene_ids(raw: str) -> set[str]:
    text = unicodedata.normalize("NFKC", str(raw))
    scan_ids = {str(int(match)) for match in SCAN_RE.findall(text)}
    if scan_ids:
        return scan_ids
    other_ids: set[str] = set()
    for pattern in OTHER_SCENE_RES:
        other_ids.update(str(int(match)) for match in pattern.findall(text))
    if other_ids:
        return other_ids
    pure = PURE_DIGITS_RE.match(text)
    if pure:
        return {str(int(pure.group(1)))}
    return set()


def canonical_scene(raw: Any, path: str, dataset_id: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise Refusal("missing_scene", "scene identity is missing")
    ids = extract_scene_ids(raw)
    if not ids:
        simple = str(raw).strip()
        if SIMPLE_SCENE_RE.match(simple):
            scene_id = simple.casefold()
            if path:
                path_ids = extract_scene_ids(path)
                if path_ids and next(iter(path_ids)) != scene_id:
                    raise Refusal(
                        "path_scene_mismatch",
                        "scene identity does not match the path",
                        scene=scene_id,
                        path_scene=sorted(path_ids),
                    )
            return scene_id
        raise Refusal("unknown_scene_format", f"cannot extract a scene id from {raw!r}")
    if len(ids) > 1:
        raise Refusal("ambiguous_scene", "scene identity contains more than one id", ids=sorted(ids))
    scene_id = next(iter(ids))
    if path:
        path_ids = extract_scene_ids(path)
        if len(path_ids) > 1:
            raise Refusal("ambiguous_path_scene", "path contains more than one scene id", ids=sorted(path_ids))
        if path_ids and next(iter(path_ids)) != scene_id:
            raise Refusal(
                "path_scene_mismatch",
                "scene identity does not match the path",
                scene=scene_id,
                path_scene=next(iter(path_ids)),
            )
    return scene_id


def dataset_from_path(path: str, registry: dict[str, Any]) -> set[str]:
    if not path:
        return set()
    mapping = alias_map(registry)
    return {mapping[normalize_alias(part)] for part in path_components(path) if normalize_alias(part) in mapping}


def check(
    request: dict[str, Any],
    registry: dict[str, Any],
    *,
    registry_path: str | None = None,
) -> dict[str, Any]:
    """Return a refusal or an eligible decision.  Never raises for bad input."""
    base: dict[str, Any] = {
        "schema": SCHEMA_ADMISSION,
        "decision": "refuse",
        "code": "unknown",
        "reason": "admission did not complete",
        "request": dict(request),
        "canonical": None,
        "entry": None,
        "budget": None,
        "registry": {
            "id": registry.get("registry_id"),
            "sha256": registry_digest(registry),
            "path": registry_path,
        },
        "tool": {"name": TOOL_NAME, "version": TOOL_VERSION},
        "created_utc": utc_now(),
    }
    try:
        validate_registry(registry)
        dataset_raw = request.get("dataset")
        scene_raw = request.get("scene")
        path = request.get("path") or ""
        requested_bytes = request.get("requested_bytes", 0)
        if not isinstance(requested_bytes, int) or requested_bytes < 0:
            raise Refusal("invalid_request", "requested_bytes must be a non-negative integer")
        if not isinstance(path, str):
            raise Refusal("invalid_request", "path must be a string")

        dataset_id = canonical_dataset(dataset_raw, registry)
        path_datasets = dataset_from_path(path, registry)
        if len(path_datasets) > 1:
            raise Refusal("ambiguous_path_dataset", "path matches more than one dataset", datasets=sorted(path_datasets))
        if path_datasets and dataset_id not in path_datasets:
            raise Refusal(
                "path_dataset_mismatch",
                "dataset identity does not match the path",
                dataset=dataset_id,
                path_dataset=sorted(path_datasets),
            )
        scene_id = canonical_scene(scene_raw, path, dataset_id)
        base["canonical"] = {"dataset": dataset_id, "scene": scene_id}

        dataset = registry["datasets"].get(dataset_id)
        if dataset is None:
            raise Refusal("unknown_dataset", f"unknown dataset identity {dataset_id!r}")
        if dataset.get("status", "active") != "active":
            raise Refusal("dataset_not_active", f"dataset {dataset_id!r} is {dataset.get('status')!r}")
        scene = dataset["scenes"].get(scene_id)
        if scene is None:
            raise Refusal(
                "unknown_scene",
                f"dataset {dataset_id!r} has no admitted scene {scene_id!r}",
                dataset=dataset_id,
                scene=scene_id,
            )
        status = scene.get("status")
        if status != "eligible":
            raise Refusal(
                "non_eligible_scene",
                f"dataset {dataset_id!r} scene {scene_id!r} is {status!r}",
                dataset=dataset_id,
                scene=scene_id,
                status=status,
                scene_reason=scene.get("reason"),
            )
        for field in ("kind", "license", "license_evidence", "provenance"):
            if not scene.get(field):
                raise Refusal(
                    "invalid_eligible_entry",
                    f"eligible scene {dataset_id}/{scene_id} is missing {field}",
                )
        if scene.get("kind") == "real_measured" and not isinstance(scene.get("source"), dict):
            raise Refusal(
                "invalid_eligible_entry",
                f"real measured scene {dataset_id}/{scene_id} is missing source metadata",
            )
        requested_max = scene.get("requested_bytes_max")
        if requested_max is not None and isinstance(requested_max, int) and requested_bytes > requested_max:
            raise Refusal(
                "scene_request_exceeds_metadata_cap",
                f"requested_bytes {requested_bytes} exceeds scene metadata cap {requested_max}",
            )
        budget = registry["budget"]
        remaining = budget["cap_bytes"] - budget["spent_bytes"]
        if requested_bytes > remaining:
            raise Refusal(
                "budget_exceeded",
                f"requested_bytes {requested_bytes} exceeds remaining {remaining}",
                requested_bytes=requested_bytes,
                remaining_bytes=remaining,
            )
        base.update(
            {
                "decision": "admit",
                "code": "eligible",
                "reason": f"dataset {dataset_id!r} scene {scene_id!r} is eligible and within budget",
                "canonical": {
                    "dataset": dataset_id,
                    "scene": scene_id,
                    "kind": scene.get("kind"),
                    "license": scene.get("license"),
                },
                "entry": {
                    "dataset": dataset_id,
                    "scene": scene_id,
                    "status": status,
                    "kind": scene.get("kind"),
                    "license": scene.get("license"),
                    "license_evidence": scene.get("license_evidence"),
                    "provenance": scene.get("provenance"),
                    "requested_bytes_max": requested_max,
                    "source": scene.get("source"),
                },
                "budget": {
                    "cap_bytes": budget["cap_bytes"],
                    "spent_bytes": budget["spent_bytes"],
                    "remaining_bytes": remaining,
                    "requested_bytes": requested_bytes,
                    "post_request_remaining_bytes": remaining - requested_bytes,
                },
            }
        )
    except Refusal as exc:
        base.update(
            {
                "decision": "refuse",
                "code": exc.code,
                "reason": exc.reason,
                "details": exc.details,
            }
        )
    except Exception as exc:  # fail closed on any unexpected error
        base.update(
            {
                "decision": "refuse",
                "code": "internal_error",
                "reason": f"admission failed closed: {type(exc).__name__}: {exc}",
            }
        )
    return base


def record_payload(result: dict[str, Any]) -> dict[str, Any]:
    nonce = secrets.token_hex(16)
    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = {
        key: result[key]
        for key in (
            "schema",
            "decision",
            "code",
            "reason",
            "request",
            "canonical",
            "entry",
            "budget",
            "registry",
            "tool",
            "created_utc",
        )
        if key in result
    }
    payload["record_id"] = f"adm-{now}-{nonce[:8]}"
    payload["nonce"] = nonce
    return payload


def seal_record(result: dict[str, Any]) -> dict[str, Any]:
    payload = record_payload(result)
    payload["record_sha256"] = sha256_bytes(canonical_json(payload).encode("utf-8"))
    return payload


def write_record(result: dict[str, Any], out_path: Path) -> dict[str, Any]:
    record = seal_record(result)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return record


def verify_record(
    record_path: Path,
    registry_path: Path,
    *,
    expected_dataset: str | None = None,
    expected_scene: str | None = None,
    requested_bytes: int | None = None,
) -> dict[str, Any]:
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise Refusal("admission_unavailable", f"cannot read admission record: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise Refusal("admission_invalid", f"admission record is not valid JSON: {exc}") from exc
    if not isinstance(record, dict) or record.get("schema") != SCHEMA_ADMISSION:
        raise Refusal("admission_invalid", f"admission schema must be {SCHEMA_ADMISSION!r}")
    claimed = record.get("record_sha256")
    if not isinstance(claimed, str):
        raise Refusal("admission_invalid", "admission record has no record_sha256")
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    actual = sha256_bytes(canonical_json(payload).encode("utf-8"))
    if not secrets.compare_digest(claimed, actual):
        raise Refusal("admission_tampered", "admission record hash does not match its content")
    try:
        registry = load_registry(registry_path)
    except Refusal:
        raise
    registry_info = record.get("registry") or {}
    if registry_info.get("sha256") != registry_digest(registry):
        raise Refusal("registry_changed", "registry content changed since the admission was issued")
    if registry_info.get("id") != registry.get("registry_id"):
        raise Refusal("registry_changed", "registry id changed since the admission was issued")
    request = record.get("request")
    if not isinstance(request, dict):
        raise Refusal("admission_invalid", "admission request is missing")
    if requested_bytes is not None and request.get("requested_bytes", 0) != requested_bytes:
        raise Refusal(
            "admission_scope_mismatch",
            "admission requested_bytes does not match the launcher request",
            admitted=request.get("requested_bytes", 0),
            attempted=requested_bytes,
        )
    fresh = check(request, registry, registry_path=str(registry_path))
    if fresh["decision"] != "admit":
        raise Refusal(
            "admission_stale",
            "the registry no longer admits this request",
            fresh_code=fresh.get("code"),
            fresh_reason=fresh.get("reason"),
        )
    if fresh.get("canonical") != record.get("canonical"):
        raise Refusal("admission_scope_mismatch", "admission canonical identity changed")
    if expected_dataset is not None:
        try:
            expected_id = canonical_dataset(expected_dataset, registry)
        except Refusal as exc:
            raise Refusal("expected_identity_invalid", exc.reason) from exc
        if expected_id != fresh["canonical"]["dataset"]:
            raise Refusal(
                "admission_scope_mismatch",
                "admission dataset does not match the launcher expectation",
                admitted=fresh["canonical"]["dataset"],
                expected=expected_id,
            )
    if expected_scene is not None:
        try:
            expected_scene_id = canonical_scene(expected_scene, "", fresh["canonical"]["dataset"])
        except Refusal as exc:
            raise Refusal("expected_identity_invalid", exc.reason) from exc
        if expected_scene_id != fresh["canonical"]["scene"]:
            raise Refusal(
                "admission_scope_mismatch",
                "admission scene does not match the launcher expectation",
                admitted=fresh["canonical"]["scene"],
                expected=expected_scene_id,
            )
    fresh["verified"] = True
    fresh["record"] = {
        "path": str(record_path),
        "record_id": record.get("record_id"),
        "record_sha256": claimed,
    }
    return fresh


def refusal_exit(result: dict[str, Any]) -> int:
    return 0 if result.get("decision") == "admit" else 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    sub = parser.add_subparsers(dest="command", required=True)

    check_parser = sub.add_parser("check", help="Check a dataset/scene identity.")
    check_parser.add_argument("--dataset", required=True)
    check_parser.add_argument("--scene", required=True)
    check_parser.add_argument("--path", default="")
    check_parser.add_argument("--requested-bytes", type=int, default=0)
    check_parser.add_argument("--out", type=Path)

    verify_parser = sub.add_parser("verify", help="Verify an admission record before a side effect.")
    verify_parser.add_argument("--record", type=Path, required=True)
    verify_parser.add_argument("--dataset")
    verify_parser.add_argument("--scene")
    verify_parser.add_argument("--requested-bytes", type=int)

    digest_parser = sub.add_parser("digest", help="Print the canonical registry digest.")
    digest_parser.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "digest":
        registry = load_registry(args.registry)
        value = {
            "registry_id": registry.get("registry_id"),
            "sha256": registry_digest(registry),
            "path": str(args.registry),
        }
        print(json.dumps(value, indent=2) if args.json else value["sha256"])
        return 0

    if args.command == "check":
        registry = load_registry(args.registry)
        result = check(
            {
                "dataset": args.dataset,
                "scene": args.scene,
                "path": args.path,
                "requested_bytes": args.requested_bytes,
            },
            registry,
            registry_path=str(args.registry),
        )
        if args.out:
            write_record(result, args.out)
        print(json.dumps(result, indent=2, sort_keys=True))
        return refusal_exit(result)

    if args.command == "verify":
        try:
            result = verify_record(
                args.record,
                args.registry,
                expected_dataset=args.dataset,
                expected_scene=args.scene,
                requested_bytes=args.requested_bytes,
            )
        except Refusal as exc:
            result = {
                "decision": "refuse",
                "code": exc.code,
                "reason": exc.reason,
                "details": exc.details,
                "verified": False,
            }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("verified") else 2

    parser.error("unknown command")
    return 1


if __name__ == "__main__":
    sys.exit(main())
