#!/usr/bin/env python3
"""Small shared file/tree identity helpers for benchmark receipts.

The dense-gate producer and consumer must agree on the exact tree digest, so
both sides use these functions instead of reimplementing the walk.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_files(root: Path) -> list[dict[str, Any]]:
    """Sorted regular-file identities under root; caller owns link policy."""
    root = root.resolve()
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file():
            continue
        files.append({
            "path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return files


def tree_digest_from_files(files: list[dict[str, Any]]) -> str:
    return hashlib.sha256(canonical_json(files).encode("utf-8")).hexdigest()


def tree_digest(root: Path) -> str:
    return tree_digest_from_files(tree_files(root))


def file_identity(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": sha256_file(path)}
