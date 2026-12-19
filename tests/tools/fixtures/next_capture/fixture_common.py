"""Shared deterministic fixtures for the next-capture Windows rehearsal.

These scripts are inert.  They write tiny text/JSON/PLY assets and never read
the evaluation truth or reference to create inference output.  The camera
orbit and sphere parameters come from the disposable bundle's own
``params.json`` so the rehearsal is reproducible without any real capture.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_params(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def mark(phase: str, params: dict[str, Any]) -> None:
    directory = Path(params["marker_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / f"{phase}-{os.getpid()}.json",
               {"phase": phase, "pid": os.getpid()})


def _surface_score(params: dict[str, Any] | None = None):
    repo_tools = None
    if params and params.get("repo_tools"):
        repo_tools = Path(params["repo_tools"])
    if repo_tools is None:
        marker = Path(__file__).with_name("repo_tools.txt")
        if marker.is_file():
            repo_tools = Path(marker.read_text(encoding="utf-8").strip())
    if repo_tools is None:
        repo_tools = Path(__file__).resolve().parents[4] / "tools"
    if str(repo_tools) not in sys.path:
        sys.path.insert(0, str(repo_tools))
    import surface_score  # noqa: E402

    return surface_score


def write_model(target: Path, count: int, params: dict[str, Any]) -> None:
    target.mkdir(parents=True, exist_ok=True)
    frames = list(params["frames"])[:count]
    centers = list(params["centers"])[:count]
    width, height = params["image_size"]
    (target / "cameras.txt").write_text(
        f"1 PINHOLE {width} {height} {params['focal']} {params['focal']} "
        f"{params['principal'][0]} {params['principal'][1]}\n",
        encoding="utf-8",
    )
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME"]
    for index, (name, center) in enumerate(zip(frames, centers), start=1):
        # Identity camera-to-world rotation; COLMAP stores world-to-camera
        # translation, which is -R*C.
        lines.append(
            f"{index} 1 0 0 0 {-center[0]:.17g} {-center[1]:.17g} "
            f"{-center[2]:.17g} 1 {name}")
        lines.append("")
    (target / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (target / "points3D.txt").write_text("# empty\n", encoding="utf-8")


def write_mesh(path: Path, params: dict[str, Any]) -> None:
    surface_score = _surface_score(params)
    from score_w2_mesh import write_ply  # noqa: E402

    path.parent.mkdir(parents=True, exist_ok=True)
    vertices, triangles = surface_score._uv_sphere(
        float(params["radius"]), int(params["segments"]), int(params["rings"]))
    write_ply(str(path), vertices, triangles)


def mesh_counts(path: Path, params: dict[str, Any] | None = None) -> tuple[int, int]:
    surface_score = _surface_score(params)
    vertices, triangles = surface_score.load_mesh(path, "rehearsal fixture")
    return len(vertices), len(triangles)
