#!/usr/bin/env python3
"""Inert fake CPU stage engine for the benchmark dress rehearsal.

It deliberately implements only the fixture surface needed to exercise the
closed CPU executor: COLMAP-style stage names, OpenMVS-style ``-i``/``-o``
stages, template model/mesh copies and deterministic camera-failure variants.
It performs no reconstruction and reads no evaluation or truth file.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path


def log_call(run: Path | None, line: str) -> None:
    if run is None:
        return
    run.mkdir(parents=True, exist_ok=True)
    with (run / "adapter-calls.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def variant_model(source: Path, target: Path, variant: str) -> None:
    if target.exists():
        raise SystemExit(f"fake_cpu: model target exists: {target}")
    shutil.copytree(source, target)
    images_path = target / "images.txt"
    if variant == "pass":
        return
    lines = images_path.read_text(encoding="utf-8").splitlines()
    records = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line and not line.lstrip().startswith("#"):
            records.append([line, lines[index + 1] if index + 1 < len(lines) else ""])
            index += 2
        else:
            index += 1
    header = [line for line in lines if line.lstrip().startswith("#")]
    if variant == "low-registration":
        kept = records[:5]
    elif variant == "permute":
        order = list(range(len(records)))
        random.Random(7).shuffle(order)
        kept = []
        for index, (record, points) in enumerate(records):
            source = records[order[index]][0].split()
            parts = record.split()
            parts[5:8] = source[5:8]
            kept.append([" ".join(parts), points])
    else:
        raise SystemExit(f"fake_cpu: unknown model variant {variant!r}")
    out = header + [item for pair in kept for item in pair]
    images_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def copy_model(source: Path, target: Path) -> None:
    if target.exists():
        raise SystemExit(f"fake_cpu: output exists: {target}")
    shutil.copytree(source, target)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("input_file", nargs="?")
    parser.add_argument("--database-path", type=Path)
    parser.add_argument("--image-path", type=Path)
    parser.add_argument("--output-path", type=Path)
    parser.add_argument("--input-path", type=Path)
    parser.add_argument("-i", "--input", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--image-folder", type=Path)
    parser.add_argument("--output-type")
    parser.add_argument("--fixture-template", type=Path)
    parser.add_argument("--fixture-mesh", type=Path)
    parser.add_argument("--fixture-run", type=Path)
    parser.add_argument("--fixture-model-variant", default="pass",
                        choices=("pass", "low-registration", "permute"))
    parser.add_argument("--fixture-fail", default="")
    parser.add_argument("--fixture-sleep-ms", type=int, default=0)
    args, unknown = parser.parse_known_args(argv)
    if args.fixture_sleep_ms:
        time.sleep(args.fixture_sleep_ms / 1000.0)
    if args.fixture_fail == args.stage:
        print(f"fake_cpu: injected failure at {args.stage}", file=sys.stderr)
        return 7
    stage = args.stage
    if stage == "feature_extractor":
        args.database_path.parent.mkdir(parents=True, exist_ok=True)
        args.database_path.write_bytes(b"fake-colmap-db\n")
        log_call(args.fixture_run, "align:feature_extractor")
    elif stage == "exhaustive_matcher":
        with args.database_path.open("ab") as stream:
            stream.write(b"fake-matches\n")
        log_call(args.fixture_run, "align:exhaustive_matcher")
    elif stage == "mapper":
        if args.fixture_template is None:
            raise SystemExit("fake_cpu: mapper needs --fixture-template")
        variant_model(args.fixture_template, args.output_path / "0",
                      args.fixture_model_variant)
        log_call(args.fixture_run, "align:mapper")
    elif stage == "model_converter":
        copy_model(args.input_path, args.output_path)
        log_call(args.fixture_run, "align:model_converter")
    elif stage == "image_undistorter":
        sparse = args.output_path / "sparse"
        sparse.parent.mkdir(parents=True, exist_ok=True)
        copy_model(args.input_path, sparse)
        (args.output_path / "images").mkdir(parents=True, exist_ok=True)
        log_call(args.fixture_run, "align:image_undistorter")
    elif stage == "interface":
        source = args.input
        target = args.output
        if not (source / "sparse" / "images.txt").is_file() and \
                not (source / "images.txt").is_file():
            raise SystemExit(f"fake_cpu: interface input has no model: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-mvs\n", encoding="utf-8")
        log_call(args.fixture_run, "dense:interface")
    elif stage == "densify":
        source = Path(args.input_file) if args.input_file else args.input
        if source is None or not source.is_file():
            raise SystemExit(f"fake_cpu: densify input missing: {source}")
        stem = source.with_suffix("")
        Path(str(stem) + "_dense.mvs").write_text("fake-dense-mvs\n", encoding="utf-8")
        (Path(str(stem) + "_dense.ply")).write_text("fake-dense-ply\n", encoding="utf-8")
        if args.fixture_mesh is not None:
            shutil.copyfile(args.fixture_mesh, Path(str(stem) + "_dense.ply"))
        log_call(args.fixture_run, "dense:densify")
    elif stage == "reconstruct":
        if args.fixture_mesh is None:
            raise SystemExit("fake_cpu: reconstruct needs --fixture-mesh")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.fixture_mesh, args.output)
        log_call(args.fixture_run, "dense:reconstruct")
    elif stage == "align":
        (args.output).mkdir(parents=True, exist_ok=False)
        log_call(args.fixture_run, "align:fake")
    elif stage == "dense":
        (args.output).mkdir(parents=True, exist_ok=False)
        log_call(args.fixture_run, "dense:fake")
    elif stage == "camera":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"fake": True}) + "\n", encoding="utf-8")
    elif stage == "compare":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"fake": True}) + "\n", encoding="utf-8")
    else:
        raise SystemExit(f"fake_cpu: unknown stage {stage!r}")
    print(json.dumps({"stage": stage, "decision": "ok", "unknown": unknown}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
