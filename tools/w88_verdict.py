#!/usr/bin/env python3
"""W88 reusable fail-closed verdict and immutable finalization helpers.

Successor harness for the defects preserved in the W87 audit
(Docs/07_validation/w88_preregistration.md, Part A):

- the kernel label is assigned by the exact preregistered rule:
  partial iff the ONLY diagnostic failure is the pooled gate (which
  makes strata-present-and-passing, partial passing with its
  candidate floor, and pooled actually above its bound all required);
- gate metrics must be present, unique, finite and consistent with
  their ok flags, otherwise VerdictError is raised and no label is
  assigned (missing/duplicate/nonfinite/unknown/strata-missing gates
  fail closed);
- JSON is strict: no Infinity/NaN tokens, no non-finite floats, no
  duplicate object keys, on both write and read;
- finalization is immutable and non-circular: the final stage record
  is appended first (payload hashes only, never a manifest/stage
  hash), then the LF SHA256SUMS manifest is written exclusively and
  re-verified from disk; any later append/overwrite is refused and
  any modified/missing/extra file fails verification.

Evaluation/audit only. Nothing here deletes any file.
"""
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path


class VerdictError(ValueError):
    """Structural gate defect: fail closed, assign no verdict."""


class StrictJsonError(ValueError):
    """Non-strict JSON (non-finite token/value or duplicate key)."""


class FinalizationError(RuntimeError):
    """Finalization protocol defect (stale root, circular hash, ...)."""


W87_CANONICAL_DIAGNOSTIC = (
    "pooled_trimmed_ratio_renorm",
    "partial_trimmed_ratio",
    "foreign_active_nonregression",
    "flat_panel_nonregression",
    "active2x2_proxy_distinguished",
    "sine_panel_nonregression",
    "timing_median_ratio",
    "timing_min_ratio",
    "timing_working_set",
)
POOLED_GATE = "pooled_trimmed_ratio_renorm"
PARTIAL_GATE = "partial_trimmed_ratio"
W87_DEFAULTS = {"pooled_max": 0.60, "partial_max": 0.90, "partial_min": 1000}
MANIFEST_NAME = "SHA256SUMS"
STAGES_NAME = "STAGES.jsonl"
_MANIFEST_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")
# Keys (lowercased, non-alphanumerics stripped) that would make a stage
# record or summary hash itself / the manifest: circular by construction.
_CIRCULAR_KEY_FRAGMENTS = (
    "manifestsha256",
    "sha256sumssha256",
    "stagessha256",
    "stagesha256",
    "stagefilesha256",
    "selfsha256",
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(float(value)))


# ---------------------------------------------------------------- strict JSON

def assert_finite(obj, path="$"):
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise StrictJsonError(f"non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise StrictJsonError(f"non-string key at {path}: {k!r}")
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")
    elif obj is None or isinstance(obj, (str, int, bool)):
        return
    else:
        raise StrictJsonError(f"unsupported JSON type at {path}: {type(obj).__name__}")


def strict_dumps(obj, indent=2):
    # assert_finite + allow_nan=False guarantee no non-finite numeric
    # token is emitted; the words Infinity/NaN inside string values
    # are legitimate JSON strings and must not be rejected.
    assert_finite(obj)
    return json.dumps(obj, indent=indent, sort_keys=True, allow_nan=False)


def _reject_constant(token):
    raise StrictJsonError(f"non-standard JSON constant: {token}")


def _finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise StrictJsonError(f"non-finite float literal: {text}")
    return value


def _no_duplicate_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise StrictJsonError(f"duplicate object key: {k}")
        out[k] = v
    return out


def strict_loads(text):
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8")
    return json.loads(text, parse_constant=_reject_constant,
                      parse_float=_finite_float,
                      object_pairs_hook=_no_duplicate_object)


def load_strict_json(path):
    return strict_loads(Path(path).read_bytes())


def write_strict_json_exclusive(path, obj):
    """Write strict JSON (LF) refusing to overwrite. Returns sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (strict_dumps(obj) + "\n").encode("utf-8")
    with open(path, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    return sha256_file(path)


def legacy_parse(text):
    """Tolerant parse for auditing legacy files ONLY.

    Returns (obj, info) where info records duplicate keys and
    non-standard constant tokens exactly as a permissive reader
    (last-duplicate-wins, Infinity -> inf) would see them.
    """
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8")
    info = {"duplicateKeys": [], "constants": []}

    def hook(pairs):
        out = {}
        seen = set()
        for k, v in pairs:
            if k in seen:
                info["duplicateKeys"].append(k)
            seen.add(k)
            out[k] = v
        return out

    def constant(token):
        info["constants"].append(token)
        return {"Infinity": math.inf, "-Infinity": -math.inf,
                "NaN": math.nan}[token]

    obj = json.loads(text, parse_constant=constant, object_pairs_hook=hook)
    return obj, info


def find_nonfinite_paths(obj, cap=50):
    """Paths of non-finite floats in a tolerantly parsed object."""
    found = []

    def walk(v, path):
        if len(found) >= cap:
            return
        if isinstance(v, float) and not math.isfinite(v):
            found.append({"path": path, "value": str(v)})
        elif isinstance(v, dict):
            for k in sorted(v):
                walk(v[k], f"{path}.{k}")
        elif isinstance(v, list):
            for i, item in enumerate(v):
                walk(item, f"{path}[{i}]")

    walk(obj, "$")
    return found


def count_nonfinite(obj):
    if isinstance(obj, float):
        return 0 if math.isfinite(obj) else 1
    if isinstance(obj, dict):
        return sum(count_nonfinite(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(count_nonfinite(v) for v in obj)
    return 0


# ------------------------------------------------------------------- verdicts

@dataclass(frozen=True)
class Gate:
    name: str
    ok: bool
    value: object = None


@dataclass(frozen=True)
class VerdictResult:
    verdict: str
    sanityFailures: tuple
    diagnosticFailures: tuple
    pooledRatio: float
    partialRatio: float
    partialCandidates: int

    def to_dict(self):
        return {"verdict": self.verdict,
                "sanityFailures": list(self.sanityFailures),
                "diagnosticFailures": list(self.diagnosticFailures),
                "pooledRatio": self.pooledRatio,
                "partialRatio": self.partialRatio,
                "partialCandidates": self.partialCandidates}


def _normalize_gates(gates, label):
    """Accept mapping, list of Gate/(name,gate)/dict{name,...}; reject dups."""
    items = []
    if isinstance(gates, dict):
        iterable = list(gates.items())
    else:
        iterable = list(gates)
    for entry in iterable:
        if isinstance(entry, Gate):
            name, gate = entry.name, entry
            ok, value = gate.ok, gate.value
            detail = None
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            name, gate = entry
            if isinstance(gate, Gate):
                ok, value, detail = gate.ok, gate.value, None
            elif isinstance(gate, bool):
                ok, value, detail = gate, None, None
            elif isinstance(gate, dict):
                ok, value, detail = gate.get("ok"), gate.get("value"), gate.get("detail")
            else:
                raise VerdictError(f"{label} gate {name!r}: unsupported gate form {type(gate).__name__}")
        elif isinstance(entry, dict) and "name" in entry:
            name = entry["name"]
            ok, value, detail = entry.get("ok"), entry.get("value"), entry.get("detail")
        else:
            raise VerdictError(f"{label}: unsupported gate entry {entry!r}")
        if not isinstance(name, str) or not name:
            raise VerdictError(f"{label}: gate name must be a non-empty string")
        if not isinstance(ok, bool):
            raise VerdictError(f"{label} gate {name}: ok must be bool, got {ok!r}")
        if value is not None and not _finite_number(value):
            raise VerdictError(f"{label} gate {name}: non-finite gate metric {value!r}")
        items.append((name, {"ok": ok, "value": value, "detail": detail}))
    names = [n for n, _ in items]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        raise VerdictError(f"{label}: duplicate gate names {dups}")
    return dict(items)


def _metric(gates, name, explicit, label):
    gate = gates[name]
    candidates = []
    if explicit is not None:
        candidates.append(("argument", explicit))
    if gate["value"] is not None:
        candidates.append(("gate value", gate["value"]))
    detail = gate["detail"]
    if isinstance(detail, dict):
        for key in ("ratio", "value"):
            if key in detail:
                candidates.append((f"detail.{key}", detail[key]))
    if not candidates:
        raise VerdictError(f"{label} gate {name}: missing finite metric")
    value = None
    for src, cand in candidates:
        if not _finite_number(cand):
            raise VerdictError(f"{label} gate {name}: non-finite metric from {src}: {cand!r}")
        if value is None:
            value = float(cand)
        elif float(cand) != value:
            raise VerdictError(
                f"{label} gate {name}: metric mismatch {src}={cand!r} vs {value!r}")
    return value


def decide_w87_verdict(sanity, diagnostic, *, pooled_ratio=None, partial_ratio=None,
                       partial_candidates=None, pooled_max=0.60, partial_max=0.90,
                       partial_min=1000, expected_sanity_names=None,
                       canonical_diagnostic=W87_CANONICAL_DIAGNOSTIC,
                       strata_prefix="strata_", require_strata=True):
    """Exact W87 preregistered rule, fail-closed on structural defects.

    sanity/diagnostic: mapping or list of gates (see _normalize_gates).
    pooled/partial metrics are required (explicit argument, gate value
    and/or detail.ratio must all agree when present).
    """
    for label, bound in (("pooled_max", pooled_max), ("partial_max", partial_max)):
        if not _finite_number(bound):
            raise VerdictError(f"{label} must be finite, got {bound!r}")
    if not isinstance(partial_min, int) or isinstance(partial_min, bool) or partial_min < 0:
        raise VerdictError(f"partial_min must be a non-negative int, got {partial_min!r}")
    san = _normalize_gates(sanity, "sanity")
    dia = _normalize_gates(diagnostic, "diagnostic")
    if not san:
        raise VerdictError("sanity: no gates supplied (missing cases)")
    if expected_sanity_names is not None:
        expected = set(expected_sanity_names)
        if set(san) != expected:
            raise VerdictError(
                f"sanity: gate set mismatch missing={sorted(expected - set(san))} "
                f"extra={sorted(set(san) - expected)}")
    canonical = set(canonical_diagnostic)
    missing = sorted(canonical - set(dia))
    if missing:
        raise VerdictError(f"diagnostic: missing required gates {missing}")
    unknown = sorted(n for n in dia if n not in canonical and not n.startswith(strata_prefix))
    if unknown:
        raise VerdictError(f"diagnostic: unknown gates {unknown}")
    strata = sorted(n for n in dia if n.startswith(strata_prefix))
    if require_strata and not strata:
        raise VerdictError("diagnostic: strata gates required but none present")
    pooled = _metric(dia, POOLED_GATE, pooled_ratio, "diagnostic")
    partial = _metric(dia, PARTIAL_GATE, partial_ratio, "diagnostic")
    if partial_candidates is None:
        detail = dia[PARTIAL_GATE]["detail"]
        if isinstance(detail, dict) and "candidates" in detail:
            partial_candidates = detail["candidates"]
    if partial_candidates is None:
        raise VerdictError("diagnostic: partial candidate count missing")
    if (not isinstance(partial_candidates, int) or isinstance(partial_candidates, bool)
            or partial_candidates < 0):
        raise VerdictError(f"diagnostic: partial candidates must be a non-negative int, "
                           f"got {partial_candidates!r}")
    detail = dia[PARTIAL_GATE]["detail"]
    if isinstance(detail, dict) and "candidates" in detail \
            and detail["candidates"] != partial_candidates:
        raise VerdictError("diagnostic: partial candidate count mismatch")
    if dia[POOLED_GATE]["ok"] != (pooled <= float(pooled_max)):
        raise VerdictError("diagnostic: pooled gate ok flag inconsistent with ratio/threshold")
    if dia[PARTIAL_GATE]["ok"] != (partial <= float(partial_max)
                                    and partial_candidates >= partial_min):
        raise VerdictError("diagnostic: partial gate ok flag inconsistent with ratio/floor")
    sanity_failures = tuple(sorted(n for n, g in san.items() if not g["ok"]))
    diag_failures = tuple(sorted(n for n, g in dia.items() if not g["ok"]))
    if sanity_failures:
        verdict = "FAIL-SANITY"
    elif not diag_failures:
        verdict = "RENORM_PASS"
    elif (diag_failures == (POOLED_GATE,) and pooled > float(pooled_max)
          and partial <= float(partial_max) and partial_candidates >= partial_min):
        verdict = "RENORM_PARTIAL_BENEFIT_POOLED_FAIL"
    else:
        verdict = "RENORM_REJECTED"
    return VerdictResult(verdict, sanity_failures, diag_failures,
                         pooled, partial, int(partial_candidates))


# --------------------------------------------------------------- finalization

def _check_no_circular(obj, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            norm = re.sub(r"[^a-z0-9]", "", str(k).lower())
            for frag in _CIRCULAR_KEY_FRAGMENTS:
                if frag in norm:
                    raise FinalizationError(
                        f"circular hash reference forbidden at {path}.{k}")
            _check_no_circular(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_no_circular(v, f"{path}[{i}]")


def refuse_if_finalized(results_dir, manifest_name=MANIFEST_NAME):
    manifest = Path(results_dir) / manifest_name
    if manifest.exists():
        raise FinalizationError(
            f"root already finalized (manifest exists): {manifest}")


def read_stage_records(results_dir, stages_name=STAGES_NAME):
    path = Path(results_dir) / stages_name
    if not path.is_file():
        return []
    records = []
    seen = set()
    for lno, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line.strip():
            raise FinalizationError(f"{path}:{lno}: blank stage line")
        rec = strict_loads(line)
        stage = rec.get("stage") if isinstance(rec, dict) else None
        if not isinstance(stage, str) or not stage:
            raise FinalizationError(f"{path}:{lno}: stage record without stage name")
        if stage in seen:
            raise FinalizationError(f"{path}:{lno}: duplicate stage {stage!r}")
        seen.add(stage)
        records.append(rec)
    return records


def append_stage_record(results_dir, record, stages_name=STAGES_NAME,
                        manifest_name=MANIFEST_NAME, expected_sequence=None):
    """Append one strict stage line BEFORE any manifest exists.

    Returns sha256 of the stage file after the append. The record must
    not reference the manifest or the stage file hash (non-circular).
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise FinalizationError(f"results directory missing: {results_dir}")
    refuse_if_finalized(results_dir, manifest_name)
    if not isinstance(record, dict):
        raise FinalizationError("stage record must be a mapping")
    assert_finite(record)
    _check_no_circular(record)
    stage = record.get("stage")
    if not isinstance(stage, str) or not stage:
        raise FinalizationError("stage record requires a non-empty 'stage'")
    existing = read_stage_records(results_dir, stages_name)
    names = [r["stage"] for r in existing]
    if stage in names:
        raise FinalizationError(f"duplicate stage {stage!r}")
    if expected_sequence is not None:
        seq = list(expected_sequence)
        if stage not in seq or names != seq[:len(names)] or stage != seq[len(names)]:
            raise FinalizationError(
                f"stage {stage!r} out of expected sequence {seq} after {names}")
    line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if "\n" in line:
        raise FinalizationError("stage record serialization contains newline")
    path = results_dir / stages_name
    with open(path, "ab") as fh:
        fh.write(line.encode("utf-8") + b"\n")
        fh.flush()
        os.fsync(fh.fileno())
    return sha256_file(path)


def manifest_entries(results_dir, manifest_name=MANIFEST_NAME):
    results_dir = Path(results_dir)
    entries = []
    for path in sorted(results_dir.rglob("*"), key=lambda p: p.relative_to(results_dir).as_posix()):
        if not path.is_file() or path.is_symlink():
            if path.is_symlink():
                raise FinalizationError(f"symlink refused in finalized root: {path}")
            continue
        rel = path.relative_to(results_dir).as_posix()
        if rel == manifest_name:
            continue
        entries.append(rel)
    return entries


def verify_manifest(results_dir, manifest_name=MANIFEST_NAME, stages_name=STAGES_NAME,
                    verify_stages=True):
    """Re-read a manifest from disk and verify it exactly.

    Rejects CR bytes, malformed/duplicate/unsorted lines, missing or
    extra files (stale root), and any hash mismatch.
    """
    results_dir = Path(results_dir)
    manifest = results_dir / manifest_name
    if not manifest.is_file():
        raise FinalizationError(f"manifest missing: {manifest}")
    raw = manifest.read_bytes()
    if b"\r" in raw:
        raise FinalizationError("manifest contains CR bytes (LF only required)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FinalizationError(f"manifest is not UTF-8: {exc}") from exc
    listed = {}
    order = []
    for line in text.splitlines():
        if not line:
            continue
        m = _MANIFEST_LINE.match(line)
        if not m:
            raise FinalizationError(f"malformed manifest line: {line!r}")
        digest, rel = m.group(1), m.group(2)
        if rel in listed:
            raise FinalizationError(f"duplicate manifest entry: {rel}")
        listed[rel] = digest
        order.append(rel)
    if order != sorted(order):
        raise FinalizationError("manifest entries are not in sorted order")
    actual = manifest_entries(results_dir, manifest_name)
    missing = sorted(set(order) - set(actual))
    extra = sorted(set(actual) - set(order))
    if missing:
        raise FinalizationError(f"manifest lists missing files: {missing[:5]}")
    if extra:
        raise FinalizationError(f"stale root: unlisted files present: {extra[:5]}")
    for rel in order:
        got = sha256_file(results_dir / rel)
        if got != listed[rel]:
            raise FinalizationError(f"hash mismatch for {rel}: manifest {listed[rel]} actual {got}")
    if verify_stages and stages_name in listed:
        read_stage_records(results_dir, stages_name)
    return {"entries": len(order), "verified": len(order)}


def finalize_results(results_dir, final_record, manifest_name=MANIFEST_NAME,
                     stages_name=STAGES_NAME, expected_stage_sequence=None):
    """Immutable finalization, in the only safe order:

    1. append the final stage record (payload hashes only);
    2. write the LF manifest over all files except itself;
    3. re-verify the manifest from disk before returning.
    The manifest's own hash is reported to the caller only; writing
    it back into any finalized file would be circular and is refused
    by append_stage_record's circular-key check.
    """
    results_dir = Path(results_dir)
    refuse_if_finalized(results_dir, manifest_name)
    stages_sha = append_stage_record(results_dir, final_record, stages_name,
                                     manifest_name, expected_stage_sequence)
    entries = manifest_entries(results_dir, manifest_name)
    lines = "".join(f"{sha256_file(results_dir / rel)}  {rel}\n" for rel in entries)
    manifest = results_dir / manifest_name
    with open(manifest, "xb") as fh:
        fh.write(lines.encode("utf-8"))
        fh.flush()
        os.fsync(fh.fileno())
    result = verify_manifest(results_dir, manifest_name, stages_name)
    return {"stage": final_record.get("stage"), "stagesSha256": stages_sha,
            "entries": result["entries"], "verified": result["verified"],
            "manifestSha256": sha256_file(manifest)}
