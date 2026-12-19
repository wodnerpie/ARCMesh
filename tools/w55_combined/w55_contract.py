#!/usr/bin/env python3
"""W55 strict machine-readable fixture contract (evaluation only).

One canonical success/failure vocabulary is shared by the fixture
generator (w55_prospective.cpp, `gen` mode) and every consumer
(this module / w55_evaluate.py). The vocabulary mirrors the C++ tokens
in w55_adapter.hpp exactly; parse_adapter_tokens() proves the two lists
agree (regression-tested by w55_contract_tests.py).

Manifest format (JSON, strict):
  {"version": 1, "fixtures": [{"name": "<snake_name>", "expected": "<TOKEN>"}, ...]}
Rejected (each with a named CONTRACT_* error, nothing silently ignored):
  * missing manifest file / unreadable / not JSON object
  * duplicate JSON keys at any level, duplicate fixture names
  * top-level keys other than exactly {version, fixtures}
  * version != 1 (or non-integer), fixtures not a list
  * fixture objects with keys other than exactly {name, expected}
  * missing / empty / malformed fixture names (must match [a-z0-9_]+)
  * expected tokens outside ALLOWED_TOKENS -- this includes the two
    historical W54 mismatches: "success" (W54 generator manifest) and
    "W54_OK" (W54 solver code), which must never reappear as W55 tokens.
Comparison against a frozen expectation additionally rejects missing and
unexpected fixtures and token mismatches per fixture.
"""
import json
import re
from pathlib import Path

ALLOWED_TOKENS = {
    "W55_OK",
    "W55_OK_DISABLED",
    "W55_FAIL_INVALID_CONFIG",
    "W55_FAIL_EXTRACTION",
    "W55_FAIL_BUDGET_BEFORE_ALLOC",
    "W55_FAIL_ORIENTATION_EMPTY",
    "W55_FAIL_ORIENTATION_INDEX_RANGE",
    "W55_FAIL_ORIENTATION_NONFINITE",
    "W55_FAIL_ORIENTATION_REPEATED_INDEX",
    "W55_FAIL_ORIENTATION_DUPLICATE_TRIANGLE",
    "W55_FAIL_ORIENTATION_INCIDENCE_GT2",
    "W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT",
    "W55_FAIL_ORIENTATION_ZERO_EVIDENCE",
    "W55_FAIL_ORIENTATION_UNKNOWN",
}

# Historical tokens that caused the frozen W54 185/186 manifest failure:
# generator wrote "success", evaluator expected "W54_OK". Neither is a
# W55 token; the contract must reject both as malformed.
HISTORICAL_FORBIDDEN_TOKENS = {"success", "W54_OK"}

NAME_RE = re.compile(r"^[a-z0-9_]+$")


class _DupKeyError(ValueError):
    pass


def _no_dup_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise _DupKeyError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_adapter_tokens(header_path):
    """Extract the canonical token strings from w55_adapter.hpp."""
    text = Path(header_path).read_text()
    tokens = set(re.findall(r'"(W55_[A-Z0-9_]+)"', text))
    return tokens


def load_manifest_errors(path):
    """Return (data_or_None, errors). data is {'version':1,'fixtures':[...]} on success."""
    p = Path(path)
    if not p.exists():
        return None, [f"CONTRACT_MISSING_MANIFEST path={path}"]
    try:
        raw = p.read_text()
    except OSError as exc:
        return None, [f"CONTRACT_UNREADABLE_MANIFEST {exc}"]
    try:
        data = json.loads(raw, object_pairs_hook=_no_dup_object)
    except _DupKeyError as exc:
        return None, [f"CONTRACT_DUPLICATE_KEY {exc}"]
    except json.JSONDecodeError as exc:
        return None, [f"CONTRACT_MALFORMED_JSON {exc}"]
    errors = []
    if not isinstance(data, dict):
        return None, ["CONTRACT_MALFORMED_TOPLEVEL not an object"]
    if set(data.keys()) != {"version", "fixtures"}:
        errors.append(
            f"CONTRACT_MALFORMED_TOPLEVEL keys={sorted(data.keys())} expected=['fixtures', 'version']")
        return None, errors
    if not isinstance(data["version"], int) or isinstance(data["version"], bool) or data["version"] != 1:
        errors.append(f"CONTRACT_MALFORMED_VERSION version={data['version']!r}")
        return None, errors
    fixtures = data["fixtures"]
    if not isinstance(fixtures, list):
        return None, ["CONTRACT_MALFORMED_FIXTURES not a list"]
    seen = set()
    for idx, fx in enumerate(fixtures):
        if not isinstance(fx, dict):
            errors.append(f"CONTRACT_MALFORMED_FIXTURE index={idx} not an object")
            continue
        if set(fx.keys()) != {"name", "expected"}:
            errors.append(
                f"CONTRACT_MALFORMED_FIXTURE index={idx} keys={sorted(fx.keys())} expected=['expected', 'name']")
            continue
        name, token = fx["name"], fx["expected"]
        if not isinstance(name, str) or not NAME_RE.match(name):
            errors.append(f"CONTRACT_MALFORMED_NAME index={idx} name={name!r}")
            continue
        if name in seen:
            errors.append(f"CONTRACT_DUPLICATE_FIXTURE name={name}")
            continue
        seen.add(name)
        if not isinstance(token, str) or token not in ALLOWED_TOKENS:
            kind = ("historical W54 token" if token in HISTORICAL_FORBIDDEN_TOKENS
                    else "unknown token")
            errors.append(f"CONTRACT_MALFORMED_TOKEN name={name} token={token!r} ({kind})")
    if errors:
        return None, errors
    return data, []


def manifest_map(data):
    return {fx["name"]: fx["expected"] for fx in data["fixtures"]}


def compare_to_expected(data, expected):
    """Strict comparison vs frozen expectation {name: token}. Returns error list."""
    got = manifest_map(data)
    errors = []
    for name in sorted(set(expected) - set(got)):
        errors.append(f"CONTRACT_MISSING_FIXTURE name={name}")
    for name in sorted(set(got) - set(expected)):
        errors.append(f"CONTRACT_UNEXPECTED_FIXTURE name={name}")
    for name in sorted(set(got) & set(expected)):
        if got[name] != expected[name]:
            errors.append(
                f"CONTRACT_TOKEN_MISMATCH name={name} got={got[name]!r} expected={expected[name]!r}")
    return errors


def preflight_manifest(path, expected):
    """Full preflight: load strictly, then compare to frozen expectation.

    Returns (ok, errors, data). Must run BEFORE any measurement; on
    failure the evaluator aborts without running the prospective body.
    """
    data, errors = load_manifest_errors(path)
    if errors:
        return False, errors, None
    errors = compare_to_expected(data, expected)
    return (not errors), errors, data
