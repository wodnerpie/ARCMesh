#!/usr/bin/env python3
"""W88 Part A: W87 frozen prospective verdict/integrity audit.

Reads ONLY (as prospective content)
  D:/ARCMesh/W87-prospective-20261212/results/summary.json
  D:/ARCMesh/W87-prospective-20261212/results/SHA256SUMS
  D:/ARCMesh/W87-prospective-20261212/results/STAGES.jsonl
No other prospective file is read, hashed, reanalysed or rescored; no
gate is recomputed from diagnostic data. The serialized gates inside
summary.json are counted and fed to the exact preregistered rule in
tools/w88_verdict.py. Repository code/docs are cited by line for the
defect proof. Writes one strict-JSON receipt (exclusive, LF) under
the evidence root. W87 files are never modified.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w88_verdict import (  # noqa: E402
    MANIFEST_NAME, STAGES_NAME, W87_CANONICAL_DIAGNOSTIC, count_nonfinite,
    decide_w87_verdict, find_nonfinite_paths, legacy_parse, load_strict_json,
    sha256_file, strict_loads, write_strict_json_exclusive,
)

PROSPECTIVE_RESULTS = Path("D:/ARCMesh/W87-prospective-20261212/results")
ALLOWED = ("summary.json", "SHA256SUMS", "STAGES.jsonl")
EXPECTED_STAGE_SEQUENCE = ["preflight", "raster-check", "build-probe",
                           "run-probe", "run-timing", "external", "finalize"]
THRESHOLDS = {"pooled_max": 0.60, "partial_max": 0.90, "partial_min": 1000}


def _sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prospective-results", default=str(PROSPECTIVE_RESULTS))
    ap.add_argument("--evidence-root", required=True)
    args = ap.parse_args()
    results = Path(args.prospective_results)
    expected_dir = PROSPECTIVE_RESULTS.resolve()
    if results.resolve() != expected_dir:
        print(f"ABORT prospective root not the frozen W87 root: {results}")
        return 2
    paths = {name: results / name for name in ALLOWED}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        print(f"ABORT allowlisted files missing: {missing}")
        return 2
    out_path = Path(args.evidence_root) / "evidence" / "w88_audit_receipt.json"
    if out_path.exists():
        print(f"ABORT receipt exists (immutable): {out_path}")
        return 2
    raw = {name: paths[name].read_bytes() for name in ALLOWED}
    hashes = {name: _sha256_bytes(raw[name]) for name in ALLOWED}
    sizes = {name: len(raw[name]) for name in ALLOWED}
    cr_counts = {name: raw[name].count(b"\r") for name in ALLOWED}

    # --- SHA256SUMS structure (allowlisted file only) ---
    sums_text = raw["SHA256SUMS"].decode("utf-8")
    sums_lines = [ln for ln in sums_text.splitlines() if ln]
    sums_entries = {}
    malformed = []
    duplicates = []
    for ln in sums_lines:
        parts = ln.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            malformed.append(ln[:120])
            continue
        if parts[1] in sums_entries:
            duplicates.append(parts[1])
        sums_entries[parts[1]] = parts[0]
    order = [ln.split("  ", 1)[1] for ln in sums_lines
             if len(ln.split("  ", 1)) == 2 and len(ln.split("  ", 1)[0]) == 64]

    # --- STAGES.jsonl structure (allowlisted file only) ---
    stage_lines = raw["STAGES.jsonl"].decode("utf-8").splitlines()
    stage_records = []
    stage_parse_errors = []
    for i, line in enumerate(stage_lines, 1):
        try:
            stage_records.append(strict_loads(line))
        except Exception as exc:  # recorded, not hidden
            stage_parse_errors.append({"line": i, "error": str(exc)})
    stage_names = [r.get("stage") if isinstance(r, dict) else None for r in stage_records]
    first6 = b"\n".join(raw["STAGES.jsonl"].splitlines()[:6]) + b"\n"
    first6_sha = _sha256_bytes(first6)
    finalize_rec = stage_records[-1] if len(stage_records) == 7 else {}
    external_rec = stage_records[5] if len(stage_records) == 7 else {}
    sums_audit = {
        "entriesParsed": len(sums_entries),
        "linesTotal": len(sums_lines),
        "malformedLines": malformed,
        "duplicateEntries": sorted(set(duplicates)),
        "sortedOrder": order == sorted(order),
        "entryForSummaryMatchesComputed": sums_entries.get("summary.json") == hashes["summary.json"],
        "entryForStagesMatchesComputedFullFile":
            sums_entries.get("STAGES.jsonl") == hashes["STAGES.jsonl"],
        "entryForStagesMatchesFirstSixLinesPrefix":
            sums_entries.get("STAGES.jsonl") == first6_sha,
        "firstSixLinesSha256": first6_sha,
        "note": ("Manifest generated before the finalize stage record was "
                 "appended (tools/w87_evaluate.py:1244-1258), so the "
                 "STAGES.jsonl entry matches the 6-line prefix, not the final "
                 "7-line file. Full 4152-file re-verification was not redone "
                 "in W88 (allowlist); parent-reported result is 4151/4152 "
                 "with this same sole mismatch."),
    }
    ext_extra = external_rec.get("extra", {}) if isinstance(external_rec, dict) else {}
    fin_extra = finalize_rec.get("extra", {}) if isinstance(finalize_rec, dict) else {}
    stages_audit = {
        "records": len(stage_records),
        "stageNames": stage_names,
        "expectedSequence": EXPECTED_STAGE_SEQUENCE,
        "sequenceMatches": stage_names == EXPECTED_STAGE_SEQUENCE,
        "duplicateStages": [s for s, c in Counter(stage_names).items() if c > 1],
        "strictParseErrors": stage_parse_errors,
        "externalRecordSummarySha256": ext_extra.get("summarySha256"),
        "externalRecordMatchesFinalSummary":
            ext_extra.get("summarySha256") == hashes["summary.json"],
        "finalizeRecordSummarySha256": fin_extra.get("summarySha256"),
        "finalizeRecordMatchesFinalSummary":
            fin_extra.get("summarySha256") == hashes["summary.json"],
        "finalizeSha256sumsEntriesField": fin_extra.get("sha256sumsEntries"),
        "finalizeSha256sumsVerifiedField": fin_extra.get("sha256sumsVerified"),
        "note": ("The external record (line 6) hashes summary.json before "
                 "finalize injects launchTiming and rewrites it "
                 "(tools/w87_evaluate.py:1238-1243); the finalize record "
                 "(line 7) hashes the rewritten summary. The finalize "
                 "record was appended after SHA256SUMS was generated and "
                 "verified (:1258), which is the sole manifest mismatch."),
    }

    # --- summary.json strictness (legacy tolerant parse for audit) ---
    summary_text = raw["summary.json"].decode("utf-8")
    strict_ok = True
    strict_error = None
    try:
        strict_loads(summary_text)
    except Exception as exc:
        strict_ok = False
        strict_error = str(exc)
    summary, legacy_info = legacy_parse(summary_text)
    nonfinite_total = count_nonfinite(summary)
    nonfinite_paths = find_nonfinite_paths(summary, cap=25)

    sanity = summary.get("sanity", {})
    diagnostic = summary.get("diagnostic", {})
    strata_results = summary.get("strata", {})
    sanity_fail = sorted(n for n, g in sanity.items() if not g.get("ok"))
    diag_fail = sorted(n for n, g in diagnostic.items() if not g.get("ok"))
    strata_diag_fail = [n for n in diag_fail if n.startswith("strata_")]
    canonical_present = [n for n in W87_CANONICAL_DIAGNOSTIC if n in diagnostic]
    strata_structural = {"diagnosticStrataKeys": 0, "strataResultKeys": 0,
                         "diagnosticStrataKeysWithoutResult": [],
                         "gatedStrataResultsWithoutDiagnosticKey": []}
    if isinstance(strata_results, dict):
        strata_structural["strataResultKeys"] = len(strata_results)
        gated = set()
        for key, val in strata_results.items():
            if isinstance(val, dict) and not val.get("excluded") and val.get("count", 0) > 0:
                gated.add(key)
        diag_strata = {n for n in diagnostic if n.startswith("strata_")}
        strata_structural["diagnosticStrataKeys"] = len(diag_strata)
        # Structural key correspondence only (no rescoring of values):
        # strata_results keys are "variant|pat_src|v{vi}|c{comp}|zone";
        # diagnostic keys are "strata_variant_pat_src_v{vi}_c{comp}_zone".
        def _to_diag(k):
            variant, combo, view, comp, zone = k.split("|")
            return f"strata_{variant}_{combo}_{view}_{comp}_{zone}"
        expected_diag = {_to_diag(k) for k in gated}
        strata_structural["diagnosticStrataKeysWithoutResult"] = sorted(
            diag_strata - expected_diag)[:25]
        strata_structural["gatedStrataResultsWithoutDiagnosticKey"] = sorted(
            expected_diag - diag_strata)[:25]
        strata_structural["structuralKeySetsEqual"] = diag_strata == expected_diag

    pooled_detail = diagnostic.get("pooled_trimmed_ratio_renorm", {}).get("detail", {})
    partial_detail = diagnostic.get("partial_trimmed_ratio", {}).get("detail", {})
    pooled_ratio = pooled_detail.get("ratio")
    partial_ratio = partial_detail.get("ratio")
    partial_candidates = partial_detail.get("candidates")
    sine_panel = summary.get("sinePanel", {})
    decision = None
    decision_error = None
    try:
        result = decide_w87_verdict(
            sanity, diagnostic,
            pooled_ratio=pooled_ratio, partial_ratio=partial_ratio,
            partial_candidates=partial_candidates, **THRESHOLDS)
        decision = result.to_dict()
    except Exception as exc:
        decision_error = str(exc)

    receipt = {
        "schema": "w88_w87_frozen_verdict_audit_v1",
        "allowlistedFiles": {name: {"sha256": hashes[name], "bytes": sizes[name],
                                     "crBytes": cr_counts[name]} for name in ALLOWED},
        "prospectiveContentRead": list(ALLOWED),
        "fullManifestReverification": "not_redone_per_allowlist",
        "parentReportedManifestVerification": {"verified": 4151, "entries": 4152},
        "manifestAudit": sums_audit,
        "stagesAudit": stages_audit,
        "summaryStrictJsonAudit": {
            "strictParseOk": strict_ok,
            "strictParseError": strict_error,
            "legacyDuplicateKeys": sorted(set(legacy_info["duplicateKeys"])),
            "legacyNonstandardConstants": Counter(legacy_info["constants"]),
            "nonfiniteValueCount": nonfinite_total,
            "nonfiniteExamplePaths": nonfinite_paths,
            "note": ("Legacy summary.json was serialized with Python default "
                     "json.dumps (allow_nan=True), so _ratio infinities "
                     "(tools/w87_evaluate.py:432-433) appear as Infinity "
                     "tokens; rejected by the W88 strict loader."),
        },
        "serializedVerdicts": {
            "verdictSanity": summary.get("verdictSanity"),
            "sanityPassed": summary.get("sanityPassed"),
            "sanityTotal": summary.get("sanityTotal"),
            "verdictDiagnostic": summary.get("verdictDiagnostic"),
            "diagnosticPassed": summary.get("diagnosticPassed"),
            "diagnosticTotal": summary.get("diagnosticTotal"),
            "verdictKernel": summary.get("verdictKernel"),
            "verdictW72AbsoluteBil": summary.get("verdictW72AbsoluteBil"),
            "verdictW72AbsoluteRenorm": summary.get("verdictW72AbsoluteRenorm"),
            "w72BilPassed": (summary.get("w72", {}).get("bil", {}) or {}).get("passed"),
            "w72BilTotal": (summary.get("w72", {}).get("bil", {}) or {}).get("total"),
            "w72RenormPassed": (summary.get("w72", {}).get("renorm", {}) or {}).get("passed"),
            "w72RenormTotal": (summary.get("w72", {}).get("renorm", {}) or {}).get("total"),
        },
        "serializedGateCounts": {
            "sanityGates": len(sanity),
            "sanityFailures": sanity_fail,
            "diagnosticGates": len(diagnostic),
            "diagnosticFailures": diag_fail,
            "diagnosticFailureCount": len(diag_fail),
            "strataDiagnosticFailures": len(strata_diag_fail),
            "nonStrataDiagnosticFailures": [n for n in diag_fail if not n.startswith("strata_")],
            "canonicalDiagnosticPresent": canonical_present,
        },
        "strataStructuralAudit": strata_structural,
        "preregisteredRuleInputs": {
            "thresholds": THRESHOLDS,
            "pooledRatioSerialized": pooled_ratio,
            "sinePanelTrimmedRatioSerialized": sine_panel.get("trimmedRatio"),
            "pooledRatiosAgree": pooled_ratio == sine_panel.get("trimmedRatio"),
            "partialRatioSerialized": partial_ratio,
            "sinePanelPartialTrimmedRatioSerialized": sine_panel.get("partialTrimmedRatio"),
            "partialRatiosAgree": partial_ratio == sine_panel.get("partialTrimmedRatio"),
            "partialCandidatesSerialized": partial_candidates,
            "pooledGateOkSerialized": diagnostic.get("pooled_trimmed_ratio_renorm", {}).get("ok"),
            "partialGateOkSerialized": diagnostic.get("partial_trimmed_ratio", {}).get("ok"),
        },
        "correctVerdictUnderPreregisteredRule": decision,
        "correctVerdictError": decision_error,
        "discrepancy": {
            "serializedKernelVerdict": summary.get("verdictKernel"),
            "preregisteredRuleVerdict": (decision or {}).get("verdict"),
            "labelsDiffer": bool(decision) and summary.get("verdictKernel") != decision["verdict"],
            "frozenDiscrepancyPreserved": True,
            "mechanism": ("tools/w87_evaluate.py:1062-1065 assigns "
                          "RENORM_PARTIAL_BENEFIT_POOLED_FAIL from pooled>0.60, "
                          "partial<=0.90 and candidates>=1000 alone, without "
                          "requiring the other diagnostic gates (incl. strata) "
                          "to pass, contrary to "
                          "Docs/07_validation/w87_preregistration.md:208-213. "
                          "Serialized diagnostic failures here are exactly the "
                          "pooled gate plus 260 strata gates, so the preregistered "
                          "text verdict is RENORM_REJECTED."),
            "w87FilesModifiedByW88": False,
            "w87RerunOrRescored": False,
        },
        "codeReferences": {
            "legacyPartialBranch": "tools/w87_evaluate.py:1062-1065",
            "finalizeAppendAfterHashing": "tools/w87_evaluate.py:1244-1258",
            "legacyJsonDumps": "tools/w87_evaluate.py:1089-1090 and 1242-1243",
            "ratioInfinitySource": "tools/w87_evaluate.py:432-433",
            "preregisteredDecisionRule": "Docs/07_validation/w87_preregistration.md:202-214",
            "preregisteredGateBounds": "Docs/07_validation/w87_preregistration.md:184-200",
        },
    }
    # Counter is not JSON-serializable for strict writer if left as Counter of str->int it is a dict subclass; convert.
    receipt["summaryStrictJsonAudit"]["legacyNonstandardConstants"] = dict(
        receipt["summaryStrictJsonAudit"]["legacyNonstandardConstants"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sha = write_strict_json_exclusive(out_path, receipt)
    print(f"[w88_audit] serialized={summary.get('verdictKernel')} "
          f"preregistered={(decision or {}).get('verdict')} "
          f"diagFail={len(diag_fail)} strataFail={len(strata_diag_fail)} receiptSha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
