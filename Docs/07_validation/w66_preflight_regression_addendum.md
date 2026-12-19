# W66 preflight regression addendum (harness-expectation fix)

Short addendum to `Docs/07_validation/w66_native_integration.md`. The
two tripwire-harness expectation defects recorded there are fixed in a
new standalone successor, `tools/w66_preflight_regression.py`, and
re-proven against the **dev** preregistration/build only. All frozen
W66 files, the frozen battery (`tools/w66_test_preflight.py`), and W66
evidence are unchanged — verified at handoff: every
`tools/w66_*`/`tools/w65_evaluate.py` hash in the prospective
preregistration still matches the file on disk. No builds, scoring,
frozen-suite rerun, reconstruction, GPU, or real/closed/reserved/W5
inputs; nothing deleted, committed, pushed, or installed. Evidence:
`D:/ARCMesh/W66-preflight-regression-20261212/`.

## Command

```text
python tools/w66_preflight_regression.py --root D:/ARCMesh/W66-diag-20261212 --build-dir D:/ARCMesh/W66-diag-20261212/build --trip-root D:/ARCMesh/W66-preflight-regression-20261212
```

## Result: 14/14, exit 0 (every case exact-set strict, tripwire-proven)

Tripwire = `sitecustomize.py` recording every `subprocess.Popen`
inside the unchanged `tools/w66_evaluate.py` process. Self-test proves
recording works (1 launch recorded). Every bad case: exit 2, **0
launches**, category set exactly as expected:

| case | category (exact) |
|---|---|
| missing preregistration | `prereg_missing` |
| malformed JSON | `prereg_malformed` |
| **W65 phantom keys (corrected)** | exactly `hash_coverage_extra`, detail naming **both** `retained:ordinary:field.tsdf` and `retained:thingap:field.tsdf` |
| duplicate JSON key | `prereg_duplicate_json_keys` |
| alias absolute-for-relative | `hash_key_noncanonical_or_alias` + `hash_key_duplicate_alias` + `hash_coverage_extra` |
| omitted entry | `hash_coverage_omitted` |
| extra unknown key | `hash_coverage_extra` |
| hash mismatch / malformed value | `hash_mismatch` / `hash_value_malformed` |
| config tamper (`peakFactor`) | `config_mismatch` |
| wrong/empty build dir | `hash_coverage_omitted` + `hash_coverage_extra` |
| **non-fresh results root (corrected)** | stdout exactly `PREFLIGHT-FAIL results_root_not_fresh`; sole sentinel byte-identical afterwards, no `PREFLIGHT_FAILED.json`, zero writes |
| valid control (`--preflight-only`, dev prereg) | exit 0, proof JSON ok, 0 launches |

## Hashes and timings

- Results JSON (`w66_preflight_regression_results.json`):
  SHA-256 `51a9e6c6…f5ca` (genuine dev preregistration `adfb4e8d…0e13`).
- LF `SHA256SUMS` over the regression tree: 25 entries, 0 CR bytes,
  `sha256sum -c` re-verified 25 OK; file SHA-256 `120d12c7…3f29`.
  (A post-hoc `sha256sum_check.log` sits beside it, outside the sums.)
- Timings (wall): regression run **3.744 s** shell (case total
  3.546 s); slowest case `tripwire_selftest_records_launch` **0.475 s**
  (all evaluator cases 0.117–0.287 s); external `sha256sum -c` 0.094 s.

Disposition: the harness-expectation gap from the W66 report is closed
by this successor under the dev preregistration. The frozen W66
prospective record (161/161) and the frozen battery (12/14 recorded)
stand exactly as written; no production or release claim is made.
