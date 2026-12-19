#!/usr/bin/env python3
"""Validation-throughput runner: parallel dev validation without weakening gates.

Deep module, small interface: declare independent jobs (argv, deps, resources,
cpu weight), and this module schedules them under a logical-CPU budget,
streaming each job's log live, keeping other independent lanes running when one
lane fails (unless --fail-fast), and writing one-shot immutable evidence.

It is development orchestration only.  It does not replace the supervisor /
benchmark-workflow policy for production attempts: no gate is added, removed,
retried or reordered here.  Dependencies and exclusive/resource constraints are
the caller's declaration of the *existing* ordering (e.g. a dense stage that
must wait for a camera gate stays a dependent job; GPU work stays behind the
single gpu lease).  Synthetic timing jobs in the tests prove scheduling only,
never production speedup.

Resource contract
-----------------
* ``weight`` -- logical CPUs a job may use; running weights sum to at most
  ``--max-cpu`` (default 2).  A job heavier than the budget is refused.
* ``resources`` -- named capacity-1 leases (e.g. ``gpu``, ``build:<tree>``).
  Held in-process and, when ``--lease-dir`` is given (or by default next to the
  evidence root), as cross-process O_EXCL lease files so two vt runs on one
  machine cannot both hold the A770 lease or build in one tree.
* ``exclusive`` -- job runs alone (CTest RUN_SERIAL semantics).
* ``cpus`` -- explicit logical processors reserved for this job alone: no
  other running job may use them (in-process, and across processes via the
  same capacity-1 lease files as ``resources`` when a lease dir is in effect),
  and the child process affinity is set to exactly this set before resume.
  The declared set must be a subset of the launcher's own affinity mask:
  the runner refuses a reservation that would broaden parent affinity.
  ``len(cpus)`` must equal ``weight``. Reservation binds cooperating
  validation-throughput runs only; it is not a guarantee of exclusive cores
  against unrelated processes on the machine.
* ``priority`` -- declared child priority class (``low``/``below_normal``/
  ``normal``; empty = inherit the launcher's class). Empty is the default
  everywhere, including CTest shards, so an intentional low-priority
  launcher limit is preserved unless the caller explicitly declares a
  priority (receipted either way). Above-normal classes are refused.
* ``deps`` -- job starts only after every dep passed; a failed dep marks the
  dependent ``skipped_dependency_failed`` (visible, verdict still fail).

One-attempt evidence: the evidence directory must be fresh; an O_EXCL attempt
claim is written before the first child.  Re-running into the same directory
is refused, never resumed or retried.  Job timeouts are enforced through the
repo's Windows Job Object runner (``tools/win_job.py``) on Windows, so a
timed-out child tree is terminated and ownership is receipted.

CTest shards: per-test TIMEOUT properties stay ctest's own enforcement (no
``--timeout`` is passed); the outer shard bound is the SUM of member
effective timeouts plus grace, so it cannot kill a shard whose members each
finish within their own timeout.  After a shard finishes, its log is
verified against the exact member list — missing, unexpected, duplicated or
non-passed members fail the job even on exit 0.  Inherited thread/GPU
environment is capped or scrubbed to the declared budget (receipted);
explicit per-job attempts to overbook are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA_ATTEMPT = "arcmesh-validation-throughput-attempt-v1"
SCHEMA_RECEIPT = "arcmesh-validation-throughput-job-v1"
SCHEMA_SUMMARY = "arcmesh-validation-throughput-summary-v1"
SCHEMA_ANALYSIS = "arcmesh-validation-throughput-analysis-v1"
TOOL_VERSION = "1.2.0"
# Declared child priority classes (Windows constants). Deliberately no
# above-normal/high/realtime: validation jobs get at most a normal share,
# and only when the caller explicitly declares it (default is inherit).
PRIORITY_CLASSES = {"low": 0x00000040, "below_normal": 0x00004000, "normal": 0x00000020}

# Inherited environment that can silently overbook the CPU budget or select a
# GPU behind the lease's back. Inherited values are capped/scrubbed in
# _execute (and receipted); explicit per-job env attempting the same is
# refused in validate_jobs. Never a substitute for the declared contract
# (weight / gpu resource), only a guard against ambient shell state.
THREAD_ENV_VARS = (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
)
GPU_ENV_VARS = (
    "ONEAPI_DEVICE_SELECTOR", "SYCL_DEVICE_FILTER", "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
)
GPU_DEVICE_VALUES = {"gpu", "cuda", "level_zero", "l0", "opencl", "sycl", "oneapi"}
SHARD_GRACE_S = 300  # ctest startup/teardown slack on top of the member-timeout sum

_TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


class Refusal(Exception):
    def __init__(self, code: str, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.details = details


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass
class Job:
    id: str
    argv: list[str]
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_s: int = 600
    weight: int = 1
    resources: list[str] = field(default_factory=list)
    deps: list[str] = field(default_factory=list)
    lane: str = ""
    exclusive: bool = False
    priority: str = ""
    cpus: list[int] = field(default_factory=list)
    # CTest jobs only: post-run log verification against `members`, with each
    # member's effective CTest TIMEOUT (property, or the assumed default for
    # property-less tests) receipted in `member_timeouts`.
    kind: str = ""
    members: list[str] = field(default_factory=list)
    member_timeouts: dict[str, int] = field(default_factory=dict)

    def spec_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "argv": list(self.argv), "cwd": self.cwd,
            "env": dict(sorted(self.env.items())), "timeout_s": self.timeout_s,
            "weight": self.weight, "resources": sorted(set(self.resources)),
            "deps": list(self.deps), "lane": self.lane or self.id,
            "exclusive": bool(self.exclusive), "kind": self.kind,
            "priority": self.priority, "cpus": list(self.cpus),
            "members": list(self.members),
            "member_timeouts": dict(sorted(self.member_timeouts.items())),
        }


def _makeflags_parallel_limit(value: str) -> int | None:
    """Parallelism declared by a MAKEFLAGS string: None = unused, -1 = unbounded."""
    m = re.search(r"(?:^|\s)-j\s*(\d*)", value)
    if not m:
        return None
    return int(m.group(1)) if m.group(1) else -1


def clamp_makeflags(value: str, limit: int) -> tuple[str, bool]:
    """Rewrite an inherited MAKEFLAGS -j to at most `limit`; return (new, changed)."""
    def repl(m: re.Match) -> str:
        head, num = m.group(1), m.group(2)
        return f"{head}-j{limit}" if (not num or int(num) > limit) else m.group(0)
    new, n = re.subn(r"(^|\s)-j\s*(\d*)", repl, value, count=1)
    return new, n > 0 and new != value


def _argv_parallel_limit(argv: list[str]) -> int | None:
    """Parallelism declared in argv (--parallel/-j/--jobs): None=unused, -1=unbounded."""
    for i, tok in enumerate(argv):
        if tok in ("--parallel", "--jobs", "-j"):
            nxt = argv[i + 1] if i + 1 < len(argv) else ""
            return int(nxt) if nxt.isdigit() else -1
        m = re.fullmatch(r"(?:--parallel|--jobs)=(\d+)", tok) or re.fullmatch(r"-j(\d+)", tok)
        if m:
            return int(m.group(1))
        if tok.startswith(("--parallel=", "--jobs=")):
            return -1
    return None


def _argv_requests_gpu(argv: list[str]) -> bool:
    for i, tok in enumerate(argv):
        if tok in ("--gpu", "--cuda", "--level-zero", "--use-gpu"):
            return True
        if tok == "--device" and i + 1 < len(argv) and \
                argv[i + 1].strip().lower() in GPU_DEVICE_VALUES:
            return True
        if tok.startswith("--device=") and \
                tok.split("=", 1)[1].strip().lower() in GPU_DEVICE_VALUES:
            return True
    return False


def validate_jobs(jobs: list[Job], *, max_cpu: int, allow_gpu: bool) -> None:
    if not jobs:
        raise Refusal("no_jobs", "job list is empty; nothing to run (refusing vacuous pass)")
    if isinstance(max_cpu, bool) or not isinstance(max_cpu, int) or max_cpu < 1:
        raise Refusal("max_cpu_invalid", f"--max-cpu must be a positive integer, got {max_cpu!r}")
    seen: set[str] = set()
    for job in jobs:
        if not JOB_ID_RE.match(job.id):
            raise Refusal("job_id_invalid", f"invalid job id: {job.id!r}")
        if job.id in seen:
            raise Refusal("job_id_duplicate", f"duplicate job id: {job.id}")
        seen.add(job.id)
        if not job.argv or not all(isinstance(a, str) and a for a in job.argv):
            raise Refusal("argv_invalid", f"job {job.id}: argv must be non-empty strings")
        if isinstance(job.weight, bool) or not isinstance(job.weight, int) or job.weight < 1:
            raise Refusal("weight_invalid", f"job {job.id}: weight must be a positive integer")
        if job.weight > max_cpu:
            raise Refusal("weight_over_budget",
                          f"job {job.id}: weight {job.weight} exceeds --max-cpu {max_cpu}")
        if isinstance(job.timeout_s, bool) or not isinstance(job.timeout_s, int) or job.timeout_s < 1:
            raise Refusal("timeout_invalid", f"job {job.id}: timeout_s must be positive")
        if not isinstance(job.priority, str) or job.priority not in ("", *PRIORITY_CLASSES):
            raise Refusal("priority_invalid",
                          f"job {job.id}: priority {job.priority!r} must be one of "
                          f"{sorted(PRIORITY_CLASSES)} (or empty to inherit); "
                          f"above-normal classes are refused on this dev scheduler")
        cpus = list(job.cpus or [])
        if any(isinstance(c, bool) or not isinstance(c, int) for c in cpus):
            raise Refusal("cpus_invalid",
                          f"job {job.id}: cpus must be logical processor numbers, got {cpus!r}")
        if len(set(cpus)) != len(cpus):
            raise Refusal("cpus_duplicate", f"job {job.id}: duplicate cpus {cpus}")
        ncpu = os.cpu_count() or 0
        if cpus and (min(cpus) < 0 or (ncpu and max(cpus) >= ncpu)):
            raise Refusal("cpus_invalid",
                          f"job {job.id}: cpus {cpus} outside 0..{ncpu - 1}")
        if cpus and len(cpus) != job.weight:
            raise Refusal("cpu_weight_mismatch",
                          f"job {job.id}: declares {len(cpus)} reserved cpus {cpus} but "
                          f"weight {job.weight}; the reservation must match the CPU "
                          f"budget it consumes (set weight == len(cpus))")
        if "gpu" in job.resources and not allow_gpu:
            raise Refusal("gpu_not_allowed",
                          f"job {job.id}: declares the gpu resource; pass --allow-gpu to run it here")
        # Ambient/explicit overbooking must not defeat the weight budget.
        limit = _argv_parallel_limit(job.argv)
        if limit == -1:
            raise Refusal("parallel_unbounded",
                          f"job {job.id}: argv declares unbounded parallelism "
                          f"(--parallel/-j without a value); set an explicit value <= weight "
                          f"or raise weight (and --max-cpu) to match")
        if limit is not None and limit > job.weight:
            raise Refusal("parallel_overbooked",
                          f"job {job.id}: argv declares parallelism {limit} > weight {job.weight}; "
                          f"the scheduler budget would be a lie")
        if _argv_requests_gpu(job.argv) and "gpu" not in job.resources:
            raise Refusal("gpu_undeclared",
                          f"job {job.id}: argv appears to request a GPU but the job does not "
                          f"declare the gpu resource (lease bypass); declare resources=['gpu'] "
                          f"and pass --allow-gpu, or run it on CPU")
        for var in THREAD_ENV_VARS + ("CMAKE_BUILD_PARALLEL_LEVEL",):
            if var in job.env:
                try:
                    val = int(str(job.env[var]).strip())
                except ValueError:
                    raise Refusal("env_thread_invalid",
                                  f"job {job.id}: env {var}={job.env[var]!r} is not an integer") from None
                if val < 1 or val > job.weight:
                    raise Refusal("env_thread_overbooked",
                                  f"job {job.id}: env {var}={val} exceeds weight {job.weight}; "
                                  f"declare the real parallelism as weight instead")
        if "CTEST_PARALLEL_LEVEL" in job.env:
            try:
                cval = int(str(job.env["CTEST_PARALLEL_LEVEL"]).strip())
            except ValueError:
                raise Refusal("env_thread_invalid",
                              f"job {job.id}: env CTEST_PARALLEL_LEVEL is not an integer") from None
            cap = 1 if job.kind == "ctest" else job.weight
            if cval < 1 or cval > cap:
                raise Refusal("env_thread_overbooked",
                              f"job {job.id}: env CTEST_PARALLEL_LEVEL={cval} exceeds {cap} "
                              f"for this job (ctest shards must stay sequential internally)")
        if "MAKEFLAGS" in job.env:
            mlim = _makeflags_parallel_limit(job.env["MAKEFLAGS"])
            if mlim == -1 or (mlim is not None and mlim > job.weight):
                raise Refusal("env_thread_overbooked",
                              f"job {job.id}: env MAKEFLAGS declares parallelism beyond "
                              f"weight {job.weight}")
        if not allow_gpu:
            for var in GPU_ENV_VARS:
                if var in job.env:
                    raise Refusal("gpu_env_forbidden",
                                  f"job {job.id}: env {var} selects a device behind the gpu "
                                  f"lease; pass --allow-gpu (and declare the gpu resource) or drop it")
        if job.kind == "ctest":
            if not job.members:
                raise Refusal("ctest_members_empty",
                              f"job {job.id}: ctest job with no members (refusing vacuous pass)")
            if len(set(job.members)) != len(job.members):
                raise Refusal("ctest_members_duplicate", f"job {job.id}: duplicate ctest members")
            if set(job.member_timeouts) != set(job.members):
                raise Refusal("ctest_timeouts_incomplete",
                              f"job {job.id}: member_timeouts must cover exactly the members")
    for job in jobs:
        for dep in job.deps:
            if dep not in seen:
                raise Refusal("dep_unknown", f"job {job.id}: unknown dep {dep!r}")
            if dep == job.id:
                raise Refusal("dep_self", f"job {job.id}: cannot depend on itself")
    # Cycle check (Kahn).
    indeg = {j.id: 0 for j in jobs}
    dependents: dict[str, list[str]] = {j.id: [] for j in jobs}
    for j in jobs:
        for d in j.deps:
            indeg[j.id] += 1
            dependents[d].append(j.id)
    ready = [i for i, n in indeg.items() if n == 0]
    done = 0
    while ready:
        n = ready.pop()
        done += 1
        for m in dependents[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    if done != len(jobs):
        raise Refusal("dep_cycle", "job dependencies contain a cycle")


def load_spec(path: Path) -> list[Job]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise Refusal("spec_unavailable", f"cannot read spec: {exc}", path=str(path)) from exc
    except json.JSONDecodeError as exc:
        raise Refusal("spec_invalid", f"spec is not valid JSON: {exc}") from exc
    raw = doc.get("jobs") if isinstance(doc, dict) else None
    if not isinstance(raw, list):
        raise Refusal("spec_invalid", "spec must be an object with a 'jobs' array")
    base = path.resolve().parent
    jobs: list[Job] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise Refusal("spec_invalid", f"jobs[{i}] must be an object")
        if item.get("retries", 0) not in (0, None):
            raise Refusal("retry_forbidden",
                          f"jobs[{i}]: retries are forbidden here; one attempt per evidence directory")
        cwd = item.get("cwd")
        if cwd:
            cwd = str(Path(cwd) if os.path.isabs(str(cwd)) else base / str(cwd))
        raw_cpus = item.get("cpus") or []
        if not isinstance(raw_cpus, list) or any(isinstance(c, bool) for c in raw_cpus):
            raise Refusal("cpus_invalid",
                          f"jobs[{i}]: cpus must be a list of logical processor numbers")
        try:
            cpus = [int(c) for c in raw_cpus]
        except (TypeError, ValueError):
            raise Refusal("cpus_invalid",
                          f"jobs[{i}]: cpus must be logical processor numbers, got {raw_cpus!r}") from None
        jobs.append(Job(
            id=str(item.get("id", "")),
            argv=[str(a) for a in item.get("argv", [])],
            cwd=cwd,
            env={str(k): str(v) for k, v in (item.get("env") or {}).items()},
            timeout_s=int(item.get("timeout_s", 600)),
            weight=int(item.get("weight", 1)),
            resources=[str(r) for r in item.get("resources", [])],
            deps=[str(d) for d in item.get("deps", [])],
            lane=str(item.get("lane", "")),
            exclusive=bool(item.get("exclusive", False)),
            priority=str(item.get("priority", "") or ""),
            cpus=cpus,
        ))
    return jobs


# ---------------------------------------------------------------- leases

def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import win_job  # repo runner ships the Job-verified pid check
        return bool(win_job.pid_alive(pid))
    except Exception:
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class LeaseDir:
    """Cross-process capacity-1 leases as O_EXCL files with owner pid."""

    def __init__(self, root: Path | None) -> None:
        self.root = root
        if root is not None:
            root.mkdir(parents=True, exist_ok=True)
        self.held: dict[str, str] = {}  # resource -> token

    def _path(self, resource: str) -> Path:
        name = hashlib.sha256(resource.encode()).hexdigest()[:24] + ".lease.json"
        return (self.root / name) if self.root else Path(name)

    def acquire(self, resource: str, attempt_id: str) -> bool:
        if resource in self.held:
            return True
        if self.root is None:
            self.held[resource] = "in-process"
            return True
        path = self._path(resource)
        token = uuid.uuid4().hex
        payload = {"resource": resource, "token": token, "pid": os.getpid(),
                   "attempt_id": attempt_id, "acquired_at": now_iso()}
        for _ in range(2):  # second pass only after reclaiming a stale lease
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, sort_keys=True)
                self.held[resource] = token
                return True
            except FileExistsError:
                try:
                    holder = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    return False
                if _pid_alive(int(holder.get("pid", 0))):
                    return False
                # Holder process is dead: reclaim. Log via the lease itself.
                try:
                    path.unlink()
                except OSError:
                    return False
        return False

    def release(self, resource: str) -> None:
        token = self.held.pop(resource, None)
        if token is None or self.root is None:
            return
        path = self._path(resource)
        try:
            holder = json.loads(path.read_text(encoding="utf-8"))
            if holder.get("token") == token:
                path.unlink()
        except (OSError, json.JSONDecodeError):
            pass

    def release_all(self) -> None:
        for r in list(self.held):
            self.release(r)


# ---------------------------------------------------------------- execution

class LogTailer:
    """Stream a job log to the console line-prefixed, as it is written."""

    def __init__(self, path: Path, prefix: str, enabled: bool, max_lines: int = 2000) -> None:
        self.path, self.prefix, self.enabled = path, prefix, enabled
        self.pos = 0
        self.buf = b""
        self.printed = 0
        self.max_lines = max_lines
        self.truncated = False

    def _emit(self, data: bytes) -> None:
        if not self.enabled:
            return
        text = data.decode("utf-8", errors="replace")
        for line in text.splitlines():
            if self.printed >= self.max_lines:
                self.truncated = True
                continue
            self.printed += 1
            print(f"[{self.prefix}] {line[:500]}", flush=True)

    def poll(self) -> None:
        try:
            size = self.path.stat().st_size
        except OSError:
            return
        if size < self.pos:  # rewritten; start over
            self.pos, self.buf = 0, b""
        if size == self.pos:
            return
        with self.path.open("rb") as fh:
            fh.seek(self.pos)
            data = fh.read()
            self.pos = fh.tell()
        data = self.buf + data
        idx = data.rfind(b"\n")
        if idx >= 0:
            self._emit(data[:idx + 1])
            self.buf = data[idx + 1:]
        else:
            self.buf = data

    def flush(self) -> None:
        self.poll()
        if self.buf:
            self._emit(self.buf)
            self.buf = b""
        if self.truncated:
            print(f"[{self.prefix}] <console stream truncated; full log in evidence>", flush=True)


def _execute(job: Job, job_dir: Path, cancel: threading.Event, *,
             allow_gpu: bool = False) -> dict[str, Any]:
    """Run one job through the repo Job runner; return its receipt fields."""
    log_path = job_dir / "log.txt"
    command = list(job.argv)
    if command and not Path(command[0]).is_absolute():
        # CreateProcess (win_job) does not search PATH like a shell does;
        # resolve to an absolute exe so bare names (cmake, ctest, ninja) launch.
        resolved = shutil.which(command[0])
        if resolved:
            command[0] = resolved
    env = dict(os.environ)
    # Cap inherited parallelism to this job's declared weight, whatever the
    # calling shell exported. Explicit job.env (validated <= weight) applies
    # after these caps and wins. GPU device selectors inherited from the
    # shell are scrubbed unless GPU use was explicitly allowed for the run.
    env_caps: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        env[var] = str(job.weight)
        env_caps[var] = str(job.weight)
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(job.weight)
    env_caps["CMAKE_BUILD_PARALLEL_LEVEL"] = str(job.weight)
    env["CTEST_PARALLEL_LEVEL"] = "1"
    env_caps["CTEST_PARALLEL_LEVEL"] = "1"
    makeflags_clamped = False
    if "MAKEFLAGS" in env:
        env["MAKEFLAGS"], makeflags_clamped = clamp_makeflags(env["MAKEFLAGS"], job.weight)
    env_scrubbed: list[str] = []
    if not allow_gpu:
        for var in GPU_ENV_VARS:
            if var in env:
                del env[var]
                env_scrubbed.append(var)
    env.update(job.env)
    result: dict[str, Any] = {}
    priority_class = PRIORITY_CLASSES.get(job.priority) if job.priority else None
    affinity_mask = 0
    for c in (job.cpus or []):
        affinity_mask |= (1 << c)
    try:
        import win_job
        result = win_job.run_bounded(
            command, log_path, int(job.timeout_s),
            cwd=Path(job.cwd) if job.cwd else None, env=env,
            grace_seconds=30, cancel=cancel,
            priority_class=priority_class,
            affinity_mask=affinity_mask or None)
    except ImportError:
        with log_path.open("wb") as log:
            log.write((f"$ {subprocess.list2cmdline(command)}\n").encode())
            proc = subprocess.Popen(command, cwd=job.cwd, env=env,
                                    stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + job.timeout_s
            timed_out = False
            while proc.poll() is None:
                if cancel.is_set():
                    break
                if time.monotonic() > deadline:
                    timed_out = True
                    break
                time.sleep(0.05)
            if proc.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                   capture_output=True, timeout=30)
                else:
                    proc.kill()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
            result = {"exit": proc.returncode if proc.returncode is not None else -9,
                      "timed_out": timed_out, "cancelled": cancel.is_set(),
                      "launch_ok": True, "refused": False, "refusal_code": "",
                      "priority_class": priority_class,
                      "affinity_mask": affinity_mask or None,
                      "owned_zero": None, "seconds": 0.0, "error": "subprocess fallback (non-Windows)"}
    except Exception as exc:  # noqa: BLE001 - launch failure is a job failure, receipted
        result = {"exit": -9, "timed_out": False, "cancelled": False, "launch_ok": False,
                  "refused": True, "refusal_code": "launch_exception", "owned_zero": False,
                  "priority_class": priority_class,
                  "affinity_mask": affinity_mask or None,
                  "seconds": 0.0, "error": f"{type(exc).__name__}: {exc}"}
        if not log_path.exists():
            log_path.write_text(f"$ {subprocess.list2cmdline(command)}\n<launch failed: {exc}>\n",
                                encoding="utf-8", errors="replace")
    result["argv_resolved"] = command
    result["env_caps"] = env_caps
    result["env_scrubbed"] = env_scrubbed
    result["makeflags_clamped"] = makeflags_clamped
    result["env_override_keys"] = sorted(job.env)
    result["declared_priority"] = job.priority or None
    result["declared_cpus"] = list(job.cpus or [])
    result.setdefault("priority_class", priority_class)
    result.setdefault("affinity_mask", affinity_mask or None)
    return result


TERMINAL_OK = {"passed"}
FAIL_STATUSES = {"failed", "timed_out", "cancelled", "refused",
                 "skipped_dependency_failed", "cancelled_not_started"}


def decide_status(res: dict[str, Any], cancel_set: bool) -> str:
    """Map a runner result to a job status. Fail-closed: an exit-0 child
    whose Job ownership was not verified (`owned_zero is False`) is refused,
    never passed. `owned_zero=None` (non-Windows fallback) is not evidence
    against the job and does not block a pass."""
    if res.get("timed_out"):
        return "timed_out"
    if res.get("cancelled") or (cancel_set and res.get("exit") not in (0, None)):
        return "cancelled"
    if res.get("refused") or res.get("launch_ok") is False:
        return "refused"
    if res.get("owned_zero") is False:
        return "refused"
    if res.get("exit") == 0:
        return "passed"
    return "failed"


_CTEST_EXEC_RE = re.compile(r"^\s*\d+/\d+\s+Test\s+#\d+:\s+(.*)$")
_CTEST_TAIL_RE = re.compile(r"^(.*?)\s*\.{3,}\s*(.*)$")
BAD_CTEST_STATUSES = {"failed", "timeout", "exception", "not_run", "unknown"}


def parse_ctest_run_log(text: str) -> list[dict[str, Any]]:
    """Executed tests and effective statuses from one ctest stdout log.

    Handles Passed/***Failed/***Timeout/***Exception/Exit-code/Not Run/
    Skipped tails. A name line whose tail cannot be classified yields
    status `unknown`, which verification treats as bad (fail-closed).
    """
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _CTEST_EXEC_RE.match(line)
        if not m:
            continue
        mm = _CTEST_TAIL_RE.match(m.group(1))
        if not mm:
            name, tail = m.group(1).strip(), ""
        else:
            name, tail = mm.group(1).strip(), mm.group(2).strip()
        if tail.startswith("Passed"):
            status = "passed"
        elif tail.startswith("***Failed"):
            status = "failed"
        elif tail.startswith("***Timeout"):
            status = "timeout"
        elif tail.startswith("***Exception") or tail.startswith("Exit code"):
            status = "exception"
        elif "Not Run" in tail:
            status = "not_run"
        elif "Skipped" in tail:
            status = "skipped"
        else:
            status = "unknown"
        sm = re.search(r"([\d.]+)\s*sec", tail)
        rows.append({"name": name, "status": status,
                     "seconds": float(sm.group(1)) if sm else None})
    return rows


def verify_ctest_log(text: str, expected: list[str]) -> dict[str, Any]:
    """Exact-set verification of a shard log against its member list.

    Catches false success: exit 0 with missing/unexpected/duplicate tests,
    or a member whose effective status is not pass/skip.
    """
    rows = parse_ctest_run_log(text)
    executed = [r["name"] for r in rows]
    counts: dict[str, int] = {}
    for n in executed:
        counts[n] = counts.get(n, 0) + 1
    # Bad effective statuses count only for expected members; unexpected
    # tests already fail via `unexpected` (their statuses are still parsed).
    expected_set = set(expected)
    bad = [{"name": r["name"], "status": r["status"]} for r in rows
           if r["status"] in BAD_CTEST_STATUSES and r["name"] in expected_set]
    missing = sorted(set(expected) - set(executed))
    unexpected = sorted(set(executed) - set(expected))
    duplicates = sorted(n for n, c in counts.items() if c > 1)
    ok = bool(executed) and not missing and not unexpected and not duplicates and not bad
    return {"expected": list(expected), "executed": executed,
            "missing": missing, "unexpected": unexpected, "duplicates": duplicates,
            "bad_status": bad, "ok": ok}


def lease_names(job: Job) -> list[str]:
    """Capacity-1 leases a job must hold: declared resources plus one per
    reserved CPU (``cpu:<n>``), so CPU reservations serialize across
    cooperating processes through the same lease files as e.g. ``gpu``.
    This coordinates validation-throughput runs with each other; it does
    not (and cannot) exclude unrelated processes from those processors."""
    return sorted(set(job.resources) | {f"cpu:{c}" for c in (job.cpus or [])})


def run_jobs(jobs: list[Job], evidence: Path, *, max_cpu: int = 2,
             lease_dir: Path | None = None, fail_fast: bool = False,
             allow_gpu: bool = False, stream: bool = True,
             spec_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    validate_jobs(jobs, max_cpu=max_cpu, allow_gpu=allow_gpu)
    evidence = evidence.resolve()
    if evidence.exists() and any(evidence.iterdir()):
        raise Refusal("attempt_exists",
                      f"evidence directory is not fresh (one attempt per directory): {evidence}")
    evidence.mkdir(parents=True, exist_ok=True)
    spec_canonical = canonical({"jobs": [j.spec_dict() for j in jobs],
                                "max_cpu": max_cpu, "allow_gpu": allow_gpu,
                                "fail_fast": fail_fast, "extra": spec_extra or {}})
    attempt_id = sha256_bytes(spec_canonical.encode())[:32]
    claim = evidence / "attempt.json"
    try:
        fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise Refusal("attempt_exists", f"attempt already claimed: {claim}") from exc
    attempt = {
        "schema": SCHEMA_ATTEMPT, "attempt_id": attempt_id, "tool_version": TOOL_VERSION,
        "created_at": now_iso(), "evidence": str(evidence),
        "spec_sha256": sha256_bytes(spec_canonical.encode()),
        "tool_sha256": sha256_file(Path(__file__).resolve()),
        "max_cpu": max_cpu, "allow_gpu": allow_gpu, "fail_fast": fail_fast,
        "extra": spec_extra or {},
        "jobs": [j.spec_dict() for j in jobs],
    }
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(attempt, fh, indent=2, sort_keys=True)
        fh.write("\n")

    leases = LeaseDir(lease_dir.resolve() if lease_dir else evidence.parent / "vt-leases")
    cancel = threading.Event()
    lock = threading.Lock()
    results: dict[str, dict[str, Any]] = {}
    running: dict[str, dict[str, Any]] = {}  # id -> {job, thread, done, tailer, started}
    started_at = time.monotonic()
    wall_start = now_iso()
    waiting_noted: set[str] = set()

    def job_dir(job: Job) -> Path:
        return evidence / "jobs" / job.id

    def write_terminal(job: Job, status: str, note: str) -> None:
        d = job_dir(job)
        d.mkdir(parents=True, exist_ok=True)
        log = d / "log.txt"
        if not log.exists():
            log.write_text(note + "\n", encoding="utf-8")
        receipt = base_receipt(job, attempt_id, status=status, seconds=0.0,
                               exit_code=None, log_path=log, started_wall=None)
        receipt["note"] = note
        receipt["ended_at"] = now_iso()
        atomic_write_json(d / "receipt.json", receipt)
        with lock:
            results[job.id] = receipt
        print(f"[vt] {job.id}: {status} ({note})", flush=True)

    print(f"[vt] attempt {attempt_id[:12]}: {len(jobs)} job(s), max_cpu={max_cpu}, "
          f"fail_fast={fail_fast}, evidence={evidence}", flush=True)
    pending = list(jobs)
    try:
        while pending or running:
            # 1. reap finished
            finished_any = False
            for jid, entry in list(running.items()):
                if not entry["done"].is_set():
                    entry["tailer"].poll()
                    continue
                entry["tailer"].flush()
                entry["thread"].join(timeout=5)
                job = entry["job"]
                res = entry.get("result") or {}
                status = decide_status(res, cancel.is_set())
                elapsed = time.monotonic() - entry["t0"]
                res_seconds = float(res.get("seconds", 0.0) or 0.0)
                receipt = base_receipt(job, attempt_id, status=status,
                                       seconds=res_seconds if res_seconds > 0 else elapsed,
                                       exit_code=res.get("exit"),
                                       log_path=job_dir(job) / "log.txt",
                                       started_wall=entry["started_wall"])
                receipt.update({
                    "argv_resolved": res.get("argv_resolved"),
                    "timed_out": bool(res.get("timed_out")), "cancelled": bool(res.get("cancelled")),
                    "launch_ok": res.get("launch_ok"), "refused": bool(res.get("refused")),
                    "refusal_code": res.get("refusal_code", ""),
                    "owned_zero": res.get("owned_zero"), "error": res.get("error", ""),
                    "declared_priority": res.get("declared_priority"),
                    "declared_cpus": res.get("declared_cpus", []),
                    "priority_class": res.get("priority_class"),
                    "affinity_mask": res.get("affinity_mask"),
                    "env_caps": res.get("env_caps", {}),
                    "env_scrubbed": res.get("env_scrubbed", []),
                    "makeflags_clamped": bool(res.get("makeflags_clamped")),
                    "env_override_keys": res.get("env_override_keys", []),
                })
                if job.kind == "ctest":
                    log_file = job_dir(job) / "log.txt"
                    log_text = log_file.read_text(encoding="utf-8", errors="replace") \
                        if log_file.is_file() else ""
                    verification = verify_ctest_log(log_text, job.members)
                    receipt["ctest_verification"] = verification
                    if not verification["ok"] and status == "passed":
                        status = "failed"
                        receipt["status"] = "failed"
                        receipt["verification_failed"] = True
                atomic_write_json(job_dir(job) / "receipt.json", receipt)
                with lock:
                    results[job.id] = receipt
                for r in lease_names(job):
                    leases.release(r)
                elapsed = time.monotonic() - entry["t0"]
                print(f"[vt] {job.id}: {status} exit={res.get('exit')} {elapsed:.2f}s "
                      f"(lane={job.lane or job.id})", flush=True)
                if status != "passed" and fail_fast and not cancel.is_set():
                    print("[vt] fail-fast: cancelling pending jobs; running jobs get grace then terminate",
                          flush=True)
                    cancel.set()
                del running[jid]
                finished_any = True
            # 2. propagate skips / cancellations for pending whose deps are terminal
            progressed = True
            while progressed:
                progressed = False
                for job in list(pending):
                    dep_status = {d: results[d]["status"] for d in job.deps if d in results}
                    if len(dep_status) < len(job.deps):
                        continue
                    if any(s != "passed" for s in dep_status.values()):
                        pending.remove(job)
                        write_terminal(job, "skipped_dependency_failed",
                                       f"dependency not passed: {dep_status}")
                        progressed = True
                    elif cancel.is_set():
                        pending.remove(job)
                        write_terminal(job, "cancelled_not_started",
                                       "fail-fast cancellation before start")
                        progressed = True
            # 3. admit ready jobs (spec order) within budget/resources
            running_weight = sum(e["job"].weight for e in running.values())
            running_resources = {r for e in running.values() for r in lease_names(e["job"])}
            running_exclusive = any(e["job"].exclusive for e in running.values())
            admitted = False
            for job in list(pending):
                if any(results.get(d, {}).get("status") != "passed" for d in job.deps):
                    continue
                if running_exclusive:
                    break
                if job.exclusive and running:
                    break
                if running_weight + job.weight > max_cpu:
                    continue
                if running_resources & set(lease_names(job)):
                    continue
                # cross-process leases (no-op if none declared)
                acquired: list[str] = []
                blocked = None
                for r in lease_names(job):
                    if leases.acquire(r, attempt_id):
                        acquired.append(r)
                    else:
                        blocked = r
                        break
                if blocked is not None:
                    for r in acquired:
                        leases.release(r)
                    key = f"{job.id}:{blocked}"
                    if key not in waiting_noted:
                        waiting_noted.add(key)
                        print(f"[vt] {job.id}: waiting for lease '{blocked}' "
                              f"(held by another run/process)", flush=True)
                    continue
                pending.remove(job)
                d = job_dir(job)
                d.mkdir(parents=True, exist_ok=True)
                tailer = LogTailer(d / "log.txt", job.id, stream)
                entry = {"job": job, "done": threading.Event(), "tailer": tailer,
                         "t0": time.monotonic(), "started_wall": now_iso(), "result": None}
                # _execute result must land in entry before done is set: wrap worker.
                def run_wrapper(j: Job = job, e: dict[str, Any] = entry) -> None:
                    e["result"] = _execute(j, job_dir(j), cancel, allow_gpu=allow_gpu)
                    e["done"].set()
                th = threading.Thread(target=run_wrapper, name=f"vt-{job.id}", daemon=True)
                entry["thread"] = th
                running[job.id] = entry
                running_resources |= set(lease_names(job))
                running_weight += job.weight
                if job.exclusive:
                    running_exclusive = True
                th.start()
                print(f"[vt] {job.id}: started (lane={job.lane or job.id}, "
                      f"weight={job.weight}, resources={sorted(set(job.resources)) or '-'})",
                      flush=True)
                admitted = True
            if not finished_any and not admitted:
                time.sleep(0.05)
    except KeyboardInterrupt:
        print("[vt] interrupted: cancelling running jobs, pending jobs will not start", flush=True)
        cancel.set()
        for job in list(pending):
            pending.remove(job)
            write_terminal(job, "cancelled_not_started", "interrupted before start")
        for entry in running.values():
            entry["done"].wait(timeout=40)
    finally:
        leases.release_all()

    summary_jobs = []
    for job in jobs:
        r = results.get(job.id)
        if r is None:  # interrupted while running and thread never receipted
            d = job_dir(job)
            d.mkdir(parents=True, exist_ok=True)
            log = d / "log.txt"
            if not log.exists():
                log.write_text("<no receipt: interrupted>\n", encoding="utf-8")
            r = base_receipt(job, attempt_id, status="cancelled", seconds=0.0,
                             exit_code=None, log_path=log, started_wall=None)
            r["note"] = "no receipt (interrupted)"
            atomic_write_json(d / "receipt.json", r)
            results[job.id] = r
        summary_jobs.append({
            "id": job.id, "lane": job.lane or job.id, "status": r["status"],
            "exit": r.get("exit"), "seconds": r.get("seconds"),
            "log_sha256": r.get("log_sha256"),
            "receipt": f"jobs/{job.id}/receipt.json",
        })
    verdict = "pass" if all(s["status"] == "passed" for s in summary_jobs) else "fail"
    summary = {
        "schema": SCHEMA_SUMMARY, "attempt_id": attempt_id, "tool_version": TOOL_VERSION,
        "started_at": wall_start, "ended_at": now_iso(),
        "seconds": round(time.monotonic() - started_at, 3),
        "max_cpu": max_cpu, "allow_gpu": allow_gpu, "fail_fast": fail_fast,
        "spec_sha256": attempt["spec_sha256"],
        "verdict": verdict,
        "counts": {s: sum(1 for j in summary_jobs if j["status"] == s)
                   for s in sorted({j["status"] for j in summary_jobs})},
        "jobs": summary_jobs,
    }
    atomic_write_json(evidence / "summary.json", summary)
    sdata = (evidence / "summary.json").read_bytes()
    sha_tmp = evidence / f"summary.sha256.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    sha_tmp.write_text(sha256_bytes(sdata) + "  summary.json\n", encoding="utf-8")
    os.replace(sha_tmp, evidence / "summary.sha256")
    print(f"[vt] verdict={verdict} in {summary['seconds']}s counts={summary['counts']} "
          f"summary={evidence / 'summary.json'}", flush=True)
    return summary


def base_receipt(job: Job, attempt_id: str, *, status: str, seconds: float,
                 exit_code: Any, log_path: Path, started_wall: str | None) -> dict[str, Any]:
    exe = Path(job.argv[0]) if job.argv else Path("")
    log_rel = None
    log_sha = None
    log_bytes = 0
    if log_path.is_file():
        log_bytes = log_path.stat().st_size
        log_sha = sha256_file(log_path)
        log_rel = str(log_path)
    return {
        "schema": SCHEMA_RECEIPT, "attempt_id": attempt_id, "job_id": job.id,
        "lane": job.lane or job.id, "argv": list(job.argv),
        "command_sha256": sha256_bytes(canonical(list(job.argv)).encode()),
        "exe_sha256": sha256_file(exe.resolve()) if exe.is_file() else None,
        "cwd": job.cwd, "timeout_s": job.timeout_s, "weight": job.weight,
        "resources": sorted(set(job.resources)), "deps": list(job.deps),
        "exclusive": bool(job.exclusive), "kind": job.kind,
        "priority": job.priority or None, "cpus": list(job.cpus or []),
        "members": list(job.members),
        "member_timeouts": dict(sorted(job.member_timeouts.items())),
        "env_value_sha256": sha256_bytes(canonical(dict(sorted(job.env.items()))).encode()),
        "started_at": started_wall, "ended_at": now_iso(), "seconds": round(seconds, 6),
        "exit": exit_code, "status": status,
        "log": log_rel, "log_bytes": log_bytes, "log_sha256": log_sha,
    }


# ---------------------------------------------------------------- analyzer

def parse_ctest_log(path: Path) -> list[dict[str, Any]]:
    """Parse an aggregate CTest LastTest.log into per-test durations.

    In LastTest.log the ``Test time =`` line precedes ``Test Passed./Failed.``,
    so rows are collected by name and the status line updates the open row.
    """
    rows: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    current: str | None = None

    def row_for(name: str) -> dict[str, Any]:
        if name not in by_name:
            by_name[name] = {"name": name, "status": "unknown", "seconds": 0.0}
            rows.append(by_name[name])
        return by_name[name]

    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(r"\d+/\d+ Test:\s+(\S+)\s*$", line.strip())
        if m:
            current = m.group(1)
            row_for(current)
            continue
        m = re.search(r"Test time =\s+([\d.]+) sec", line)
        if m and current is not None:
            row_for(current)["seconds"] = float(m.group(1))
            continue
        if current is not None:
            if "Test Passed." in line:
                row_for(current)["status"] = "passed"
            elif "Test Failed." in line:
                row_for(current)["status"] = "failed"
            elif "Timeout" in line and "Test" in line:
                row_for(current)["status"] = "timeout"
    return rows


def _cmake_tokens(text: str, start: int) -> list[str]:
    """Tokenise one CMake command starting after '('; handles quotes/brackets."""
    tokens: list[str] = []
    i, n, depth = start, len(text), 1
    while i < n and depth > 0:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif c == "(":
            depth += 1
            tokens.append("(")
            i += 1
        elif c == ")":
            depth -= 1
            if depth > 0:
                tokens.append(")")
            i += 1
        elif c == "[" and text.startswith("[=[", i):
            j = text.find("]=]", i)
            tokens.append(text[i + 3:j])
            i = j + 3
        elif c == '"':
            j = i + 1
            buf: list[str] = []
            while j < n and text[j] != '"':
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                else:
                    buf.append(text[j])
                    j += 1
            tokens.append("".join(buf))
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in " \t\r\n()#\"":
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _parse_timeout_value(val: str) -> Any:
    """Positive int seconds, or an `invalid:<raw>` sentinel (never silently None)."""
    try:
        f = float(val)
    except ValueError:
        return f"invalid:{val}"
    return int(f) if f == int(f) else f"invalid:{val}"


def parse_test_properties(build_dir: Path) -> dict[str, dict[str, Any]]:
    """name -> {labels, run_serial, timeout} from CTestTestfile(s).

    Supports both generated `set_tests_properties(... PROPERTIES ...)` and
    `set_property(TEST name [APPEND] PROPERTY ...)` forms. A TIMEOUT that
    does not parse to a positive integer is kept as `invalid:<raw>` so the
    caller refuses instead of guessing. Tests with no property commands are
    absent from the result (by definition they carry no labels/timeouts);
    see parse_test_universe for the full name set.
    """
    props: dict[str, dict[str, Any]] = {}

    def entry_for(name: str) -> dict[str, Any]:
        return props.setdefault(name, {"labels": [], "run_serial": False, "timeout": None})

    def apply(entry: dict[str, Any], key: str, values: list[str]) -> None:
        if key == "LABELS":
            entry["labels"] = [x for v in values for x in v.replace(";", " ").split() if x]
        elif key == "RUN_SERIAL" and values:
            entry["run_serial"] = values[0].upper() in ("TRUE", "1", "ON", "YES")
        elif key == "TIMEOUT" and values:
            entry["timeout"] = _parse_timeout_value(values[0])

    for path in sorted(build_dir.rglob("CTestTestfile.cmake")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"set_tests_properties\s*\(", text):
            toks = _cmake_tokens(text, m.end())
            if len(toks) < 3 or toks[1] != "PROPERTIES":
                continue
            entry = entry_for(toks[0])
            kv = toks[2:]
            for k in range(0, len(kv) - 1, 2):
                apply(entry, kv[k], [kv[k + 1]])
        for m in re.finditer(r"set_property\s*\(", text):
            toks = _cmake_tokens(text, m.end())
            if len(toks) < 5 or toks[0] != "TEST":
                continue
            try:
                pi = toks.index("PROPERTY")
            except ValueError:
                continue
            if pi + 2 < len(toks):
                apply(entry_for(toks[1]), toks[pi + 1], toks[pi + 2:])
    return props


def parse_test_universe(build_dir: Path) -> set[str]:
    """All test names declared by add_test(...) in the tree's CTestTestfile(s)."""
    names: set[str] = set()
    for path in sorted(build_dir.rglob("CTestTestfile.cmake")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"add_test\s*\(", text):
            toks = _cmake_tokens(text, m.end())
            if not toks:
                continue
            if toks[0] == "NAME" and len(toks) > 1:
                names.add(toks[1])
            else:
                names.add(toks[0])
    return names


def simulate(durations: list[tuple[str, float]], props: dict[str, dict[str, Any]],
             *, max_cpu: int = 2, include_gpu: bool = False) -> dict[str, Any]:
    """FIFO list-scheduling estimate with the same semantics as the runner."""
    jobs = []
    excluded = 0
    for name, dur in durations:
        p = props.get(name, {"labels": [], "run_serial": False})
        is_gpu = "gpu" in p.get("labels", [])
        if is_gpu and not include_gpu:
            excluded += 1
            continue
        jobs.append({"name": name, "dur": float(dur), "gpu": is_gpu,
                     "exclusive": bool(p.get("run_serial"))})
    serial = sum(j["dur"] for j in jobs)

    def makespan(ordered: list[dict[str, Any]]) -> float:
        t, running, pending, weight = 0.0, [], list(ordered), 0
        span = 0.0
        while pending or running:
            progress = True
            while progress:
                progress = False
                for job in list(pending):
                    if any(r["exclusive"] for r in running):
                        break
                    if job["exclusive"] and running:
                        break
                    if weight + 1 > max_cpu:
                        break
                    if job["gpu"] and any(r["gpu"] for r in running):
                        continue
                    pending.remove(job)
                    running.append({**job, "end": t + job["dur"]})
                    weight += 1
                    progress = True
            if not running:
                break
            t = min(r["end"] for r in running)
            span = max(span, t)
            weight = 0
            running2 = []
            for r in running:
                if r["end"] <= t + 1e-9:
                    continue
                running2.append(r)
                weight += 1
            running = running2
        return span

    longest = max((j["dur"] for j in jobs), default=0.0)
    return {"tests": len(jobs), "excluded_gpu": excluded, "serial_seconds": round(serial, 3),
            "estimated_makespan_seconds": round(makespan(jobs), 3),
            "estimated_makespan_lpt_seconds": round(
                makespan(sorted(jobs, key=lambda j: -j["dur"])), 3),
            "lpt_note": "longest-processing-time-first order (what the ctest sharder uses "
                        "when --durations-log is supplied); FIFO matches plain ctest -j order",
            "longest_single_seconds": round(longest, 3), "max_cpu": max_cpu,
            "theoretical_floor_seconds": round(max(longest, serial / max(max_cpu, 1)), 3)}


def analyze(build_dir: Path, log_path: Path | None, *, max_cpu: int,
            source_dir: Path | None) -> dict[str, Any]:
    if not build_dir.is_dir():
        raise Refusal("build_dir_missing", f"build directory not found: {build_dir}")
    props = parse_test_properties(build_dir)
    rows: list[dict[str, Any]] = []
    if log_path and log_path.is_file():
        rows = parse_ctest_log(log_path)
    durations = [(r["name"], r["seconds"]) for r in rows]
    by_label: dict[str, float] = {}
    for r in rows:
        for lab in props.get(r["name"], {}).get("labels", ["(unlabeled)"]):
            by_label[lab] = round(by_label.get(lab, 0.0) + r["seconds"], 3)
    top = sorted(rows, key=lambda r: -r["seconds"])[:10]
    preset_notes: list[str] = []
    if source_dir is not None and (source_dir / "CMakePresets.json").is_file():
        presets = json.loads((source_dir / "CMakePresets.json").read_text(encoding="utf-8"))
        for kind in ("buildPresets", "testPresets"):
            for p in presets.get(kind, []):
                if "jobs" not in (p.get("execution") or {}):
                    preset_notes.append(
                        f"{kind}[{p.get('name')}]: execution.jobs unset "
                        f"(generator/ctest default; no explicit parallelism budget)")
    return {
        "schema": SCHEMA_ANALYSIS, "build_dir": str(build_dir.resolve()),
        "log": str(log_path.resolve()) if log_path else None,
        "tests_in_log": len(rows), "tests_with_properties": len(props),
        "sum_seconds": round(sum(d for _, d in durations), 3),
        "by_label_seconds": dict(sorted(by_label.items())),
        "top_durations": [{"name": r["name"], "seconds": r["seconds"]} for r in top],
        "run_serial_tests": sorted(n for n, p in props.items() if p["run_serial"]),
        "simulation": simulate(durations, props, max_cpu=max_cpu),
        "preset_notes": preset_notes,
        "note": "Aggregate-log estimate only; durations come from the supplied LastTest.log. "
                "RUN_SERIAL tests are treated exclusive and gpu-labelled tests excluded "
                "(single A770 lease) unless include_gpu is requested by the caller.",
    }


# ---------------------------------------------------------------- ctest mode

def parse_discovery_names(text: str) -> list[str]:
    """Names from `ctest -N` output, integrity-checked against its total.

    Names are taken as the rest of the line (spaces preserved). Duplicate
    names or a mismatch with ctest's own `Total Tests:` count are refused:
    a truncated/ambiguous selection must never become a silent subset.
    """
    names = re.findall(r"^\s*Test\s+#\d+:\s+(.+?)\s*$", text, re.MULTILINE)
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise Refusal("ctest_discovery_duplicate",
                      f"ctest -N listed duplicate test names: {dupes}")
    m = re.search(r"Total Tests:\s*(\d+)", text)
    if m and int(m.group(1)) != len(names):
        raise Refusal("ctest_discovery_truncated",
                      f"ctest -N reported {m.group(1)} tests but {len(names)} names were parsed")
    return names


def discover_ctest(build_dir: Path, pattern: str | None, label: str | None,
                   exclude_label: str | None) -> list[str]:
    ctest = shutil.which("ctest") or r"C:\Program Files\CMake\bin\ctest.exe"
    cmd = [ctest, "--test-dir", str(build_dir), "-N"]
    if pattern:
        cmd += ["-R", pattern]
    if label:
        cmd += ["-L", label]
    if exclude_label:
        cmd += ["-LE", exclude_label]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if done.returncode != 0:
        raise Refusal("ctest_discovery_failed",
                      f"ctest -N failed (exit {done.returncode})",
                      stdout=(done.stdout or "")[-1000:], stderr=(done.stderr or "")[-1000:])
    names = parse_discovery_names(done.stdout + "\n" + done.stderr)
    if not names:
        raise Refusal("ctest_discovery_failed",
                      "ctest -N selected no tests (empty selection refuses, never vacuous pass)",
                      stdout=(done.stdout or "")[-1000:], stderr=(done.stderr or "")[-1000:])
    return names


def ctest_jobs(build_dir: Path, names: list[str], props: dict[str, dict[str, Any]],
               durations: dict[str, float], *, max_cpu: int,
               allow_gpu: bool, known_tests: set[str] | None = None,
               default_test_timeout: int = 600,
               reserve_cpus: list[int] | None = None,
               priority: str = "") -> list[Job]:
    """Shard a discovered CTest selection into scheduler jobs.

    Semantics preserved exactly: no `--timeout` is passed (per-test TIMEOUT
    properties remain ctest's own enforcement, identical to a plain serial
    run), shard members run sequentially inside their shard, and the union
    of shard members is exactly `names`. The outer job timeout is a pure
    safety bound: SUM of member effective timeouts + SHARD_GRACE_S, so it
    can never kill a shard whose members each finish within their own
    timeout. Members without a TIMEOUT property contribute
    `default_test_timeout` to that sum (their hang is bounded by the outer
    kill, receipted as timed_out — never a pass). Invalid (unparseable,
    zero/negative, non-integral) TIMEOUT properties, duplicate/empty
    selections, and names outside the parsed `add_test` universe are
    refused rather than guessed at.

    Placement only -- timeouts, assertions and selection are untouched:
    tests labelled ``supervisor`` join the RUN_SERIAL bucket (one exclusive
    job) even if their RUN_SERIAL property is absent, so a parallel shard
    cannot compete with their short wall-clock fixture deadlines.
    ``priority`` (default empty = inherit the launcher's class, preserving
    intentional low-priority launch limits) is declared on every shard
    only when the caller passes it explicitly. ``reserve_cpus`` (logical
    processors for the serial bucket alone) pins that bucket and holds
    cross-process ``cpu:<n>`` leases for it; the set must lie within the
    launcher's affinity (enforced at launch in win_job) and exactly when a
    serial bucket exists -- never silently ignored.
    """
    if isinstance(max_cpu, bool) or not isinstance(max_cpu, int) or max_cpu < 1:
        raise Refusal("max_cpu_invalid", f"max_cpu must be a positive integer, got {max_cpu!r}")
    if isinstance(default_test_timeout, bool) or not isinstance(default_test_timeout, int) \
            or default_test_timeout < 1:
        raise Refusal("default_test_timeout_invalid",
                      f"default_test_timeout must be a positive integer, got {default_test_timeout!r}")
    if not isinstance(priority, str) or priority not in ("", *PRIORITY_CLASSES):
        raise Refusal("priority_invalid",
                      f"priority {priority!r} must be one of {sorted(PRIORITY_CLASSES)} "
                      f"(or empty to inherit the launcher's priority class)")
    if reserve_cpus is not None:
        if (not reserve_cpus
                or any(isinstance(c, bool) or not isinstance(c, int) for c in reserve_cpus)
                or len(set(reserve_cpus)) != len(reserve_cpus)):
            raise Refusal("reserve_cpus_invalid",
                          f"reserve_cpus must be a non-empty list of distinct logical "
                          f"processors, got {reserve_cpus!r}")
        ncpu = os.cpu_count() or 0
        if min(reserve_cpus) < 0 or (ncpu and max(reserve_cpus) >= ncpu):
            raise Refusal("reserve_cpus_invalid",
                          f"reserve_cpus {reserve_cpus} outside 0..{ncpu - 1}")
        if len(reserve_cpus) > max_cpu:
            raise Refusal("reserve_cpus_over_budget",
                          f"reserve_cpus {reserve_cpus} exceeds --max-cpu {max_cpu}; "
                          f"the serial bucket's weight would overbook the budget")
    if not names:
        raise Refusal("ctest_selection_empty", "empty CTest selection (refusing vacuous pass)")
    if len(set(names)) != len(names):
        raise Refusal("ctest_selection_duplicate", "duplicate names in CTest selection")
    if known_tests is not None:
        unknown = sorted(n for n in names if n not in known_tests and n not in props)
        if unknown:
            raise Refusal("test_unparsed",
                          f"selected tests are absent from the parsed CTestTestfile "
                          f"add_test/properties universe (unsupported declaration?): {unknown}")
    ctest = shutil.which("ctest") or r"C:\Program Files\CMake\bin\ctest.exe"

    def effective_timeout(name: str) -> int:
        raw = props.get(name, {}).get("timeout")
        if raw is None:
            return default_test_timeout
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or float(raw) != int(raw) \
                or int(raw) < 1:
            raise Refusal("timeout_property_invalid",
                          f"test {name}: TIMEOUT property {raw!r} is not a positive integer; "
                          f"refusing to guess its bound")
        return int(raw)

    serial: list[str] = []
    gpu: list[str] = []
    normal: list[str] = []
    for n in names:
        p = props.get(n, {"labels": [], "run_serial": False, "timeout": None})
        effective_timeout(n)  # validate every member up front, before any job exists
        if "gpu" in p["labels"]:
            if not allow_gpu:
                raise Refusal("gpu_not_allowed",
                              f"test {n} is gpu-labelled but --allow-gpu was not passed")
            gpu.append(n)
        elif p["run_serial"] or "supervisor" in p["labels"]:
            serial.append(n)
        else:
            normal.append(n)

    if reserve_cpus and not serial:
        raise Refusal("reserve_cpus_unused",
                      f"reserve_cpus {reserve_cpus} given but the selection has no "
                      f"RUN_SERIAL/supervisor test to reserve them for; refusing to "
                      f"silently ignore the reservation")

    def mk(jid: str, members: list[str], *, exclusive: bool, resources: list[str],
           cpus: list[int] | None = None) -> Job:
        if not members:
            raise Refusal("ctest_members_empty", f"shard {jid} would be empty")
        regex = "^(" + "|".join(re.escape(m) for m in members) + ")$"
        member_timeouts = {m: effective_timeout(m) for m in members}
        cpus = list(cpus or [])
        return Job(
            id=jid,
            argv=[ctest, "--test-dir", str(build_dir), "-R", regex,
                  "--output-on-failure"],
            cwd=str(build_dir), timeout_s=sum(member_timeouts.values()) + SHARD_GRACE_S,
            weight=len(cpus) if cpus else 1, resources=resources, lane="ctest:" + jid,
            exclusive=exclusive, priority=priority, cpus=cpus,
            kind="ctest", members=list(members), member_timeouts=member_timeouts)

    jobs: list[Job] = []
    if serial:
        jobs.append(mk("ctest-serial", serial, exclusive=True,
                       cpus=list(reserve_cpus or []),
                       resources=["gpu"] if any("gpu" in props.get(m, {}).get("labels", [])
                                                 for m in serial) else []))
    if gpu:
        jobs.append(mk("ctest-gpu", gpu, exclusive=False, resources=["gpu"]))
    # LPT shard the normal tests over max_cpu lanes (known durations first).
    ordered = sorted(normal, key=lambda n: -durations.get(n, 0.0))
    shards: list[list[str]] = [[] for _ in range(max(1, min(max_cpu, len(ordered) or 1)))]
    loads = [0.0] * len(shards)
    for n in ordered:
        # Tie-break on shard size too: with unknown/zero durations this must
        # degenerate to round-robin, not pile everything into shard 0.
        k = min(range(len(shards)), key=lambda i: (loads[i], len(shards[i])))
        shards[k].append(n)
        loads[k] += durations.get(n, 0.0)
    for i, members in enumerate(shards):
        if members:
            jobs.append(mk(f"ctest-shard{i}", members, exclusive=False, resources=[]))
    # Selection preservation, checked before anything runs.
    covered = sorted(m for j in jobs for m in j.members)
    if covered != sorted(names):
        raise Refusal("ctest_selection_mismatch",
                      f"shard members {covered} do not reproduce the selection {sorted(names)}")
    return jobs


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run a JSON job spec under the CPU/lease budget")
    p_run.add_argument("--spec", type=Path, required=True)
    p_run.add_argument("--evidence", type=Path, required=True)
    p_run.add_argument("--max-cpu", type=int, default=2)
    p_run.add_argument("--lease-dir", type=Path)
    p_run.add_argument("--fail-fast", action="store_true")
    p_run.add_argument("--allow-gpu", action="store_true")
    p_run.add_argument("--quiet", action="store_true", help="per-job logs still written to evidence")

    p_ct = sub.add_parser("ctest", help="run a CTest selection sharded over independent lanes")
    p_ct.add_argument("--build-dir", type=Path, required=True)
    p_ct.add_argument("--evidence", type=Path, required=True)
    p_ct.add_argument("--max-cpu", type=int, default=2)
    p_ct.add_argument("--lease-dir", type=Path)
    p_ct.add_argument("--fail-fast", action="store_true")
    p_ct.add_argument("--allow-gpu", action="store_true")
    p_ct.add_argument("--quiet", action="store_true")
    p_ct.add_argument("-R", dest="pattern")
    p_ct.add_argument("-L", dest="label")
    p_ct.add_argument("-LE", dest="exclude_label", default="gpu")
    p_ct.add_argument("--durations-log", type=Path,
                      help="LastTest.log used only to balance shards (LPT); runs no tests")
    p_ct.add_argument("--reserve-cpus", dest="reserve_cpus", default="",
                      help="comma-separated logical processors reserved for the "
                           "RUN_SERIAL/supervisor bucket alone (pinned affinity + "
                           "cross-process cpu:<n> leases, weight = count); "
                           "must not exceed --max-cpu and must lie within this "
                           "process's affinity (never broadened for you)")
    p_ct.add_argument("--priority", dest="priority", default="",
                      help="declared child priority class for every shard "
                           "(low/below_normal/normal); empty (default) inherits "
                           "this launcher's priority class unchanged")
    p_ct.add_argument("--default-test-timeout", type=int, default=600,
                      help="assumed TIMEOUT (s) for members without a TIMEOUT property; "
                           "contributes to the shard outer bound only (ctest itself "
                           "gets no --timeout)")

    p_an = sub.add_parser("analyze", help="aggregate-log bottleneck estimate (runs no tests)")
    p_an.add_argument("--build-dir", type=Path, required=True)
    p_an.add_argument("--log", type=Path)
    p_an.add_argument("--source-dir", type=Path)
    p_an.add_argument("--max-cpu", type=int, default=2)
    p_an.add_argument("--out", type=Path)

    args = ap.parse_args(argv)
    try:
        if args.command == "run":
            jobs = load_spec(args.spec)
            extra = {"mode": "run", "spec": str(args.spec.resolve())}
            summary = run_jobs(jobs, args.evidence, max_cpu=args.max_cpu,
                               lease_dir=args.lease_dir, fail_fast=args.fail_fast,
                               allow_gpu=args.allow_gpu, stream=not args.quiet,
                               spec_extra=extra)
            return 0 if summary["verdict"] == "pass" else 1
        if args.command == "ctest":
            build_dir = args.build_dir.resolve()
            if not (build_dir / "CTestTestfile.cmake").is_file():
                raise Refusal("build_dir_missing",
                              f"no CTestTestfile.cmake under {build_dir} (not a configured tree?)")
            props = parse_test_properties(build_dir)
            durations: dict[str, float] = {}
            if args.durations_log:
                # Read BEFORE discovery: `ctest -N` rewrites the build tree's
                # own LastTest.log, which would clobber a durations log there.
                durations = {r["name"]: r["seconds"] for r in parse_ctest_log(args.durations_log)}
            names = discover_ctest(build_dir, args.pattern, args.label, args.exclude_label)
            known = parse_test_universe(build_dir) | set(props)
            reserve_cpus = None
            if args.reserve_cpus:
                try:
                    reserve_cpus = [int(x) for x in
                                    args.reserve_cpus.replace(";", ",").split(",") if x.strip()]
                except ValueError:
                    raise Refusal("reserve_cpus_invalid",
                                  f"--reserve-cpus {args.reserve_cpus!r} is not a "
                                  f"comma-separated list of logical processors") from None
            jobs = ctest_jobs(build_dir, names, props, durations,
                              max_cpu=args.max_cpu, allow_gpu=args.allow_gpu,
                              known_tests=known,
                              default_test_timeout=args.default_test_timeout,
                              reserve_cpus=reserve_cpus, priority=args.priority)
            extra = {"mode": "ctest", "build_dir": str(build_dir), "selected": names,
                     "pattern": args.pattern, "label": args.label,
                     "exclude_label": args.exclude_label,
                     "reserve_cpus": reserve_cpus,
                     "shard_priority": args.priority or "inherit",
                     "default_test_timeout": args.default_test_timeout,
                     "known_tests_parsed": len(known),
                     "timeout_policy": "no --timeout passed to ctest (property semantics "
                                       "unchanged); outer shard bound = sum of member "
                                       "effective timeouts + grace",
                     "note": "supervisor-labelled and RUN_SERIAL tests run in one "
                             "exclusive serial bucket (reserve CPUs for it with "
                             "--reserve-cpus; shards inherit this launcher's priority "
                             "unless --priority declares one); several ctest processes share one build dir; use a fresh/private "
                             "tree. Per-job logs/receipts in evidence are authoritative, and "
                             "each ctest receipt verifies its executed set against members."}
            summary = run_jobs(jobs, args.evidence, max_cpu=args.max_cpu,
                               lease_dir=args.lease_dir, fail_fast=args.fail_fast,
                               allow_gpu=args.allow_gpu, stream=not args.quiet,
                               spec_extra=extra)
            return 0 if summary["verdict"] == "pass" else 1
        if args.command == "analyze":
            report = analyze(args.build_dir.resolve(), args.log, max_cpu=args.max_cpu,
                             source_dir=args.source_dir.resolve() if args.source_dir else None)
            text = json.dumps(report, indent=2, sort_keys=True)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(text + "\n", encoding="utf-8")
            print(text)
            return 0
    except Refusal as exc:
        print(json.dumps({"decision": "refuse", "code": exc.code, "reason": exc.reason,
                          **exc.details}, indent=2, sort_keys=True))
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
