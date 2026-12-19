#!/usr/bin/env python3
"""Bounded Windows child execution with atomic Job Object ownership.

The release runner must never leave a COLMAP/OpenMVS or supervisor descendant
alive after an outer timeout, and user code must never execute before the child
is owned.  This module creates the child suspended
(``CREATE_SUSPENDED``), assigns it to a kill-on-close Job Object, verifies
``IsProcessInJob``, and only then resumes its primary thread.  An assignment,
membership or resume failure terminates the still-suspended child and refuses;
an empty, unassigned Job is never accepted as owned-zero proof.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

IS_WINDOWS = os.name == "nt"
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS = 1
CREATE_SUSPENDED = 0x00000004
PRIORITY_CLASS_LOW = 0x00000040
PRIORITY_CLASS_BELOW_NORMAL = 0x00004000
PRIORITY_CLASS_NORMAL = 0x00000020
WAIT_OBJECT_0 = 0
WAIT_TIMEOUT = 258
STILL_ACTIVE = 259

if IS_WINDOWS:
    import _winapi
    import msvcrt


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
        ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("TotalUserTime", wintypes.LARGE_INTEGER),
        ("TotalKernelTime", wintypes.LARGE_INTEGER),
        ("ThisPeriodTotalUserTime", wintypes.LARGE_INTEGER),
        ("ThisPeriodTotalKernelTime", wintypes.LARGE_INTEGER),
        ("TotalPageFaultCount", wintypes.DWORD),
        ("TotalProcesses", wintypes.DWORD),
        ("ActiveProcesses", wintypes.DWORD),
        ("TotalTerminatedProcesses", wintypes.DWORD),
    ]


class WindowsJobError(RuntimeError):
    pass


if IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.IsProcessInJob.argtypes = [
        wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    _kernel32.IsProcessInJob.restype = wintypes.BOOL
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateJobObject.restype = wintypes.BOOL
    _kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.TerminateProcess.restype = wintypes.BOOL
    _kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    _kernel32.ResumeThread.restype = wintypes.DWORD
    _kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _kernel32.SetPriorityClass.restype = wintypes.BOOL
    _kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    _kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    _kernel32.GetProcessAffinityMask.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    _kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    _kernel32.QueryInformationJobObject.restype = wintypes.BOOL


class Job:
    def __init__(self) -> None:
        self.handle = None
        if not IS_WINDOWS:
            return
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise WindowsJobError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _kernel32.SetInformationJobObject(
                handle, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                ctypes.byref(info), ctypes.sizeof(info)):
            _kernel32.CloseHandle(handle)
            raise WindowsJobError(
                f"SetInformationJobObject failed: {ctypes.get_last_error()}")
        self.handle = handle

    def assign(self, process_handle: int) -> bool:
        if not IS_WINDOWS or self.handle is None:
            return False
        return bool(_kernel32.AssignProcessToJobObject(
            self.handle, wintypes.HANDLE(process_handle)))

    def contains(self, process_handle: int) -> bool:
        if not IS_WINDOWS or self.handle is None:
            return False
        result = wintypes.BOOL()
        ok = _kernel32.IsProcessInJob(
            wintypes.HANDLE(process_handle), self.handle, ctypes.byref(result))
        return bool(ok and result.value)

    def terminate(self) -> bool:
        if not IS_WINDOWS or self.handle is None:
            return False
        return bool(_kernel32.TerminateJobObject(self.handle, 124))

    def active_processes(self) -> tuple[int | None, bool]:
        if not IS_WINDOWS or self.handle is None:
            return None, False
        accounting = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
        ok = _kernel32.QueryInformationJobObject(
            self.handle, JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
            ctypes.byref(accounting), ctypes.sizeof(accounting), None)
        return (int(accounting.ActiveProcesses), True) if ok else (None, False)

    def close(self) -> None:
        if self.handle is not None:
            _kernel32.CloseHandle(self.handle)
            self.handle = None


def pid_alive(pid: int) -> bool:
    if not IS_WINDOWS or pid <= 0:
        return False
    handle = _kernel32.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    try:
        code = wintypes.DWORD()
        if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        _kernel32.CloseHandle(handle)


def taskkill_tree(pid: int) -> dict[str, Any]:
    """Test cleanup only; the launch/watchdog path never uses this fallback."""
    if not IS_WINDOWS:
        return {"attempted": False}
    try:
        completed = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True, text=True, timeout=30, check=False)
        return {"attempted": True, "exit": completed.returncode,
                "stdout": completed.stdout[-2000:], "stderr": completed.stderr[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"attempted": True, "error": str(exc)}


def _close_handle(handle: Any) -> None:
    if handle:
        try:
            _kernel32.CloseHandle(wintypes.HANDLE(handle))
        except Exception:  # noqa: BLE001 - cleanup must not mask the launch result
            pass


def _terminate_suspended(process_handle: Any) -> bool:
    if not process_handle:
        return True
    try:
        terminated = bool(_kernel32.TerminateProcess(
            wintypes.HANDLE(process_handle), 2))
    except Exception:  # noqa: BLE001
        terminated = False
    try:
        _winapi.WaitForSingleObject(process_handle, 5000)
    except Exception:  # noqa: BLE001
        pass
    return terminated


def _wait_process(process_handle: Any, milliseconds: int) -> bool:
    try:
        return int(_winapi.WaitForSingleObject(process_handle, milliseconds)) == WAIT_OBJECT_0
    except Exception:  # noqa: BLE001
        return False


def _exit_code(process_handle: Any) -> int:
    try:
        return int(_winapi.GetExitCodeProcess(process_handle))
    except Exception:  # noqa: BLE001
        return -9


def run_bounded(command: list[str], log_path: Path, timeout_seconds: int,
                *, cwd: Path | None = None, env: dict[str, str] | None = None,
                grace_seconds: int = 30,
                cancel: Any = None,
                priority_class: int | None = None,
                affinity_mask: int | None = None) -> dict[str, Any]:
    """Run one child only after atomic Job ownership is proven.

    The child is created suspended, assigned to a kill-on-close Job Object,
    verified with ``IsProcessInJob``, and only then resumed. Assignment,
    membership, resume or Job-creation failure refuses without running user
    code. On outer timeout or cancellation the child first receives the grace
    window to finish its own cleanup and write a receipt; only then is the
    owned tree terminated. A normal child exit still verifies that no
    descendant survived. Optional ``priority_class``/``affinity_mask``
    (both default ``None`` = inherit the caller's, preserving every
    existing caller's scheduling) are applied to the still-suspended child
    after ownership is verified and before resume; any failure refuses
    without running user code. A declared affinity mask must be a subset
    of the mask the child inherited from its launcher -- this runner never
    broadens a parent's affinity on a caller's behalf. ``cancel`` may be a callable returning truthy (or an
    Event with ``is_set``) and is polled while the child runs.
    """
    if not command:
        raise ValueError("command must not be empty")
    if timeout_seconds < 1:
        raise ValueError("timeout_seconds must be positive")
    if grace_seconds < 1:
        raise ValueError("grace_seconds must be positive")
    if affinity_mask is not None and affinity_mask <= 0:
        raise ValueError("affinity_mask must be positive when given")
    if priority_class is not None and priority_class <= 0:
        raise ValueError("priority_class must be positive when given")
    log_path = log_path.resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    deadline = started + timeout_seconds
    timed_out = False
    cancelled = False
    interrupted = False
    exited_during_grace = False
    job: Job | None = None
    process_handle: Any = None
    thread_handle: Any = None
    log_stream = None
    stdin_stream = None
    assigned = False
    membership_verified = False
    resume_ok = False
    job_terminated = False
    exit_code: int | None = None
    active_after: int | None = None
    active_ok = False
    owned_zero = False
    suspended_child_terminated = False
    refusal_code = ""
    error = ""

    def cancel_requested() -> bool:
        if cancel is None:
            return False
        if hasattr(cancel, "is_set"):
            return bool(cancel.is_set())
        return bool(cancel())

    def wait_grace(seconds: int) -> bool:
        if not process_handle:
            return True
        grace_deadline = time.monotonic() + seconds
        while time.monotonic() < grace_deadline:
            if _wait_process(process_handle, 100):
                return True
        return False

    def receipt() -> dict[str, Any]:
        return {
            "command": command,
            "exit": int(exit_code) if exit_code is not None else -9,
            "timed_out": timed_out,
            "cancelled": cancelled,
            "interrupted": interrupted,
            "exited_during_grace": exited_during_grace,
            "launch_ok": bool(assigned and membership_verified and resume_ok),
            "refused": bool(refusal_code),
            "refusal_code": refusal_code,
            "job_created": job is not None,
            "job_assigned": assigned,
            "membership_verified": membership_verified,
            "resume_ok": resume_ok,
            "job_terminated": job_terminated,
            "owned_zero": owned_zero,
            "active_processes_after": active_after,
            "suspended_child_terminated": suspended_child_terminated,
            "suspended_before_ownership": True,
            "priority_class": priority_class,
            "affinity_mask": affinity_mask,
            "seconds": round(time.monotonic() - started, 6),
            "log": str(log_path),
            "log_bytes": log_path.stat().st_size if log_path.is_file() else 0,
            "error": error,
        }

    def finish_refusal(code: str, reason: str) -> dict[str, Any]:
        nonlocal refusal_code, error, active_after, active_ok, owned_zero
        nonlocal job_terminated, suspended_child_terminated
        refusal_code = code
        error = reason
        if job is not None and assigned and membership_verified:
            job_terminated = job.terminate() or job_terminated
        if process_handle:
            suspended_child_terminated = _terminate_suspended(process_handle)
        if job is not None:
            active_after, active_ok = job.active_processes()
            owned_zero = bool(
                assigned and membership_verified and active_ok and active_after == 0)
            job.close()
        _close_handle(thread_handle)
        _close_handle(process_handle)
        if log_stream is not None:
            log_stream.close()
        if stdin_stream is not None:
            stdin_stream.close()
        return receipt()

    try:
        if not IS_WINDOWS:
            return finish_refusal("job_unavailable", "Job Objects require Windows")
        try:
            job = Job()
        except Exception as exc:  # noqa: BLE001 - no Job means no launch
            return finish_refusal("job_unavailable", f"could not create the Job Object: {exc}")
        try:
            log_stream = log_path.open("wb", buffering=0)
            log_stream.write(("$ " + subprocess.list2cmdline(command) + "\n").encode("utf-8"))
            log_stream.write(
                (f"# outer_timeout_seconds={timeout_seconds} "
                 f"grace_seconds={grace_seconds}\n").encode("utf-8"))
            stdin_stream = open(os.devnull, "rb")
            os.set_inheritable(log_stream.fileno(), True)
            os.set_inheritable(stdin_stream.fileno(), True)
            log_handle = msvcrt.get_osfhandle(log_stream.fileno())
            stdin_handle = msvcrt.get_osfhandle(stdin_stream.fileno())
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= _winapi.STARTF_USESTDHANDLES | _winapi.STARTF_USESHOWWINDOW
            startup.hStdInput = stdin_handle
            startup.hStdOutput = log_handle
            startup.hStdError = log_handle
            startup.wShowWindow = _winapi.SW_HIDE
            startup.lpAttributeList = {"handle_list": [stdin_handle, log_handle]}
            process_handle, thread_handle, pid, tid = _winapi.CreateProcess(
                command[0], subprocess.list2cmdline(command), None, None, True,
                CREATE_SUSPENDED, env, str(cwd) if cwd is not None else None, startup)
        except Exception as exc:  # noqa: BLE001 - CreateProcess launch failure is a refusal
            return finish_refusal("launch_failed", f"could not start suspended: {exc}")
        try:
            assigned = job.assign(int(process_handle))
        except Exception:  # noqa: BLE001 - assignment failure is a refusal
            assigned = False
        if not assigned:
            return finish_refusal(
                "job_assignment_failed",
                "AssignProcessToJobObject failed; the suspended child was terminated")
        try:
            membership_verified = job.contains(int(process_handle))
        except Exception:  # noqa: BLE001 - membership failure is a refusal
            membership_verified = False
        if not membership_verified:
            return finish_refusal(
                "job_membership_unverified",
                "IsProcessInJob did not confirm ownership; the suspended child was terminated")
        # Declared scheduling share, applied while still suspended and owned.
        # Any failure refuses: running the child at an undeclared priority or
        # on undeclared processors would void the caller's CPU contract.
        if affinity_mask is not None:
            inherited = ctypes.c_size_t()
            system_mask = ctypes.c_size_t()
            try:
                queried = bool(_kernel32.GetProcessAffinityMask(
                    wintypes.HANDLE(process_handle),
                    ctypes.byref(inherited), ctypes.byref(system_mask)))
            except Exception:  # noqa: BLE001 - refusal below, never resume undeclared
                queried = False
            if not queried:
                return finish_refusal(
                    "affinity_failed",
                    "GetProcessAffinityMask failed; the suspended child was terminated")
            if affinity_mask & ~inherited.value:
                return finish_refusal(
                    "affinity_broadening_refused",
                    f"declared affinity mask {affinity_mask:#x} extends beyond the "
                    f"launcher's inherited affinity mask {inherited.value:#x}; "
                    f"refusing to broaden parent affinity (widen the launcher's "
                    f"own affinity deliberately instead)")
            try:
                affinity_ok = bool(_kernel32.SetProcessAffinityMask(
                    wintypes.HANDLE(process_handle), ctypes.c_size_t(affinity_mask)))
            except Exception:  # noqa: BLE001 - refusal below, never resume undeclared
                affinity_ok = False
            if not affinity_ok:
                return finish_refusal(
                    "affinity_failed",
                    "SetProcessAffinityMask failed; the suspended child was terminated")
        if priority_class is not None:
            try:
                priority_ok = bool(_kernel32.SetPriorityClass(
                    wintypes.HANDLE(process_handle), wintypes.DWORD(priority_class)))
            except Exception:  # noqa: BLE001 - refusal below, never resume undeclared
                priority_ok = False
            if not priority_ok:
                return finish_refusal(
                    "priority_failed",
                    "SetPriorityClass failed; the suspended child was terminated")
        try:
            resume_count = int(_kernel32.ResumeThread(wintypes.HANDLE(thread_handle)))
        except Exception:  # noqa: BLE001 - resume failure is a refusal
            resume_count = 0xFFFFFFFF
        if resume_count == 0xFFFFFFFF:
            return finish_refusal(
                "resume_failed",
                "ResumeThread failed; the owned suspended child was terminated")
        resume_ok = True
        _close_handle(thread_handle)
        thread_handle = None

        while True:
            if _wait_process(process_handle, 100):
                exit_code = _exit_code(process_handle)
                break
            if cancel_requested():
                cancelled = True
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break
        if timed_out or cancelled:
            exited_during_grace = wait_grace(grace_seconds)
            if not exited_during_grace:
                job_terminated = job.terminate() or job_terminated
                if not wait_grace(grace_seconds):
                    _terminate_suspended(process_handle)
            exit_code = _exit_code(process_handle)
            if exit_code == 0:
                exit_code = 124

        active_after, active_ok = job.active_processes()
        if active_ok and active_after != 0:
            job_terminated = job.terminate() or job_terminated
            if not wait_grace(grace_seconds):
                _terminate_suspended(process_handle)
            active_after, active_ok = job.active_processes()
        owned_zero = bool(
            assigned and membership_verified and resume_ok and active_ok and
            active_after == 0)
        job.close()
        _close_handle(process_handle)
        process_handle = None
        if log_stream is not None:
            log_stream.close()
            log_stream = None
        if stdin_stream is not None:
            stdin_stream.close()
            stdin_stream = None
        return receipt()
    except BaseException as exc:
        interrupted = True
        if job is not None:
            if assigned and membership_verified:
                job_terminated = job.terminate() or job_terminated
            if not wait_grace(grace_seconds):
                _terminate_suspended(process_handle)
            active_after, active_ok = job.active_processes()
            owned_zero = bool(
                assigned and membership_verified and active_ok and active_after == 0)
            job.close()
        _close_handle(thread_handle)
        _close_handle(process_handle)
        if log_stream is not None:
            log_stream.close()
        if stdin_stream is not None:
            stdin_stream.close()
        try:
            exc.win_job_result = receipt()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass
        raise
    finally:
        _close_handle(thread_handle)
        _close_handle(process_handle)
        if log_stream is not None:
            try:
                log_stream.close()
            except Exception:  # noqa: BLE001
                pass
        if stdin_stream is not None:
            try:
                stdin_stream.close()
            except Exception:  # noqa: BLE001
                pass
        if job is not None:
            job.close()


if __name__ == "__main__":  # pragma: no cover - tiny manual smoke
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=int, default=5)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    result = run_bounded(command, Path("bounded-child.log"), args.timeout)
    print(result)
    sys.exit(0 if result["launch_ok"] and not result["timed_out"] and
             not result["cancelled"] and result["exit"] == 0 else 1)
