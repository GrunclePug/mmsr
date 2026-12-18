#!/usr/bin/env python3
"""Run a Windows CI command in a job object whose memory is capped.

A hosted Windows runner that runs out of memory stops answering GitHub, which
then drops the step's log (#44). The job caps the committed memory of the
command and of every process it starts, so a runaway test fails its own
allocations instead, and the step ends with a log. Closing the job also kills
any process the tests leave behind.

Usage: python scripts/ci_memory_cap.py [--reserve-mib N] -- COMMAND...
"""

from __future__ import annotations

import argparse
import ctypes
import subprocess
import sys
import threading
from ctypes import wintypes

MIB = 1024 * 1024
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
JOB_OBJECT_LIMIT_JOB_MEMORY = 0x200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


class IoCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in ("reads", "writes", "others", "read_bytes", "written_bytes", "other_bytes")
    ]


class BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimits),
        ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--reserve-mib",
        type=int,
        default=4096,
        help="physical memory left outside the cap for the runner itself",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command given")
    if sys.platform != "win32":
        parser.error("job objects exist only on Windows")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
    ]

    def check(ok: int, what: str) -> None:
        if not ok:
            raise OSError(ctypes.get_last_error(), f"{what} failed")

    memory = MemoryStatus(dwLength=ctypes.sizeof(MemoryStatus))
    check(kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)), "GlobalMemoryStatusEx")
    cap = memory.ullTotalPhys - args.reserve_mib * MIB
    if cap <= 0:
        parser.error("--reserve-mib leaves no memory for the command")

    job = kernel32.CreateJobObjectW(None, None)
    check(job, "CreateJobObjectW")
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    )
    limits.JobMemoryLimit = cap
    size = ctypes.sizeof(limits)
    check(
        kernel32.SetInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), size),
        "SetInformationJobObject",
    )
    # Join the job first, so the command and everything it starts are in it
    # from their first instruction. This process ends last, closing the job.
    check(kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess()), "AssignProcessToJobObject")

    def peak() -> int:
        used = ExtendedLimits()
        check(
            kernel32.QueryInformationJobObject(job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(used), size, None),
            "QueryInformationJobObject",
        )
        return used.PeakJobMemoryUsed // MIB

    print(f"[memory cap] {cap // MIB} of {memory.ullTotalPhys // MIB} MiB for `{' '.join(command)}`", flush=True)
    process = subprocess.Popen(command)
    done = threading.Event()

    def report() -> None:
        while not done.wait(60):
            try:
                print(f"[memory cap] peak so far {peak()} MiB", flush=True)
            except MemoryError:
                pass  # This process shares the cap: skip a tick while it is full.

    threading.Thread(target=report, daemon=True).start()
    code = process.wait()
    done.set()
    used = peak()
    print(f"[memory cap] peak {used} of {cap // MIB} MiB", flush=True)
    if used * MIB >= cap - 64 * MIB:
        print("[memory cap] the command reached the cap: something ran away with memory", flush=True)
        return code or 1
    return code


if __name__ == "__main__":
    sys.exit(main())
