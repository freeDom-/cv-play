"""Conservative, opt-in resource admission for bounded offline workloads.

Estimates are not OS memory limits or guarantees of future availability.
CUDA is queried only after explicit request; no automatic device switching.
"""
import ctypes
import os
from pathlib import Path
import sys

MIB=1024**2
MAX_WORKERS=4
DEFAULT_WORKER_MIB=256
RESERVE_MIB=512


def _read(path):
    try:
        return Path(path).read_text(encoding="ascii").strip()
    except (OSError,UnicodeError):
        return None


def _linux_memory():
    raw=_read("/proc/meminfo")
    available=None
    if raw:
        for line in raw.splitlines():
            if line.startswith("MemAvailable:"):
                parts=line.split()
                if len(parts)>=3 and parts[1].isdecimal() and parts[2]=="kB":
                    available=int(parts[1])*1024
    limit=_read("/sys/fs/cgroup/memory.max")
    used=_read("/sys/fs/cgroup/memory.current")
    if limit and used and limit.isdecimal() and used.isdecimal():
        remaining=max(0,int(limit)-int(used))
        available=remaining if available is None else min(available,remaining)
    return available


def _windows_memory():
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[
            (name,ctypes.c_ulonglong) for name in
            ("total","available","page_total","page_available","virtual_total","virtual_available","extended")]
    value=Status()
    value.length=ctypes.sizeof(value)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
        return int(value.available)
    return None


def discover(*,cuda=False):
    if type(cuda) is not bool:
        raise ValueError("Invalid CUDA probe flag")
    cpu=os.cpu_count() or 1
    try:
        cpu=min(cpu,len(os.sched_getaffinity(0)))
    except (AttributeError,OSError):
        pass
    if sys.platform.startswith("linux"):
        quota=_read("/sys/fs/cgroup/cpu.max")
        if quota:
            parts=quota.split()
            if len(parts)==2 and all(x.isdecimal() for x in parts) and int(parts[1])>0:
                cpu=min(cpu,max(1,int(parts[0])//int(parts[1])))
        available=_linux_memory()
    elif sys.platform=="win32":
        available=_windows_memory()
    else:
        available=None
    gpu=None
    if cuda:
        try:
            import torch
            if torch.cuda.is_available():
                free,total=torch.cuda.mem_get_info()
                gpu=dict(index=torch.cuda.current_device(),free_mib=free//MIB,total_mib=total//MIB)
        except (ImportError,RuntimeError,OSError,AssertionError):
            pass
    return dict(cpu_slots=max(1,cpu),available_mib=None if available is None else available//MIB,
                cuda_probed=cuda,cuda=gpu)


def plan(snapshot,*,episodes,workers="auto",worker_mib=DEFAULT_WORKER_MIB,memory_budget_mib=None,
         device="cpu",gpu_mib=256):
    if (type(episodes) is not int or not 1<=episodes<=512 or
            not (workers=="auto" or type(workers) is int and 1<=workers<=MAX_WORKERS) or
            type(worker_mib) is not int or not 64<=worker_mib<=65536 or
            memory_budget_mib is not None and (type(memory_budget_mib) is not int or not 64<=memory_budget_mib<=1048576) or
            device not in ("cpu","cuda") or type(gpu_mib) is not int or not 64<=gpu_mib<=65536):
        raise ValueError("Invalid resource request")
    cpu=snapshot["cpu_slots"]
    available=snapshot["available_mib"]
    if type(cpu) is not int or cpu<1 or available is not None and (type(available) is not int or available<0):
        raise ValueError("Invalid resource snapshot")
    usable=None if available is None else max(0,available-RESERVE_MIB)
    if memory_budget_mib is not None:
        usable=memory_budget_mib if usable is None else min(usable,memory_budget_mib)
    # Unknown memory permits only one worker unless an explicit budget exists.
    memory_slots=1 if usable is None else usable//worker_mib
    maximum=min(MAX_WORKERS,episodes,max(1,cpu-1),memory_slots)
    selected=maximum if workers=="auto" else workers
    if not 1<=selected<=maximum:
        raise ValueError("Resource request exceeds available worker budget")
    if device=="cuda":
        gpu=snapshot.get("cuda")
        if not snapshot.get("cuda_probed") or not gpu or type(gpu.get("free_mib")) is not int or gpu["free_mib"]<gpu_mib:
            raise ValueError("Requested CUDA memory/device unavailable; no CPU fallback")
    return dict(device=device,workers=selected,episodes=episodes,worker_mib=worker_mib,
                estimated_worker_mib=selected*worker_mib,usable_worker_mib=usable,
                gpu_requested_mib=gpu_mib if device=="cuda" else None,
                hard_memory_limit=False,automatic=workers=="auto")


def worker_arg(value):
    return value if value=="auto" else int(value)
