"""Optional (Windows only): keep model weights resident in RAM while measuring.

On a 7.7 GB laptop other apps push the weights out to the page file, which shows up as noise in TTFT.
`pin(model, min_mb)` raises the process minimum working set and VirtualLocks the weights.
Nothing is killed; other processes are only paged out, and everything is released when this process exits.
"""
import ctypes
import sys

import torch

QUOTA_LIMITS_HARDWS_MIN_ENABLE = 0x1
QUOTA_LIMITS_HARDWS_MAX_DISABLE = 0x8


def _set_working_set(k32, min_mb):
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32]
    k32.SetProcessWorkingSetSizeEx.restype = ctypes.c_int
    lo = int(min_mb) * 2**20
    return bool(k32.SetProcessWorkingSetSizeEx(k32.GetCurrentProcess(), lo, lo * 2,
                                               QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))


def _lock_weights(k32, model):
    k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.VirtualLock.restype = ctypes.c_int
    locked = failed = 0
    seen = set()
    for p in model.parameters():
        ptr, nbytes = p.data_ptr(), p.numel() * p.element_size()
        if ptr in seen or nbytes == 0:
            continue
        seen.add(ptr)
        if k32.VirtualLock(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes)):
            locked += nbytes
        else:
            failed += nbytes
    return {"locked_mb": round(locked / 2**20), "lock_failed_mb": round(failed / 2**20)}


def pin(model, min_mb):
    if sys.platform != "win32":
        return {"pinned": False, "reason": "not windows"}
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    info = {"pinned": _set_working_set(k32, min_mb), "min_mb": int(min_mb)}
    with torch.inference_mode():
        for p in model.parameters():
            p.data.view(-1)[::1024].sum()  # touch every page once so it is resident before locking
    info.update(_lock_weights(k32, model))
    return info
