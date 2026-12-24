"""What this PC has, and how fast its RAM and SSD really are."""

import mmap
import os
import platform
import random
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import psutil

GPU_FIELDS = {
    "name": "name",
    "vram_mib": "memory.total",
    "free_mib": "memory.free",
    "driver": "driver_version",
    "pcie_gen": "pcie.link.gen.max",
    "pcie_width": "pcie.link.width.max",
    "temperature_c": "temperature.gpu",
    "clock_mhz": "clocks.sm",
}


def gpu() -> dict | None:
    """The first NVIDIA card, or None."""
    query = ["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS.values()), "--format=csv,noheader,nounits"]
    try:
        out = subprocess.run(query, capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    if not out.strip():
        return None
    values = dict(zip(GPU_FIELDS, (v.strip() for v in out.splitlines()[0].split(","))))
    for key in values.keys() - {"name", "driver"}:
        try:
            values[key] = round(float(values[key]))  # newer drivers write the temperature with decimals
        except ValueError:
            values[key] = None
    return values


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    try:
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()


def ram_bandwidth(seconds=1.0, block=128 << 20, threads=None) -> float:
    """Bytes per second when every core reads a different block. Blocks are larger than the CPU caches."""
    threads = threads or psutil.cpu_count(logical=False) or 4
    blocks = [np.ones(block // 8) for _ in range(threads)]

    def read(data):
        done, stop = 0, time.perf_counter() + seconds
        while time.perf_counter() < stop:
            data.max()
            done += data.nbytes
        return done

    with ThreadPoolExecutor(threads) as pool:
        started = time.perf_counter()
        total = sum(pool.map(read, blocks))
        return total / (time.perf_counter() - started)


@contextmanager
def hold_ram(free: float):
    """Occupy RAM until only `free` bytes are left, to see how an engine behaves on a smaller PC. Yields the bytes held."""
    size = max(0, int(psutil.virtual_memory().available - free))
    block, done = np.ones(size // 8), threading.Event()

    def keep_in_use():  # otherwise Windows would move the block to the page file
        while not done.wait(0.5):
            block[::512] += 1

    keeper = threading.Thread(target=keep_in_use, daemon=True)
    keeper.start()
    try:
        yield block.nbytes
    finally:
        done.set()
        keeper.join()


def ssd_bandwidth(path, seconds=1.0, block=1 << 20, threads=4) -> float:
    """Bytes per second for random 1 MiB reads (about one expert) that skip the system's file cache."""
    blocks = os.path.getsize(path) // block
    if not blocks:
        raise ValueError(f"{path} is smaller than one {block}-byte block")

    def read(seed):
        rng, done = random.Random(seed), 0
        with _UncachedFile(path) as f, mmap.mmap(-1, block) as buffer:  # mmap gives the aligned memory this needs
            stop = time.perf_counter() + seconds
            while time.perf_counter() < stop:
                done += f.read_into(buffer, rng.randrange(blocks) * block)
        return done

    with ThreadPoolExecutor(threads) as pool:
        started = time.perf_counter()
        total = sum(pool.map(read, range(threads)))
        return total / (time.perf_counter() - started)


def profile(ssd_file=None) -> dict:
    memory = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "cpu": cpu_name(),
        "cores": psutil.cpu_count(logical=False),
        "threads": psutil.cpu_count(),
        "ram_bytes": memory.total,
        "ram_free_bytes": memory.available,
        "ram_bandwidth": ram_bandwidth(),
        "ssd_bandwidth": ssd_bandwidth(ssd_file) if ssd_file else None,
        "gpu": gpu(),
    }


class _UncachedFile:
    """A file opened for reads that bypass the system's file cache."""

    def __init__(self, path):
        self.path = str(path)

    if sys.platform == "win32":

        def __enter__(self):
            import ctypes
            from ctypes import wintypes

            self._ctypes, self._k32 = ctypes, ctypes.WinDLL("kernel32", use_last_error=True)
            self._k32.CreateFileW.restype = wintypes.HANDLE
            self._k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            self._k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
            self._k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
            self._k32.CloseHandle.argtypes = [wintypes.HANDLE]
            read, share_all, open_existing, no_buffering = 0x80000000, 7, 3, 0x20000000
            self._handle = self._k32.CreateFileW(self.path, read, share_all, None, open_existing, no_buffering, None)
            if self._handle == wintypes.HANDLE(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            return self

        def read_into(self, buffer, offset):
            ctypes = self._ctypes
            view, count = (ctypes.c_char * len(buffer)).from_buffer(buffer), ctypes.c_ulong()
            ok = self._k32.SetFilePointerEx(self._handle, offset, None, 0) and self._k32.ReadFile(self._handle, view, len(buffer), ctypes.byref(count), None)
            del view  # the buffer cannot be closed while a view of it exists
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
            return count.value

        def __exit__(self, *_):
            self._k32.CloseHandle(self._handle)

    else:

        def __enter__(self):
            self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            return self

        def read_into(self, buffer, offset):
            return os.preadv(self._fd, [buffer], offset)

        def __exit__(self, *_):
            os.close(self._fd)
