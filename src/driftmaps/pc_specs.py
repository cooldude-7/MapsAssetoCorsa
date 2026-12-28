"""What this PC has (graphics card, its memory, RAM, processor) and how busy the card is.

Used to suggest a detail level (`driftmaps.detail`). Everything is read locally and nothing is
sent anywhere. NVIDIA cards answer through `nvidia-smi`, which comes with the driver; other cards
give their name and memory through the Windows registry, but not how busy they are. Anything
that can't be read is None.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["GpuLoad", "Specs", "gpu_load", "read_specs"]

_DISPLAY = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_CPU = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"


@dataclass(frozen=True)
class Specs:
    gpu: str | None = None
    vram_mb: int | None = None
    ram_mb: int | None = None
    cpu: str | None = None
    cores: int | None = None  # as Windows counts them (threads)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GpuLoad:
    """One reading of the whole card: every program on it, not only the game."""

    busy: float  # percent
    used_mb: float
    total_mb: float


def _smi(fields: str) -> list[list[str]]:
    """The rows `nvidia-smi` gives for `fields`; none without an NVIDIA card."""
    exe = shutil.which("nvidia-smi")
    if exe is None and sys.platform == "win32":
        path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(path) if path.is_file() else None
    if exe is None:
        return []
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return []
    return [[c.strip() for c in line.split(",")] for line in out.splitlines() if line.strip()]


def gpu_load(query: Callable[[str], list[list[str]]] = _smi) -> GpuLoad | None:
    """How busy the (biggest) NVIDIA card is right now."""
    best = None
    for row in query("utilization.gpu,memory.used,memory.total"):
        try:
            load = GpuLoad(*(float(v) for v in row))
        except (TypeError, ValueError):  # "[N/A]"
            continue
        if best is None or load.total_mb > best.total_mb:
            best = load
    return best


def _registry_gpu() -> tuple[str | None, int | None]:
    """The display adapter with the most memory of its own, from the Windows registry."""
    import winreg

    best: tuple[str | None, int | None] = (None, None)
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY) as adapters:
        for i in range(winreg.QueryInfoKey(adapters)[0]):
            try:
                with winreg.OpenKey(adapters, winreg.EnumKey(adapters, i)) as key:
                    name = str(winreg.QueryValueEx(key, "DriverDesc")[0])
                    size = winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0]
            except OSError:
                continue
            mb = int(size) >> 20
            if mb > (best[1] or 0):
                best = (name, mb)
    return best


def _registry_cpu() -> str | None:
    import winreg

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _CPU) as key:
        return " ".join(str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).split())


class _MemoryStatus(ctypes.Structure):
    _fields_ = (
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    )


def _ram_mb() -> int | None:
    if sys.platform == "win32":
        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullTotalPhys >> 20
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 20


def read_specs(query: Callable[[str], list[list[str]]] = _smi) -> Specs:
    gpu: str | None = None
    vram: int | None = None
    for row in query("name,memory.total"):
        try:
            name, mb = row[0], int(float(row[1]))
        except (IndexError, ValueError):
            continue
        if mb > (vram or 0):
            gpu, vram = name, mb
    cpu = platform.processor() or None
    if sys.platform == "win32":
        if gpu is None:
            try:
                gpu, vram = _registry_gpu()
            except OSError:
                pass
        try:
            cpu = _registry_cpu()
        except OSError:
            pass
    try:
        ram = _ram_mb()
    except (OSError, ValueError, AttributeError):
        ram = None
    return Specs(gpu, vram, ram, cpu, os.cpu_count())
