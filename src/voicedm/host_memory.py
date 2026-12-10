"""The memory of the machine voicedm runs on, and of voicedm itself, from ``/proc``.

Both files stay readable in the hardened service (see ``nix/module.nix``):
``ProtectProc=invisible`` hides other users' processes, not the service's own, and
without ``ProcSubset=pid`` the system-wide ``/proc/meminfo`` is there too.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger

MEMINFO = Path("/proc/meminfo")
STATUS = Path("/proc/self/status")


def _kilobytes(path: Path, keys: tuple[str, ...]) -> dict[str, int]:
    """The ``key: N kB`` lines of ``path`` with the given keys, in bytes."""
    found: dict[str, int] = {}
    for line in path.read_text().splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            number, _, unit = value.strip().partition(" ")
            if unit == "kB" and number.isdigit():
                found[key] = int(number) * 1024
    return found


def host_memory(meminfo: Path = MEMINFO, status: Path = STATUS) -> dict[str, int | None]:
    """In bytes: the machine's memory in total (``total``), how much of it programs
    can still have without swapping (``available``), and how much voicedm's process
    holds in it (``process``, its resident set). None for what cannot be read."""
    memory: dict[str, int | None] = {"total": None, "available": None, "process": None}
    try:
        lines = _kilobytes(meminfo, ("MemTotal", "MemAvailable"))
        memory["total"], memory["available"] = lines.get("MemTotal"), lines.get("MemAvailable")
    except OSError as e:
        logger.info(f"Cannot read the machine's memory: {e}")
    try:
        memory["process"] = _kilobytes(status, ("VmRSS",)).get("VmRSS")
    except OSError as e:
        logger.info(f"Cannot read voicedm's own memory: {e}")
    return memory
