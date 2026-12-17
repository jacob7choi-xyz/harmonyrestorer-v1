"""Tell whether a model v2 run on the training VM has made no progress for too long.

Progress is the newest of: an epoch checkpoint in one of the run's parts, the runner's
heartbeat (written when a part starts), its done or stopped marker, and the VM's boot. A VM
that boots and is never given a run therefore counts as stalled too, once the limit passes.
Standard library only, so it runs with the system Python even if the training environment
is broken.

Usage:
    python3 scripts/vm/watchdog.py RUNS_ROOT TAG LIMIT_SECONDS
Exits 3 when the run is stalled, 0 when it is not.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

EXIT_STALLED = 3
_EPOCH_FILE = re.compile(r"epoch_\d{4}\.pt")


def boot_time() -> float:
    """The VM's boot time in seconds since the epoch, from /proc/stat's btime line."""
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("btime "):
            return float(line.split()[1])
    raise RuntimeError("/proc/stat has no btime line")


def last_progress(runs_root: Path, tag: str, booted: float) -> float:
    """The time of the run's newest sign of progress, at least the boot time.

    Args:
        runs_root: The directory that holds the run's parts and markers.
        tag: The run's tag, as in v2_<arm>_<tag>.
        booted: The VM's boot time.

    Returns:
        Seconds since the epoch.
    """
    part = re.compile(rf"v2_(synthetic|mixed)_{re.escape(tag)}(_r[1-9][0-9]*)?")
    times = [booted]
    for marker in ("heartbeat", "done", "stopped"):
        path = runs_root / f"runner_{tag}.{marker}"
        if path.is_file():
            times.append(path.stat().st_mtime)
    for directory in runs_root.iterdir() if runs_root.is_dir() else ():
        if directory.is_dir() and part.fullmatch(directory.name):
            times.extend(
                p.stat().st_mtime for p in directory.iterdir() if _EPOCH_FILE.fullmatch(p.name)
            )
    return max(times)


def main(argv: list[str]) -> int:
    """Print the seconds since the last progress; return EXIT_STALLED past the limit."""
    runs_root, tag, limit = Path(argv[0]), argv[1], float(argv[2])
    idle = time.time() - last_progress(runs_root, tag, boot_time())
    print(f"{idle:.0f} s since the last progress of run {tag} (limit {limit:.0f} s)")
    return EXIT_STALLED if idle > limit else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
