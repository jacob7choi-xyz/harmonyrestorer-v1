"""Run model v2's two arms on a training VM, one part at a time, until both are finished.

docs/model-v2-compute.md fixes the settings, and its amendment of 2026-12-16 how a run
continues after the VM restarts: every start is a new part, resumed from the newest
checkpoint into the next directory (v2_<arm>_<tag>, then _r1, _r2). This module decides the
next part from the part directories alone, so a VM that restarts mid-epoch continues where its
last checkpoint left off, and it runs dataset/train.py for each part.

A part that ends in any other way than finishing its epochs stops the run: train.py's
divergence exit, a refusal, a crash or a kill by signal. Restarting those would repeat the
failure, so the run is marked stopped and held until the marker is removed. Only a restart of
the VM itself, which ends the part without an exit being recorded, leads to a new part; and
two newest parts in a row that saved no checkpoint also stop the run.

Usage (on the VM, from the repository root, with the environment's own Python):
    .venv/bin/python -m dataset.run_parts --runs-root data/training_runs --tag 2 --epochs 100
"""

from __future__ import annotations

import argparse
import fcntl
import logging
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import torch

from dataset.train import EXIT_DIVERGED

logger = logging.getLogger(__name__)

ARMS = ("synthetic", "mixed")
PAIRS_ROOT = Path("data/pairs_v2_2")
VALIDATION = PAIRS_ROOT / "mixed" / "validation"
RUN_SHA256 = (
    "e180643159cb06f66a56eb20a70ea1e3c8d7cb9de0560d22fc15817b7534ef79"  # pragma: allowlist secret
)
SEED = 20261208
# The CUDA build scripts/vm/torch_cu126_hashed.txt installs over the lock's CPU build
TORCH_BUILD = "2.14.1+cu126"
BATCH_SIZE = 16
LEARNING_RATE = 2e-4

EXIT_DONE = 0
EXIT_STOPPED = 10
EXIT_HELD = 11
EXIT_INTERRUPTED = 12
# Newest parts in a row that saved no checkpoint before the run is treated as looping
_MAX_PARTS_WITHOUT_PROGRESS = 2
_TAG = re.compile(r"[a-z0-9]+")
_EPOCH_FILE = re.compile(r"epoch_(\d{4})\.pt")


class StepKind(StrEnum):
    """What the run does next."""

    START = "start"
    RESUME = "resume"
    DONE = "done"
    STOP = "stop"


@dataclass(frozen=True)
class Step:
    """The next step: which arm, into which new directory, from which checkpoint."""

    kind: StepKind
    arm: str | None = None
    checkpoint_dir: Path | None = None
    resume_from: Path | None = None
    reason: str = ""


def _parts(runs_root: Path, arm: str, tag: str) -> list[tuple[int, Path]]:
    """An arm's part directories with their numbers, the base directory as 0, in order."""
    base = f"v2_{arm}_{tag}"
    pattern = re.compile(re.escape(base) + r"(?:_r([1-9][0-9]*))?")
    found = []
    for path in runs_root.iterdir() if runs_root.is_dir() else ():
        match = pattern.fullmatch(path.name)
        if match and path.is_dir():
            found.append((int(match.group(1) or 0), path))
    return sorted(found)


def _epochs(part: Path) -> list[tuple[int, Path]]:
    """The epoch checkpoints train.py saved in one part, by epoch."""
    found = []
    for path in part.iterdir():
        match = _EPOCH_FILE.fullmatch(path.name)
        if match and path.is_file():
            found.append((int(match.group(1)), path))
    return sorted(found)


def _arm_step(runs_root: Path, arm: str, tag: str, epochs: int) -> Step | None:
    """The arm's next step, or None if the arm has reached its last epoch."""
    base = runs_root / f"v2_{arm}_{tag}"
    parts = _parts(runs_root, arm, tag)
    if not parts:
        return Step(StepKind.START, arm, base)
    saved = [(epochs_saved, number) for number, part in parts for epochs_saved in _epochs(part)]
    newest = max(saved, default=None)
    if newest is not None and newest[0][0] >= epochs:
        return None
    without_progress = 0
    for _number, part in reversed(parts):
        if _epochs(part):
            break
        without_progress += 1
    if without_progress >= _MAX_PARTS_WITHOUT_PROGRESS:
        reason = f"{without_progress} newest parts of {base.name} ended without a new checkpoint"
        return Step(StepKind.STOP, arm, reason=reason)
    next_dir = runs_root / f"{base.name}_r{parts[-1][0] + 1}"
    if newest is None:
        return Step(StepKind.START, arm, next_dir)
    return Step(StepKind.RESUME, arm, next_dir, newest[0][1])


def plan(runs_root: Path, tag: str, epochs: int) -> Step:
    """The run's next step, from the part directories under `runs_root`.

    Args:
        runs_root: The directory that holds every part directory.
        tag: The run's tag, as in v2_<arm>_<tag>: lowercase letters and digits only.
        epochs: The epoch an arm ends at.

    Returns:
        The first unfinished arm's next step, a stop if that arm is looping, or done.

    Raises:
        ValueError: If the tag is not lowercase letters and digits.
    """
    if not _TAG.fullmatch(tag):
        raise ValueError(f"tag {tag!r} must be lowercase letters and digits")
    for arm in ARMS:
        step = _arm_step(runs_root, arm, tag, epochs)
        if step is not None:
            return step
    return Step(StepKind.DONE)


def train_command(step: Step, epochs: int) -> list[str]:
    """The dataset/train.py command for a start or resume step, with the fixed settings.

    Args:
        step: A START or RESUME step.
        epochs: The epoch the arm ends at.

    Returns:
        The command, run with this interpreter from the repository root.
    """
    command = [sys.executable, "-m", "dataset.train"]
    command += ["--pairs", str(PAIRS_ROOT / str(step.arm) / "training")]
    command += ["--val-pairs", str(VALIDATION), "--verify-root", str(PAIRS_ROOT)]
    command += ["--run-sha256", RUN_SHA256, "--epochs", str(epochs)]
    command += ["--batch-size", str(BATCH_SIZE)]
    command += ["--lr-gen", str(LEARNING_RATE), "--lr-disc", str(LEARNING_RATE)]
    command += ["--seed", str(SEED), "--checkpoint-dir", str(step.checkpoint_dir)]
    if step.resume_from is not None:
        command += ["--resume", str(step.resume_from)]
    return command


def launch(command: list[str], log: Path) -> int:
    """Run one part, appending its output to the part's log, and return its exit code.

    The log is appended to under a header for each attempt: a restart after the log was made
    but before train.py made the part's directory leads to another attempt at the same part.
    A negative code means the part was ended by that signal.
    """
    with log.open("a") as handle:
        handle.write(f"=== attempt started {datetime.now(UTC).isoformat()}\n")
        handle.flush()
        return subprocess.run(
            command, stdout=handle, stderr=subprocess.STDOUT, check=False
        ).returncode


def _stop(runs_root: Path, tag: str, reason: str) -> int:
    (runs_root / f"runner_{tag}.stopped").write_text(reason + "\n")
    logger.error("Run %s stopped: %s", tag, reason)
    return EXIT_STOPPED


def run_arms(
    runs_root: Path,
    tag: str,
    epochs: int,
    command: Callable[[Step], list[str]],
    run_part: Callable[[list[str], Path], int],
) -> int:
    """Run parts until both arms are done, a part fails, or the run is held.

    Args:
        runs_root: The directory that holds every part directory and the run's markers.
        tag: The run's tag.
        epochs: The epoch each arm ends at.
        command: Builds a part's command from its step (train_command on the VM).
        run_part: Runs a command with a log file and returns its exit code (launch on the VM).

    Returns:
        EXIT_DONE when both arms are done, EXIT_STOPPED when a part failed or the run is
        looping, EXIT_HELD when a marker from an earlier stop or finish is present (so that
        starting the VM to look at it runs nothing) or another runner holds the run's lock,
        EXIT_INTERRUPTED when a part was ended by SIGTERM as the VM shuts down.
    """
    runs_root.mkdir(parents=True, exist_ok=True)
    for marker in (f"runner_{tag}.stopped", f"runner_{tag}.done"):
        if (runs_root / marker).exists():
            logger.warning("Run %s is held by %s; nothing was started", tag, marker)
            return EXIT_HELD
    with (runs_root / f"runner_{tag}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.warning("Run %s is locked by another runner; nothing was started", tag)
            return EXIT_HELD
        return _run_locked(runs_root, tag, epochs, command, run_part)


def _run_locked(
    runs_root: Path,
    tag: str,
    epochs: int,
    command: Callable[[Step], list[str]],
    run_part: Callable[[list[str], Path], int],
) -> int:
    """run_arms' loop, once the run's lock is held."""
    while True:
        step = plan(runs_root, tag, epochs)
        if step.kind is StepKind.DONE:
            (runs_root / f"runner_{tag}.done").write_text("both arms finished\n")
            logger.info("Run %s done", tag)
            return EXIT_DONE
        if step.kind is StepKind.STOP:
            return _stop(runs_root, tag, step.reason)
        if step.checkpoint_dir is None:
            raise RuntimeError(f"a {step.kind} step names no checkpoint directory")
        (runs_root / f"runner_{tag}.heartbeat").write_text(f"{step.checkpoint_dir.name}\n")
        logger.info(
            "Starting %s (%s, from %s)", step.checkpoint_dir.name, step.kind, step.resume_from
        )
        code = run_part(command(step), runs_root / f"{step.checkpoint_dir.name}.log")
        if code == -signal.SIGTERM:
            # The VM is shutting down; the next boot resumes, so nothing is marked
            logger.warning("%s ended by SIGTERM; not marked", step.checkpoint_dir.name)
            return EXIT_INTERRUPTED
        if code == EXIT_DIVERGED:
            return _stop(runs_root, tag, f"{step.checkpoint_dir.name} diverged (exit {code})")
        if code != 0:
            return _stop(runs_root, tag, f"{step.checkpoint_dir.name}: train.py exited {code}")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns EXIT_DONE, EXIT_STOPPED or EXIT_HELD."""
    parser = argparse.ArgumentParser(description="Run model v2's arms part by part.")
    parser.add_argument("--runs-root", type=Path, default=Path("data/training_runs"))
    parser.add_argument("--tag", required=True, help="Run tag: v2_<arm>_<tag> (for example 2)")
    parser.add_argument("--epochs", type=int, required=True, help="Epoch each arm ends at")
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help=f"Run without CUDA and torch {TORCH_BUILD}, for checks off the training VM",
    )
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if not _TAG.fullmatch(args.tag):
        parser.error("--tag must be lowercase letters and digits")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    if not args.allow_cpu and not (torch.cuda.is_available() and torch.__version__ == TORCH_BUILD):
        args.runs_root.mkdir(parents=True, exist_ok=True)
        found = f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
        return _stop(args.runs_root, args.tag, f"needs CUDA with torch {TORCH_BUILD}; {found}")
    return run_arms(
        args.runs_root, args.tag, args.epochs, lambda s: train_command(s, args.epochs), launch
    )


if __name__ == "__main__":
    sys.exit(main())
