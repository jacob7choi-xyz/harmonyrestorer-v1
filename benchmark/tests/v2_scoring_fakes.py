"""Fake engines, recordings and loaders for the model v2 scoring tests and the LSD band tests.

Each engine returns its input times a fixed gain, so every system's output is known and a run on
the same inputs gives the same values. The recordings are short synthetic tones written as
canonical float64 files, two per stratum, each with its own performer cluster.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmark.measurements import v2_fresh_scoring_run as run
from benchmark.measurements.v2_fresh_scoring_inputs import (
    MIXED,
    SYNTHETIC,
    V1,
    Checkpoint,
    FreshRecording,
    NamedSystem,
)
from benchmark.protocol import Protocol
from benchmark.runner import CanonicalFile

RATE = 16000
GAINS = {V1: 1.0, SYNTHETIC: 0.9, MIXED: 0.8}


class GainEngine:
    """An engine that returns its input times `gain`."""

    def __init__(self, gain: float) -> None:
        self.gain = gain

    def denoise(self, input_path: Path) -> Path:
        samples, rate = sf.read(str(input_path), dtype="float64")
        output = input_path.with_name(f"out-{self.gain}.wav")
        sf.write(str(output), samples * self.gain, rate, subtype="FLOAT")
        return output


class FailingEngine:
    """An engine whose call fails."""

    def denoise(self, input_path: Path) -> Path:
        raise RuntimeError("engine fault")


def gain_factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    """Each checkpoint's system as a `GainEngine` with its gain from `GAINS`."""
    return NamedSystem(checkpoint.system, GainEngine(GAINS[checkpoint.system]))


def failing_factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    """`gain_factory`, except that the `mixed` checkpoint's engine fails."""
    if checkpoint.system == MIXED:
        return NamedSystem(checkpoint.system, FailingEngine())
    return gain_factory(checkpoint, output_dir)


def forbidden_factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    """A factory for a dry run, which must build no system."""
    raise AssertionError("a dry run builds no system")


def fake_recording(root: Path, stratum: str, index: int) -> FreshRecording:
    """A short recording with a few eligible frames."""
    t = np.arange(RATE * 12) / RATE
    level = 0.05 + 0.1 * index + 0.2 * (np.floor(t / 3) % 3)
    noise = 0.01 * np.random.default_rng(index).normal(size=t.size)
    data = (level * np.sin(2 * np.pi * (200 + 40 * index) * t) + noise).astype("<f8").tobytes()
    path = root / f"{stratum}-{index}.f64"
    path.write_bytes(data)
    canonical = CanonicalFile(path, hashlib.sha256(data).hexdigest(), t.size, "b" * 64, "c" * 64)
    return FreshRecording(stratum, f"{stratum}-{index}", f"{stratum}-performer-{index}", canonical)


def fake_loader(protocol: Protocol, root: Path) -> Callable[[Path], run.ScoringInputs]:
    """A loader of two recordings per stratum and a two-disc noise bank."""
    root.mkdir(parents=True, exist_ok=True)
    recordings = tuple(
        fake_recording(root, stratum, index)
        for stratum in ("solo_piano", "chamber")
        for index in (0, 1)
    )
    rng = np.random.default_rng(9)
    noise = [[rng.normal(size=RATE) * 0.1], [rng.normal(size=RATE) * 0.3]]

    def load(aalto_dir: Path) -> run.ScoringInputs:
        return run.ScoringInputs(
            protocol, recordings, noise, run.measured_frames(recordings, protocol)
        )

    return load
