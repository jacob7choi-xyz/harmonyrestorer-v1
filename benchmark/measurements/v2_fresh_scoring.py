"""Model v2 scoring: v1 and the two selected checkpoints on the fresh partition, under Aalto noise.

The rule is fixed in `docs/model-v2-evaluation.md`. Each fresh recording is cut into the
benchmark's frames, and up to `FRAMES_PER_RECORDING` eligible frames are taken at evenly spaced
positions, as in Phase 0. Each frame is brought to training level as the systems stage sets it,
and one noise excerpt from the 987 Aalto discs that no measurement has read is drawn for it from
a generator seeded with `MEASUREMENT_SEED` and the frame's identity, then added at every SNR in
`SNR_GRID_DB`. Every system restores the same written mixture, and the mixture and each output
are scored against the clean frame with the benchmark's `score_output`.

A system failure, or an output that conditioning refuses, stops the measurement: the rule's
per-recording differences compare every system on the same frames, and a frame left out for one
system only would break that.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from benchmark.frame_scoring import FrameScore, degrade_with_reference, score_output
from benchmark.measurements.real_noise_gap import (
    CROSSFADE_S,
    SNR_GRID_DB,
    Pieces,
    canonical_frame_indices,
    noise_excerpt,
    scale_to_snr,
)
from benchmark.measurements.real_noise_split import DiscSplit
from benchmark.measurements.v2_fresh_scoring_inputs import FreshRecording
from benchmark.protocol import Protocol
from benchmark.systems_stage import (
    FrameIdentity,
    System,
    SystemOutput,
    call_system,
    write_frame_input,
)

__all__ = [
    "MEASUREMENT_SEED",
    "PRIMARY_NOISE",
    "FrameEntry",
    "RecordingResult",
    "ScoringError",
    "ScoringRun",
    "frame_generator",
    "frame_values",
    "measure_recording",
    "primary_discs",
    "score_mixture",
]

logger = logging.getLogger(__name__)

MEASUREMENT_SEED = 20261209
PRIMARY_NOISE = "aalto_held_out"
# Each noise has its own code in the seed, so that a later noise draws a separate stream.
_NOISE_CODES = {PRIMARY_NOISE: 0}
IMPROVEMENT = "si_snr_improvement_db"
LSD = "lsd_output"
_SI_SNR = "si_snr"
_LOG_SPECTRAL_DISTANCE = "log_spectral_distance"
_INPUT_NAME = "input.wav"
_MARKER_NAME = "marker.json"

SystemValues = dict[str, dict[str, float]]


class ScoringError(RuntimeError):
    """Raised when the measurement cannot run as the rule fixes it; nothing is written."""


def primary_discs(split: DiscSplit) -> frozenset[str]:
    """The discs of the primary noise: every validation and training disc of the split.

    Raises:
        ScoringError: If any of them is also an evaluation disc.
    """
    discs = frozenset(split.validation) | frozenset(split.training)
    if discs & frozenset(split.evaluation):
        raise ScoringError("an evaluation disc is also a validation or training disc")
    return discs


def frame_generator(canonical_sha256: str, index: int, noise: str) -> np.random.Generator:
    """One generator per frame and noise, as Phase 0 seeds its draws, with this rule's seed.

    The excerpt is drawn once and only its scale changes across SNRs.
    """
    words = [int(canonical_sha256[i : i + 8], 16) for i in range(0, 64, 8)]
    entropy = [MEASUREMENT_SEED, *words, index, _NOISE_CODES[noise]]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


@dataclass(frozen=True)
class ScoringRun:
    """What every frame needs: the protocol, the systems in order, the noise and a scratch folder."""

    protocol: Protocol
    systems: tuple[System, ...]
    noise: list[Pieces]
    scratch: Path


@dataclass(frozen=True)
class FrameEntry:
    """One frame at one SNR: each system's SI-SNR improvement and output LSD."""

    frame: int
    snr_db: float
    values: SystemValues


@dataclass(frozen=True)
class RecordingResult:
    """A recording's entries, and each system's means over its frames and SNRs."""

    recording: FreshRecording
    entries: tuple[FrameEntry, ...]
    means: SystemValues


def _value(score: object, metric: str, what: str) -> float:
    """A metric's value from a `FrameScore`.

    Raises:
        ScoringError: If conditioning refused the pair.
    """
    if not isinstance(score, FrameScore):
        raise ScoringError(f"conditioning refused {what}: {score}")
    return float(score.results[metric].value)


def _restored(
    run: ScoringRun, system: System, identity: FrameIdentity, path: Path
) -> npt.NDArray[np.float64]:
    """One system's output for the written mixture.

    Raises:
        ScoringError: If the system fails on it.
    """
    rate = run.protocol.canonicalisation.resample.target_sample_rate
    marker = run.scratch / _MARKER_NAME
    result = call_system(system, path, identity=identity, marker_path=marker, sample_rate=rate)
    if not isinstance(result, SystemOutput):
        raise ScoringError(f"{system.name} failed on {identity}: {result.reason}")
    return result.samples


def score_mixture(
    run: ScoringRun,
    identity: FrameIdentity,
    reference: npt.NDArray[np.float64],
    mixture: npt.NDArray[np.float64],
) -> SystemValues:
    """Every system's SI-SNR improvement and output LSD on one mixture, written once.

    Raises:
        ScoringError: If a system fails, or conditioning refuses the mixture or an output.
    """
    rate = run.protocol.canonicalisation.resample.target_sample_rate
    path = run.scratch / _INPUT_NAME
    write_frame_input(mixture.astype(np.float32), path, rate)
    before = _value(score_output(reference, mixture, run.protocol), _SI_SNR, "the mixture")
    values: SystemValues = {}
    for system in run.systems:
        after = score_output(reference, _restored(run, system, identity, path), run.protocol)
        values[system.name] = {
            IMPROVEMENT: _value(after, _SI_SNR, system.name) - before,
            LSD: _value(after, _LOG_SPECTRAL_DISTANCE, system.name),
        }
    return values


def frame_values(
    run: ScoringRun, identity: FrameIdentity, reference: npt.NDArray[np.float64]
) -> list[FrameEntry]:
    """One frame's entries, one per SNR, all from one excerpt of one randomly drawn disc."""
    rng = frame_generator(identity.canonical_sha256, identity.frame_index, PRIMARY_NOISE)
    crossfade = int(CROSSFADE_S * run.protocol.canonicalisation.resample.target_sample_rate)
    disc = run.noise[int(rng.integers(len(run.noise)))]
    noise = noise_excerpt(disc, reference.size, crossfade, rng)
    return [
        FrameEntry(
            frame=identity.frame_index,
            snr_db=snr,
            values=score_mixture(
                run, identity, reference, reference + scale_to_snr(reference, noise, snr)
            ),
        )
        for snr in SNR_GRID_DB
    ]


def _means(entries: Sequence[FrameEntry], systems: Sequence[str]) -> SystemValues:
    """Each system's mean of each value over the entries."""
    return {
        name: {
            key: float(np.mean([entry.values[name][key] for entry in entries]))
            for key in (IMPROVEMENT, LSD)
        }
        for name in systems
    }


def measure_recording(run: ScoringRun, recording: FreshRecording) -> RecordingResult:
    """Every measured frame of one recording at every SNR, and each system's means.

    Raises:
        ScoringError: If the recording has no eligible frame, or a frame cannot be scored.
    """
    waveform, framed, indices = canonical_frame_indices(recording.canonical, run.protocol)
    if not indices:
        raise ScoringError(f"{recording.identifier} has no eligible frame")
    peak = float(np.max(np.abs(waveform.samples)))
    entries: list[FrameEntry] = []
    for index in indices:
        _, reference = degrade_with_reference(
            framed.frames[index], peak, recording.canonical.sha256, index, run.protocol
        )
        identity = FrameIdentity(recording.canonical.sha256, index)
        entries.extend(frame_values(run, identity, reference))
    logger.info("Scored %s on %d frames", recording.identifier, len(indices))
    names = [system.name for system in run.systems]
    return RecordingResult(recording, tuple(entries), _means(entries, names))
