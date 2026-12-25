r"""Run the model v2 scoring on the fresh partition and write its results, or nothing.

The inputs are checked before any engine is built: the fresh manifest and every canonical file
by digest, each checkpoint by digest and generator keys, and the noise discs by the frozen
split. `--dry-run` stops there and reports what a run would score. A run scores every
recording with v1 and the two selected model v2 checkpoints, applies the rule of
`docs/model-v2-evaluation.md`, and writes `scores.json` into a new directory under
`data/v2_fresh_scoring/`, named by its UTC start. Restored audio stays in a temporary
directory that is removed when the run ends. A refused input, a system failure or a refused
output stops the run before anything is written.

Usage, from the repository root:

    PYTHONPATH=backend uv run --frozen python -m benchmark.measurements.v2_fresh_scoring_run \\
        --dry-run
    PYTHONPATH=backend uv run --frozen python -m benchmark.measurements.v2_fresh_scoring_run
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from app.services.opgan_denoiser import CheckpointMismatchError

from benchmark.atomic_write import write_directory_atomically
from benchmark.golden_fixture import platform_token
from benchmark.measurements.real_noise_gap import (
    FRAMES_PER_RECORDING,
    SNR_GRID_DB,
    GapError,
    Pieces,
    canonical_frame_indices,
    disc_pieces,
)
from benchmark.measurements.real_noise_split import (
    PINNED_SPLIT_SHA256,
    NoiseSplitError,
    load_split,
)
from benchmark.measurements.v2_fresh_scoring import (
    MEASUREMENT_SEED,
    PRIMARY_NOISE,
    RecordingResult,
    ScoringError,
    ScoringRun,
    measure_recording,
    primary_discs,
)
from benchmark.measurements.v2_fresh_scoring_inputs import (
    CHECKPOINTS,
    FRESH_MANIFEST_SHA256,
    MIXED,
    SYNTHETIC,
    FreshRecording,
    ScoringInputError,
    SystemFactory,
    build_systems,
    check_generator_keys,
    load_fresh_recordings,
    opgan_system,
)
from benchmark.measurements.v2_fresh_scoring_rule import (
    BOOTSTRAP_SEED,
    CONFIDENCE,
    ITERATIONS,
    MARGIN_DB,
    MIN_CLUSTERS,
    STRATA,
    Comparison,
    RuleError,
    arm_is_better,
    compare,
    recording_pairs,
)
from benchmark.measurements.v2_fresh_walk_spec import REPO_ROOT, SPEC_SHA256
from benchmark.protocol import Protocol, load_protocol
from benchmark.runner import CanonicalFileError

__all__ = [
    "RESULTS_NAME",
    "SCORING_RUNS_ROOT",
    "ScoringInputs",
    "compare_arms",
    "dry_run_report",
    "load_inputs",
    "main",
    "measured_frames",
    "results_document",
]

logger = logging.getLogger(__name__)

SCORING_RUNS_ROOT = REPO_ROOT / "data" / "v2_fresh_scoring"
DEFAULT_AALTO_DIR = REPO_ROOT / "data" / "noise_aalto_gramophone"
RESULTS_NAME = "scores.json"
ARMS = (SYNTHETIC, MIXED)
EXIT_OK = 0
EXIT_REFUSED = 1
_REFUSALS = (
    CanonicalFileError,
    CheckpointMismatchError,
    GapError,
    NoiseSplitError,
    OSError,
    RuleError,
    ScoringError,
    ScoringInputError,
    json.JSONDecodeError,
)


@dataclass(frozen=True)
class ScoringInputs:
    """The checked inputs: the protocol, the recordings, the noise, and each measured frame count."""

    protocol: Protocol
    recordings: tuple[FreshRecording, ...]
    noise: list[Pieces]
    frames: dict[str, int]


def measured_frames(recordings: Sequence[FreshRecording], protocol: Protocol) -> dict[str, int]:
    """Each recording's measured frame count, from its canonical file read and checked."""
    return {
        r.identifier: len(canonical_frame_indices(r.canonical, protocol)[2]) for r in recordings
    }


def load_inputs(aalto_dir: Path) -> ScoringInputs:
    """Every input, checked: the fresh recordings, the checkpoints and the 987 discs' noise.

    Raises:
        ScoringInputError, CanonicalFileError, CheckpointMismatchError, GapError, NoiseSplitError:
            If an input is not the one the measurement is bound to.
    """
    protocol = load_protocol()
    recordings = load_fresh_recordings()
    for checkpoint in CHECKPOINTS:
        check_generator_keys(checkpoint)
    rate = protocol.canonicalisation.resample.target_sample_rate
    noise = disc_pieces(aalto_dir, rate, primary_discs(load_split()))
    logger.info("Loaded %d noise discs and %d recordings", len(noise), len(recordings))
    return ScoringInputs(protocol, recordings, noise, measured_frames(recordings, protocol))


def dry_run_report(inputs: ScoringInputs) -> dict[str, Any]:
    """What a run would score: recordings and clusters per stratum, frames and engine calls."""
    frames = sum(inputs.frames.values())
    clusters = {(r.stratum, r.cluster) for r in inputs.recordings}
    return {
        "recordings": dict(Counter(r.stratum for r in inputs.recordings)),
        "clusters": dict(Counter(stratum for stratum, _ in clusters)),
        "frames": frames,
        "engine_calls": frames * len(SNR_GRID_DB) * len(CHECKPOINTS),
        "noise_discs": len(inputs.noise),
        "noise_pieces": sum(len(disc) for disc in inputs.noise),
    }


def compare_arms(results: Sequence[RecordingResult]) -> dict[str, dict[str, Comparison]]:
    """Each arm against v1 in each stratum, the recordings in manifest order."""
    return {
        arm: {
            stratum: compare(
                recording_pairs([r for r in results if r.recording.stratum == stratum], arm)
            )
            for stratum in STRATA
        }
        for arm in ARMS
    }


def _comparison_json(comparison: Comparison) -> dict[str, Any]:
    """One comparison as the results file records it."""
    return {
        "recordings": comparison.recordings,
        "clusters": comparison.clusters,
        "si_snr_improvement_difference_db": {
            "mean": comparison.improvement_mean,
            "interval": [comparison.improvement_interval.low, comparison.improvement_interval.high],
        },
        "lsd_difference": {
            "mean": comparison.lsd_mean,
            "interval": [comparison.lsd_interval.low, comparison.lsd_interval.high],
        },
        "verdict": comparison.verdict.value,
    }


def _recording_json(result: RecordingResult) -> dict[str, Any]:
    """One recording's identity, means and entries as the results file records them."""
    recording = result.recording
    return {
        "identifier": recording.identifier,
        "stratum": recording.stratum,
        "cluster": recording.cluster,
        "canonical_sha256": recording.canonical.sha256,
        "frames": len({entry.frame for entry in result.entries}),
        "means": result.means,
        "entries": [
            {"frame": e.frame, "snr_db": e.snr_db, "values": e.values} for e in result.entries
        ],
    }


def _inputs_json(inputs: ScoringInputs) -> dict[str, Any]:
    """The digests that bind the run's inputs."""
    return {
        "fresh_manifest_sha256": FRESH_MANIFEST_SHA256,
        "spec_sha256": SPEC_SHA256,
        "protocol_sha256": inputs.protocol.source_sha256,
        "disc_split_sha256": PINNED_SPLIT_SHA256,
        "checkpoints": {
            c.system: {"path": str(c.path.relative_to(REPO_ROOT)), "sha256": c.sha256}
            for c in CHECKPOINTS
        },
    }


def results_document(
    inputs: ScoringInputs,
    results: Sequence[RecordingResult],
    comparisons: Mapping[str, Mapping[str, Comparison]],
) -> bytes:
    """The results file: the rule's values, the inputs, the environment, scores and verdicts."""
    document = {
        "rule": "docs/model-v2-evaluation.md",
        "measurement_seed": MEASUREMENT_SEED,
        "bootstrap": {"seed": BOOTSTRAP_SEED, "iterations": ITERATIONS, "confidence": CONFIDENCE},
        "margin_db": MARGIN_DB,
        "min_clusters": MIN_CLUSTERS,
        "snr_grid_db": list(SNR_GRID_DB),
        "frames_per_recording": FRAMES_PER_RECORDING,
        "noise": {"name": PRIMARY_NOISE, "discs": len(inputs.noise)},
        "inputs": _inputs_json(inputs),
        "environment": {
            "platform": platform_token(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "mps_available": torch.backends.mps.is_available(),
        },
        "recordings": [_recording_json(result) for result in results],
        "comparisons": {
            arm: {
                "strata": {s: _comparison_json(c) for s, c in by_stratum.items()},
                "better_than_v1": arm_is_better(by_stratum),
            }
            for arm, by_stratum in comparisons.items()
        },
    }
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()


def _score(inputs: ScoringInputs, factory: SystemFactory) -> bytes:
    """Score every recording with every system, apply the rule, and return the results file."""
    with tempfile.TemporaryDirectory(prefix="v2-fresh-scoring-") as scratch:
        systems = build_systems(CHECKPOINTS, Path(scratch), factory)
        scoring = ScoringRun(inputs.protocol, systems, inputs.noise, Path(scratch))
        results = [measure_recording(scoring, r) for r in inputs.recordings]
    return results_document(inputs, results, compare_arms(results))


def main(
    argv: Sequence[str] | None = None,
    *,
    load: Callable[[Path], ScoringInputs] = load_inputs,
    factory: SystemFactory = opgan_system,
    runs_root: Path = SCORING_RUNS_ROOT,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    """Run the scoring, or with --dry-run report what it would score, and return the exit code."""
    parser = argparse.ArgumentParser(description="Score v1 and model v2 on the fresh partition.")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and report")
    parser.add_argument("--aalto-dir", type=Path, default=DEFAULT_AALTO_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = runs_root / now().strftime("%Y%m%dT%H%M%SZ")
    if out_dir.exists():
        logger.error("Run directory %s exists; runs are never overwritten", out_dir)
        return EXIT_REFUSED
    try:
        inputs = load(args.aalto_dir)
        if args.dry_run:
            print(json.dumps(dry_run_report(inputs), indent=2, sort_keys=True))
            return EXIT_OK
        raw = _score(inputs, factory)
    except _REFUSALS as error:
        logger.error("Scoring refused: %s: %s", type(error).__name__, error)
        return EXIT_REFUSED
    write_directory_atomically(out_dir, {RESULTS_NAME: raw})
    print(f"v2_fresh_scoring_run: wrote {out_dir / RESULTS_NAME}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
