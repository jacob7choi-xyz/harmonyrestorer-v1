r"""Run the model v2 LSD band analysis on the fresh partition and write its results, or nothing.

`docs/model-v2-lsd-bands.md` fixes the analysis. The inputs are the scoring's, checked as the
scoring checks them, and the scoring's `scores.json`, checked by digest and against those
inputs. `--dry-run` stops there and reports what a run would compute. A run rebuilds every
mixture with the scoring's seeds, has every system restore it again, and checks each frame's
SI-SNR improvement and output LSD against `scores.json` at full float precision as soon as they
are computed; a single difference stops the run. It then computes the band statistics, checks
each stratum's LSD difference and interval against the scoring's, and writes `bands.json` into a
new directory under `data/v2_lsd_bands/`, named by its UTC start. Restored audio stays in a
temporary directory that is removed when the run ends. A refused input, a system failure, a
refused output or any difference from the scoring stops the run before anything is written.

Usage, from the repository root:

    PYTHONPATH=backend uv run --frozen python -m benchmark.measurements.v2_lsd_bands_run \\
        --dry-run
    PYTHONPATH=backend uv run --frozen python -m benchmark.measurements.v2_lsd_bands_run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from app.services.opgan_denoiser import CheckpointMismatchError

from benchmark.atomic_write import write_directory_atomically
from benchmark.conditioning import ConditionedPair, condition_pair
from benchmark.frame_scoring import FrameScore, degrade_with_reference, score_output
from benchmark.golden_fixture import platform_token
from benchmark.measurements.real_noise_gap import (
    CROSSFADE_S,
    SNR_GRID_DB,
    GapError,
    canonical_frame_indices,
    noise_excerpt,
    scale_to_snr,
)
from benchmark.measurements.real_noise_split import NoiseSplitError
from benchmark.measurements.v2_fresh_scoring import (
    IMPROVEMENT,
    MEASUREMENT_SEED,
    PRIMARY_NOISE,
    ScoringError,
    ScoringRun,
    frame_generator,
)
from benchmark.measurements.v2_fresh_scoring import LSD as LSD_OUTPUT
from benchmark.measurements.v2_fresh_scoring_inputs import (
    CHECKPOINTS,
    FRESH_MANIFEST_SHA256,
    MIXED,
    SYNTHETIC,
    V1,
    FreshRecording,
    ScoringInputError,
    SystemFactory,
    build_systems,
    opgan_system,
)
from benchmark.measurements.v2_fresh_scoring_rule import STRATA
from benchmark.measurements.v2_fresh_scoring_run import (
    DEFAULT_AALTO_DIR,
    ScoringInputs,
    load_inputs,
)
from benchmark.measurements.v2_fresh_walk_spec import REPO_ROOT
from benchmark.measurements.v2_lsd_bands import (
    BANDS,
    LSD,
    MIXTURE,
    BandError,
    Difference,
    FrameBands,
    RecordingBands,
    Statistics,
    arm_differences,
    check_bands,
    pair_statistics,
    recording_bands,
    source_means,
)
from benchmark.metrics import MetricInputError
from benchmark.protocol import Protocol
from benchmark.runner import CanonicalFileError
from benchmark.systems_stage import (
    FrameIdentity,
    System,
    SystemOutput,
    call_system,
    write_frame_input,
)

__all__ = [
    "BANDS_RUNS_ROOT",
    "LABEL",
    "RESULTS_NAME",
    "SCORES_PATH",
    "SCORES_SHA256",
    "ConsistencyError",
    "StoredScores",
    "check_scores_match",
    "load_scores",
    "main",
    "measure_recording_bands",
    "stratum_results",
]

logger = logging.getLogger(__name__)

SCORES_PATH = REPO_ROOT / "data" / "v2_fresh_scoring" / "20261225T011255Z" / "scores.json"
SCORES_SHA256 = (
    "70f772de856fba0659139ebaf2fdde55ed8b116d9a20ef52f64bb2791600ff01"  # pragma: allowlist secret
)
BANDS_RUNS_ROOT = REPO_ROOT / "data" / "v2_lsd_bands"
RESULTS_NAME = "bands.json"
LABEL = "post-hoc, descriptive; fixed in docs/model-v2-lsd-bands.md before it ran"
ARMS = (SYNTHETIC, MIXED)
EXIT_OK = 0
EXIT_REFUSED = 1
_SI_SNR = "si_snr"
_LOG_SPECTRAL_DISTANCE = "log_spectral_distance"
_INPUT_NAME = "input.wav"
_MARKER_NAME = "marker.json"


class ConsistencyError(RuntimeError):
    """Raised when the run does not reproduce the scoring; nothing is written."""


_REFUSALS = (
    BandError,
    CanonicalFileError,
    CheckpointMismatchError,
    ConsistencyError,
    GapError,
    MetricInputError,
    NoiseSplitError,
    OSError,
    ScoringError,
    ScoringInputError,
    json.JSONDecodeError,
)


StoredKey = tuple[str, int, float]


@dataclass(frozen=True)
class StoredScores:
    """The scoring's results, by frame and SNR, by recording, and by arm and stratum."""

    entries: Mapping[StoredKey, Mapping[str, Mapping[str, float]]]
    recordings: Mapping[str, Mapping[str, Any]]
    comparisons: Mapping[str, Mapping[str, Any]]
    inputs: Mapping[str, Any]


def _refuse(message: str) -> ConsistencyError:
    """Log a difference from the scoring and return the error that stops the run."""
    logger.error("%s", message)
    return ConsistencyError(message)


def load_scores(path: Path, expected_sha256: str) -> StoredScores:
    """The scoring's results file, checked by digest before it is parsed.

    Raises:
        ConsistencyError: If the file's digest is not the pinned one, or it is not a scoring
            results file.
    """
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise _refuse(f"{path} does not have the pinned digest")
    document = json.loads(raw)
    try:
        recordings = {r["identifier"]: r for r in document["recordings"]}
        if len(recordings) != len(document["recordings"]):
            raise _refuse(f"{path} names a recording twice")
        entries = {
            (identifier, e["frame"], e["snr_db"]): e["values"]
            for identifier, r in recordings.items()
            for e in r["entries"]
        }
        return StoredScores(entries, recordings, document["comparisons"], document["inputs"])
    except (KeyError, TypeError) as error:
        raise _refuse(f"{path} is not a scoring results file: {error!r}") from error


def check_scores_match(stored: StoredScores, inputs: ScoringInputs) -> None:
    """Check that the scoring ran on these inputs and measured the same frames.

    Raises:
        ConsistencyError: If a digest, a recording or a frame count differs.
    """
    bound = {
        "fresh_manifest_sha256": FRESH_MANIFEST_SHA256,
        "protocol_sha256": inputs.protocol.source_sha256,
        "checkpoints": {c.system: c.sha256 for c in CHECKPOINTS},
    }
    found = {
        "fresh_manifest_sha256": stored.inputs.get("fresh_manifest_sha256"),
        "protocol_sha256": stored.inputs.get("protocol_sha256"),
        "checkpoints": {
            k: v.get("sha256") for k, v in stored.inputs.get("checkpoints", {}).items()
        },
    }
    if found != bound:
        raise _refuse(f"the scores were made on other inputs: {found} is not {bound}")
    expected = {r.identifier: inputs.frames[r.identifier] for r in inputs.recordings}
    measured = {identifier: r["frames"] for identifier, r in stored.recordings.items()}
    digests = {r.identifier: r.canonical.sha256 for r in inputs.recordings}
    if {i: r["canonical_sha256"] for i, r in stored.recordings.items()} != digests:
        raise _refuse("the scores do not hold the same recordings and canonical digests")
    if measured != expected:
        raise _refuse("the scores do not hold the same recordings and frame counts")
    if len(stored.entries) != sum(expected.values()) * len(SNR_GRID_DB):
        raise _refuse("the scores do not hold one entry per frame and SNR")
    for arm in ARMS:
        for stratum in STRATA:
            saved = stored.comparisons.get(arm, {}).get("strata", {}).get(stratum, {})
            difference = saved.get("lsd_difference", {})
            if set(difference) != {"mean", "interval"} or len(difference["interval"]) != 2:
                raise _refuse(f"the scores have no LSD difference for {arm} in {stratum}")


def _expect(stored: float, value: float, where: str) -> None:
    """Stop the run unless a recomputed value is the scoring's, bit for bit."""
    if value != stored:
        raise _refuse(f"{where}: {value!r} is not the scoring's {stored!r}")


def _statistics(
    reference: npt.NDArray[np.float64],
    estimate: npt.NDArray[np.float64],
    protocol: Protocol,
    what: str,
) -> tuple[FrameScore, Statistics]:
    """The scoring's score of one estimate, and its band statistics on the same conditioned pair.

    Raises:
        ConsistencyError: If conditioning refuses the pair, or the full-band LSD differs.
    """
    score = score_output(reference, estimate, protocol)
    conditioned = condition_pair(reference, estimate, protocol.conditioning)
    if not isinstance(score, FrameScore) or not isinstance(conditioned, ConditionedPair):
        raise _refuse(f"conditioning refused {what}")
    values = pair_statistics(
        conditioned.reference, conditioned.estimate, protocol.metrics.log_spectral_distance
    )
    _expect(float(score.results[_LOG_SPECTRAL_DISTANCE].value), values[LSD], f"{what} LSD")
    return score, values


def _restored(
    run: ScoringRun, system: System, identity: FrameIdentity, path: Path
) -> npt.NDArray[np.float64]:
    """One system's output for the written mixture, called as the scoring calls it.

    Raises:
        ConsistencyError: If the system fails on it.
    """
    rate = run.protocol.canonicalisation.resample.target_sample_rate
    marker = run.scratch / _MARKER_NAME
    result = call_system(system, path, identity=identity, marker_path=marker, sample_rate=rate)
    if not isinstance(result, SystemOutput):
        raise _refuse(f"{system.name} failed on {identity}: {result.reason}")
    return result.samples


def _mixture_bands(
    run: ScoringRun,
    identity: FrameIdentity,
    reference: npt.NDArray[np.float64],
    mixture: npt.NDArray[np.float64],
    saved: Mapping[str, Mapping[str, float]],
    where: str,
) -> dict[str, Statistics]:
    """Every source's statistics on one mixture, each system checked against its saved values.

    Raises:
        ConsistencyError: If a system fails, or any value differs from the scoring's.
    """
    path = run.scratch / _INPUT_NAME
    rate = run.protocol.canonicalisation.resample.target_sample_rate
    write_frame_input(mixture.astype(np.float32), path, rate)
    before, mixture_values = _statistics(reference, mixture, run.protocol, "the mixture")
    values = {MIXTURE: mixture_values}
    for system in run.systems:
        output = _restored(run, system, identity, path)
        after, values[system.name] = _statistics(reference, output, run.protocol, system.name)
        improvement = float(after.results[_SI_SNR].value) - float(before.results[_SI_SNR].value)
        lsd = float(after.results[_LOG_SPECTRAL_DISTANCE].value)
        _expect(saved[system.name][IMPROVEMENT], improvement, f"{system.name} at {where} SI-SNRi")
        _expect(saved[system.name][LSD_OUTPUT], lsd, f"{system.name} at {where} LSD")
    return values


def _frame_bands(
    run: ScoringRun,
    stored: StoredScores,
    identifier: str,
    identity: FrameIdentity,
    reference: npt.NDArray[np.float64],
) -> list[FrameBands]:
    """One frame's entries, one per SNR, from the excerpt the scoring drew for it.

    Raises:
        ConsistencyError: If the scoring has no entry for the frame at an SNR, or any value
            differs from it.
    """
    rng = frame_generator(identity.canonical_sha256, identity.frame_index, PRIMARY_NOISE)
    crossfade = int(CROSSFADE_S * run.protocol.canonicalisation.resample.target_sample_rate)
    disc = run.noise[int(rng.integers(len(run.noise)))]
    noise = noise_excerpt(disc, reference.size, crossfade, rng)
    entries = []
    for snr in SNR_GRID_DB:
        key = (identifier, identity.frame_index, snr)
        if key not in stored.entries:
            raise _refuse(f"the scores have no entry for {key}")
        mixture = reference + scale_to_snr(reference, noise, snr)
        values = _mixture_bands(run, identity, reference, mixture, stored.entries[key], str(key))
        entries.append(FrameBands(identity.frame_index, snr, values))
    return entries


def measure_recording_bands(
    run: ScoringRun, stored: StoredScores, recording: FreshRecording
) -> RecordingBands:
    """One recording's band statistics, every frame checked against the scoring as it is made.

    Raises:
        ConsistencyError: If any value differs from the scoring's, or a system fails.
    """
    waveform, framed, indices = canonical_frame_indices(recording.canonical, run.protocol)
    peak = float(np.max(np.abs(waveform.samples)))
    entries: list[FrameBands] = []
    for index in indices:
        _, reference = degrade_with_reference(
            framed.frames[index], peak, recording.canonical.sha256, index, run.protocol
        )
        identity = FrameIdentity(recording.canonical.sha256, index)
        entries.extend(_frame_bands(run, stored, recording.identifier, identity, reference))
    result = recording_bands(recording.identifier, recording.stratum, recording.cluster, entries)
    saved = stored.recordings[recording.identifier]["means"]
    for system in run.systems:
        _expect(
            saved[system.name][LSD_OUTPUT],
            result.means[system.name][LSD],
            f"{recording.identifier} {system.name} mean LSD",
        )
    logger.info("Measured bands of %s on %d frames", recording.identifier, len(indices))
    return result


def _difference_json(difference: Difference) -> dict[str, Any]:
    """One difference as the results file records it."""
    return {"mean": difference.mean, "interval": [difference.low, difference.high]}


def _arm_result(
    recordings: Sequence[RecordingBands], stored: StoredScores, arm: str, stratum: str
) -> dict[str, Any]:
    """One arm's differences from v1 in one stratum, its LSD checked against the scoring's.

    Raises:
        ConsistencyError: If the full-band LSD difference or its interval differs.
    """
    overall, per_snr = arm_differences(recordings, arm, V1)
    saved = stored.comparisons[arm]["strata"][stratum]["lsd_difference"]
    lsd = overall[LSD]
    where = f"{arm} in {stratum}"
    _expect(saved["mean"], lsd.mean, f"{where} LSD difference")
    _expect(saved["interval"][0], lsd.low, f"{where} LSD interval low")
    _expect(saved["interval"][1], lsd.high, f"{where} LSD interval high")
    return {
        "differences": {key: _difference_json(d) for key, d in overall.items()},
        "lsd_by_snr_db": {f"{snr:g}": _difference_json(d) for snr, d in per_snr.items()},
    }


def stratum_results(
    recordings: Sequence[RecordingBands], stored: StoredScores
) -> dict[str, dict[str, Any]]:
    """Each stratum's source means and each arm's differences, checked against the scoring.

    Raises:
        ConsistencyError: If a stratum's full-band LSD difference or interval differs from the
            scoring's.
    """
    results = {}
    for stratum in STRATA:
        members = [r for r in recordings if r.stratum == stratum]
        results[stratum] = {
            "recordings": len(members),
            "clusters": len({r.cluster for r in members}),
            "source_means": source_means(members),
            "arms": {arm: _arm_result(members, stored, arm, stratum) for arm in ARMS},
        }
    return results


def _recording_json(result: RecordingBands) -> dict[str, Any]:
    """One recording's identity and means as the results file records them."""
    return {
        "identifier": result.identifier,
        "stratum": result.stratum,
        "cluster": result.cluster,
        "means": result.means,
        "snr_means": {f"{snr:g}": means for snr, means in result.snr_means.items()},
    }


def _results_document(
    inputs: ScoringInputs,
    scores_sha256: str,
    recordings: Sequence[RecordingBands],
    strata: Mapping[str, Any],
) -> bytes:
    """The results file: the label, the inputs, the bands, every recording and every stratum."""
    document = {
        "label": LABEL,
        "analysis": "docs/model-v2-lsd-bands.md",
        "scores_sha256": scores_sha256,
        "measurement_seed": MEASUREMENT_SEED,
        "snr_grid_db": list(SNR_GRID_DB),
        "inputs": {
            "fresh_manifest_sha256": FRESH_MANIFEST_SHA256,
            "protocol_sha256": inputs.protocol.source_sha256,
            "checkpoints": {c.system: c.sha256 for c in CHECKPOINTS},
        },
        "bands": [
            {"name": b.name, "hz": [b.low_hz, b.high_hz], "bins": [b.first_bin, b.last_bin]}
            for b in BANDS
        ],
        "environment": {
            "platform": platform_token(),
            "torch": torch.__version__,
            "mps_available": torch.backends.mps.is_available(),
        },
        "recordings": [_recording_json(r) for r in recordings],
        "strata": strata,
    }
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()


def _dry_run_report(inputs: ScoringInputs, stored: StoredScores) -> dict[str, Any]:
    """What a run would compute: recordings per stratum, frames, engine calls, stored entries."""
    frames = sum(inputs.frames.values())
    return {
        "recordings": dict(Counter(r.stratum for r in inputs.recordings)),
        "frames": frames,
        "engine_calls": frames * len(SNR_GRID_DB) * len(CHECKPOINTS),
        "stored_entries": len(stored.entries),
    }


def _score(
    inputs: ScoringInputs, factory: SystemFactory, stored: StoredScores, scores_sha256: str
) -> bytes:
    """Measure every recording with every system, check the strata, and return the results."""
    with tempfile.TemporaryDirectory(prefix="v2-lsd-bands-") as scratch:
        systems = build_systems(CHECKPOINTS, Path(scratch), factory)
        scoring = ScoringRun(inputs.protocol, systems, inputs.noise, Path(scratch))
        recordings = [measure_recording_bands(scoring, stored, r) for r in inputs.recordings]
    strata = stratum_results(recordings, stored)
    return _results_document(inputs, scores_sha256, recordings, strata)


def _checked_inputs(
    load: Callable[[Path], ScoringInputs], aalto_dir: Path, scores_path: Path, scores_sha256: str
) -> tuple[ScoringInputs, StoredScores]:
    """The scoring's inputs and results, each checked, and the bands checked against the protocol."""
    inputs = load(aalto_dir)
    check_bands(
        inputs.protocol.metrics.log_spectral_distance, inputs.protocol.conditioning.sample_rate
    )
    stored = load_scores(scores_path, scores_sha256)
    check_scores_match(stored, inputs)
    return inputs, stored


def main(
    argv: Sequence[str] | None = None,
    *,
    load: Callable[[Path], ScoringInputs] = load_inputs,
    factory: SystemFactory = opgan_system,
    scores_path: Path = SCORES_PATH,
    scores_sha256: str = SCORES_SHA256,
    runs_root: Path = BANDS_RUNS_ROOT,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    """Run the analysis, or with --dry-run report what it would compute; return the exit code."""
    parser = argparse.ArgumentParser(description="Measure model v2's LSD by band.")
    parser.add_argument("--dry-run", action="store_true", help="check the inputs and report")
    parser.add_argument("--aalto-dir", type=Path, default=DEFAULT_AALTO_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = runs_root / now().strftime("%Y%m%dT%H%M%SZ")
    if out_dir.exists():
        logger.error("Run directory %s exists; runs are never overwritten", out_dir)
        return EXIT_REFUSED
    try:
        inputs, stored = _checked_inputs(load, args.aalto_dir, scores_path, scores_sha256)
        if args.dry_run:
            print(json.dumps(_dry_run_report(inputs, stored), indent=2, sort_keys=True))
            return EXIT_OK
        raw = _score(inputs, factory, stored, scores_sha256)
    except _REFUSALS as error:
        logger.error("Band analysis refused: %s: %s", type(error).__name__, error)
        return EXIT_REFUSED
    write_directory_atomically(out_dir, {RESULTS_NAME: raw})
    print(f"v2_lsd_bands_run: wrote {out_dir / RESULTS_NAME}")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
