r"""How does v1 change real 78 rpm transfers, and does the input's level change its output?

The measurement and its readings are fixed in `docs/v1-real-78-changes.md` before it runs.
Each side of study 2's acquisition is decoded as the site decodes an upload and restored by
the OpGAN service the site serves. M1 compares the output with its own input per 2-second
frame and octave band; M2 restores the side at five input levels and compares each output,
divided by its gain, with the output at the training level. Both are descriptive.

Run from the repository root:

    PYTHONPATH=backend uv run --frozen python -m benchmark.measurements.v1_real_78 \\
        --acquire-dir data/listening_acquire_1 --out-dir data/v1_real_78/<UTC> [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import soundfile as sf
from app.config import OPGAN_CHECKPOINT_SHA256, settings
from app.services.audio_decode import (
    AudioDecodeError,
    DecoderUnavailableError,
    decode_to_wav,
    demuxer_for,
    ffmpeg_version,
)
from app.services.engines import DenoiserEngine, input_sample_rate
from app.services.opgan_denoiser import (
    CheckpointMismatchError,
    OpGANDenoiserService,
    read_verified_checkpoint,
)
from app.services.wav_io import load_mono

from benchmark.atomic_write import write_directory_atomically
from benchmark.measurements.v2_lsd_bands import (
    BANDS,
    ENERGY_RATIO,
    SIGNED,
    BandError,
    Statistics,
    band_key,
    check_bands,
    pair_statistics,
)
from benchmark.metrics import MetricInputError, si_snr, stft_magnitude
from benchmark.protocol import LogSpectralDistance, Protocol, load_protocol
from benchmark.run_systems import OPGAN_CHECKPOINT

__all__ = [
    "FRAME_SAMPLES",
    "LEVEL_THRESHOLD_DB",
    "Environment",
    "RealMeasureError",
    "Side",
    "across_sides",
    "band_summary",
    "frame_changes",
    "level_changes_output",
    "level_gains",
    "level_response",
    "load_sides",
    "loud_and_quiet",
    "m1_readings",
    "main",
    "measure_side",
    "measure_sides",
]

logger = logging.getLogger(__name__)

SAMPLE_RATE = input_sample_rate(DenoiserEngine.OPGAN)
FRAME_SAMPLES = 2 * SAMPLE_RATE
# The readings' margins and the level threshold are the judgements the document fixes.
CUT_MARGIN_DB = 3.0
ALIKE_MARGIN_DB = 1.0
LEVEL_THRESHOLD_DB = 30.0
LEVEL_STEPS_DB = (6, 12, 20)
OWN = "own"
TRAINING = "training"
ALL, LOUD, QUIET = "all", "loud", "quiet"
INPUT_CONTRAST = "input_contrast_db"
_QUARTER = 4
_TOP_BAND = len(BANDS) - 1
_SUMMARY_KEYS = tuple(band_key(band, s) for band in BANDS for s in (ENERGY_RATIO, SIGNED))
_RESULTS_NAME = "results.json"
_DOCUMENT = "docs/v1-real-78-changes.md"
_HASH_CHUNK = 1 << 20
_MAGIC_BYTES = 16

Samples = npt.NDArray[np.float64]


class RealMeasureError(RuntimeError):
    """Raised when the measurement cannot run as the document fixes it; nothing is written."""


@dataclass(frozen=True)
class Side:
    """One transfer, read only when its SHA-256 equals the acquisition record's."""

    identifier: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class Environment:
    """What every side needs: the protocol, the site's decode, and the engine's restore."""

    protocol: Protocol
    decode: Callable[[Path, Path], object]
    restore: Callable[[Path], Path]


@dataclass(frozen=True)
class FrameChange:
    """One frame's band statistics of the output against its input, and the input's own.

    `input_energy` is the input's summed squared STFT magnitude in each band, by band name.
    """

    rms: float
    statistics: Statistics
    input_energy: dict[str, float]


@dataclass(frozen=True)
class FrameChanges:
    """Every measured frame of a side, and how many were left out for having no energy."""

    frames: tuple[FrameChange, ...]
    skipped: int


def _refuse(message: str) -> RealMeasureError:
    logger.error("Measurement refused: %s", message)
    return RealMeasureError(message)


def frame_changes(x: Samples, y: Samples, protocol: Protocol) -> FrameChanges:
    """Band statistics of *y* against *x* on each whole 2-second frame.

    A frame with no energy in *x* or *y*, in the whole frame or in a band, has no energy
    ratio; it is left out and counted. A last frame shorter than 2 seconds is left out.

    Raises:
        RealMeasureError: If the two signals differ in length.
    """
    if x.shape != y.shape:
        raise _refuse(f"output has {y.shape} samples and input {x.shape}")
    config = protocol.metrics.log_spectral_distance
    frames: list[FrameChange] = []
    skipped = 0
    for start in range(0, x.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
        reference = x[start : start + FRAME_SAMPLES]
        try:
            statistics = pair_statistics(reference, y[start : start + FRAME_SAMPLES], config)
        except (MetricInputError, BandError) as error:
            logger.info("Frame at sample %d left out: %s", start, error)
            skipped += 1
            continue
        rms = float(np.sqrt(np.mean(reference**2)))
        frames.append(FrameChange(rms, statistics, _band_energy(reference, config)))
    return FrameChanges(tuple(frames), skipped)


def _band_energy(frame: Samples, config: LogSpectralDistance) -> dict[str, float]:
    """The frame's summed squared STFT magnitude in each band."""
    magnitude = stft_magnitude(frame, config)
    return {
        band.name: float(np.sum(magnitude[:, band.first_bin : band.last_bin + 1] ** 2))
        for band in BANDS
    }


def loud_and_quiet(changes: FrameChanges) -> tuple[list[FrameChange], list[FrameChange]]:
    """The top and bottom quarter of the frames by input RMS, at least one frame each.

    Raises:
        RealMeasureError: If no frame could be measured.
    """
    if not changes.frames:
        raise _refuse("no frame of the side could be measured")
    ordered = sorted(changes.frames, key=lambda frame: frame.rms)
    count = max(1, len(ordered) // _QUARTER)
    return ordered[-count:], ordered[:count]


def _means(frames: Sequence[FrameChange]) -> dict[str, float]:
    return {key: float(np.mean([f.statistics[key] for f in frames])) for key in _SUMMARY_KEYS}


def _input_contrast(loud: Sequence[FrameChange], quiet: Sequence[FrameChange]) -> dict[str, float]:
    """Per band, the input's mean energy in the loud frames over the quiet frames, in dB.

    Near 0 dB in a band, the input's level there does not follow the music's loudness, so
    the band carries little music and mostly surface noise.
    """
    return {
        band.name: 10.0
        * math.log10(
            float(np.mean([f.input_energy[band.name] for f in loud]))
            / float(np.mean([f.input_energy[band.name] for f in quiet]))
        )
        for band in BANDS
    }


def band_summary(changes: FrameChanges) -> dict[str, dict[str, float]]:
    """Each band's mean energy ratio and signed difference over all, loud and quiet frames.

    `input_contrast_db` holds the input's loud-over-quiet energy per band.
    """
    loud, quiet = loud_and_quiet(changes)
    return {
        ALL: _means(changes.frames),
        LOUD: _means(loud),
        QUIET: _means(quiet),
        INPUT_CONTRAST: _input_contrast(loud, quiet),
    }


def across_sides(
    summaries: Sequence[Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Per subset and statistic, the mean over sides and the lowest and highest side."""
    result: dict[str, dict[str, dict[str, float]]] = {}
    for subset, first in summaries[0].items():
        result[subset] = {}
        for key in first:
            values = [summary[subset][key] for summary in summaries]
            result[subset][key] = {
                "mean": float(np.mean(values)),
                "low": float(min(values)),
                "high": float(max(values)),
            }
    return result


def m1_readings(across: Mapping[str, Mapping[str, Mapping[str, float]]]) -> dict[str, Any]:
    """The M1 readings the document fixes, applied to the means over sides."""

    def ratio(subset: str, band_index: int) -> float:
        return across[subset][band_key(BANDS[band_index], ENERGY_RATIO)]["mean"]

    top_loud, top_quiet = ratio(LOUD, _TOP_BAND), ratio(QUIET, _TOP_BAND)
    contrast = across[INPUT_CONTRAST][BANDS[_TOP_BAND].name]["mean"]
    return {
        "top_band_input_contrast_db": contrast,
        "top_band_carries_little_music": contrast < CUT_MARGIN_DB,
        "top_band_cut_most_in_loud_frames": all(
            top_loud <= ratio(LOUD, i) - CUT_MARGIN_DB for i in range(_TOP_BAND)
        ),
        "top_band_cut_alike_in_loud_and_quiet": abs(top_loud - top_quiet) <= ALIKE_MARGIN_DB,
        "top_band_cut_less_in_loud_frames": top_loud >= top_quiet + CUT_MARGIN_DB,
        "bands_with_added_energy": [
            band.name for i, band in enumerate(BANDS) if ratio(ALL, i) > 0.0
        ],
    }


def level_gains(peak: float, headroom: float) -> dict[str, float]:
    """The gain that takes a side of this peak to each of M2's five levels.

    Raises:
        RealMeasureError: If the peak is zero, so no gain reaches the training level.
    """
    if not peak > 0.0:
        raise _refuse(f"the side's peak is {peak}, so no gain reaches the training level")
    training = headroom / peak
    gains = {OWN: 1.0, TRAINING: training}
    for step in LEVEL_STEPS_DB:
        gains[f"minus_{step}_db"] = training * 10 ** (-step / 20)
    return gains


def level_response(
    restore_samples: Callable[[Samples], Samples], x: Samples, protocol: Protocol
) -> dict[str, dict[str, Any]]:
    """Each level's output, divided by its gain, against the output at the training level."""
    gains = level_gains(float(np.max(np.abs(x))), protocol.degradation.ranges.headroom)
    outputs = {name: restore_samples(x * gain) / gain for name, gain in gains.items()}
    reference = outputs.pop(TRAINING)
    metrics = protocol.metrics
    response: dict[str, dict[str, Any]] = {}
    for name, output in outputs.items():
        statistics = pair_statistics(reference, output, metrics.log_spectral_distance)
        response[name] = {
            "gain": gains[name],
            "si_snr_db": float(si_snr(reference, output, metrics.si_snr).value),
            "energy_ratio_db": {b.name: statistics[band_key(b, ENERGY_RATIO)] for b in BANDS},
        }
    return response


def level_changes_output(responses: Sequence[Mapping[str, Mapping[str, Any]]]) -> bool:
    """True if any level's output on any side is below the threshold against the reference."""
    return any(
        entry["si_snr_db"] < LEVEL_THRESHOLD_DB
        for response in responses
        for entry in response.values()
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_sides(acquire_dir: Path) -> list[Side]:
    """Every side of the acquisition record, each checked against its recorded SHA-256.

    Raises:
        RealMeasureError: If the record cannot be read, a path leaves the sources folder,
            or a file is missing or does not match its digest.
    """
    root = acquire_dir.resolve()
    sources = (root / "sources").resolve()
    try:
        items = json.loads((root / "acquisition.json").read_text())["items"]
        sides = []
        for item in items:
            path = (root / item["flac"]["path"]).resolve()
            if not path.is_relative_to(sources):
                raise _refuse(f"{item['identifier']} is outside the sources folder")
            digest = _sha256(path)
            if digest != item["flac"]["sha256"]:
                raise _refuse(f"{item['identifier']} does not match its recorded SHA-256")
            sides.append(Side(item["identifier"], path, digest))
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        raise _refuse(f"the acquisition record cannot be read: {error!r}") from error
    return sides


def _read_mono(path: Path) -> Samples:
    return np.asarray(load_mono(path, SAMPLE_RATE), dtype=np.float64)


def _restorer(env: Environment, scratch: Path) -> Callable[[Samples], Samples]:
    """Restore samples as an upload at their level: a 16-bit WAV through the engine."""
    counter = itertools.count()

    def restore(samples: Samples) -> Samples:
        path = scratch / f"level_{next(counter)}.wav"
        sf.write(path, samples.astype(np.float32), SAMPLE_RATE, subtype="PCM_16")
        return _read_mono(env.restore(path))

    return restore


def measure_side(side: Side, env: Environment, scratch: Path) -> dict[str, Any]:
    """M1 and M2 for one side, with every decoded and restored file kept in *scratch*."""
    scratch.mkdir(parents=True, exist_ok=True)
    decoded = scratch / "decoded.wav"
    env.decode(side.path, decoded)
    x = _read_mono(decoded)
    changes = frame_changes(x, _read_mono(env.restore(decoded)), env.protocol)
    response = level_response(_restorer(env, scratch), x, env.protocol)
    logger.info(
        "Measured %s: %d frames, %d left out", side.identifier, len(changes.frames), changes.skipped
    )
    return {
        "identifier": side.identifier,
        "flac_sha256": side.sha256,
        "duration_s": x.size / SAMPLE_RATE,
        "peak_dbfs": 20 * math.log10(float(np.max(np.abs(x)))),
        "m1": {
            "frames": len(changes.frames),
            "skipped_frames": changes.skipped,
            "bands": band_summary(changes),
        },
        "m2": {"levels": response},
    }


def measure_sides(sides: Sequence[Side], env: Environment, root: Path) -> list[dict[str, Any]]:
    """Every side, in a temporary folder under *root* that is removed however the run ends."""
    with tempfile.TemporaryDirectory(prefix="v1-real-78-", dir=root) as scratch:
        return [
            measure_side(side, env, Path(scratch) / f"side_{index}")
            for index, side in enumerate(sides)
        ]


def _site_decode(source: Path, destination: Path) -> float:
    """Decode a side as the site decodes an upload of it.

    Raises:
        RealMeasureError: If ffmpeg cannot run or cannot decode the side.
    """
    try:
        with source.open("rb") as handle:
            demuxer = demuxer_for(source.suffix.lower(), handle.read(_MAGIC_BYTES))
        return decode_to_wav(
            source,
            destination,
            demuxer=demuxer,
            sample_rate=SAMPLE_RATE,
            max_seconds=settings.max_audio_duration_seconds,
            timeout_s=settings.decode_timeout_seconds,
        )
    except (AudioDecodeError, DecoderUnavailableError) as error:
        raise _refuse(f"{source.name} cannot be decoded as the site decodes it: {error}") from error


def _check_inputs(acquire_dir: Path) -> tuple[Protocol, list[Side], str]:
    """The protocol, the checked sides and the ffmpeg version, or a refusal."""
    protocol = load_protocol()
    check_bands(protocol.metrics.log_spectral_distance, SAMPLE_RATE)
    sides = load_sides(acquire_dir)
    try:
        read_verified_checkpoint(OPGAN_CHECKPOINT, OPGAN_CHECKPOINT_SHA256)
    except (OSError, CheckpointMismatchError) as error:
        raise _refuse(f"the served checkpoint cannot be verified: {error}") from error
    version = ffmpeg_version(settings.decode_timeout_seconds)
    if version is None:
        raise _refuse("ffmpeg cannot run")
    return protocol, sides, version


def _document(per_side: list[dict[str, Any]], version: str) -> bytes:
    across = across_sides([side["m1"]["bands"] for side in per_side])
    responses = [side["m2"]["levels"] for side in per_side]
    document = {
        "document": _DOCUMENT,
        "checkpoint_sha256": OPGAN_CHECKPOINT_SHA256,
        "ffmpeg": version,
        "sides": per_side,
        "m1": {"across_sides": across, "readings": m1_readings(across)},
        "m2": {
            "threshold_db": LEVEL_THRESHOLD_DB,
            "own_peaks_dbfs": [side["peak_dbfs"] for side in per_side],
            "level_changes_output": level_changes_output(responses),
        },
    }
    return (json.dumps(document, indent=1, sort_keys=True) + "\n").encode()


def run_measurement(acquire_dir: Path) -> bytes:
    """Check every input, measure every side, and return the results file's bytes."""
    protocol, sides, version = _check_inputs(acquire_dir)
    with tempfile.TemporaryDirectory(prefix="v1-real-78-engine-") as scratch:
        restored = Path(scratch) / "restored"
        restored.mkdir()
        service = OpGANDenoiserService(
            restored, OPGAN_CHECKPOINT, expected_sha256=OPGAN_CHECKPOINT_SHA256
        )
        env = Environment(protocol=protocol, decode=_site_decode, restore=service.denoise)
        per_side = measure_sides(sides, env, Path(scratch))
    return _document(per_side, version)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the measurement, or with --dry-run only check its inputs; write nothing on refusal."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--acquire-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.out_dir.exists():
        print(f"v1_real_78: {args.out_dir} exists; the output directory must be new")
        return 1
    try:
        if args.dry_run:
            _, sides, version = _check_inputs(args.acquire_dir)
            print(f"v1_real_78: dry run passed: {len(sides)} sides, {version}")
            return 0
        raw = run_measurement(args.acquire_dir)
    except RealMeasureError as error:
        print(f"v1_real_78: {error}")
        return 1
    write_directory_atomically(args.out_dir, {_RESULTS_NAME: raw})
    print(f"v1_real_78: wrote {args.out_dir / _RESULTS_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
