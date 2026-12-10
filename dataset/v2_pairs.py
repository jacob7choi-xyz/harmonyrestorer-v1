"""Model v2's training and validation pairs, in two arms (docs/model-v2-pairs.md).

The clean audio is the 145 training corpus recordings, checked against the pinned clean split
manifest and cut into frames by `dataset/preprocess.py`, unchanged. Each frame gets five
variants. The `synthetic` arm adds `random_degradation`'s noise without the low-pass; the
`mixed` arm takes, for each variant, either that same synthetic noise or an excerpt of the
Freesound vinyl noise of the frame's side. Every pair is recorded in a JSON Lines file per arm
and side, and the run manifest is written last, after the document's checks pass; a run that
stops leaves no run manifest.

libsndfile writes a PEAK chunk holding the time of writing into every float WAV file, so two
runs from the same inputs write the same samples and records but not the same file bytes. The
run manifest's frame digest is therefore taken over the frames' samples, not their files.

The noise files are untrusted. Run from the repository root under Python's isolated mode; the
project is not installed in its environment, so the launcher adds only the repository root to
`sys.path`:

    .venv/bin/python -I -c 'import runpy, sys; sys.path.insert(0, sys.argv[1]); \
sys.argv = ["v2_pairs", *sys.argv[2:]]; \
runpy.run_module("dataset.v2_pairs", run_name="__main__")' \
"$PWD" generate --raw-dir data/raw --noise-dir data/noise_freesound_cc0_train \
--frames-dir data/clean_frames_v2_1 --output data/pairs_v2_1

`check --output DIR --frames-dir DIR` reads an existing output back and runs the checks alone,
against the frames it was made from, and compares the frames with the run manifest's digest.
`generate` also writes `files.sha256`, the SHA-256 of every file under the output directory
except the run manifest and the listing itself; the rebuilt frames directory is not listed.
`verify --output DIR --run-sha256 HEX` checks that the run manifest has the given SHA-256, that
the listing is the one it records, and that the files under the output directory are exactly
the listed ones with their listed digests; run it before training reads the pairs. Any other
file, such as one a file browser adds, makes it refuse. The listing is in `shasum` format, so
`shasum -a 256 -c files.sha256` in the output directory also checks the listed files. Because of
the PEAK chunk, the listing and the run manifest's digest of it differ between runs.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import logging
import platform
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path, PurePosixPath

import librosa
import numpy as np
import numpy.typing as npt
import soundfile as sf

from benchmark.atomic_write import write_atomically
from benchmark.measurements import v2_clean_split as clean_split
from benchmark.measurements import vinyl_noise_split as vinyl
from benchmark.run_preconditions import file_sha256
from benchmark.training_corpus import TrainingRecording, load_training_manifest
from dataset.noise import DegradationParams, random_degradation
from dataset.preprocess import preprocess_directory

__all__ = [
    "PairGenerationError",
    "check_pairs",
    "draw_real",
    "frames_of",
    "generate",
    "load_noise_bank",
    "mix_real",
    "seed_sequence",
    "synthetic_seed",
    "uploader_weights",
    "verify",
]

logger = logging.getLogger(__name__)

BASE_SEED = 20261205
VARIANTS = 5
RATE = 16_000
FRAME_LEN = 32_000
REAL_SHARE = 0.5
REAL_SNR_DB = (5.0, 30.0)
UPLOADER_CAP_S = 60.0
# Frames counted in data/clean_frames on 2026-12-05; the rebuilt count is compared with it.
V1_FRAME_COUNT = 29_240
SYNTHETIC = "synthetic"
MIXED = "mixed"
ARMS = (SYNTHETIC, MIXED)
REAL = "real"
SIDES = (clean_split.TRAINING, clean_split.VALIDATION)
CLEAN = "clean"
NOISY = "noisy"
FRAME_SEPARATOR = "__frame_"
VARIANT_SEPARATOR = "__v"
RECORDS_NAME = "pairs.jsonl"
RUN_MANIFEST_NAME = "run.json"
LISTING_NAME = "files.sha256"
LISTING_FIELD = "files_sha256"
_LISTING_LINE = re.compile(r"([0-9a-f]{64})  ([^\n]+)")
VERSIONED_PACKAGES = ("numpy", "scipy", "librosa", "soundfile", "soxr")
# provenance() runs git here, so it records this repository whatever the working directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent

Audio = npt.NDArray[np.float32]
Samples = npt.NDArray[np.float64]
Record = dict[str, object]
Records = dict[tuple[str, str], list[Record]]


class PairGenerationError(ValueError):
    """Raised when an input, a draw or the written pairs break a rule of the document."""


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------


def seed_sequence(recording_sha256: str, index: int, variant: int) -> np.random.SeedSequence:
    """The seed of variant `variant` of frame `index` of the recording with this SHA-256.

    The digest enters as eight fixed-width 32-bit words, so the entropy has the same layout
    for every digest, whatever its leading zero bytes. Passed as one integer, a digest would
    be split into as many words as its value needs.

    Raises:
        PairGenerationError: If `recording_sha256` is not 32 bytes of hex.
    """
    digest = bytes.fromhex(recording_sha256)
    if len(digest) != 32:
        raise PairGenerationError(f"{recording_sha256} is not a SHA-256 digest")
    words = [int(word) for word in np.frombuffer(digest, dtype=">u4")]
    return np.random.SeedSequence([BASE_SEED, *words, index, variant])


def variant_streams(
    recording_sha256: str, index: int, variant: int
) -> tuple[np.random.SeedSequence, np.random.SeedSequence, np.random.SeedSequence]:
    """The variant's streams, in a fixed order: synthetic noise, source choice, real noise."""
    synthetic, choice, real = seed_sequence(recording_sha256, index, variant).spawn(3)
    return synthetic, choice, real


def synthetic_seed(stream: np.random.SeedSequence) -> int:
    """A 128-bit integer seed for `random_degradation`, taken from the synthetic stream."""
    words = stream.generate_state(4, dtype=np.uint32)
    return int.from_bytes(words.astype(">u4").tobytes(), "big")


# ---------------------------------------------------------------------------
# Clean frames
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Frame:
    """One clean frame: its file, its recording, and its index among that recording's frames.

    The index counts the frames `preprocess.py` kept after its silence filter; it is not a
    position in time.
    """

    path: Path
    recording: str
    sha256: str
    index: int
    side: str


def check_raw(
    raw_dir: Path,
    corpus: Sequence[TrainingRecording],
    split_entries: Sequence[Mapping[str, object]],
) -> None:
    """Refuse raw files that do not give exactly the pinned split's digests, tags and sides.

    Raises:
        CleanSplitError: If a raw file is missing, extra or changed, or a tag is empty.
        PairGenerationError: If the raw files give another split than `split_entries`.
    """
    built = clean_split.build_entries(raw_dir, corpus)
    if built != [dict(entry) for entry in split_entries]:
        logger.error("The raw files in %s do not give the pinned clean split", raw_dir)
        raise PairGenerationError("the raw files do not give the pinned clean split")


def _frames_by_stem(frames_dir: Path, stems: Sequence[str]) -> dict[str, list[tuple[int, Path]]]:
    """Each recording stem's frames, refusing any file that is not one of their frames."""
    found: dict[str, list[tuple[int, Path]]] = {stem: [] for stem in stems}
    for path in sorted(frames_dir.iterdir()):
        stem, separator, number = path.stem.rpartition(FRAME_SEPARATOR)
        known = path.is_file() and path.suffix == ".wav" and stem in found
        if not (separator and known and number.isdigit()):
            raise PairGenerationError(f"{path.name} is not a frame of a split recording")
        found[stem].append((int(number), path))
    return found


def frames_of(frames_dir: Path, split_entries: Sequence[Mapping[str, object]]) -> list[Frame]:
    """Every frame in `frames_dir`, mapped to its recording, in the split's order.

    Raises:
        PairGenerationError: If a file is not a frame of a split recording, a recording has no
            frame, or a recording's frame indices are not 0 to n - 1.
    """
    entries = {Path(str(entry["filename"])).stem: entry for entry in split_entries}
    found = _frames_by_stem(frames_dir, list(entries))
    empty = sorted(stem for stem, items in found.items() if not items)
    if empty:
        logger.error("No frame was made for %d recordings: %s", len(empty), empty)
        raise PairGenerationError(f"no frame for {empty}")
    frames: list[Frame] = []
    for stem, items in found.items():
        items.sort()
        if [index for index, _ in items] != list(range(len(items))):
            raise PairGenerationError(f"{stem}'s frame indices are not 0 to {len(items) - 1}")
        entry = entries[stem]
        frames.extend(
            Frame(path, str(entry["filename"]), str(entry["sha256"]), index, str(entry["side"]))
            for index, path in items
        )
    return frames


def build_frames(
    raw_dir: Path, frames_dir: Path, split_entries: Sequence[Mapping[str, object]]
) -> list[Frame]:
    """Rebuild the frames into a new directory with `preprocess.py`, unchanged.

    Raises:
        PairGenerationError: If `frames_dir` exists, or the frames break a rule of `frames_of`.
    """
    if frames_dir.exists():
        raise PairGenerationError(f"{frames_dir} exists; frames are rebuilt into a new directory")
    preprocess_directory(raw_dir, frames_dir, target_sr=RATE, frame_len=FRAME_LEN)
    return frames_of(frames_dir, split_entries)


def frame_counts(
    frames: Sequence[Frame], split_entries: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    """The frame counts in total, by side, by performer and by recording."""
    artists = {str(entry["filename"]): str(entry["artist"]) for entry in split_entries}
    return {
        "total": len(frames),
        "difference_from_v1_count": len(frames) - V1_FRAME_COUNT,
        "by_side": dict(sorted(Counter(frame.side for frame in frames).items())),
        "by_performer": dict(sorted(Counter(artists[frame.recording] for frame in frames).items())),
        "by_recording": dict(Counter(frame.recording for frame in frames)),
    }


# ---------------------------------------------------------------------------
# Real noise
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class NoiseClip:
    """One noise clip as mono float64 at the frame rate."""

    freesound_id: int
    file: str
    samples: Samples


@dataclasses.dataclass(frozen=True)
class NoiseBank:
    """One side's real noise: its uploaders in name order, their weights and their clips."""

    side: str
    uploaders: tuple[str, ...]
    weights: Samples
    clips: Mapping[str, tuple[NoiseClip, ...]]


@dataclasses.dataclass(frozen=True)
class RealDraw:
    """One real-noise draw: the uploader, the clip, the window start and the SNR."""

    uploader: str
    clip: NoiseClip
    start: int
    snr_db: float


def uploader_weights(entries: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Each uploader's weight, in name order: their clips' total duration, capped at 60 s."""
    totals: dict[str, float] = {}
    for entry in entries:
        uploader = str(entry["uploader"])
        totals[uploader] = totals.get(uploader, 0.0) + float(str(entry["duration_s"]))
    return {uploader: min(total, UPLOADER_CAP_S) for uploader, total in sorted(totals.items())}


def read_noise(path: Path, expected_sha256: str) -> Samples:
    """A noise file, its digest checked, as float64 mono at the frame rate.

    The file is read once: the bytes that are hashed are the bytes that are decoded, so the
    file cannot change between the check and the decode.

    Raises:
        PairGenerationError: If the path is not a regular file, the digest differs, a sample
            is not finite, or the clip is shorter than one frame.
    """
    if path.is_symlink() or not path.is_file():
        raise PairGenerationError(f"{path.name} is not a regular file")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        logger.error("%s has digest %s, the manifest records %s", path, digest, expected_sha256)
        raise PairGenerationError(f"{path.name} has another digest than the noise manifest")
    samples, rate = sf.read(io.BytesIO(data), dtype="float64", always_2d=True)
    if not np.isfinite(samples).all():
        raise PairGenerationError(f"{path.name} holds a sample that is not finite")
    mono: Samples = samples.mean(axis=1)
    if rate != RATE:
        mono = librosa.resample(mono, orig_sr=rate, target_sr=RATE)
    if mono.size < FRAME_LEN:
        raise PairGenerationError(f"{path.name} is shorter than one frame")
    return mono


def load_noise_bank(
    noise_dir: Path, noise_entries: Sequence[Mapping[str, object]], side: str
) -> NoiseBank:
    """The clips of one side, each read and checked, grouped by uploader.

    Raises:
        PairGenerationError: If the side has no clip, a file name is not a bare name, or a
            clip breaks a rule of `read_noise`.
    """
    entries = sorted(
        (entry for entry in noise_entries if entry["split"] == side),
        key=lambda entry: int(str(entry["freesound_id"])),
    )
    if not entries:
        raise PairGenerationError(f"no {side} noise clip")
    clips: dict[str, list[NoiseClip]] = {}
    for entry in entries:
        name = str(entry["file"])
        if Path(name).name != name:
            raise PairGenerationError(f"{name} is not a bare file name")
        clip = NoiseClip(
            int(str(entry["freesound_id"])),
            name,
            read_noise(noise_dir / name, str(entry["sha256"])),
        )
        clips.setdefault(str(entry["uploader"]), []).append(clip)
    weights = uploader_weights(entries)
    total = sum(weights.values())
    return NoiseBank(
        side=side,
        uploaders=tuple(weights),
        weights=np.array([weight / total for weight in weights.values()], dtype=np.float64),
        clips={uploader: tuple(clips[uploader]) for uploader in weights},
    )


def window_count(clips: Sequence[NoiseClip]) -> int:
    """The number of positions, over all `clips`, at which a whole frame fits."""
    return sum(clip.samples.size - FRAME_LEN + 1 for clip in clips)


def locate(clips: Sequence[NoiseClip], position: int) -> tuple[NoiseClip, int]:
    """The clip and window start of `position`, counting window starts through `clips` in order.

    Raises:
        PairGenerationError: If `position` is past the last window start.
    """
    for clip in clips:
        starts = clip.samples.size - FRAME_LEN + 1
        if position < starts:
            return clip, position
        position -= starts
    raise PairGenerationError("the window position is past the uploader's clips")


def draw_real(bank: NoiseBank, stream: np.random.SeedSequence) -> RealDraw:
    """Draw, in this order, the uploader, the window start and the SNR."""
    rng = np.random.default_rng(stream)
    uploader = bank.uploaders[int(rng.choice(len(bank.uploaders), p=bank.weights))]
    clips = bank.clips[uploader]
    clip, start = locate(clips, int(rng.integers(0, window_count(clips))))
    return RealDraw(uploader, clip, start, float(rng.uniform(*REAL_SNR_DB)))


def mix_real(clean: Audio, excerpt: Samples, snr_db: float) -> Audio:
    """The clean frame plus the excerpt, its mean removed and scaled to `snr_db`, clipped.

    Raises:
        PairGenerationError: If the excerpt has zero power once its mean is removed.
    """
    noise = excerpt - excerpt.mean()
    noise_power = float(np.mean(noise**2))
    if noise_power == 0.0:
        raise PairGenerationError("a real-noise excerpt has zero power")
    signal = clean.astype(np.float64)
    scale = np.sqrt(float(np.mean(signal**2)) / (noise_power * 10 ** (snr_db / 10)))
    return np.clip(signal + scale * noise, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------


def samples_at_limit(audio: Audio) -> int:
    """The number of samples at -1.0 or 1.0, the clipping limits."""
    return int(np.count_nonzero(np.abs(audio) >= 1.0))


def _params_record(params: DegradationParams) -> dict[str, object]:
    """The drawn synthetic parameters as JSON values."""
    record: dict[str, object] = {}
    for name, value in dataclasses.asdict(params).items():
        if isinstance(value, (bool, np.bool_)):
            record[name] = bool(value)
        elif isinstance(value, str):
            record[name] = str(value)
        else:
            record[name] = float(value)
    return record


def make_variant(
    frame: Frame, clean: Audio, variant: int, bank: NoiseBank
) -> dict[str, tuple[Audio, Record]]:
    """One variant of a frame in both arms: each arm's noisy audio and record."""
    synthetic_stream, choice_stream, real_stream = variant_streams(
        frame.sha256, frame.index, variant
    )
    seed = synthetic_seed(synthetic_stream)
    synthetic, params = random_degradation(clean, RATE, include_rolloff=False, seed=seed)
    base: Record = {
        "clean_frame": frame.path.name,
        "noisy": f"{frame.path.stem}{VARIANT_SEPARATOR}{variant:02d}.wav",
        "recording": frame.recording,
        "frame_index": frame.index,
        "variant": variant,
    }
    synthetic_record: Record = base | {
        "source": SYNTHETIC,
        "synthetic_seed": str(seed),
        "params": _params_record(params),
        "samples_at_limit": samples_at_limit(synthetic),
    }
    if np.random.default_rng(choice_stream).random() >= REAL_SHARE:
        return {SYNTHETIC: (synthetic, synthetic_record), MIXED: (synthetic, synthetic_record)}
    draw = draw_real(bank, real_stream)
    real = mix_real(clean, draw.clip.samples[draw.start : draw.start + FRAME_LEN], draw.snr_db)
    real_record: Record = base | {
        "source": REAL,
        "freesound_id": draw.clip.freesound_id,
        "uploader": draw.uploader,
        "clip_file": draw.clip.file,
        "window_start": draw.start,
        "snr_db": draw.snr_db,
        "samples_at_limit": samples_at_limit(real),
    }
    return {SYNTHETIC: (synthetic, synthetic_record), MIXED: (real, real_record)}


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def wav_bytes(audio: Audio) -> bytes:
    """A frame as 32-bit float WAV bytes, as v1's pairs were written."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, RATE, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


def read_frame(frame: Frame) -> tuple[bytes, Audio]:
    """A frame's bytes and samples, refusing another rate or length, or a non-finite sample.

    Raises:
        PairGenerationError: If the frame is not one frame's length at the frame rate, or a
            sample is not finite.
    """
    data = frame.path.read_bytes()
    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    if rate != RATE or audio.shape != (FRAME_LEN,):
        raise PairGenerationError(f"{frame.path.name} is not {FRAME_LEN} samples at {RATE} Hz")
    if not np.isfinite(audio).all():
        raise PairGenerationError(f"{frame.path.name} holds a sample that is not finite")
    return data, audio


def prepare_output(root: Path) -> None:
    """Create a new output root with `clean/` and `noisy/` for each arm and side.

    Raises:
        PairGenerationError: If `root` exists.
    """
    if root.exists():
        raise PairGenerationError(f"{root} exists; pairs are written into a new directory")
    for arm in ARMS:
        for side in SIDES:
            for folder in (CLEAN, NOISY):
                (root / arm / side / folder).mkdir(parents=True)


def write_frame(
    root: Path, frame: Frame, bank: NoiseBank, lines: dict[tuple[str, str], list[str]]
) -> str:
    """Write one frame's clean copies and its variants in both arms; return its samples' digest."""
    data, clean = read_frame(frame)
    for arm in ARMS:
        write_atomically(root / arm / frame.side / CLEAN / frame.path.name, data)
    for variant in range(VARIANTS):
        outputs = make_variant(frame, clean, variant, bank)
        synthetic_bytes = wav_bytes(outputs[SYNTHETIC][0])
        for arm, (audio, record) in outputs.items():
            payload = synthetic_bytes if record["source"] == SYNTHETIC else wav_bytes(audio)
            write_atomically(root / arm / frame.side / NOISY / str(record["noisy"]), payload)
            lines[(arm, frame.side)].append(json.dumps(record))
    return hashlib.sha256(clean.tobytes()).hexdigest()


def write_pairs(
    root: Path, frames: Sequence[Frame], banks: Mapping[str, NoiseBank]
) -> dict[str, str]:
    """Write every pair and each arm and side's records; return each frame's samples' digest."""
    prepare_output(root)
    lines: dict[tuple[str, str], list[str]] = {(arm, side): [] for arm in ARMS for side in SIDES}
    digests: dict[str, str] = {}
    for count, frame in enumerate(frames, start=1):
        digests[frame.path.name] = write_frame(root, frame, banks[frame.side], lines)
        if count % 500 == 0:
            logger.info("Wrote %d of %d frames", count, len(frames))
    for (arm, side), records in lines.items():
        text = "".join(f"{line}\n" for line in records)
        write_atomically(root / arm / side / RECORDS_NAME, text.encode())
    return digests


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def read_records(root: Path) -> Records:
    """Each arm and side's records, read back from its JSON Lines file."""
    return {
        (arm, side): [
            json.loads(line) for line in (root / arm / side / RECORDS_NAME).read_text().splitlines()
        ]
        for arm in ARMS
        for side in SIDES
    }


def _names(folder: Path) -> list[str]:
    """The file names in a folder, sorted."""
    return sorted(path.name for path in folder.iterdir())


def _expected_names(frames: Sequence[Frame], side: str) -> tuple[list[str], list[str]]:
    """The clean and noisy file names one side must hold, each list sorted."""
    clean = sorted(frame.path.name for frame in frames if frame.side == side)
    noisy = sorted(
        f"{Path(name).stem}{VARIANT_SEPARATOR}{variant:02d}.wav"
        for name in clean
        for variant in range(VARIANTS)
    )
    return clean, noisy


def check_counts(root: Path, records: Records, frames: Sequence[Frame]) -> None:
    """Check 1: each arm and side holds exactly its frames and their variants, each recorded once.

    Raises:
        PairGenerationError: If a clean or noisy file is missing or extra, or the records do not
            name exactly the noisy files.
    """
    for (arm, side), side_records in records.items():
        clean, noisy = _expected_names(frames, side)
        if _names(root / arm / side / CLEAN) != clean:
            raise PairGenerationError(f"{arm}/{side}/{CLEAN} does not hold exactly its frames")
        if _names(root / arm / side / NOISY) != noisy:
            raise PairGenerationError(f"{arm}/{side} does not hold {VARIANTS} pairs per frame")
        if sorted(str(record["noisy"]) for record in side_records) != noisy:
            raise PairGenerationError(f"{arm}/{side}'s records do not name its noisy files")


def _names_agree(record: Record) -> bool:
    """Whether a record's frame, recording, index and variant agree with its noisy file name."""
    frame_stem = Path(str(record["clean_frame"])).stem
    recording_stem, separator, number = frame_stem.rpartition(FRAME_SEPARATOR)
    variant = record["variant"]
    if not (separator and number.isdigit() and isinstance(variant, int)):
        return False
    return (
        record["noisy"] == f"{frame_stem}{VARIANT_SEPARATOR}{variant:02d}.wav"
        and recording_stem == Path(str(record["recording"])).stem
        and record["frame_index"] == int(number)
    )


def check_record_names(records: Records) -> None:
    """Check 1, continued: each record's fields name the frame and variant of its own file.

    Raises:
        PairGenerationError: If a record names another frame, recording, index or variant.
    """
    for (arm, side), side_records in records.items():
        for record in side_records:
            if not _names_agree(record):
                raise PairGenerationError(f"{arm}/{side}/{record['noisy']} names another frame")


def check_clean_frames(root: Path, frames: Sequence[Frame]) -> None:
    """Check 2: every clean copy, in both arms, is byte-identical to the frame it was copied from.

    Raises:
        PairGenerationError: If a clean copy differs from its frame.
    """
    for frame in frames:
        data = frame.path.read_bytes()
        for arm in ARMS:
            if (root / arm / frame.side / CLEAN / frame.path.name).read_bytes() != data:
                raise PairGenerationError(
                    f"{arm}/{frame.side}/{CLEAN}/{frame.path.name} differs from its frame"
                )


def check_sides(
    records: Records,
    split_entries: Sequence[Mapping[str, object]],
    noise_entries: Sequence[Mapping[str, object]],
) -> None:
    """Check 3: every pair's recording, and every real pair's clip and uploader, is its side's.

    Raises:
        PairGenerationError: If a pair records a recording, clip or uploader of the other side.
    """
    recording_side = {str(entry["filename"]): entry["side"] for entry in split_entries}
    clip_side = {entry["freesound_id"]: entry["split"] for entry in noise_entries}
    uploader_side = {str(entry["uploader"]): entry["split"] for entry in noise_entries}
    for (arm, side), side_records in records.items():
        for record in side_records:
            sides = [recording_side.get(str(record["recording"]))]
            if record["source"] == REAL:
                sides.append(clip_side.get(record["freesound_id"]))
                sides.append(uploader_side.get(str(record["uploader"])))
            if any(found != side for found in sides):
                raise PairGenerationError(f"{arm}/{side}/{record['noisy']} uses the other side")


def check_shared_synthetic(root: Path, records: Records) -> None:
    """Check 4: each `mixed` file with synthetic noise is byte-identical to the `synthetic` one.

    Raises:
        PairGenerationError: If the `synthetic` arm records real noise, or a file differs.
    """
    for side in SIDES:
        if any(record["source"] != SYNTHETIC for record in records[(SYNTHETIC, side)]):
            raise PairGenerationError(f"{SYNTHETIC}/{side} records real noise")
        for record in records[(MIXED, side)]:
            if record["source"] != SYNTHETIC:
                continue
            name = str(record["noisy"])
            mixed = (root / MIXED / side / NOISY / name).read_bytes()
            if mixed != (root / SYNTHETIC / side / NOISY / name).read_bytes():
                raise PairGenerationError(f"{MIXED}/{side}/{name} differs from {SYNTHETIC}'s")


def report(records: Records) -> dict[str, object]:
    """Check 5: the samples at the limits and the real-noise draws, per arm and side."""
    summary: dict[str, object] = {}
    for (arm, side), side_records in records.items():
        real = [record for record in side_records if record["source"] == REAL]
        at_limit = [int(str(record["samples_at_limit"])) for record in side_records]
        summary[f"{arm}/{side}"] = {
            "pairs": len(side_records),
            "real_pairs": len(real),
            "samples_at_limit": sum(at_limit),
            "pairs_with_samples_at_limit": sum(count > 0 for count in at_limit),
            "real_pairs_by_uploader": dict(
                sorted(Counter(str(record["uploader"]) for record in real).items())
            ),
        }
    return summary


def check_pairs(
    root: Path,
    frames: Sequence[Frame],
    split_entries: Sequence[Mapping[str, object]],
    noise_entries: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Run the document's checks on written pairs against their frames, and return the report.

    Raises:
        PairGenerationError: If any of checks 1 to 4 fails.
    """
    records = read_records(root)
    check_counts(root, records, frames)
    check_record_names(records)
    check_clean_frames(root, frames)
    check_sides(records, split_entries, noise_entries)
    check_shared_synthetic(root, records)
    return report(records)


# ---------------------------------------------------------------------------
# File listing and verification
# ---------------------------------------------------------------------------


def _listed_files(root: Path) -> list[Path]:
    """Every file under `root` but the run manifest and the listing, in relative path order.

    Raises:
        PairGenerationError: If an entry is a symbolic link or neither a file nor a directory.
    """
    excluded = {root / RUN_MANIFEST_NAME, root / LISTING_NAME}
    found: list[Path] = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise PairGenerationError(f"{path.relative_to(root)} is a symbolic link")
        if path.is_dir() or path in excluded:
            continue
        if not path.is_file():
            raise PairGenerationError(f"{path.relative_to(root)} is not a regular file")
        found.append(path)
    return sorted(found, key=lambda path: path.relative_to(root).as_posix())


def write_listing(root: Path) -> str:
    """Write `files.sha256` and return its digest.

    The listing holds, in `shasum` format, the SHA-256 of every file under the output directory
    except the run manifest and the listing itself. The rebuilt frames directory is not listed.

    Raises:
        PairGenerationError: If a file cannot be hashed as a regular file.
    """
    lines: list[str] = []
    for path in _listed_files(root):
        digest = file_sha256(path)
        if digest is None:
            raise PairGenerationError(f"{path.relative_to(root)} could not be hashed")
        lines.append(f"{digest}  {path.relative_to(root).as_posix()}\n")
    data = "".join(lines).encode()
    write_atomically(root / LISTING_NAME, data)
    logger.info("Listed %d files in %s", len(lines), root / LISTING_NAME)
    return hashlib.sha256(data).hexdigest()


def parse_listing(data: bytes) -> dict[str, str]:
    """A listing's relative paths and digests, refusing a malformed or unsafe line.

    Raises:
        PairGenerationError: If a line is malformed, a path is absolute or leaves the output,
            or a path is listed twice.
    """
    entries: dict[str, str] = {}
    for line in data.decode().splitlines():
        match = _LISTING_LINE.fullmatch(line)
        if match is None:
            raise PairGenerationError("the file listing has a malformed line")
        digest, name = match.groups()
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts or "." in parts or name in entries:
            raise PairGenerationError(f"the file listing names an unsafe or repeated path {name}")
        entries[name] = digest
    return entries


def _read_regular(path: Path) -> bytes:
    """A regular file's bytes, refusing a symbolic link or a missing file.

    Raises:
        PairGenerationError: If `path` is a symbolic link or not a regular file.
    """
    if path.is_symlink() or not path.is_file():
        raise PairGenerationError(f"{path} is not a regular file")
    return path.read_bytes()


def verify(root: Path, run_sha256: str) -> int:
    """Check that a finished run's files are the files it wrote; return how many were checked.

    The run manifest must have the expected digest, the listing the digest the run manifest
    records, and the files on disk must be exactly the listed ones, each with its listed digest.

    Raises:
        PairGenerationError: If the run manifest or the listing is not the expected one, or a
            file is missing, extra or changed.
    """
    run_bytes = _read_regular(root / RUN_MANIFEST_NAME)
    if hashlib.sha256(run_bytes).hexdigest() != run_sha256:
        raise PairGenerationError("the run manifest is not the expected one")
    listing = _read_regular(root / LISTING_NAME)
    if hashlib.sha256(listing).hexdigest() != json.loads(run_bytes).get(LISTING_FIELD):
        raise PairGenerationError("the file listing is not the one the run manifest records")
    expected = parse_listing(listing)
    found = {path.relative_to(root).as_posix(): path for path in _listed_files(root)}
    if set(found) != set(expected):
        missing, extra = sorted(set(expected) - set(found)), sorted(set(found) - set(expected))
        logger.error("Missing %d listed files, %d extra files", len(missing), len(extra))
        raise PairGenerationError(
            f"files differ from the listing: missing {missing[:5]}, extra {extra[:5]}"
        )
    for name, path in found.items():
        if file_sha256(path) != expected[name]:
            raise PairGenerationError(f"{name} has changed since the run wrote it")
    logger.info("Verified %d files in %s", len(found), root)
    return len(found)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def frame_listing_digest(frames: Sequence[Frame], frame_digests: Mapping[str, str]) -> str:
    """One SHA-256 over the lines `<frame name> <sample digest>`, in the frames' order."""
    listing = "".join(f"{frame.path.name} {frame_digests[frame.path.name]}\n" for frame in frames)
    return hashlib.sha256(listing.encode()).hexdigest()


def check_frame_digest(root: Path, frames: Sequence[Frame]) -> None:
    """The frames' samples still give the frame digest the run manifest recorded.

    Raises:
        PairGenerationError: If there is no run manifest, or the digest differs.
    """
    path = root / RUN_MANIFEST_NAME
    if not path.is_file():
        raise PairGenerationError(f"{path} does not exist; the run did not finish")
    recorded = json.loads(path.read_text()).get("frame_samples_sha256")
    digests = {
        frame.path.name: hashlib.sha256(read_frame(frame)[1].tobytes()).hexdigest()
        for frame in frames
    }
    if frame_listing_digest(frames, digests) != recorded:
        raise PairGenerationError("the frames do not give the run manifest's frame digest")


def run_manifest(
    frames: Sequence[Frame],
    frame_digests: Mapping[str, str],
    noise_entries: Sequence[Mapping[str, object]],
    summary: Mapping[str, object],
    provenance: Mapping[str, object],
    listing_sha256: str,
) -> bytes:
    """The run manifest's bytes: settings, provenance, inputs, the listing, counts and report."""
    document = {
        "description": "Model v2 training and validation pairs (docs/model-v2-pairs.md).",
        "settings": {
            "base_seed": BASE_SEED,
            "variants": VARIANTS,
            "rate_hz": RATE,
            "frame_len": FRAME_LEN,
            "real_share": REAL_SHARE,
            "real_snr_db": list(REAL_SNR_DB),
            "uploader_cap_s": UPLOADER_CAP_S,
            "synthetic": "random_degradation defaults with include_rolloff=False",
            "samples_at_limit": "samples at -1.0 or 1.0 after clipping",
        },
        "provenance": dict(provenance),
        "raw_files": {frame.recording: frame.sha256 for frame in frames},
        "noise_files": {str(entry["file"]): entry["sha256"] for entry in noise_entries},
        "frame_samples_sha256": frame_listing_digest(frames, frame_digests),
        LISTING_FIELD: listing_sha256,
        "checks": dict(summary),
    }
    return (json.dumps(document, indent=1, ensure_ascii=False) + "\n").encode()


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Where a run reads from and writes to, and the manifests' entries."""

    raw_dir: Path
    noise_dir: Path
    frames_dir: Path
    root: Path
    corpus: Sequence[TrainingRecording]
    split_entries: Sequence[Mapping[str, object]]
    noise_entries: Sequence[Mapping[str, object]]


def generate(inputs: Inputs, provenance: Mapping[str, object]) -> dict[str, object]:
    """Make a run: check the inputs, rebuild the frames, then write, check and list the pairs.

    The run manifest is written last, after the checks pass and every file is listed.

    Raises:
        PairGenerationError: If an output directory exists, or an input, a draw or a check
            breaks a rule.
        CleanSplitError: If a raw file is missing, extra or changed.
    """
    for folder in (inputs.frames_dir, inputs.root):
        if folder.exists():
            raise PairGenerationError(f"{folder} exists; a run writes into new directories")
    check_raw(inputs.raw_dir, inputs.corpus, inputs.split_entries)
    frames = build_frames(inputs.raw_dir, inputs.frames_dir, inputs.split_entries)
    counts = frame_counts(frames, inputs.split_entries)
    logger.info(
        "Rebuilt %d frames (%+d from v1's count)", len(frames), counts["difference_from_v1_count"]
    )
    banks = {side: load_noise_bank(inputs.noise_dir, inputs.noise_entries, side) for side in SIDES}
    digests = write_pairs(inputs.root, frames, banks)
    summary = check_pairs(inputs.root, frames, inputs.split_entries, inputs.noise_entries)
    listing_sha256 = write_listing(inputs.root)
    document = run_manifest(
        frames,
        digests,
        inputs.noise_entries,
        {"frames": counts, **summary},
        provenance,
        listing_sha256,
    )
    write_atomically(inputs.root / RUN_MANIFEST_NAME, document)
    logger.info("Wrote %s", inputs.root / RUN_MANIFEST_NAME)
    return summary


def _git(*args: str) -> str:
    """The output of a git command run in this repository's root.

    The root is found from this file, not the working directory, so a run started from
    another directory still records this repository rather than failing or naming another one.
    """
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, cwd=_REPO_ROOT
    ).stdout


def provenance() -> dict[str, object]:
    """The code, platform and packages a run used, and the pinned manifests' digests."""
    return {
        "git_head": _git("rev-parse", "HEAD").strip(),
        "git_tracked_changes": bool(_git("status", "--porcelain", "--untracked-files=no").strip()),
        "platform": f"{sys.platform}_{platform.machine()}",
        "python": platform.python_version(),
        "packages": {name: metadata.version(name) for name in VERSIONED_PACKAGES},
        "clean_split_manifest_sha256": clean_split.PINNED_MANIFEST_SHA256,
        "noise_manifest_sha256": vinyl.PINNED_MANIFEST_SHA256,
    }


def _parser() -> argparse.ArgumentParser:
    """The command line: `generate` makes a run, `check` checks one, `verify` rehashes one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("generate")
    for name in ("--raw-dir", "--noise-dir", "--frames-dir", "--output"):
        make.add_argument(name, type=Path, required=True)
    check = commands.add_parser("check")
    for name in ("--output", "--frames-dir"):
        check.add_argument(name, type=Path, required=True)
    rehash = commands.add_parser("verify")
    rehash.add_argument("--output", type=Path, required=True)
    rehash.add_argument("--run-sha256", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Generate the pairs into new directories, or check or verify pairs already written."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    if args.command == "verify":
        count = verify(args.output, args.run_sha256)
        print(f"v2_pairs: verified {count} files in {args.output}")
        return 0
    if args.command == "check":
        split_entries = clean_split.load_manifest()
        frames = frames_of(args.frames_dir, split_entries)
        summary = check_pairs(args.output, frames, split_entries, vinyl.load_manifest())
        check_frame_digest(args.output, frames)
        print(json.dumps(summary, indent=1))
        return 0
    for folder in (args.frames_dir, args.output):
        if folder.exists():
            print(f"v2_pairs: {folder} exists; a run writes into new directories")
            return 1
    inputs = Inputs(
        raw_dir=args.raw_dir,
        noise_dir=args.noise_dir,
        frames_dir=args.frames_dir,
        root=args.output,
        corpus=load_training_manifest(),
        split_entries=clean_split.load_manifest(),
        noise_entries=vinyl.load_manifest(),
    )
    print(json.dumps(generate(inputs, provenance()), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
