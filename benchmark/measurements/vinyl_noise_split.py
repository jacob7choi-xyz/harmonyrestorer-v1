"""The manifest and uploader split of the Freesound vinyl noise that model v2 may train on.

`docs/model-v2-noise.md` fixes the rules this module applies. Each clip that passed stage A
of the screening gets one manifest entry, built from its stage A record and from the
downloaded file itself; the split puts whole uploaders into validation or training, so no
uploader's clips are on both sides. The manifest is written once to a tracked file, and
`load_manifest` refuses any manifest whose digest is not the pinned one.

The downloaded files are untrusted. Build the manifest from the repository root under
Python's isolated mode; the project is not installed in its environment, so the launcher
adds only the repository root to `sys.path`:

    .venv/bin/python -I -c 'import runpy, sys; sys.path.insert(0, sys.argv[1]); \
sys.argv = ["vinyl_noise_split", *sys.argv[2:]]; \
runpy.run_module("benchmark.measurements.vinyl_noise_split", run_name="__main__")' \
"$PWD" --stage-a data/noise_screening_1/stage_a.json --noise-dir data/noise_freesound_cc0_train

> **Note:** No one has listened to these clips (stage B was not done, by the author's
> decision on 2026-12-04), and every entry says so. Music, speech or other sounds their pages
> do not mention may be in them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmark.atomic_write import write_atomically

__all__ = [
    "VinylNoiseError",
    "build_entries",
    "check_entries",
    "load_manifest",
    "parse_manifest",
    "split_uploaders",
]

logger = logging.getLogger(__name__)

SPLIT_SEED = 20261127
VALIDATION_MIN_SHARE = 0.10
VALIDATION_MAX_SHARE = 0.20
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifests" / "freesound_vinyl_noise.json"
# Set from the manifest written by `main`; a manifest with any other digest is refused.
PINNED_MANIFEST_SHA256 = (
    "b21bf61a0dbb46c69bed92946893d4e52a5ffa28e3646d0151dc4877173da726"  # pragma: allowlist secret
)
CC0_LICENCE = "https://creativecommons.org/publicdomain/zero/1.0/"
STAGE_B_NOT_LISTENED = "not listened (author's decision, 2026-12-04)"
VALIDATION = "validation"
TRAINING = "training"
# The three Phase 0 evaluation clips (docs/model-v2-noise.md, exclusions 2 and 3).
EVALUATION_IDS = frozenset({244676, 341761, 481811})
EVALUATION_SHA256 = frozenset(
    {
        "4cc24d61ff8efd4c15f65ff437f34c332cf7912648eb7749cb98ea5c571b779a",  # pragma: allowlist secret
        "cf4d06dcdb0abd0d2ae5a86ba6b8ae3f4428721affca8e74ffb6064ca231b17c",  # pragma: allowlist secret
        "fb52004ad0b9158aa0fb8e6e6f2d8d3ebac0ce557cc989458822f2822ffd907c",  # pragma: allowlist secret
    }
)
EXCLUDED_UPLOADERS = frozenset({"hifijohn", "nervousneal", "notsawry"})
ENTRY_FIELDS = (
    "freesound_id",
    "url",
    "uploader",
    "title",
    "licence",
    "licence_checked_on",
    "stage_a_summary",
    "stage_b",
    "file",
    "bytes",
    "sha256",
    "format",
    "sample_rate_hz",
    "channels",
    "frames",
    "duration_s",
    "split",
)
_FILE_ID = re.compile(r"^(\d+)__")


class VinylNoiseError(ValueError):
    """Raised when the screening record, the noise files or the manifest cannot be used."""


def split_uploaders(durations: Mapping[str, float], seed: int = SPLIT_SEED) -> frozenset[str]:
    """The uploaders taken into validation, by the rule in docs/model-v2-noise.md.

    Uploaders are sorted by code point and permuted with the seed. In that order, an uploader
    is taken if validation stays at or below the maximum share of the total duration; the
    pass stops once validation holds at least the minimum share.

    Raises:
        VinylNoiseError: If the pass ends with validation below the minimum share.
    """
    uploaders = sorted(durations)
    total = sum(durations.values())
    if total <= 0:
        raise VinylNoiseError("no noise duration to split")
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(uploaders))
    taken: set[str] = set()
    held = 0.0
    for index in order:
        uploader = uploaders[int(index)]
        if held + durations[uploader] <= VALIDATION_MAX_SHARE * total:
            taken.add(uploader)
            held += durations[uploader]
        if held >= VALIDATION_MIN_SHARE * total:
            return frozenset(taken)
    raise VinylNoiseError(
        f"validation ends at {held / total:.3f} of the duration, below the minimum"
    )


def _uploader_durations(entries: Sequence[Mapping[str, object]]) -> dict[str, float]:
    """Each uploader's total duration in seconds, from frames and sample rate."""
    durations: dict[str, float] = {}
    for entry in entries:
        seconds = int(str(entry["frames"])) / int(str(entry["sample_rate_hz"]))
        uploader = str(entry["uploader"])
        durations[uploader] = durations.get(uploader, 0.0) + seconds
    return durations


def _refuse_excluded(entry: Mapping[str, object]) -> None:
    """Refuse an evaluation clip, by ID or digest, and an excluded uploader's clip."""
    if entry["freesound_id"] in EVALUATION_IDS or entry["sha256"] in EVALUATION_SHA256:
        raise VinylNoiseError(f"clip {entry['freesound_id']} is an evaluation clip")
    if str(entry["uploader"]).casefold() in EXCLUDED_UPLOADERS:
        raise VinylNoiseError(f"clip {entry['freesound_id']} is from an excluded uploader")


def check_entries(entries: Sequence[Mapping[str, object]]) -> None:
    """Check manifest entries against every rule a stored split must meet.

    Raises:
        VinylNoiseError: If any entry breaks a rule, or the split is not the one the rule gives.
    """
    for entry in entries:
        if tuple(entry) != ENTRY_FIELDS:
            raise VinylNoiseError(f"entry {entry.get('freesound_id')} has the wrong fields")
        _refuse_excluded(entry)
        if entry["licence"] != CC0_LICENCE or entry["stage_b"] != STAGE_B_NOT_LISTENED:
            raise VinylNoiseError(f"clip {entry['freesound_id']} has another licence or stage B")
    for field in ("freesound_id", "sha256", "file"):
        if len({entry[field] for entry in entries}) != len(entries):
            raise VinylNoiseError(f"two entries share a {field}")
    sides: dict[str, set[object]] = {}
    for entry in entries:
        sides.setdefault(str(entry["uploader"]), set()).add(entry["split"])
    if any(len(side) != 1 for side in sides.values()):
        raise VinylNoiseError("an uploader has clips in both validation and training")
    expected = split_uploaders(_uploader_durations(entries))
    for entry in entries:
        if entry["split"] != (VALIDATION if entry["uploader"] in expected else TRAINING):
            raise VinylNoiseError(f"clip {entry['freesound_id']} is not on the side the rule gives")


def parse_manifest(raw: bytes) -> list[dict[str, object]]:
    """A manifest's entries, checked.

    Raises:
        VinylNoiseError: If the manifest is malformed or an entry breaks a rule.
    """
    document = json.loads(raw)
    if document.get("seed") != SPLIT_SEED:
        raise VinylNoiseError("the manifest's seed is not the fixed one")
    entries = document["clips"]
    check_entries(entries)
    return [dict(entry) for entry in entries]


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, object]]:
    """The frozen manifest, refused unless its bytes have the pinned digest.

    Raises:
        VinylNoiseError: If the manifest's digest is not the pinned one, or it is malformed.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PINNED_MANIFEST_SHA256:
        logger.error("Manifest %s has digest %s, not the pinned one", path, digest)
        raise VinylNoiseError(f"manifest digest {digest} is not the pinned one")
    return parse_manifest(raw)


def _file_sha256(path: Path) -> str:
    """The SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _passes(stage_a: Sequence[Mapping[str, object]]) -> dict[int, Mapping[str, object]]:
    """The stage A passes by Freesound ID, each checked to show only the CC0 licence."""
    passes = {int(str(r["freesound_id"])): r for r in stage_a if r["decision"] == "pass"}
    for sound_id, record in passes.items():
        if record["licences"] != [CC0_LICENCE.removeprefix("https://")]:
            raise VinylNoiseError(f"pass {sound_id} does not show only the CC0 licence")
    return passes


def _files_by_id(noise_dir: Path, ids: frozenset[int]) -> dict[int, Path]:
    """Each pass's downloaded file, refusing any missing, extra or doubled file."""
    found: dict[int, Path] = {}
    for path in sorted(noise_dir.iterdir()):
        match = _FILE_ID.match(path.name)
        if match is None or int(match.group(1)) not in ids or not path.is_file():
            raise VinylNoiseError(f"{path.name} is not a stage A pass's file")
        if int(match.group(1)) in found:
            raise VinylNoiseError(f"two files for clip {match.group(1)}")
        found[int(match.group(1))] = path
    missing = sorted(ids - set(found))
    if missing:
        raise VinylNoiseError(f"no file for clips {missing}")
    return found


def _entry(record: Mapping[str, object], path: Path) -> dict[str, object]:
    """One manifest entry, without its split, from a stage A record and its file."""
    info = sf.info(str(path))
    return {
        "freesound_id": int(str(record["freesound_id"])),
        "url": record["url"],
        "uploader": record["uploader"],
        "title": record["title"],
        "licence": CC0_LICENCE,
        "licence_checked_on": record["checked_on"],
        "stage_a_summary": record["summary"],
        "stage_b": STAGE_B_NOT_LISTENED,
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
        "format": f"{info.format} {info.subtype}",
        "sample_rate_hz": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
        "duration_s": round(info.frames / info.samplerate, 6),
    }


def build_entries(
    stage_a: Sequence[Mapping[str, object]], noise_dir: Path
) -> list[dict[str, object]]:
    """The manifest entries, with their split, for every stage A pass and its file.

    Raises:
        VinylNoiseError: If a file is missing or extra, a licence is not CC0, a clip is excluded,
            or the split ends below the minimum share.
    """
    passes = _passes(stage_a)
    files = _files_by_id(noise_dir, frozenset(passes))
    entries = [_entry(passes[sound_id], files[sound_id]) for sound_id in sorted(passes)]
    for entry in entries:
        _refuse_excluded(entry)
    durations = _uploader_durations(entries)
    validation = split_uploaders(durations)
    for entry in entries:
        entry["split"] = VALIDATION if entry["uploader"] in validation else TRAINING
    check_entries(entries)
    logger.info(
        "Built %d clips from %d uploaders: %d uploaders in validation, holding %.3f of %.1f s",
        len(entries),
        len(durations),
        len(validation),
        sum(durations[name] for name in validation) / sum(durations.values()),
        sum(durations.values()),
    )
    return entries


def manifest_bytes(entries: Sequence[Mapping[str, object]], stage_a_sha256: str) -> bytes:
    """The manifest's bytes: the rule, the screening record's digest and the entries."""
    durations = _uploader_durations(entries)
    held = sum(
        durations[u] for u in {str(e["uploader"]) for e in entries if e["split"] == VALIDATION}
    )
    document = {
        "description": "Freesound CC0 vinyl noise for model v2 training (docs/model-v2-noise.md).",
        "seed": SPLIT_SEED,
        "validation_share_bounds": [VALIDATION_MIN_SHARE, VALIDATION_MAX_SHARE],
        "source": [{"file": "stage_a.json", "sha256": stage_a_sha256}],
        "total_duration_s": round(sum(durations.values()), 6),
        "validation_duration_s": round(held, 6),
        "clips": list(entries),
    }
    return (json.dumps(document, indent=1, ensure_ascii=False) + "\n").encode()


def main(argv: Sequence[str] | None = None) -> int:
    """Write the manifest once; refuse when it already exists."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if MANIFEST_PATH.exists():
        print(f"vinyl_noise_split: {MANIFEST_PATH} exists; it is written once")
        return 1
    stage_a_raw = args.stage_a.read_bytes()
    entries = build_entries(json.loads(stage_a_raw), args.noise_dir)
    raw = manifest_bytes(entries, hashlib.sha256(stage_a_raw).hexdigest())
    write_atomically(MANIFEST_PATH, raw)
    print(f"vinyl_noise_split: wrote {MANIFEST_PATH} sha256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
