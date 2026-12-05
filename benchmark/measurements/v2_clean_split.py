"""The performer split of model v2's clean recordings into training and validation.

`docs/model-v2-pairs.md` fixes the rule this module applies. The clean audio is the 145
recordings of `benchmark/manifests/training_corpus.json`, and each one is on the side its
performer is on: every recording whose `artist` tag is the validation performer is
validation, and every other recording is training, so no performer is on both sides. The
manifest is written once to a tracked file, and `load_manifest` refuses any manifest whose
digest is not the pinned one.

Build the manifest from the repository root under Python's isolated mode; the project is not
installed in its environment, so the launcher adds only the repository root to `sys.path`:

    .venv/bin/python -I -c 'import runpy, sys; sys.path.insert(0, sys.argv[1]); \
sys.argv = ["v2_clean_split", *sys.argv[2:]]; \
runpy.run_module("benchmark.measurements.v2_clean_split", run_name="__main__")' \
"$PWD" --raw-dir data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import soundfile as sf

from benchmark.atomic_write import write_atomically
from benchmark.run_preconditions import file_sha256
from benchmark.training_corpus import TrainingRecording, corpus_sha256, load_training_manifest

__all__ = [
    "CleanSplitError",
    "build_entries",
    "check_entries",
    "load_manifest",
    "parse_manifest",
    "side_for",
]

logger = logging.getLogger(__name__)

VALIDATION_PERFORMER = "Shelley Katz"
MANIFEST_PATH = Path(__file__).resolve().parents[1] / "manifests" / "v2_clean_split.json"
# Set from the manifest written by `main`; a manifest with any other digest is refused.
PINNED_MANIFEST_SHA256 = (
    "11da76e1f7f03207da005ec503379862c5723ee73cb66b9eec9a09eafdba1555"  # pragma: allowlist secret
)
VALIDATION = "validation"
TRAINING = "training"
ENTRY_FIELDS = ("filename", "sha256", "artist", "side")
DOCUMENT_FIELDS = ("description", "validation_performer", "corpus_sha256", "recordings")


class CleanSplitError(ValueError):
    """Raised when the raw recordings or the split manifest cannot be used."""


def side_for(artist: str) -> str:
    """The side a recording with this artist tag is on."""
    return VALIDATION if artist == VALIDATION_PERFORMER else TRAINING


def _check_corpus_match(
    entries: Sequence[Mapping[str, object]], corpus: Sequence[TrainingRecording]
) -> None:
    """Refuse entries that are not exactly the corpus's recordings, each once."""
    names = [str(entry["filename"]) for entry in entries]
    if len(set(names)) != len(names):
        raise CleanSplitError("two entries share a filename")
    named = {str(entry["filename"]): entry["sha256"] for entry in entries}
    expected = {recording.filename: recording.sha256 for recording in corpus}
    if set(named) != set(expected):
        extra = sorted(set(named) - set(expected))
        missing = sorted(set(expected) - set(named))
        raise CleanSplitError(f"entries differ from the corpus: extra {extra}, missing {missing}")
    for name, digest in named.items():
        if digest != expected[name]:
            raise CleanSplitError(f"{name} has another digest than the corpus records")


def check_entries(
    entries: Sequence[Mapping[str, object]], corpus: Sequence[TrainingRecording]
) -> None:
    """Check manifest entries against every rule a stored split must meet.

    Raises:
        CleanSplitError: If the entries are not exactly the corpus, an artist tag is empty,
            a recording is not on its performer's side, or a side is empty.
    """
    for entry in entries:
        if tuple(entry) != ENTRY_FIELDS:
            raise CleanSplitError(f"entry {entry.get('filename')} has the wrong fields")
        artist = entry["artist"]
        if not isinstance(artist, str) or not artist.strip():
            raise CleanSplitError(f"{entry['filename']} has no artist tag")
        if entry["side"] != side_for(artist):
            raise CleanSplitError(f"{entry['filename']} is not on the side its performer is on")
    _check_corpus_match(entries, corpus)
    sides = {entry["side"] for entry in entries}
    if sides != {VALIDATION, TRAINING}:
        raise CleanSplitError(f"the split must have both sides, got {sorted(map(str, sides))}")


def parse_manifest(raw: bytes, corpus: Sequence[TrainingRecording]) -> list[dict[str, object]]:
    """A manifest's entries, checked against the corpus.

    Raises:
        CleanSplitError: If the manifest is malformed, names another performer or corpus,
            or an entry breaks a rule.
    """
    document = json.loads(raw)
    if not isinstance(document, dict) or tuple(document) != DOCUMENT_FIELDS:
        raise CleanSplitError("the manifest has the wrong fields")
    if document["validation_performer"] != VALIDATION_PERFORMER:
        raise CleanSplitError("the manifest names another validation performer")
    if document["corpus_sha256"] != corpus_sha256({r.filename: r.sha256 for r in corpus}):
        raise CleanSplitError("the manifest was made for another training corpus")
    entries = document["recordings"]
    check_entries(entries, corpus)
    return [dict(entry) for entry in entries]


def load_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, object]]:
    """The frozen manifest, refused unless its bytes have the pinned digest.

    Raises:
        CleanSplitError: If the manifest's digest is not the pinned one, or it is malformed.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PINNED_MANIFEST_SHA256:
        logger.error("Manifest %s has digest %s, not the pinned one", path, digest)
        raise CleanSplitError(f"manifest digest {digest} is not the pinned one")
    return parse_manifest(raw, load_training_manifest())


def _raw_files(raw_dir: Path, corpus: Sequence[TrainingRecording]) -> dict[str, Path]:
    """Each corpus recording's file, refusing any missing or extra entry in *raw_dir*."""
    names = {recording.filename for recording in corpus}
    found: dict[str, Path] = {}
    for path in sorted(raw_dir.iterdir()):
        if path.name not in names or not path.is_file():
            raise CleanSplitError(f"{path.name} is not a training corpus recording")
        found[path.name] = path
    missing = sorted(names - set(found))
    if missing:
        raise CleanSplitError(f"no file for {missing}")
    return found


def _entry(recording: TrainingRecording, path: Path) -> dict[str, object]:
    """One manifest entry, from a corpus recording and its file, digest checked."""
    digest = file_sha256(path)
    if digest != recording.sha256:
        logger.error("%s has digest %s, the corpus records %s", path, digest, recording.sha256)
        raise CleanSplitError(f"{recording.filename} has another digest than the corpus records")
    with sf.SoundFile(str(path)) as audio:
        artist = audio.artist
    if not artist.strip():
        raise CleanSplitError(f"{recording.filename} has no artist tag")
    return {
        "filename": recording.filename,
        "sha256": digest,
        "artist": artist,
        "side": side_for(artist),
    }


def build_entries(raw_dir: Path, corpus: Sequence[TrainingRecording]) -> list[dict[str, object]]:
    """The manifest entries, in corpus order, for every corpus recording in *raw_dir*.

    Raises:
        CleanSplitError: If a file is missing, extra or changed, an artist tag is empty, or a
            side is empty.
    """
    files = _raw_files(raw_dir, corpus)
    entries = [_entry(recording, files[recording.filename]) for recording in corpus]
    check_entries(entries, corpus)
    performers = Counter(str(entry["artist"]) for entry in entries)
    logger.info(
        "Built %d recordings from %d performers: %d in validation (%s)",
        len(entries),
        len(performers),
        performers[VALIDATION_PERFORMER],
        VALIDATION_PERFORMER,
    )
    return entries


def manifest_bytes(
    entries: Sequence[Mapping[str, object]], corpus: Sequence[TrainingRecording]
) -> bytes:
    """The manifest's bytes: the rule, the corpus digest and the entries."""
    document = {
        "description": ("Performer split of model v2's clean recordings (docs/model-v2-pairs.md)."),
        "validation_performer": VALIDATION_PERFORMER,
        "corpus_sha256": corpus_sha256({r.filename: r.sha256 for r in corpus}),
        "recordings": list(entries),
    }
    return (json.dumps(document, indent=1, ensure_ascii=False) + "\n").encode()


def main(argv: Sequence[str] | None = None) -> int:
    """Write the manifest once; refuse when it already exists."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if MANIFEST_PATH.exists():
        print(f"v2_clean_split: {MANIFEST_PATH} exists; it is written once")
        return 1
    corpus = load_training_manifest()
    raw = manifest_bytes(build_entries(args.raw_dir, corpus), corpus)
    write_atomically(MANIFEST_PATH, raw)
    print(f"v2_clean_split: wrote {MANIFEST_PATH} sha256 {hashlib.sha256(raw).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
