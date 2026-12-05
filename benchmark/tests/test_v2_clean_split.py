"""Tests for the performer split of model v2's clean recordings."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmark.measurements import v2_clean_split as split
from benchmark.training_corpus import TrainingRecording, load_training_manifest

RATE = 8000
# Two validation recordings and three training ones from two other performers.
ARTISTS = {
    "a.flac": split.VALIDATION_PERFORMER,
    "b.flac": split.VALIDATION_PERFORMER,
    "c.flac": "Orchestra",
    "d.flac": "Orchestra",
    "e.flac": "Quartet",
}


def _write(path: Path, artist: str, seed: int) -> None:
    """A short FLAC file carrying *artist* as its artist tag."""
    samples = np.random.default_rng(seed).normal(0, 0.01, RATE // 10)
    with sf.SoundFile(str(path), "w", RATE, 1, format="FLAC") as audio:
        audio.artist = artist
        audio.write(samples)


def _corpus(folder: Path) -> list[TrainingRecording]:
    """The corpus records of the files in *folder*, in sorted filename order."""
    return [
        TrainingRecording(
            filename=path.name,
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in sorted(folder.iterdir())
    ]


@pytest.fixture
def raw(tmp_path: Path) -> tuple[Path, list[TrainingRecording]]:
    """Five tagged recordings and the corpus records naming them."""
    folder = tmp_path / "raw"
    folder.mkdir()
    for seed, (name, artist) in enumerate(ARTISTS.items()):
        _write(folder / name, artist, seed)
    return folder, _corpus(folder)


class TestBuildEntries:
    """The builder reads every corpus file and puts it on its performer's side."""

    def test_each_recording_is_on_its_performers_side(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        sides = {entry["filename"]: entry["side"] for entry in entries}
        assert sides == {
            "a.flac": split.VALIDATION,
            "b.flac": split.VALIDATION,
            "c.flac": split.TRAINING,
            "d.flac": split.TRAINING,
            "e.flac": split.TRAINING,
        }
        assert [entry["sha256"] for entry in entries] == [r.sha256 for r in corpus]

    def test_a_changed_file_is_refused(self, raw: tuple[Path, list[TrainingRecording]]) -> None:
        folder, corpus = raw
        _write(folder / "c.flac", "Orchestra", 99)
        with pytest.raises(split.CleanSplitError, match=r"c\.flac has another digest"):
            split.build_entries(folder, corpus)

    def test_an_extra_file_is_refused(self, raw: tuple[Path, list[TrainingRecording]]) -> None:
        folder, corpus = raw
        _write(folder / "f.flac", "Orchestra", 5)
        with pytest.raises(split.CleanSplitError, match=r"f\.flac is not a training corpus"):
            split.build_entries(folder, corpus)

    def test_a_missing_file_is_refused(self, raw: tuple[Path, list[TrainingRecording]]) -> None:
        folder, corpus = raw
        (folder / "d.flac").unlink()
        with pytest.raises(split.CleanSplitError, match=r"no file for \['d\.flac'\]"):
            split.build_entries(folder, corpus)

    def test_a_recording_without_an_artist_tag_is_refused(self, tmp_path: Path) -> None:
        sf.write(tmp_path / "x.flac", np.zeros(RATE // 10), RATE)
        _write(tmp_path / "y.flac", split.VALIDATION_PERFORMER, 1)
        with pytest.raises(split.CleanSplitError, match=r"x\.flac has no artist tag"):
            split.build_entries(tmp_path, _corpus(tmp_path))

    def test_a_split_without_validation_is_refused(self, tmp_path: Path) -> None:
        _write(tmp_path / "x.flac", "Orchestra", 1)
        with pytest.raises(split.CleanSplitError, match="must have both sides"):
            split.build_entries(tmp_path, _corpus(tmp_path))


class TestCheckEntries:
    """A stored split is refused if it is not exactly the corpus on its performers' sides."""

    def test_a_recording_on_the_wrong_side_is_refused(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        entries[2]["side"] = split.VALIDATION
        with pytest.raises(split.CleanSplitError, match="not on the side its performer"):
            split.check_entries(entries, corpus)

    def test_a_missing_recording_is_refused(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        with pytest.raises(split.CleanSplitError, match=r"missing \['e\.flac'\]"):
            split.check_entries(entries[:-1], corpus)

    def test_a_doubled_recording_is_refused(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        with pytest.raises(split.CleanSplitError, match="share a filename"):
            split.check_entries([*entries, dict(entries[-1])], corpus)

    def test_another_digest_than_the_corpus_is_refused(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        entries[0]["sha256"] = "0" * 64
        with pytest.raises(split.CleanSplitError, match=r"a\.flac has another digest"):
            split.check_entries(entries, corpus)


class TestParseManifest:
    """A manifest naming another performer or corpus is refused."""

    def test_another_validation_performer_is_refused(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        document = json.loads(split.manifest_bytes(split.build_entries(folder, corpus), corpus))
        document["validation_performer"] = "Orchestra"
        with pytest.raises(split.CleanSplitError, match="another validation performer"):
            split.parse_manifest(json.dumps(document).encode(), corpus)

    def test_another_corpus_is_refused(self, raw: tuple[Path, list[TrainingRecording]]) -> None:
        folder, corpus = raw
        raw_bytes = split.manifest_bytes(split.build_entries(folder, corpus), corpus)
        with pytest.raises(split.CleanSplitError, match="another training corpus"):
            split.parse_manifest(raw_bytes, corpus[:-1])

    def test_a_written_manifest_parses_back_to_its_entries(
        self, raw: tuple[Path, list[TrainingRecording]]
    ) -> None:
        folder, corpus = raw
        entries = split.build_entries(folder, corpus)
        assert split.parse_manifest(split.manifest_bytes(entries, corpus), corpus) == entries


class TestTrackedManifest:
    """The tracked manifest is the pinned one and splits the 145 recordings by performer."""

    def test_the_tracked_manifest_loads_with_the_validation_performer_alone(self) -> None:
        entries = split.load_manifest()
        corpus = load_training_manifest()
        assert [entry["filename"] for entry in entries] == [r.filename for r in corpus]
        # The four performers and counts in docs/model-v2-pairs.md; a variant spelling of
        # the validation performer would show here as a fifth artist on the training side.
        assert Counter((entry["artist"], entry["side"]) for entry in entries) == {
            ("Czech National Symphony Orchestra", split.TRAINING): 58,
            ("Paul Pitman", split.TRAINING): 26,
            ("Musopen String Quartet", split.TRAINING): 29,
            (split.VALIDATION_PERFORMER, split.VALIDATION): 32,
        }

    def test_a_manifest_with_another_digest_is_refused(self, tmp_path: Path) -> None:
        changed = tmp_path / "manifest.json"
        changed.write_bytes(split.MANIFEST_PATH.read_bytes() + b"\n")
        with pytest.raises(split.CleanSplitError, match="not the pinned one"):
            split.load_manifest(changed)
