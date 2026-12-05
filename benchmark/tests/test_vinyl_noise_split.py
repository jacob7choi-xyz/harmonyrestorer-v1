"""Tests for the manifest and uploader split of the Freesound vinyl training noise."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmark.measurements import vinyl_noise_split as vinyl

RATE = 8000


def _record(sound_id: int, uploader: str) -> dict[str, object]:
    """A stage A pass record shaped as the screening wrote it."""
    return {
        "freesound_id": sound_id,
        "uploader": uploader,
        "title": f"clip {sound_id}",
        "url": f"https://freesound.org/people/{uploader}/sounds/{sound_id}/",
        "licences": ["creativecommons.org/publicdomain/zero/1.0/"],
        "checked_on": "2026-11-26",
        "decision": "pass",
        "summary": "A record's run-out groove.",
    }


def _write_clip(folder: Path, sound_id: int, uploader: str, seconds: float) -> None:
    """A short noise WAV named as Freesound names its downloads."""
    samples = np.random.default_rng(sound_id).normal(0, 0.01, int(seconds * RATE))
    sf.write(folder / f"{sound_id}__{uploader.lower()}__clip.wav", samples, RATE)


# Ten uploaders of 10 seconds each, so validation can hold one or two of them (10% to 20%).
UPLOADERS = tuple(f"uploader{index}" for index in range(10))


@pytest.fixture
def screened(tmp_path: Path) -> tuple[list[dict[str, object]], Path]:
    """A stage A record of ten passes, one rejection, and the passes' files."""
    folder = tmp_path / "noise"
    folder.mkdir()
    records = [_record(100 + index, name) for index, name in enumerate(UPLOADERS)]
    for record in records:
        _write_clip(folder, int(str(record["freesound_id"])), str(record["uploader"]), 10.0)
    rejected = _record(999, "someone") | {"decision": "reject"}
    return [*records, rejected], folder


class TestSplitUploaders:
    """Validation takes whole uploaders, by the seeded order, within the share bounds."""

    def test_the_same_seed_gives_the_same_split_whatever_the_input_order(self) -> None:
        durations = dict.fromkeys(UPLOADERS, 10.0)
        first = vinyl.split_uploaders(durations, 7)
        reversed_input = dict(reversed(list(durations.items())))
        assert vinyl.split_uploaders(reversed_input, 7) == first
        assert len(first) == 1
        # Seeds 7 and 8 put different uploaders first, and the first one taken ends the pass.
        assert vinyl.split_uploaders(durations, 8) != first

    def test_an_uploader_that_would_pass_the_maximum_is_skipped(self) -> None:
        durations = {"big": 50.0} | {f"small{index}": 5.0 for index in range(10)}
        # Seed 2 orders one small uploader, then big, so big is reached and must be skipped
        # before a second small uploader brings validation to the minimum.
        taken = vinyl.split_uploaders(durations, 2)
        assert "big" not in taken
        assert len(taken) == 2
        assert sum(durations[name] for name in taken) == 10.0

    def test_a_split_that_cannot_reach_the_minimum_is_refused(self) -> None:
        with pytest.raises(vinyl.VinylNoiseError, match="below the minimum"):
            vinyl.split_uploaders({"one": 95.0, "two": 5.0}, 1)


class TestBuildEntries:
    """The builder reads every pass's file and refuses anything the rules leave out."""

    def test_entries_hold_the_file_digest_and_a_valid_split(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        records, folder = screened
        entries = vinyl.build_entries(records, folder)
        assert [entry["freesound_id"] for entry in entries] == list(range(100, 110))
        path = folder / str(entries[0]["file"])
        assert entries[0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert entries[0]["frames"] == 10 * RATE
        assert all(entry["stage_b"] == vinyl.STAGE_B_NOT_LISTENED for entry in entries)
        assert sum(entry["split"] == vinyl.VALIDATION for entry in entries) == 1

    def test_an_extra_file_is_refused(self, screened: tuple[list[dict[str, object]], Path]) -> None:
        records, folder = screened
        _write_clip(folder, 999, "someone", 1.0)
        with pytest.raises(vinyl.VinylNoiseError, match="not a stage A pass's file"):
            vinyl.build_entries(records, folder)

    def test_a_missing_file_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        records, folder = screened
        next(folder.glob("105__*")).unlink()
        with pytest.raises(vinyl.VinylNoiseError, match=r"no file for clips \[105\]"):
            vinyl.build_entries(records, folder)

    def test_a_pass_without_only_the_cc0_licence_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        records, folder = screened
        records[0]["licences"] = ["creativecommons.org/licenses/by/4.0/"]
        with pytest.raises(vinyl.VinylNoiseError, match="only the CC0 licence"):
            vinyl.build_entries(records, folder)

    @pytest.mark.parametrize("sound_id", sorted(vinyl.EVALUATION_IDS))
    def test_an_evaluation_clip_id_is_refused(self, tmp_path: Path, sound_id: int) -> None:
        _write_clip(tmp_path, sound_id, "anyone", 1.0)
        with pytest.raises(vinyl.VinylNoiseError, match="evaluation clip"):
            vinyl.build_entries([_record(sound_id, "anyone")], tmp_path)

    def test_an_excluded_uploader_is_refused_whatever_the_case(self, tmp_path: Path) -> None:
        _write_clip(tmp_path, 5, "HifiJohn", 1.0)
        with pytest.raises(vinyl.VinylNoiseError, match="excluded uploader"):
            vinyl.build_entries([_record(5, "HifiJohn")], tmp_path)


class TestCheckEntries:
    """A stored manifest is refused if any entry or the split breaks a rule."""

    def test_an_evaluation_digest_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        entries[0]["sha256"] = sorted(vinyl.EVALUATION_SHA256)[0]
        with pytest.raises(vinyl.VinylNoiseError, match="evaluation clip"):
            vinyl.check_entries(entries)

    def test_another_stage_b_value_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        entries[0]["stage_b"] = "pass"
        with pytest.raises(vinyl.VinylNoiseError, match="another licence or stage B"):
            vinyl.check_entries(entries)

    def test_a_shared_digest_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        entries[1]["sha256"] = entries[0]["sha256"]
        with pytest.raises(vinyl.VinylNoiseError, match="share a sha256"):
            vinyl.check_entries(entries)

    def test_a_shared_freesound_id_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        entries[1]["freesound_id"] = entries[0]["freesound_id"]
        with pytest.raises(vinyl.VinylNoiseError, match="share a freesound_id"):
            vinyl.check_entries(entries)

    def test_an_uploader_on_both_sides_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        validation = next(e for e in entries if e["split"] == vinyl.VALIDATION)
        training = next(e for e in entries if e["split"] == vinyl.TRAINING)
        training["uploader"] = validation["uploader"]
        with pytest.raises(vinyl.VinylNoiseError, match="both validation and training"):
            vinyl.check_entries(entries)

    def test_a_split_other_than_the_rule_gives_is_refused(
        self, screened: tuple[list[dict[str, object]], Path]
    ) -> None:
        entries = vinyl.build_entries(*screened)
        taken = next(e for e in entries if e["split"] == vinyl.VALIDATION)
        other = next(e for e in entries if e["split"] == vinyl.TRAINING)
        taken["split"], other["split"] = vinyl.TRAINING, vinyl.VALIDATION
        with pytest.raises(vinyl.VinylNoiseError, match="not on the side the rule gives"):
            vinyl.check_entries(entries)


class TestTrackedManifest:
    """The tracked manifest is the pinned one and meets every rule."""

    def test_the_tracked_manifest_loads_with_the_accepted_clips(self) -> None:
        entries = vinyl.load_manifest()
        assert len(entries) == 38
        assert all(entry["licence"] == vinyl.CC0_LICENCE for entry in entries)
        assert all(entry["stage_b"] == vinyl.STAGE_B_NOT_LISTENED for entry in entries)
        document = json.loads(vinyl.MANIFEST_PATH.read_bytes())
        share = document["validation_duration_s"] / document["total_duration_s"]
        assert vinyl.VALIDATION_MIN_SHARE <= share <= vinyl.VALIDATION_MAX_SHARE

    def test_a_manifest_with_another_digest_is_refused(self, tmp_path: Path) -> None:
        changed = tmp_path / "manifest.json"
        changed.write_bytes(vinyl.MANIFEST_PATH.read_bytes() + b"\n")
        with pytest.raises(vinyl.VinylNoiseError, match="not the pinned one"):
            vinyl.load_manifest(changed)
