"""Tests for model v2's pair generator."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmark.measurements import v2_clean_split as clean_split
from benchmark.training_corpus import TrainingRecording
from dataset import v2_pairs as pairs
from dataset.noise import random_degradation
from dataset.torch_dataset import AnalogAudioDataset

RATE = pairs.RATE
NOISE_RATE = 8000
TRAINING = clean_split.TRAINING
VALIDATION = clean_split.VALIDATION
# One validation recording and two training ones, each 4.5 s, so two frames each.
RECORDINGS = {
    "katz__aria.flac": clean_split.VALIDATION_PERFORMER,
    "cnso__one.flac": "Orchestra",
    "cnso__two.flac": "Orchestra",
}
# (Freesound ID, uploader, seconds, side): two training uploaders and one validation one.
CLIPS = (
    (11, "alpha", 3.0, TRAINING),
    (12, "alpha", 2.5, TRAINING),
    (21, "beta", 2.5, TRAINING),
    (31, "gamma", 2.5, VALIDATION),
)
SHA_WITH_LEADING_ZEROS = "00000000" + "ab" * 28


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


def _write_recordings(folder: Path) -> None:
    """Three tagged FLAC recordings of 4.5 s at the frame rate."""
    folder.mkdir()
    for seed, (name, artist) in enumerate(RECORDINGS.items()):
        samples = np.random.default_rng(seed).normal(0, 0.1, int(4.5 * RATE))
        with sf.SoundFile(str(folder / name), "w", RATE, 1, format="FLAC") as audio:
            audio.artist = artist
            audio.write(samples)


def _write_clips(folder: Path) -> list[dict[str, object]]:
    """Stereo noise WAVs at 8 kHz and their manifest entries."""
    folder.mkdir()
    entries: list[dict[str, object]] = []
    for sound_id, uploader, seconds, side in CLIPS:
        name = f"{sound_id}__{uploader}__clip.wav"
        samples = np.random.default_rng(sound_id).normal(0, 0.05, (int(seconds * NOISE_RATE), 2))
        sf.write(folder / name, samples, NOISE_RATE)
        entries.append(
            {
                "freesound_id": sound_id,
                "uploader": uploader,
                "file": name,
                "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest(),
                "duration_s": seconds,
                "split": side,
            }
        )
    return entries


@pytest.fixture
def inputs(tmp_path: Path) -> pairs.Inputs:
    """A small corpus, its split, noise clips and their entries, and new output paths."""
    raw = tmp_path / "raw"
    _write_recordings(raw)
    corpus = _corpus(raw)
    noise_entries = _write_clips(tmp_path / "noise")
    return pairs.Inputs(
        raw_dir=raw,
        noise_dir=tmp_path / "noise",
        frames_dir=tmp_path / "frames",
        root=tmp_path / "pairs",
        corpus=corpus,
        split_entries=clean_split.build_entries(raw, corpus),
        noise_entries=noise_entries,
    )


@pytest.fixture
def generated(inputs: pairs.Inputs) -> pairs.Inputs:
    """The small inputs after a complete run."""
    pairs.generate(inputs, {"test": True})
    return inputs


def _clip(samples: np.ndarray, sound_id: int = 1) -> pairs.NoiseClip:
    """A noise clip holding *samples*."""
    return pairs.NoiseClip(sound_id, f"{sound_id}.wav", samples.astype(np.float64))


class TestSeeds:
    """Each variant's seed is fixed by its recording, frame and variant, in a fixed layout."""

    def test_the_digest_enters_as_eight_words_with_its_leading_zeros(self) -> None:
        sequence = pairs.seed_sequence(SHA_WITH_LEADING_ZEROS, 3, 4)
        assert sequence.entropy == [pairs.BASE_SEED, 0, *[0xABABABAB] * 7, 3, 4]

    def test_the_same_inputs_give_the_same_streams_and_others_differ(self) -> None:
        sha = "cd" * 32

        def states(index: int, variant: int) -> list[list[int]]:
            streams = pairs.variant_streams(sha, index, variant)
            return [stream.generate_state(2).tolist() for stream in streams]

        assert states(1, 2) == states(1, 2)
        assert states(1, 2) != states(2, 1)
        assert len({str(state) for state in states(1, 2)}) == 3

    def test_a_short_digest_is_refused(self) -> None:
        with pytest.raises(pairs.PairGenerationError, match="not a SHA-256"):
            pairs.seed_sequence("ab" * 31, 0, 0)

    def test_the_synthetic_seed_is_a_128_bit_integer(self) -> None:
        stream = pairs.variant_streams("cd" * 32, 0, 0)[0]
        seed = pairs.synthetic_seed(stream)
        assert 0 <= seed < 2**128
        assert seed == pairs.synthetic_seed(pairs.variant_streams("cd" * 32, 0, 0)[0])


class TestRealNoise:
    """Uploader weights, window positions and the mix follow the document."""

    def test_an_uploaders_weight_is_capped_at_60_seconds(self) -> None:
        entries = [
            {"uploader": "long", "duration_s": 70.0},
            {"uploader": "long", "duration_s": 30.0},
            {"uploader": "short", "duration_s": 30.0},
        ]
        assert pairs.uploader_weights(entries) == {"long": 60.0, "short": 30.0}

    def test_window_positions_run_through_each_clip_in_order(self) -> None:
        first = _clip(np.zeros(pairs.FRAME_LEN), 1)
        second = _clip(np.zeros(pairs.FRAME_LEN + 1), 2)
        clips = (first, second)
        assert pairs.window_count(clips) == 3
        assert [pairs.locate(clips, p) for p in range(3)] == [(first, 0), (second, 0), (second, 1)]
        with pytest.raises(pairs.PairGenerationError, match="past the uploader"):
            pairs.locate(clips, 3)

    def test_draws_reach_the_first_and_last_window(self) -> None:
        clip = _clip(np.zeros(pairs.FRAME_LEN + 2))
        bank = pairs.NoiseBank(TRAINING, ("one",), np.array([1.0]), {"one": (clip,)})
        starts = {pairs.draw_real(bank, np.random.SeedSequence(seed)).start for seed in range(60)}
        assert starts == {0, 1, 2}

    def test_the_mix_has_the_drawn_snr_when_nothing_reaches_the_limit(self) -> None:
        clean = np.random.default_rng(1).normal(0, 0.05, pairs.FRAME_LEN).astype(np.float32)
        excerpt = np.random.default_rng(2).normal(0.3, 0.2, pairs.FRAME_LEN)
        mixed = pairs.mix_real(clean, excerpt, 12.5)
        noise = mixed.astype(np.float64) - clean.astype(np.float64)
        realised = 10 * np.log10(np.mean(clean.astype(np.float64) ** 2) / np.mean(noise**2))
        assert pairs.samples_at_limit(mixed) == 0
        assert abs(noise.mean()) < 1e-6
        assert realised == pytest.approx(12.5, abs=1e-3)

    def test_an_excerpt_with_zero_power_is_refused(self) -> None:
        clean = np.full(pairs.FRAME_LEN, 0.1, dtype=np.float32)
        with pytest.raises(pairs.PairGenerationError, match="zero power"):
            pairs.mix_real(clean, np.zeros(pairs.FRAME_LEN), 10.0)

    def test_a_bank_holds_only_its_sides_clips_at_the_frame_rate(
        self, inputs: pairs.Inputs
    ) -> None:
        bank = pairs.load_noise_bank(inputs.noise_dir, inputs.noise_entries, VALIDATION)
        assert bank.uploaders == ("gamma",)
        (clip,) = bank.clips["gamma"]
        assert clip.freesound_id == 31
        assert abs(clip.samples.size - 2.5 * RATE) <= 1

    def test_a_changed_clip_is_refused(self, inputs: pairs.Inputs) -> None:
        sf.write(inputs.noise_dir / "21__beta__clip.wav", np.zeros((NOISE_RATE * 3, 2)), NOISE_RATE)
        with pytest.raises(pairs.PairGenerationError, match="another digest"):
            pairs.load_noise_bank(inputs.noise_dir, inputs.noise_entries, TRAINING)

    def test_a_clip_with_a_sample_that_is_not_finite_is_refused(self, tmp_path: Path) -> None:
        samples = np.full((3 * NOISE_RATE, 2), 0.01)
        samples[100, 1] = np.nan
        path = tmp_path / "nan.wav"
        sf.write(path, samples, NOISE_RATE, subtype="FLOAT")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(pairs.PairGenerationError, match="not finite"):
            pairs.read_noise(path, digest)

    def test_a_clip_that_is_a_symlink_is_refused(self, inputs: pairs.Inputs) -> None:
        target = inputs.noise_dir / "11__alpha__clip.wav"
        link = inputs.noise_dir.parent / "link.wav"
        link.symlink_to(target)
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        with pytest.raises(pairs.PairGenerationError, match="not a regular file"):
            pairs.read_noise(link, digest)

    def test_the_decoded_bytes_are_the_bytes_that_were_hashed(
        self, inputs: pairs.Inputs, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Decoding from the path would open the file a second time after the digest check.
        decoded_from: list[object] = []
        real_read = pairs.sf.read

        def spy(source: object, *args: object, **kwargs: object) -> object:
            decoded_from.append(source)
            return real_read(source, *args, **kwargs)

        monkeypatch.setattr(pairs.sf, "read", spy)
        entry = inputs.noise_entries[0]
        pairs.read_noise(inputs.noise_dir / str(entry["file"]), str(entry["sha256"]))
        assert len(decoded_from) == 1
        assert isinstance(decoded_from[0], io.BytesIO)
        path = inputs.noise_dir / str(entry["file"])
        assert decoded_from[0].getvalue() == path.read_bytes()


class TestCleanFrames:
    """The raw files must give the pinned split, and every frame maps to its recording."""

    def test_a_changed_raw_file_is_refused(self, inputs: pairs.Inputs) -> None:
        sf.write(inputs.raw_dir / "cnso__two.flac", np.zeros(RATE * 3), RATE)
        with pytest.raises(clean_split.CleanSplitError, match="another digest"):
            pairs.check_raw(inputs.raw_dir, inputs.corpus, inputs.split_entries)

    def test_another_split_than_the_pinned_one_is_refused(self, inputs: pairs.Inputs) -> None:
        other = [dict(entry) for entry in inputs.split_entries]
        other[0]["artist"] = "Someone else"
        with pytest.raises(pairs.PairGenerationError, match="pinned clean split"):
            pairs.check_raw(inputs.raw_dir, inputs.corpus, other)

    def test_frames_map_to_their_recordings_and_sides(self, inputs: pairs.Inputs) -> None:
        frames = pairs.build_frames(inputs.raw_dir, inputs.frames_dir, inputs.split_entries)
        found = [(frame.recording, frame.index, frame.side) for frame in frames]
        assert found == [
            ("cnso__one.flac", 0, TRAINING),
            ("cnso__one.flac", 1, TRAINING),
            ("cnso__two.flac", 0, TRAINING),
            ("cnso__two.flac", 1, TRAINING),
            ("katz__aria.flac", 0, VALIDATION),
            ("katz__aria.flac", 1, VALIDATION),
        ]

    def test_a_recording_with_no_frame_is_refused(self, inputs: pairs.Inputs) -> None:
        frames = pairs.build_frames(inputs.raw_dir, inputs.frames_dir, inputs.split_entries)
        for frame in frames:
            if frame.recording == "cnso__two.flac":
                frame.path.unlink()
        with pytest.raises(pairs.PairGenerationError, match=r"no frame for \['cnso__two'\]"):
            pairs.frames_of(inputs.frames_dir, inputs.split_entries)

    def test_a_file_that_is_not_a_frame_is_refused(self, inputs: pairs.Inputs) -> None:
        pairs.build_frames(inputs.raw_dir, inputs.frames_dir, inputs.split_entries)
        (inputs.frames_dir / "other__frame_0000.wav").write_bytes(b"")
        with pytest.raises(pairs.PairGenerationError, match="not a frame of a split recording"):
            pairs.frames_of(inputs.frames_dir, inputs.split_entries)

    def test_a_frame_with_a_sample_that_is_not_finite_is_refused(self, tmp_path: Path) -> None:
        samples = np.zeros(pairs.FRAME_LEN, dtype=np.float32)
        samples[7] = np.inf
        path = tmp_path / "cnso__one__frame_0000.wav"
        sf.write(path, samples, RATE, subtype="FLOAT")
        frame = pairs.Frame(path, "cnso__one.flac", "ab" * 32, 0, TRAINING)
        with pytest.raises(pairs.PairGenerationError, match="not finite"):
            pairs.read_frame(frame)

    def test_an_existing_frames_directory_is_refused(self, inputs: pairs.Inputs) -> None:
        inputs.frames_dir.mkdir()
        with pytest.raises(pairs.PairGenerationError, match="rebuilt into a new directory"):
            pairs.build_frames(inputs.raw_dir, inputs.frames_dir, inputs.split_entries)


def _records(root: Path, arm: str, side: str) -> list[dict[str, object]]:
    """One arm and side's records."""
    lines = (root / arm / side / pairs.RECORDS_NAME).read_text().splitlines()
    return [json.loads(line) for line in lines]


def _rewrite_records(root: Path, arm: str, side: str, records: list[dict[str, object]]) -> None:
    """Replace one arm and side's records."""
    text = "".join(json.dumps(record) + "\n" for record in records)
    (root / arm / side / pairs.RECORDS_NAME).write_text(text)


class TestGenerate:
    """A complete run writes both arms in the loader's layout and passes the checks."""

    def test_each_arm_and_side_has_five_pairs_per_frame_the_loader_reads(
        self, generated: pairs.Inputs
    ) -> None:
        expected = {TRAINING: 4 * pairs.VARIANTS, VALIDATION: 2 * pairs.VARIANTS}
        for arm in pairs.ARMS:
            for side, count in expected.items():
                assert len(AnalogAudioDataset(generated.root / arm / side)) == count
        assert (generated.root / pairs.RUN_MANIFEST_NAME).is_file()

    def test_a_second_run_writes_the_same_samples_records_and_run_settings(
        self, generated: pairs.Inputs, tmp_path: Path
    ) -> None:
        # The WAV files' bytes differ only in the PEAK chunk's time of writing, so the
        # audio is compared by its samples, the listing by its names, the run manifest
        # without the listing's digest, and every other file by its bytes.
        again = dataclasses.replace(
            generated, frames_dir=tmp_path / "frames_again", root=tmp_path / "pairs_again"
        )
        pairs.generate(again, {"test": True})
        first = sorted(p.relative_to(generated.root) for p in generated.root.rglob("*"))
        assert first == sorted(p.relative_to(again.root) for p in again.root.rglob("*"))
        for relative in (path for path in first if (generated.root / path).is_file()):
            if relative.suffix == ".wav":
                original, _ = sf.read(generated.root / relative, dtype="float32")
                repeated, _ = sf.read(again.root / relative, dtype="float32")
                assert original.tobytes() == repeated.tobytes(), relative
            elif relative.name == pairs.LISTING_NAME:
                listed = pairs.parse_listing((generated.root / relative).read_bytes())
                assert set(listed) == set(pairs.parse_listing((again.root / relative).read_bytes()))
            elif relative.name == pairs.RUN_MANIFEST_NAME:
                documents = [
                    json.loads((root / relative).read_text())
                    for root in (generated.root, again.root)
                ]
                for document in documents:
                    document.pop(pairs.LISTING_FIELD)
                assert documents[0] == documents[1]
            else:
                original_bytes = (generated.root / relative).read_bytes()
                assert original_bytes == (again.root / relative).read_bytes(), relative

    def test_synthetic_variants_are_the_same_file_in_both_arms(
        self, generated: pairs.Inputs
    ) -> None:
        sources = [r["source"] for r in _records(generated.root, pairs.MIXED, TRAINING)]
        assert pairs.REAL in sources and pairs.SYNTHETIC in sources
        for record in _records(generated.root, pairs.MIXED, TRAINING):
            name = str(record["noisy"])
            mixed = (generated.root / pairs.MIXED / TRAINING / pairs.NOISY / name).read_bytes()
            synthetic = generated.root / pairs.SYNTHETIC / TRAINING / pairs.NOISY / name
            assert (mixed == synthetic.read_bytes()) == (record["source"] == pairs.SYNTHETIC)

    def test_each_side_draws_only_its_own_uploaders(self, generated: pairs.Inputs) -> None:
        for side, allowed in ((TRAINING, {"alpha", "beta"}), (VALIDATION, {"gamma"})):
            real = [
                r for r in _records(generated.root, pairs.MIXED, side) if r["source"] == pairs.REAL
            ]
            assert real
            assert {str(record["uploader"]) for record in real} <= allowed

    def test_a_synthetic_record_replays_its_pair(self, generated: pairs.Inputs) -> None:
        record = _records(generated.root, pairs.SYNTHETIC, VALIDATION)[0]
        side_dir = generated.root / pairs.SYNTHETIC / VALIDATION
        clean, _ = sf.read(side_dir / pairs.CLEAN / str(record["clean_frame"]), dtype="float32")
        noisy, _ = sf.read(side_dir / pairs.NOISY / str(record["noisy"]), dtype="float32")
        replayed, _ = random_degradation(
            clean, RATE, include_rolloff=False, seed=int(str(record["synthetic_seed"]))
        )
        assert replayed.tobytes() == noisy.tobytes()

    def test_an_existing_output_is_refused_before_anything_is_written(
        self, inputs: pairs.Inputs
    ) -> None:
        inputs.root.mkdir()
        with pytest.raises(pairs.PairGenerationError, match="new directories"):
            pairs.generate(inputs, {})
        assert not inputs.frames_dir.exists()
        assert list(inputs.root.iterdir()) == []

    def test_a_failed_run_leaves_no_run_manifest(self, inputs: pairs.Inputs) -> None:
        silent = inputs.noise_dir / "31__gamma__clip.wav"
        sf.write(silent, np.zeros((int(2.5 * NOISE_RATE), 2)), NOISE_RATE)
        entries = [dict(entry) for entry in inputs.noise_entries]
        entries[-1]["sha256"] = hashlib.sha256(silent.read_bytes()).hexdigest()
        failing = dataclasses.replace(inputs, noise_entries=entries)
        with pytest.raises(pairs.PairGenerationError, match="zero power"):
            pairs.generate(failing, {})
        assert not (inputs.root / pairs.RUN_MANIFEST_NAME).exists()

    def test_the_run_manifest_records_inputs_and_checks(self, generated: pairs.Inputs) -> None:
        document = json.loads((generated.root / pairs.RUN_MANIFEST_NAME).read_text())
        assert document["provenance"] == {"test": True}
        assert document["raw_files"] == {r.filename: r.sha256 for r in generated.corpus}
        assert document["checks"]["frames"]["by_side"] == {TRAINING: 4, VALIDATION: 2}
        assert document["checks"][f"{pairs.SYNTHETIC}/{TRAINING}"]["real_pairs"] == 0


class TestProvenance:
    """provenance() records this repository whatever directory the process runs in."""

    def test_records_this_repository_from_another_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = Path(pairs.__file__).resolve().parent.parent
        expected = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        monkeypatch.chdir(tmp_path)
        assert pairs.provenance()["git_head"] == expected


def _frames(inputs: pairs.Inputs) -> list[pairs.Frame]:
    """The frames a run was made from."""
    return pairs.frames_of(inputs.frames_dir, inputs.split_entries)


def _check(inputs: pairs.Inputs) -> Mapping[str, object]:
    """Run the checks on the written pairs, against their frames."""
    return pairs.check_pairs(
        inputs.root, _frames(inputs), inputs.split_entries, inputs.noise_entries
    )


class TestChecks:
    """Each check refuses written pairs changed in the way it guards against."""

    def test_unchanged_pairs_pass(self, generated: pairs.Inputs) -> None:
        side = _check(generated)[f"{pairs.MIXED}/{VALIDATION}"]
        assert isinstance(side, dict)
        assert side["pairs"] == 2 * pairs.VARIANTS

    def test_a_missing_noisy_file_is_refused(self, generated: pairs.Inputs) -> None:
        folder = generated.root / pairs.MIXED / TRAINING / pairs.NOISY
        next(folder.iterdir()).unlink()
        with pytest.raises(pairs.PairGenerationError, match="pairs per frame"):
            _check(generated)

    def test_a_noisy_file_without_its_clean_frame_is_refused(self, generated: pairs.Inputs) -> None:
        clean = next((generated.root / pairs.SYNTHETIC / TRAINING / pairs.CLEAN).iterdir())
        clean.rename(clean.with_name("renamed.wav"))
        with pytest.raises(pairs.PairGenerationError, match="does not hold exactly its frames"):
            _check(generated)

    def test_a_training_pair_with_a_validation_uploader_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        records = _records(generated.root, pairs.MIXED, TRAINING)
        real = next(record for record in records if record["source"] == pairs.REAL)
        real["uploader"] = "gamma"
        _rewrite_records(generated.root, pairs.MIXED, TRAINING, records)
        with pytest.raises(pairs.PairGenerationError, match="uses the other side"):
            _check(generated)

    def test_a_training_pair_with_a_validation_recording_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        records = _records(generated.root, pairs.SYNTHETIC, TRAINING)
        records[0]["recording"] = "katz__aria.flac"
        _rewrite_records(generated.root, pairs.SYNTHETIC, TRAINING, records)
        # The record no longer agrees with its file's name, which is checked before the sides.
        with pytest.raises(pairs.PairGenerationError, match="names another frame"):
            _check(generated)

    def test_a_mixed_synthetic_file_that_differs_is_refused(self, generated: pairs.Inputs) -> None:
        records = _records(generated.root, pairs.MIXED, VALIDATION)
        shared = next(record for record in records if record["source"] == pairs.SYNTHETIC)
        path = generated.root / pairs.MIXED / VALIDATION / pairs.NOISY / str(shared["noisy"])
        path.write_bytes(path.read_bytes()[:-4] + b"\x00\x00\x00\x00")
        with pytest.raises(pairs.PairGenerationError, match="differs from synthetic"):
            _check(generated)

    def test_a_clean_copy_replaced_by_another_frame_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        # Only the names were compared before; a validation frame's audio passed as training.
        training = generated.root / pairs.SYNTHETIC / TRAINING / pairs.CLEAN
        validation = generated.root / pairs.SYNTHETIC / VALIDATION / pairs.CLEAN
        target = training / "cnso__one__frame_0000.wav"
        target.write_bytes((validation / "katz__aria__frame_0000.wav").read_bytes())
        with pytest.raises(pairs.PairGenerationError, match="differs from its frame"):
            _check(generated)

    def test_a_frame_removed_with_its_pairs_and_records_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        # Each side was compared only with itself, so a consistent removal passed.
        stem = "katz__aria__frame_0001"
        for arm in pairs.ARMS:
            side_dir = generated.root / arm / VALIDATION
            (side_dir / pairs.CLEAN / f"{stem}.wav").unlink()
            for variant in range(pairs.VARIANTS):
                (side_dir / pairs.NOISY / f"{stem}__v{variant:02d}.wav").unlink()
            kept = [
                record
                for record in _records(generated.root, arm, VALIDATION)
                if not str(record["noisy"]).startswith(stem)
            ]
            _rewrite_records(generated.root, arm, VALIDATION, kept)
        with pytest.raises(pairs.PairGenerationError, match="does not hold exactly its frames"):
            _check(generated)

    def test_a_record_naming_another_frame_is_refused(self, generated: pairs.Inputs) -> None:
        records = _records(generated.root, pairs.SYNTHETIC, TRAINING)
        records[0]["clean_frame"] = "cnso__two__frame_0001.wav"
        _rewrite_records(generated.root, pairs.SYNTHETIC, TRAINING, records)
        with pytest.raises(pairs.PairGenerationError, match="names another frame"):
            _check(generated)

    def test_the_frames_give_the_run_manifests_frame_digest(self, generated: pairs.Inputs) -> None:
        pairs.check_frame_digest(generated.root, _frames(generated))

    def test_another_frame_digest_in_the_run_manifest_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        path = generated.root / pairs.RUN_MANIFEST_NAME
        document = json.loads(path.read_text())
        document["frame_samples_sha256"] = "0" * 64
        path.write_text(json.dumps(document))
        with pytest.raises(pairs.PairGenerationError, match="frame digest"):
            pairs.check_frame_digest(generated.root, _frames(generated))

    def test_a_run_without_a_run_manifest_is_refused(self, generated: pairs.Inputs) -> None:
        (generated.root / pairs.RUN_MANIFEST_NAME).unlink()
        with pytest.raises(pairs.PairGenerationError, match="did not finish"):
            pairs.check_frame_digest(generated.root, _frames(generated))


def _run_sha256(inputs: pairs.Inputs) -> str:
    """The SHA-256 of a run's manifest."""
    return hashlib.sha256((inputs.root / pairs.RUN_MANIFEST_NAME).read_bytes()).hexdigest()


class TestVerify:
    """`verify` passes only the files the run wrote, under the run manifest it was given."""

    def test_an_unchanged_run_verifies_every_file_it_wrote(self, generated: pairs.Inputs) -> None:
        # Per arm: 6 clean frames, 30 noisy files and 2 record files.
        assert pairs.verify(generated.root, _run_sha256(generated)) == 2 * (6 + 30 + 2)

    def test_the_listing_is_in_shasum_format_for_every_file(self, generated: pairs.Inputs) -> None:
        listed = pairs.parse_listing((generated.root / pairs.LISTING_NAME).read_bytes())
        for name, digest in listed.items():
            assert hashlib.sha256((generated.root / name).read_bytes()).hexdigest() == digest

    def test_a_real_noise_file_replaced_with_silence_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        # The checks compare only synthetic noisy files byte for byte, so this passed them.
        records = _records(generated.root, pairs.MIXED, TRAINING)
        real = next(record for record in records if record["source"] == pairs.REAL)
        path = generated.root / pairs.MIXED / TRAINING / pairs.NOISY / str(real["noisy"])
        sf.write(path, np.zeros(pairs.FRAME_LEN, dtype=np.float32), RATE, subtype="FLOAT")
        _check(generated)
        with pytest.raises(pairs.PairGenerationError, match="has changed"):
            pairs.verify(generated.root, _run_sha256(generated))

    def test_an_extra_file_is_refused(self, generated: pairs.Inputs) -> None:
        (generated.root / pairs.MIXED / TRAINING / "extra.wav").write_bytes(b"x")
        with pytest.raises(pairs.PairGenerationError, match="extra"):
            pairs.verify(generated.root, _run_sha256(generated))

    def test_a_missing_file_is_refused(self, generated: pairs.Inputs) -> None:
        (generated.root / pairs.SYNTHETIC / VALIDATION / pairs.RECORDS_NAME).unlink()
        with pytest.raises(pairs.PairGenerationError, match="missing"):
            pairs.verify(generated.root, _run_sha256(generated))

    def test_an_edited_listing_is_refused(self, generated: pairs.Inputs) -> None:
        path = generated.root / pairs.LISTING_NAME
        path.write_bytes(path.read_bytes().replace(b"\n", b"\n\n", 1))
        with pytest.raises(pairs.PairGenerationError, match="not the one the run manifest"):
            pairs.verify(generated.root, _run_sha256(generated))

    def test_another_run_manifest_than_the_expected_one_is_refused(
        self, generated: pairs.Inputs
    ) -> None:
        with pytest.raises(pairs.PairGenerationError, match="not the expected one"):
            pairs.verify(generated.root, "0" * 64)

    def test_a_listed_path_outside_the_output_is_refused(self, generated: pairs.Inputs) -> None:
        # A listing and run manifest changed together, so only the path check can refuse it.
        listing = generated.root / pairs.LISTING_NAME
        listing.write_bytes(listing.read_bytes() + b"0" * 64 + b"  ../outside.wav\n")
        manifest = generated.root / pairs.RUN_MANIFEST_NAME
        document = json.loads(manifest.read_text())
        document[pairs.LISTING_FIELD] = hashlib.sha256(listing.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(document))
        with pytest.raises(pairs.PairGenerationError, match="unsafe or repeated path"):
            pairs.verify(generated.root, _run_sha256(generated))

    def test_a_symbolic_link_in_the_output_is_refused(self, generated: pairs.Inputs) -> None:
        target = generated.root / pairs.SYNTHETIC / TRAINING / pairs.RECORDS_NAME
        (generated.root / pairs.SYNTHETIC / "link.jsonl").symlink_to(target)
        with pytest.raises(pairs.PairGenerationError, match="symbolic link"):
            pairs.verify(generated.root, _run_sha256(generated))


class TestFrameGeometry:
    """Training frames have the shape the backend feeds the model at inference."""

    def test_frame_length_matches_the_backend_chunking(self) -> None:
        """Both files define 32,000 samples, and nothing else ties them together."""
        from app.models.chunking import FRAME_LEN

        assert pairs.FRAME_LEN == FRAME_LEN

    def test_sample_rate_matches_the_opgan_input_rate(self) -> None:
        """The pairs are cut at the rate the OpGAN engine decodes uploads to."""
        from app.config import DenoiserEngine
        from app.services.engines import input_sample_rate

        assert input_sample_rate(DenoiserEngine.OPGAN) == pairs.RATE


def test_the_served_input_peak_is_the_peak_training_scaled_to() -> None:
    """The live engine scales uploads to the peak preprocess gave every training recording."""
    import inspect

    from app.config import OPGAN_TRAINING_PEAK

    from dataset.preprocess import normalize

    assert inspect.signature(normalize).parameters["headroom"].default == OPGAN_TRAINING_PEAK
