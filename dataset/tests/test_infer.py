"""Tests for chunking and overlap-add logic in dataset.infer."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from app.models.chunking import FRAME_LEN, OVERLAP, chunk_audio, overlap_add

from dataset import infer

_STEP = FRAME_LEN - OVERLAP


class TestChunkAudio:
    """Tests for chunk_audio frame-splitting logic."""

    def test_short_audio_returns_single_padded_chunk(self) -> None:
        """Audio shorter than FRAME_LEN produces one zero-padded chunk."""
        audio = np.ones(100, dtype=np.float32)
        chunks = chunk_audio(audio)

        assert len(chunks) == 1
        start, frame = chunks[0]
        assert start == 0
        assert len(frame) == FRAME_LEN
        np.testing.assert_array_equal(frame[:100], audio)
        np.testing.assert_array_equal(frame[100:], 0.0)

    def test_exact_frame_length_returns_single_chunk(self) -> None:
        """Audio exactly FRAME_LEN long produces one chunk with no padding."""
        audio = np.random.default_rng(42).standard_normal(FRAME_LEN).astype(np.float32)
        chunks = chunk_audio(audio)

        assert len(chunks) == 1
        start, frame = chunks[0]
        assert start == 0
        np.testing.assert_array_equal(frame, audio)

    def test_two_frames_exactly(self) -> None:
        """Audio of length FRAME_LEN + _STEP produces exactly two chunks."""
        length = FRAME_LEN + _STEP
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)

        assert len(chunks) == 2
        assert chunks[0][0] == 0
        assert chunks[1][0] == _STEP

    def test_multi_frame_correct_count_and_starts(self) -> None:
        """Multiple frames have consecutive start indices separated by _STEP."""
        length = FRAME_LEN + 3 * _STEP
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)

        starts = [s for s, _ in chunks]
        for i in range(1, len(starts)):
            assert starts[i] == starts[i - 1] + _STEP

    def test_overlap_between_consecutive_chunks(self) -> None:
        """Consecutive chunks overlap by exactly OVERLAP samples."""
        length = FRAME_LEN + 2 * _STEP
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)

        for i in range(len(chunks) - 1):
            start_a = chunks[i][0]
            start_b = chunks[i + 1][0]
            end_a = start_a + FRAME_LEN
            overlap = end_a - start_b
            assert overlap == OVERLAP

    def test_short_tail_is_dropped(self) -> None:
        """A tail shorter than OVERLAP is dropped (covered by previous chunk)."""
        # Two full chunks fit at starts 0 and _STEP. The next start is 2*_STEP.
        # remaining = length - 2*_STEP must be <= OVERLAP for the tail to be dropped.
        length = 2 * _STEP + OVERLAP
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)

        # Should only have 2 chunks; the short tail is skipped
        assert len(chunks) == 2

    def test_tail_longer_than_overlap_gets_padded_chunk(self) -> None:
        """A tail longer than OVERLAP gets its own zero-padded chunk."""
        length = FRAME_LEN + _STEP + OVERLAP + 100
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)

        assert len(chunks) == 3
        # Last chunk should be zero-padded to FRAME_LEN
        _, last_frame = chunks[-1]
        assert len(last_frame) == FRAME_LEN

    def test_empty_audio_raises_value_error(self) -> None:
        """Empty audio array raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            chunk_audio(np.array([], dtype=np.float32))

    def test_all_chunks_have_correct_length(self) -> None:
        """Every chunk is exactly FRAME_LEN samples, even for long audio."""
        length = FRAME_LEN * 10 + 5000
        audio = np.random.default_rng(7).standard_normal(length).astype(np.float32)
        chunks = chunk_audio(audio)

        for _, frame in chunks:
            assert len(frame) == FRAME_LEN

    def test_single_sample_audio(self) -> None:
        """A single-sample audio produces one padded chunk."""
        audio = np.array([0.5], dtype=np.float32)
        chunks = chunk_audio(audio)

        assert len(chunks) == 1
        start, frame = chunks[0]
        assert start == 0
        assert frame[0] == 0.5
        assert np.all(frame[1:] == 0.0)


class TestOverlapAdd:
    """Tests for overlap_add reassembly logic."""

    def test_single_chunk_returns_trimmed(self) -> None:
        """A single chunk is trimmed to original_length."""
        original_length = 500
        frame = np.ones(FRAME_LEN, dtype=np.float32)
        result = overlap_add([(0, frame)], original_length)

        assert len(result) == original_length
        np.testing.assert_array_equal(result, 1.0)

    def test_single_chunk_returns_copy(self) -> None:
        """Single-chunk result is a copy, not a view of the input."""
        frame = np.ones(FRAME_LEN, dtype=np.float32)
        result = overlap_add([(0, frame)], 100)
        result[0] = 999.0
        assert frame[0] == 1.0

    def test_identity_roundtrip_sine_wave(self) -> None:
        """Chunking then overlap-add with identity processing reconstructs original signal."""
        rng = np.random.default_rng(42)
        length = FRAME_LEN * 3 + 5000
        t = np.linspace(0, 1, length, dtype=np.float32)
        original = np.sin(2 * np.pi * 440 * t) + 0.3 * rng.standard_normal(length).astype(
            np.float32
        )

        chunks = chunk_audio(original)
        # Identity "processing": pass chunks through unchanged
        result = overlap_add(chunks, length)

        # In non-overlap regions the signal should be exact; in crossfade
        # regions the weighted average of identical data should still match.
        np.testing.assert_allclose(result, original[:length], atol=1e-5)

    def test_output_length_matches_original(self) -> None:
        """Output length equals the requested original_length."""
        length = FRAME_LEN * 2 + 1234
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)
        result = overlap_add(chunks, length)

        assert len(result) == length

    def test_first_chunk_no_fade_in(self) -> None:
        """The first chunk's leading samples are not attenuated by a fade-in."""
        length = FRAME_LEN + _STEP
        # Use a constant signal so any fade would be visible
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)
        result = overlap_add(chunks, length)

        # First few samples (well before any overlap) should be exactly 1.0
        np.testing.assert_allclose(result[:_STEP], 1.0, atol=1e-6)

    def test_last_chunk_no_fade_out(self) -> None:
        """The last chunk's trailing samples are not attenuated by a fade-out."""
        length = FRAME_LEN + _STEP
        audio = np.ones(length, dtype=np.float32)
        chunks = chunk_audio(audio)
        result = overlap_add(chunks, length)

        # Last samples (after the overlap region) should be exactly 1.0
        np.testing.assert_allclose(result[FRAME_LEN:], 1.0, atol=1e-6)

    def test_constant_signal_energy_preserved(self) -> None:
        """A constant signal is perfectly reconstructed (no gaps or double-counting)."""
        length = FRAME_LEN * 5 + 7777
        audio = np.full(length, 0.75, dtype=np.float32)
        chunks = chunk_audio(audio)
        result = overlap_add(chunks, length)

        np.testing.assert_allclose(result, 0.75, atol=1e-5)

    def test_multi_chunk_signal_energy(self) -> None:
        """Total energy is preserved through chunk-and-reassemble cycle."""
        length = FRAME_LEN * 4
        t = np.linspace(0, 1, length, dtype=np.float32)
        original = np.sin(2 * np.pi * 100 * t)

        chunks = chunk_audio(original)
        result = overlap_add(chunks, length)

        original_energy = np.sum(original**2)
        result_energy = np.sum(result**2)
        # Energy should be very close (within 1%)
        np.testing.assert_allclose(result_energy, original_energy, rtol=0.01)

    def test_zero_weight_positions_are_zero_not_nan(self) -> None:
        """Positions with no chunk coverage stay 0 and do not become NaN.

        Directly exercises the nonzero-mask guard in overlap_add:
            nonzero = weights > 0
            output[nonzero] /= weights[nonzero]
        Without this guard, positions where weights == 0 would produce NaN
        via 0.0 / 0.0. Chunk boundaries at the fade edges (linspace extremes
        that hit exactly 0.0) are also covered by this guard.
        """
        frame = np.ones(FRAME_LEN, dtype=np.float32)
        # Two chunks covering [0, FRAME_LEN) and [FRAME_LEN, 2*FRAME_LEN).
        # original_length extends to 3*FRAME_LEN; positions [2*FRAME_LEN, 3*FRAME_LEN)
        # receive no contribution from any chunk, leaving weights == 0 there.
        chunks = [(0, frame), (FRAME_LEN, frame)]
        original_length = FRAME_LEN * 3

        result = overlap_add(chunks, original_length)

        assert not np.any(np.isnan(result)), "Zero-weight positions must be 0, not NaN"
        np.testing.assert_array_equal(result[FRAME_LEN * 2 :], 0.0)


def _write_wavs(directory: Path, names: list[str]) -> None:
    """Write a short 16 kHz mono WAV for each name."""
    directory.mkdir()
    for name in names:
        sf.write(directory / name, np.zeros(1600, dtype=np.float32), 16_000)


class TestBatchExitStatus:
    """Batch mode exits with status 1 when any file fails, and 0 when every file succeeds."""

    @pytest.fixture()
    def batch(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
        """Input and output directories, with the model load replaced by a stub."""
        monkeypatch.setattr(infer, "_select_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(infer, "_load_generator", lambda path, device: object())
        source, target = tmp_path / "in", tmp_path / "out"
        _write_wavs(source, ["a.wav", "b.wav"])
        argv = ["infer", "--checkpoint", "x.pt", "--input-dir", str(source)]
        monkeypatch.setattr(sys, "argv", [*argv, "--output-dir", str(target)])
        return source, target

    def test_a_failed_file_exits_1_after_the_rest_are_restored(
        self, batch: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def restore(generator: object, source: Path, output: Path, device: object) -> None:
            if source.name == "a.wav":
                raise RuntimeError("decode failed")
            output.write_bytes(b"restored")

        monkeypatch.setattr(infer, "restore_file", restore)
        with pytest.raises(SystemExit) as stopped:
            infer.main()
        assert stopped.value.code == 1
        assert sorted(p.name for p in batch[1].iterdir()) == ["b.wav"]

    def test_every_file_restored_returns_normally(
        self, batch: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def restore(generator: object, source: Path, output: Path, device: object) -> None:
            output.write_bytes(b"restored")

        monkeypatch.setattr(infer, "restore_file", restore)
        infer.main()
        assert sorted(p.name for p in batch[1].iterdir()) == ["a.wav", "b.wav"]


class TestRestoredFileWrite:
    """The restored WAV is fsynced before it replaces the target."""

    def test_fsync_comes_before_the_replace(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = tmp_path / "in.wav"
        audio = np.linspace(-0.5, 0.5, 1600, dtype=np.float32)
        sf.write(source, audio, 16_000)
        monkeypatch.setattr(infer, "restore_audio", lambda generator, samples, device: samples)
        events: list[str] = []
        real_fsync, real_replace = os.fsync, Path.replace

        def fsync(fd: int) -> None:
            events.append("fsync")
            real_fsync(fd)

        def replace(self: Path, target: Path) -> Path:
            events.append("replace")
            return real_replace(self, target)

        monkeypatch.setattr(os, "fsync", fsync)
        monkeypatch.setattr(Path, "replace", replace)
        output = tmp_path / "out.wav"
        infer.restore_file(object(), source, output, torch.device("cpu"))
        assert events == ["fsync", "replace"]
        restored, rate = sf.read(output, dtype="float32")
        assert rate == 16_000
        np.testing.assert_allclose(restored, audio, atol=1e-4)
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
