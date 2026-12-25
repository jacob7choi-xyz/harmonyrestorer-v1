"""Tests for the model v2 scoring of the fresh partition: noise, restoration and scores."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmark import frame_scoring
from benchmark.measurements import v2_fresh_scoring as scoring
from benchmark.measurements.real_noise_gap import FRAMES_PER_RECORDING, SNR_GRID_DB
from benchmark.measurements.real_noise_split import DiscSplit, load_split
from benchmark.measurements.v2_fresh_scoring_inputs import FreshRecording
from benchmark.protocol import Protocol, load_protocol
from benchmark.runner import CanonicalFile
from benchmark.systems_stage import FrameIdentity

RATE = 16000


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen protocol."""
    return load_protocol()


class _Recorder:
    """A system that returns its input times `gain` and keeps every input it was given."""

    def __init__(self, name: str, gain: float = 1.0) -> None:
        self.name = name
        self.gain = gain
        self.inputs: list[bytes] = []

    def denoise(self, input_path: Path) -> Path:
        self.inputs.append(input_path.read_bytes())
        samples, rate = sf.read(str(input_path), dtype="float64")
        output = input_path.with_name(f"{self.name}-out.wav")
        sf.write(str(output), samples * self.gain, rate, subtype="FLOAT")
        return output


class _Raises:
    """A system whose call fails."""

    name = "v2_mixed"

    def denoise(self, input_path: Path) -> Path:
        raise RuntimeError("engine fault")


def _noise_bank() -> list[list[np.ndarray]]:
    """Two discs of noise pieces, each piece longer than a frame's crossfade."""
    rng = np.random.default_rng(5)
    return [[rng.normal(size=RATE) * 0.1, rng.normal(size=RATE) * 0.2], [rng.normal(size=RATE)]]


def _run(protocol: Protocol, tmp_path: Path, systems: tuple[object, ...]) -> scoring.ScoringRun:
    return scoring.ScoringRun(
        protocol=protocol,
        systems=systems,  # type: ignore[arg-type]
        noise=_noise_bank(),
        scratch=tmp_path,
    )


def _reference() -> np.ndarray:
    """A two-second frame at training level."""
    t = np.arange(2 * RATE) / RATE
    return 0.3 * np.sin(2 * np.pi * 330 * t) + 0.05 * np.sin(2 * np.pi * 1210 * t)


class TestPrimaryDiscs:
    """The primary noise is every validation and training disc, and no evaluation disc."""

    def test_the_frozen_split_gives_987_discs_with_no_evaluation_disc(self) -> None:
        split = load_split()
        discs = scoring.primary_discs(split)
        assert len(discs) == 987
        assert discs == frozenset(split.validation) | frozenset(split.training)
        assert not discs & frozenset(split.evaluation)

    def test_a_split_whose_parts_overlap_is_refused(self) -> None:
        split = DiscSplit(evaluation=("0000001",), validation=("0000001",), training=("0000002",))
        with pytest.raises(scoring.ScoringError, match="evaluation"):
            scoring.primary_discs(split)


class TestFrameGenerator:
    """One generator per frame and noise, from the rule's seed and the frame's identity."""

    def test_it_is_the_rules_seed_and_the_frames_identity(self) -> None:
        digest = hashlib.sha256(b"recording").hexdigest()
        words = [int(digest[i : i + 8], 16) for i in range(0, 64, 8)]
        entropy = [20261209, *words, 7, 0]
        expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))

        generator = scoring.frame_generator(digest, 7, scoring.PRIMARY_NOISE)

        assert (
            generator.integers(0, 2**32, size=4).tolist()
            == expected.integers(0, 2**32, size=4).tolist()
        )

    def test_another_frame_draws_another_stream(self) -> None:
        digest = "ab" * 32
        first = scoring.frame_generator(digest, 0, scoring.PRIMARY_NOISE).random(4)
        second = scoring.frame_generator(digest, 1, scoring.PRIMARY_NOISE).random(4)
        assert first.tolist() != second.tolist()


class TestScoreMixture:
    """Every system restores the same written mixture, and the mixture is scored once."""

    def test_every_system_gets_the_same_bytes_and_one_mixture_score(
        self, protocol: Protocol, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        systems = (_Recorder("v1"), _Recorder("v2_synthetic", 0.5), _Recorder("v2_mixed", 2.0))
        calls: list[int] = []
        real = frame_scoring.score_output

        def counted(*args: object) -> object:
            calls.append(1)
            return real(*args)  # type: ignore[arg-type]

        monkeypatch.setattr(scoring, "score_output", counted)
        reference = _reference()
        noise = np.random.default_rng(1).normal(size=reference.size)
        mixture = reference + scoring.scale_to_snr(reference, noise, 10.0)

        values = scoring.score_mixture(
            _run(protocol, tmp_path, systems), FrameIdentity("a" * 64, 0), reference, mixture
        )

        assert len(calls) == 1 + len(systems)
        assert systems[0].inputs == systems[1].inputs == systems[2].inputs
        assert len(systems[0].inputs) == 1
        assert list(values) == ["v1", "v2_synthetic", "v2_mixed"]
        assert values["v1"]["si_snr_improvement_db"] == pytest.approx(0.0, abs=1e-6)

    def test_a_system_failure_stops_the_measurement(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        systems = (_Recorder("v1"), _Raises())
        reference = _reference()
        mixture = reference + 0.01 * np.random.default_rng(2).normal(size=reference.size)
        with pytest.raises(scoring.ScoringError, match="v2_mixed failed"):
            scoring.score_mixture(
                _run(protocol, tmp_path, systems), FrameIdentity("a" * 64, 0), reference, mixture
            )


class TestFrameValues:
    """One noise excerpt per frame, scaled to every SNR."""

    def test_every_snr_scales_one_excerpt(self, protocol: Protocol, tmp_path: Path) -> None:
        system = _Recorder("v1")
        reference = _reference()
        identity = FrameIdentity("c" * 64, 3)

        entries = scoring.frame_values(_run(protocol, tmp_path, (system,)), identity, reference)

        assert [entry.snr_db for entry in entries] == list(SNR_GRID_DB)
        added = [
            sf.read(_bytes_file(tmp_path, data), dtype="float64")[0] - reference
            for data in system.inputs
        ]
        for scaled in added[1:]:
            correlation = np.corrcoef(added[0], scaled)[0, 1]
            assert correlation > 0.9999
        powers = [float(np.mean(a**2)) for a in added]
        assert powers == sorted(powers, reverse=True)


def _bytes_file(tmp_path: Path, data: bytes) -> str:
    """Write WAV bytes to a file and return its path, for reading them back."""
    path = tmp_path / f"captured-{hashlib.sha256(data).hexdigest()[:12]}.wav"
    path.write_bytes(data)
    return str(path)


def _recording(tmp_path: Path, protocol: Protocol) -> FreshRecording:
    """A fresh recording long enough to hold more eligible frames than are measured."""
    rate = protocol.canonicalisation.resample.target_sample_rate
    t = np.arange(rate * 150) / rate
    level = 0.05 + 0.2 * (np.floor(t / 3) % 4)
    samples = level * np.sin(2 * np.pi * 220 * t) + 0.01 * np.random.default_rng(3).normal(
        size=t.size
    )
    data = samples.astype("<f8").tobytes()
    path = tmp_path / "recording.f64"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    canonical = CanonicalFile(path, digest, t.size, "b" * 64, "c" * 64)
    return FreshRecording("solo_piano", "recording", "performer", canonical)


class TestMeasureRecording:
    """A recording's frames, every SNR and every system, kept per frame and averaged."""

    def test_entries_cover_every_frame_snr_and_system(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        systems = (_Recorder("v1"), _Recorder("v2_synthetic", 0.5))
        recording = _recording(tmp_path, protocol)

        result = scoring.measure_recording(_run(protocol, tmp_path, systems), recording)

        frames = {entry.frame for entry in result.entries}
        assert len(frames) == FRAMES_PER_RECORDING
        assert len(result.entries) == FRAMES_PER_RECORDING * len(SNR_GRID_DB)
        assert set(result.means) == {"v1", "v2_synthetic"}
        expected = np.mean([entry.values["v2_synthetic"]["lsd_output"] for entry in result.entries])
        assert result.means["v2_synthetic"]["lsd_output"] == pytest.approx(expected)
        assert result.means["v1"]["si_snr_improvement_db"] == pytest.approx(0.0, abs=1e-6)
