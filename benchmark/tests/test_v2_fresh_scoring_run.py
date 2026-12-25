"""Tests for running the model v2 scoring: the dry run, the results file and refusals."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from benchmark.measurements import v2_fresh_scoring_run as run
from benchmark.measurements.real_noise_gap import SNR_GRID_DB
from benchmark.measurements.v2_fresh_scoring_inputs import (
    CHECKPOINTS,
    FRESH_MANIFEST_SHA256,
    MIXED,
    SYNTHETIC,
    V1,
    Checkpoint,
    FreshRecording,
    NamedSystem,
    ScoringInputError,
)
from benchmark.protocol import Protocol, load_protocol
from benchmark.runner import CanonicalFile

RATE = 16000
STAMP = datetime(2026, 12, 25, 1, 2, 3, tzinfo=UTC)


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen protocol."""
    return load_protocol()


class _Gain:
    """An engine that returns its input times `gain`."""

    def __init__(self, gain: float) -> None:
        self.gain = gain

    def denoise(self, input_path: Path) -> Path:
        samples, rate = sf.read(str(input_path), dtype="float64")
        output = input_path.with_name(f"out-{self.gain}.wav")
        sf.write(str(output), samples * self.gain, rate, subtype="FLOAT")
        return output


class _Fails:
    """An engine whose call fails."""

    def denoise(self, input_path: Path) -> Path:
        raise RuntimeError("engine fault")


_GAINS = {V1: 1.0, SYNTHETIC: 0.9, MIXED: 0.8}


def _factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    return NamedSystem(checkpoint.system, _Gain(_GAINS[checkpoint.system]))


def _failing_factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    if checkpoint.system == MIXED:
        return NamedSystem(checkpoint.system, _Fails())
    return _factory(checkpoint, output_dir)


def _forbidden_factory(checkpoint: Checkpoint, output_dir: Path) -> NamedSystem:
    raise AssertionError("a dry run builds no system")


def _recording(root: Path, stratum: str, index: int) -> FreshRecording:
    """A short recording with a few eligible frames."""
    t = np.arange(RATE * 12) / RATE
    level = 0.05 + 0.1 * index + 0.2 * (np.floor(t / 3) % 3)
    noise = 0.01 * np.random.default_rng(index).normal(size=t.size)
    data = (level * np.sin(2 * np.pi * (200 + 40 * index) * t) + noise).astype("<f8").tobytes()
    path = root / f"{stratum}-{index}.f64"
    path.write_bytes(data)
    canonical = CanonicalFile(path, hashlib.sha256(data).hexdigest(), t.size, "b" * 64, "c" * 64)
    return FreshRecording(stratum, f"{stratum}-{index}", f"{stratum}-performer-{index}", canonical)


def _loader(protocol: Protocol, root: Path) -> Any:
    """A loader of two recordings per stratum and a two-disc noise bank."""
    root.mkdir(parents=True, exist_ok=True)
    recordings = tuple(
        _recording(root, stratum, index)
        for stratum in ("solo_piano", "chamber")
        for index in (0, 1)
    )
    rng = np.random.default_rng(9)
    noise = [[rng.normal(size=RATE) * 0.1], [rng.normal(size=RATE) * 0.3]]

    def load(aalto_dir: Path) -> run.ScoringInputs:
        return run.ScoringInputs(
            protocol, recordings, noise, run.measured_frames(recordings, protocol)
        )

    return load


def _main(tmp_path: Path, protocol: Protocol, *args: str, **kwargs: Any) -> int:
    kwargs.setdefault("factory", _factory)
    return run.main(
        list(args),
        load=_loader(protocol, tmp_path / "recordings"),
        runs_root=tmp_path / "runs",
        now=lambda: STAMP,
        **kwargs,
    )


class TestDryRun:
    """A dry run checks the inputs, reports the counts, and builds or writes nothing."""

    def test_it_reports_the_counts_and_writes_nothing(
        self, protocol: Protocol, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = _main(tmp_path, protocol, "--dry-run", factory=_forbidden_factory)

        report = json.loads(capsys.readouterr().out)
        assert code == 0
        assert report["recordings"] == {"solo_piano": 2, "chamber": 2}
        assert report["engine_calls"] == report["frames"] * len(SNR_GRID_DB) * len(CHECKPOINTS)
        assert report["frames"] > 0
        assert report["noise_discs"] == 2
        assert not (tmp_path / "runs").exists()


class TestRun:
    """A run writes one results file, or nothing at all."""

    def test_it_writes_the_inputs_the_scores_and_the_verdicts(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        assert _main(tmp_path, protocol) == 0

        written = list((tmp_path / "runs").iterdir())
        assert [p.name for p in written] == ["20261225T010203Z"]
        assert [p.name for p in written[0].iterdir()] == [run.RESULTS_NAME]
        document = json.loads((written[0] / run.RESULTS_NAME).read_text())
        assert document["inputs"]["fresh_manifest_sha256"] == FRESH_MANIFEST_SHA256
        assert document["inputs"]["checkpoints"][MIXED]["sha256"] == CHECKPOINTS[2].sha256
        assert set(document["comparisons"]) == {SYNTHETIC, MIXED}
        for arm in (SYNTHETIC, MIXED):
            assert set(document["comparisons"][arm]["strata"]) == {"solo_piano", "chamber"}
            assert document["comparisons"][arm]["better_than_v1"] is False
        assert len(document["recordings"]) == 4
        first = document["recordings"][0]
        assert len(first["entries"]) == first["frames"] * len(SNR_GRID_DB)

    def test_two_runs_on_the_same_inputs_write_the_same_bytes(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        load = _loader(protocol, tmp_path / "recordings")
        for stamp in (STAMP, STAMP.replace(second=4)):
            code = run.main(
                [],
                load=load,
                factory=_factory,
                runs_root=tmp_path / "runs",
                now=lambda stamp=stamp: stamp,
            )
            assert code == 0
        first, second = sorted((tmp_path / "runs").iterdir())
        assert (first / run.RESULTS_NAME).read_bytes() == (second / run.RESULTS_NAME).read_bytes()

    def test_a_system_failure_writes_nothing(self, protocol: Protocol, tmp_path: Path) -> None:
        assert _main(tmp_path, protocol, factory=_failing_factory) == 1
        assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())

    def test_a_refused_input_writes_nothing(self, protocol: Protocol, tmp_path: Path) -> None:
        def refuse(aalto_dir: Path) -> run.ScoringInputs:
            raise ScoringInputError("the fresh manifest does not have the pinned digest")

        code = run.main(
            [], load=refuse, factory=_factory, runs_root=tmp_path / "runs", now=lambda: STAMP
        )

        assert code == 1
        assert not (tmp_path / "runs").exists()

    def test_an_existing_run_directory_is_left_as_it_is(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        existing = tmp_path / "runs" / "20261225T010203Z"
        existing.mkdir(parents=True)
        (existing / "kept.txt").write_text("earlier run")

        assert _main(tmp_path, protocol) == 1
        assert [p.name for p in existing.iterdir()] == ["kept.txt"]
