"""Tests for running the model v2 scoring: the dry run, the results file and refusals."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from v2_scoring_fakes import failing_factory, fake_loader, forbidden_factory, gain_factory

from benchmark.measurements import v2_fresh_scoring_run as run
from benchmark.measurements.real_noise_gap import SNR_GRID_DB
from benchmark.measurements.v2_fresh_scoring_inputs import (
    CHECKPOINTS,
    FRESH_MANIFEST_SHA256,
    MIXED,
    SYNTHETIC,
    ScoringInputError,
)
from benchmark.protocol import Protocol, load_protocol

STAMP = datetime(2026, 12, 25, 1, 2, 3, tzinfo=UTC)


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen protocol."""
    return load_protocol()


def _main(tmp_path: Path, protocol: Protocol, *args: str, **kwargs: Any) -> int:
    kwargs.setdefault("factory", gain_factory)
    return run.main(
        list(args),
        load=fake_loader(protocol, tmp_path / "recordings"),
        runs_root=tmp_path / "runs",
        now=lambda: STAMP,
        **kwargs,
    )


class TestDryRun:
    """A dry run checks the inputs, reports the counts, and builds or writes nothing."""

    def test_it_reports_the_counts_and_writes_nothing(
        self, protocol: Protocol, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code = _main(tmp_path, protocol, "--dry-run", factory=forbidden_factory)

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
        load = fake_loader(protocol, tmp_path / "recordings")
        for stamp in (STAMP, STAMP.replace(second=4)):
            code = run.main(
                [],
                load=load,
                factory=gain_factory,
                runs_root=tmp_path / "runs",
                now=lambda stamp=stamp: stamp,
            )
            assert code == 0
        first, second = sorted((tmp_path / "runs").iterdir())
        assert (first / run.RESULTS_NAME).read_bytes() == (second / run.RESULTS_NAME).read_bytes()

    def test_a_system_failure_writes_nothing(self, protocol: Protocol, tmp_path: Path) -> None:
        assert _main(tmp_path, protocol, factory=failing_factory) == 1
        assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").iterdir())

    def test_a_refused_input_writes_nothing(self, protocol: Protocol, tmp_path: Path) -> None:
        def refuse(aalto_dir: Path) -> run.ScoringInputs:
            raise ScoringInputError("the fresh manifest does not have the pinned digest")

        code = run.main(
            [], load=refuse, factory=gain_factory, runs_root=tmp_path / "runs", now=lambda: STAMP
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
