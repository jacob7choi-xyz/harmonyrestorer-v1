"""Tests for running the model v2 LSD band analysis: the checks against the scoring and refusals.

These tests use fakes: gain-only engines and short synthetic recordings from `v2_scoring_fakes`.
Each test first runs the real scoring runner on those fakes to produce a `scores.json`, then runs
the band analysis against it, so agreement and every refusal are checked against a results file
the scoring itself wrote.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from v2_scoring_fakes import failing_factory, fake_loader, forbidden_factory, gain_factory

from benchmark.measurements import v2_fresh_scoring_run as scoring_run
from benchmark.measurements import v2_lsd_bands as bands
from benchmark.measurements import v2_lsd_bands_run as run
from benchmark.measurements.real_noise_gap import SNR_GRID_DB
from benchmark.measurements.v2_fresh_scoring_inputs import CHECKPOINTS, MIXED, SYNTHETIC, V1
from benchmark.protocol import Protocol, load_protocol

STAMP = datetime(2026, 12, 25, 3, 4, 5, tzinfo=UTC)
RUN_NAME = "20261225T030405Z"


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen protocol."""
    return load_protocol()


@pytest.fixture(scope="module")
def scored(protocol: Protocol, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Any]:
    """A scores.json written by the scoring runner on the fakes, and the loader it ran on."""
    root = tmp_path_factory.mktemp("scoring")
    load = fake_loader(protocol, root / "recordings")
    code = scoring_run.main(
        [], load=load, factory=gain_factory, runs_root=root / "runs", now=lambda: STAMP
    )
    assert code == 0
    (written,) = (root / "runs").iterdir()
    return written / scoring_run.RESULTS_NAME, load


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _edited(source: Path, target: Path, edit: Callable[[dict[str, Any]], None]) -> Path:
    """A copy of the scores file with one edit, written as the scoring writes it."""
    document = json.loads(source.read_text())
    edit(document)
    target.write_text(json.dumps(document, indent=1, sort_keys=True) + "\n")
    return target


def _main(
    tmp_path: Path, scored: tuple[Path, Any], *args: str, scores: Path | None = None, **kw: Any
) -> int:
    path, load = scored
    scores = scores or path
    kw.setdefault("factory", gain_factory)
    kw.setdefault("scores_sha256", _digest(scores))
    return run.main(
        list(args),
        load=load,
        scores_path=scores,
        runs_root=tmp_path / "runs",
        now=lambda: STAMP,
        **kw,
    )


def _nothing_written(tmp_path: Path) -> bool:
    runs = tmp_path / "runs"
    return not runs.exists() or not any(runs.iterdir())


def test_a_dry_run_reports_the_counts_and_builds_or_writes_nothing(
    tmp_path: Path, scored: tuple[Path, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    code = _main(tmp_path, scored, "--dry-run", factory=forbidden_factory)

    report = json.loads(capsys.readouterr().out)
    assert code == 0
    assert report["recordings"] == {"solo_piano": 2, "chamber": 2}
    assert report["frames"] > 0
    assert report["engine_calls"] == report["frames"] * len(SNR_GRID_DB) * len(CHECKPOINTS)
    assert report["stored_entries"] == report["frames"] * len(SNR_GRID_DB)
    assert not (tmp_path / "runs").exists()


def test_a_run_reproduces_the_scoring_and_writes_the_bands(
    tmp_path: Path, scored: tuple[Path, Any]
) -> None:
    assert _main(tmp_path, scored) == 0

    (written,) = (tmp_path / "runs").iterdir()
    assert written.name == RUN_NAME
    assert [p.name for p in written.iterdir()] == [run.RESULTS_NAME]
    document = json.loads((written / run.RESULTS_NAME).read_text())
    assert document["scores_sha256"] == _digest(scored[0])
    assert [band["name"] for band in document["bands"]] == [b.name for b in bands.BANDS]
    assert len(document["recordings"]) == 4
    # The fake arm returns its input times 0.9 and v1 returns it unchanged, so the level
    # difference is 20 log10(0.9), up to the float32 cast of the written mixture.
    gain_db = 20.0 * math.log10(0.9)
    for stratum in ("solo_piano", "chamber"):
        result = document["strata"][stratum]
        assert set(result["source_means"]) == {bands.MIXTURE, V1, SYNTHETIC, MIXED}
        level = result["arms"][SYNTHETIC]["differences"][bands.LEVEL]
        assert level["mean"] == pytest.approx(gain_db, abs=1e-5)
        assert set(result["arms"][MIXED]["lsd_by_snr_db"]) == {f"{s:g}" for s in SNR_GRID_DB}


def test_a_frame_value_one_unit_in_the_last_place_away_stops_the_run(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def nudge(document: dict[str, Any]) -> None:
        values = document["recordings"][-1]["entries"][-1]["values"][MIXED]
        values["lsd_output"] = float(np.nextafter(values["lsd_output"], np.inf))

    scores = _edited(scored[0], tmp_path / "scores.json", nudge)

    assert _main(tmp_path, scored, scores=scores) == 1
    assert "v2_mixed at ('chamber-1', " in caplog.text
    assert "LSD: " in caplog.text and "is not the scoring's" in caplog.text
    assert _nothing_written(tmp_path)


def test_a_stratum_interval_one_unit_in_the_last_place_away_stops_the_run(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def nudge(document: dict[str, Any]) -> None:
        interval = document["comparisons"][SYNTHETIC]["strata"]["chamber"]["lsd_difference"]
        interval["interval"][0] = float(np.nextafter(interval["interval"][0], -np.inf))

    scores = _edited(scored[0], tmp_path / "scores.json", nudge)

    assert _main(tmp_path, scored, scores=scores) == 1
    assert "v2_synthetic in chamber LSD interval low" in caplog.text
    assert _nothing_written(tmp_path)


def test_a_scores_file_without_the_pinned_digest_is_refused_before_any_system_is_built(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    code = _main(tmp_path, scored, factory=forbidden_factory, scores_sha256="0" * 64)

    assert code == 1
    assert "does not have the pinned digest" in caplog.text
    assert not (tmp_path / "runs").exists()


def test_scores_bound_to_another_checkpoint_are_refused_before_any_system_is_built(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def rebind(document: dict[str, Any]) -> None:
        document["inputs"]["checkpoints"][MIXED]["sha256"] = "d" * 64

    scores = _edited(scored[0], tmp_path / "scores.json", rebind)

    assert _main(tmp_path, scored, scores=scores, factory=forbidden_factory) == 1
    assert "the scores were made on other inputs" in caplog.text
    assert not (tmp_path / "runs").exists()


def test_scores_without_a_stratum_comparison_are_refused_before_any_system_is_built(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def drop(document: dict[str, Any]) -> None:
        del document["comparisons"][MIXED]["strata"]["solo_piano"]

    scores = _edited(scored[0], tmp_path / "scores.json", drop)

    assert _main(tmp_path, scored, scores=scores, factory=forbidden_factory) == 1
    assert "no LSD difference for v2_mixed in solo_piano" in caplog.text
    assert not (tmp_path / "runs").exists()


def test_a_system_failure_writes_nothing(
    tmp_path: Path, scored: tuple[Path, Any], caplog: pytest.LogCaptureFixture
) -> None:
    assert _main(tmp_path, scored, factory=failing_factory) == 1
    assert "v2_mixed failed on" in caplog.text
    assert _nothing_written(tmp_path)


def test_an_existing_run_directory_is_left_as_it_is(
    tmp_path: Path, scored: tuple[Path, Any]
) -> None:
    existing = tmp_path / "runs" / RUN_NAME
    existing.mkdir(parents=True)
    (existing / "kept.txt").write_text("earlier run")

    assert _main(tmp_path, scored) == 1
    assert [p.name for p in existing.iterdir()] == ["kept.txt"]


def test_a_band_lsd_that_differs_from_the_metric_stops_the_run(
    tmp_path: Path,
    scored: tuple[Path, Any],
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planted bug: the band computation's full-band LSD one unit in the last place high."""
    real = run.pair_statistics

    def planted(*args: Any) -> bands.Statistics:
        values = real(*args)
        values[bands.LSD] = float(np.nextafter(values[bands.LSD], np.inf))
        return values

    monkeypatch.setattr(run, "pair_statistics", planted)

    assert _main(tmp_path, scored) == 1
    assert "the mixture LSD" in caplog.text
    assert _nothing_written(tmp_path)
