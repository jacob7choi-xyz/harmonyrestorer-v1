"""Tests for the fresh walk's run: its plans, its walk over the reference state, its manifest."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from fresh_walk_fakes import ReferenceWalk, make_reference_walk, spec_for
from walk_fakes import long_tone_variant, read_lines, universe_of

from benchmark.candidate_universe import CandidateUniverse, ListedFile
from benchmark.fetch import staged_paths
from benchmark.measurements import v2_fresh_walk as fresh_walk
from benchmark.measurements.v2_fresh_walk import (
    FRESH_SOURCE,
    RESERVE_SOURCE,
    FreshRun,
    fresh_manifest_path,
    fresh_plan,
    run_fresh_walk,
)
from benchmark.measurements.v2_fresh_walk_prior import PriorState, prior_state
from benchmark.measurements.v2_fresh_walk_spec import FreshWalkSpec, FreshWalkSpecError
from benchmark.protocol import ArchiveItemStratum, Protocol, load_protocol
from benchmark.selection import walk_order
from benchmark.systems_pipeline import parse_walk_manifest
from benchmark.systems_stage import HarnessFailure
from benchmark.walk import AdmittedRule, AwaitingAdjudication, RunInvalid, RunLayout


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The real protocol, once per module."""
    return load_protocol()


def _examined(reference: ReferenceWalk) -> dict[str, tuple[str, ...]]:
    """Every identifier the reference walk's trail names, per stratum, as the v14 rule takes."""
    by: dict[str, set[str]] = {}
    for line in read_lines(reference.layout.audit_path):
        by.setdefault(line["stratum"], set()).add(line["identifier"])
    return {name: tuple(sorted(ids)) for name, ids in by.items()}


class Fresh:
    """A fresh walk over a reference walk: its spec, prior state, layout and universes."""

    def __init__(
        self, root: Path, reference: ReferenceWalk, protocol: Protocol | None = None
    ) -> None:
        self.reference = reference
        self.protocol = protocol or reference.protocol
        self.spec: FreshWalkSpec = spec_for(reference, _examined(reference))
        inputs = reference.harness.inputs(reference.universes)
        self.prior: PriorState = prior_state(
            self.spec,
            reference.manifest,
            inputs.training,
            inputs.training_references,
            (),
            inputs.features,
        )
        fresh = root / "fresh"
        fresh.mkdir()
        self.layout = RunLayout(fresh)
        self.universes: dict[str, CandidateUniverse] = dict(reference.universes)

    def add_piano(self, identifier: str, samples: Any, seed: int) -> None:
        """Add one piano candidate to the world and to the fresh walk's piano universe."""
        self.reference.world.add(identifier, samples, seed=seed)
        files = [
            *self.universes["solo_piano"].files,
            ListedFile(identifier, "Pianist A", None, None, None),
        ]
        self.universes["solo_piano"] = universe_of(self.protocol, "solo_piano", files)

    def run(self) -> FreshRun | RunInvalid | AwaitingAdjudication:
        """Run the fresh walk."""
        inputs = self.reference.harness.inputs(self.universes)
        return run_fresh_walk(self.spec, self.protocol, self.layout, inputs, self.prior)

    def piano_order(self) -> Sequence[str]:
        """The fresh walk's piano order over its universe."""
        return walk_order(
            [f.identifier for f in self.universes["solo_piano"].files], self.spec.seed
        )


@pytest.fixture
def fresh(tmp_path: Path, protocol: Protocol) -> Fresh:
    """A fresh walk over a reference walk whose piano universe has four unexamined candidates."""
    return Fresh(tmp_path, make_reference_walk(tmp_path, protocol, extra_piano=4))


class TestPlan:
    """Each stratum's plan: the new admissions the target leaves, and its exclusions."""

    def test_the_plan_needs_the_target_less_the_reserve(self, fresh: Fresh) -> None:
        """Target 3 with one reserve admission leaves two fresh positions in each stratum."""
        plan = fresh_plan(fresh.spec, "solo_piano", fresh.prior)
        assert plan.seed == fresh.spec.seed
        assert plan.partitions == ("fresh", "fresh")
        assert dict(plan.excluded) == dict.fromkeys(
            fresh.spec.excluded["solo_piano"], "EXCLUDED_BY_PRIOR_WALK"
        )

    def test_a_reserve_larger_than_the_target_is_refused(self, fresh: Fresh) -> None:
        """A target below the reserve cannot be met by adding, so the run refuses to start."""
        spec = dataclasses.replace(fresh.spec, target_per_stratum=0)
        with pytest.raises(FreshWalkSpecError, match="target"):
            fresh_plan(spec, "solo_piano", fresh.prior)


class TestFreshWalk:
    """The walk over the reference state, and what it writes."""

    def test_excluded_candidates_are_skipped_and_new_ones_fill_the_target(
        self, fresh: Fresh
    ) -> None:
        """Piano skips the three reference candidates and admits two new ones. Chamber has no
        candidate left, so it is short with its reserve recording only."""
        outcome = fresh.run()
        assert isinstance(outcome, FreshRun)
        excluded = set(fresh.spec.excluded["solo_piano"])
        piano = [r for r in read_lines(fresh.layout.audit_path) if r["stratum"] == "solo_piano"]
        assert all(r["outcome"] == "skipped" for r in piano if r["identifier"] in excluded)
        admitted = [r["identifier"] for r in piano if r["outcome"] == "admitted"]
        assert admitted == [i for i in fresh.piano_order() if i not in excluded][:2]
        manifest = json.loads(fresh_manifest_path(fresh.layout).read_bytes())
        assert manifest["strata"] == {
            "solo_piano": {
                "status": "complete",
                "reserve": 1,
                "admitted": 2,
                "total": 3,
                "target": 3,
            },
            "chamber": {"status": "short", "reserve": 1, "admitted": 0, "total": 1, "target": 3},
        }

    def test_every_excluded_candidate_is_skipped_and_never_fetched(self, fresh: Fresh) -> None:
        """With a target the universe cannot meet, the walk passes every candidate, so each of
        the three excluded ones has a skipped line and none is fetched by the fresh walk."""
        fresh.spec = dataclasses.replace(fresh.spec, target_per_stratum=30)
        before = len(fresh.reference.world.fetched)
        assert isinstance(fresh.run(), FreshRun)
        excluded = set(fresh.spec.excluded["solo_piano"])
        lines = [r for r in read_lines(fresh.layout.audit_path) if r["stratum"] == "solo_piano"]
        skipped = {r["identifier"] for r in lines if r["outcome"] == "skipped"}
        assert skipped == excluded and len(excluded) == 3
        assert not excluded & set(fresh.reference.world.fetched[before:])
        assert all(r["code"] == fresh.spec.skip_code for r in lines if r["outcome"] == "skipped")

    def test_the_manifest_lists_the_reserve_first_then_the_new_recordings(
        self, fresh: Fresh
    ) -> None:
        """Positions run from 1 within each stratum, reserve first, each with its source."""
        assert isinstance(fresh.run(), FreshRun)
        manifest = json.loads(fresh_manifest_path(fresh.layout).read_bytes())
        piano = [r for r in manifest["recordings"] if r["stratum"] == "solo_piano"]
        assert [(r["position"], r["source"]) for r in piano] == [
            (1, RESERVE_SOURCE),
            (2, FRESH_SOURCE),
            (3, FRESH_SOURCE),
        ]
        reserve = fresh.prior.reserve[0]
        assert (piano[0]["identifier"], piano[0]["canonical_sha256"]) == (
            reserve.identifier,
            reserve.canonical_sha256,
        )
        assert manifest["spec_sha256"] == fresh.spec.sha256
        assert (
            manifest["reference_walk_manifest_sha256"] == fresh.spec.reference_walk.manifest_sha256
        )

    def test_the_fresh_manifest_is_refused_as_a_walk_manifest(self, fresh: Fresh) -> None:
        """The systems stage's reader refuses it, so it cannot be scored as a v14 walk."""
        assert isinstance(fresh.run(), FreshRun)
        raw = fresh_manifest_path(fresh.layout).read_bytes()
        with pytest.raises(HarnessFailure):
            parse_walk_manifest(raw, fresh.layout.root, fresh.protocol.source_sha256)
        assert not fresh.layout.manifest_path.exists()

    def test_a_copy_of_a_reference_test_admission_is_rejected(self, fresh: Fresh) -> None:
        """A candidate with a reference test admission's samples fails the admitted-digest rule,
        though test admissions do not count toward the cap."""
        test_admission = next(
            a for a in fresh.reference.manifest.admissions if a.partition.value == "test"
        )
        samples = fresh.reference.world.samples[test_admission.identifier]
        fresh.add_piano("musopen-chopin-complete-works-flac/copy.flac", samples.copy(), seed=900)
        fresh.spec = dataclasses.replace(fresh.spec, target_per_stratum=30)
        assert isinstance(fresh.run(), FreshRun)
        line = next(
            r for r in read_lines(fresh.layout.audit_path) if r["identifier"].endswith("copy.flac")
        )
        assert (line["outcome"], line["code"]) == (
            "rejected",
            AdmittedRule.DECODED_PCM_SHA256.value,
        )

    def test_only_the_reserve_counts_toward_the_cap(
        self, tmp_path: Path, protocol: Protocol
    ) -> None:
        """With a cap of 2, the one reserve recording leaves room for one new admission. The two
        test admissions in the same cluster do not use it up."""
        reference = make_reference_walk(tmp_path, protocol, extra_piano=4)
        capped = _with_cap(reference.protocol, 2)
        fresh = Fresh(tmp_path, reference, capped)
        fresh.spec = dataclasses.replace(fresh.spec, target_per_stratum=30)
        assert isinstance(fresh.run(), FreshRun)
        piano = [r for r in read_lines(fresh.layout.audit_path) if r["stratum"] == "solo_piano"]
        walked = [r for r in piano if r["outcome"] != "skipped"]
        assert [r["outcome"] for r in walked][:2] == ["admitted", "rejected"]
        assert walked[1]["code"] == capped.selection.cluster_cap_code

    def test_a_flagged_candidate_halts_without_a_fresh_manifest(self, fresh: Fresh) -> None:
        """A candidate whose features match a reference admission awaits adjudication."""
        fresh.add_piano(
            "musopen-chopin-complete-works-flac/alike.flac", long_tone_variant(60), seed=100
        )
        fresh.spec = dataclasses.replace(fresh.spec, target_per_stratum=30)
        outcome = fresh.run()
        assert isinstance(outcome, AwaitingAdjudication)
        assert outcome.identifier.endswith("alike.flac")
        assert fresh.layout.halt_path.exists()
        assert not fresh_manifest_path(fresh.layout).exists()


def _with_cap(protocol: Protocol, cap: int) -> Protocol:
    """The protocol with the piano stratum's cluster cap replaced."""
    strata = tuple(
        dataclasses.replace(s, cluster_cap=cap) if isinstance(s, ArchiveItemStratum) else s
        for s in protocol.selection.strata
    )
    return dataclasses.replace(
        protocol, selection=dataclasses.replace(protocol.selection, strata=strata)
    )


def test_the_plan_mapping_is_read_only(fresh: Fresh) -> None:
    """The exclusions a plan carries cannot be changed by the walk that reads them."""
    plan = fresh_plan(fresh.spec, "solo_piano", fresh.prior)
    assert isinstance(plan.excluded, MappingProxyType)


class TestDryRun:
    """The dry run reports from the frozen inputs, and fetches and writes nothing."""

    def test_the_report_counts_what_each_stratum_would_walk(
        self, fresh: Fresh, tmp_path: Path
    ) -> None:
        """Piano: 7 candidates, 3 excluded, 4 left in one cluster, room for 2 to reach 3."""
        staging = tmp_path / "staging"
        staging.mkdir()
        report = fresh_walk.dry_run_report(
            fresh.spec, fresh.protocol, fresh.reference.manifest, fresh.universes, staging
        )
        piano = report["strata"]["solo_piano"]
        assert {k: piano[k] for k in ("candidates", "excluded", "remaining", "reserve", "needed")} == {
            "candidates": 7, "excluded": 3, "remaining": 4, "reserve": 1, "needed": 2,
        }  # fmt: skip
        assert piano["remaining_clusters"] == 1
        assert piano["cap_upper_bound"] == 4
        assert report["strata"]["chamber"]["remaining"] == 0
        assert report["spec_sha256"] == fresh.spec.sha256

    def test_staged_piano_files_are_left_out_of_the_download(
        self, fresh: Fresh, tmp_path: Path
    ) -> None:
        """A remaining candidate already staged adds nothing to the bytes still to fetch."""
        staging = tmp_path / "staging"
        staging.mkdir()
        sized = [dataclasses.replace(f, size=1000) for f in fresh.universes["solo_piano"].files]
        fresh.universes["solo_piano"] = universe_of(fresh.protocol, "solo_piano", sized)
        remaining = [f for f in sized if f.identifier not in fresh.spec.excluded["solo_piano"]]
        staged_paths(staging, remaining[0].identifier, ".flac")[0].write_bytes(b"x")
        report = fresh_walk.dry_run_report(
            fresh.spec, fresh.protocol, fresh.reference.manifest, fresh.universes, staging
        )
        piano = report["strata"]["solo_piano"]
        assert (piano["staged"], piano["bytes_to_fetch"]) == (1, 1000 * (len(remaining) - 1))

    def test_an_excluded_identifier_outside_the_universe_is_refused(
        self, fresh: Fresh, tmp_path: Path
    ) -> None:
        """Every stored exclusion must name a candidate of its stratum's frozen universe."""
        stray = {
            **fresh.spec.excluded,
            "solo_piano": (*fresh.spec.excluded["solo_piano"], "zz/none"),
        }
        spec = dataclasses.replace(fresh.spec, excluded=MappingProxyType(stray))
        with pytest.raises(FreshWalkSpecError, match="not in its universe"):
            fresh_walk.dry_run_report(
                spec, fresh.protocol, fresh.reference.manifest, fresh.universes, tmp_path
            )

    def test_main_dry_run_prints_the_report_and_never_fetches(
        self,
        fresh: Fresh,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The dry run reads the frozen inputs and stops: no chamber archive, no training
        references, no run directory."""
        _patch_loaders(monkeypatch, fresh, tmp_path)
        assert fresh_walk.main(["--dry-run"]) == fresh_walk.EXIT_OK
        report = json.loads(capsys.readouterr().out)
        assert report["strata"]["solo_piano"]["remaining"] == 4
        assert not (tmp_path / "runs").exists()

    def test_main_refuses_when_the_earlier_walks_do_not_check(
        self, fresh: Fresh, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed exclusion check refuses before any run directory exists."""
        _patch_loaders(monkeypatch, fresh, tmp_path)

        def refuse(_: FreshWalkSpec) -> Any:
            raise FreshWalkSpecError("trails derive other exclusions")

        monkeypatch.setattr(fresh_walk, "checked_exclusions", refuse)
        assert fresh_walk.main(["--dry-run"]) == fresh_walk.EXIT_REFUSED
        assert fresh_walk.main([]) == fresh_walk.EXIT_REFUSED
        assert not (tmp_path / "runs").exists()


def _patch_loaders(monkeypatch: pytest.MonkeyPatch, fresh: Fresh, tmp_path: Path) -> None:
    """Point main at the fake spec, protocol and reference walk, and make any fetch fail."""

    def forbidden(*_: Any, **__: Any) -> Any:
        raise AssertionError("a dry run must not reach this")

    monkeypatch.setattr(fresh_walk, "load_protocol", lambda: fresh.protocol)
    monkeypatch.setattr(fresh_walk, "load_spec", lambda: fresh.spec)
    monkeypatch.setattr(fresh_walk, "checked_exclusions", lambda spec: spec.excluded)
    monkeypatch.setattr(
        fresh_walk, "load_reference_manifest", lambda spec, p: fresh.reference.manifest
    )
    monkeypatch.setattr(fresh_walk, "load_universes", lambda p: fresh.universes)
    monkeypatch.setattr(fresh_walk, "STAGING_DIR", tmp_path / "staging")
    monkeypatch.setattr(fresh_walk, "FRESH_RUNS_ROOT", tmp_path / "runs")
    for name in ("prepare_chamber", "build_inputs", "new_run_layout"):
        monkeypatch.setattr(fresh_walk, name, forbidden)
