"""Tests for the fresh walk's specification and the exclusions derived from earlier walks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from benchmark.measurements.v2_fresh_walk_spec import (
    SPEC_PATH,
    SPEC_SHA256,
    ExclusionRule,
    FreshWalkSpecError,
    checked_exclusions,
    derive_exclusions,
    load_spec,
    parse_spec,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _line(stratum: str, identifier: str, outcome: str, decoded: str | None) -> dict[str, Any]:
    """An audit line with the fields the derivation reads."""
    return {
        "stratum": stratum,
        "position": 1,
        "identifier": identifier,
        "outcome": outcome,
        "code": None,
        "partition": None,
        "admission_position": None,
        "details": {"decoded_pcm_sha256": decoded},
    }


class Runs:
    """Two earlier walks written under a temporary repository root, and a spec naming them."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.protocol = root / "protocol.json"
        self.protocol.write_bytes(b'{"version": 14}')
        self.walks: dict[str, list[dict[str, Any]]] = {
            "v14": [
                _line("solo_piano", "piano/a", "admitted", "1" * 64),
                _line("solo_piano", "piano/b", "rejected", None),
                _line("chamber", "musicnet/1", "rejected", "2" * 64),
            ],
            "v13": [
                _line("solo_piano", "piano/c", "rejected", "3" * 64),
                _line("solo_piano", "piano/d", "rejected", None),
                _line("chamber", "musicnet/2", "rejected", None),
            ],
        }
        self.excluded = {"chamber": ["musicnet/1"], "solo_piano": ["piano/a", "piano/b", "piano/c"]}

    def write(self, name: str, trail: bytes | None = None, manifest: Any = None) -> dict[str, Any]:
        """Write one walk's trail and manifest, and return its spec entry."""
        run = self.root / "runs" / name
        run.mkdir(parents=True, exist_ok=True)
        if trail is None:
            trail = b"".join(json.dumps(line).encode() + b"\n" for line in self.walks[name])
        (run / "audit_trail.jsonl").write_bytes(trail)
        if manifest is None:
            manifest = {"protocol_sha256": _sha(self.protocol.read_bytes()),
                        "audit_trail_sha256": _sha(trail)}  # fmt: skip
        manifest_bytes = json.dumps(manifest).encode()
        (run / "walk_manifest.json").write_bytes(manifest_bytes)
        rule = ExclusionRule.EVERY_EXAMINED if name == "v14" else ExclusionRule.DECODED_OR_ADMITTED
        return {
            "name": name,
            "run_dir": f"runs/{name}",
            "protocol": {"path": "protocol.json", "sha256": _sha(self.protocol.read_bytes())},
            "walk_manifest": {"sha256": _sha(manifest_bytes)},
            "audit_trail": {"sha256": _sha(trail)},
            "excludes": rule.value,
        }

    def spec_bytes(self, priors: list[dict[str, Any]], **overrides: Any) -> bytes:
        """A specification over *priors*, with any top-level value replaced."""
        spec: dict[str, Any] = {
            "name": "test",
            "seed": 20261209,
            "target_per_stratum": 30,
            "partition": "fresh",
            "reserve_partition": "test_reserve",
            "skip_code": "EXCLUDED_BY_PRIOR_WALK",
            "protocol": {"path": "protocol.json", "sha256": _sha(self.protocol.read_bytes())},
            "reference_walk": "v14",
            "prior_walks": priors,
            "excluded": self.excluded,
        }
        spec.update(overrides)
        return json.dumps(spec).encode()

    def parsed(self, data: bytes) -> Any:
        """*data* parsed under this root with its own digest."""
        return parse_spec(data, _sha(data), repo_root=self.root)


@pytest.fixture
def runs(tmp_path: Path) -> Runs:
    """Two earlier walks under a temporary root."""
    return Runs(tmp_path)


class TestCommittedSpec:
    """The specification file committed with the code."""

    def test_the_committed_spec_loads_with_the_values_the_evaluation_fixes(self) -> None:
        """Seed 20261209, 30 per stratum, v14 as the reference walk, and both prior walks."""
        spec = load_spec()
        assert (spec.seed, spec.target_per_stratum, spec.reference_walk.name) == (
            20261209,
            30,
            "v14",
        )
        assert [w.name for w in spec.prior_walks] == ["v14", "v13"]
        assert {k: len(v) for k, v in spec.excluded.items()} == {"chamber": 38, "solo_piano": 96}

    def test_one_changed_byte_is_refused(self) -> None:
        """The pinned digest makes an edited file unusable."""
        with pytest.raises(FreshWalkSpecError, match="specification digest"):
            parse_spec(SPEC_PATH.read_bytes() + b" ", SPEC_SHA256)


class TestSpecShape:
    """Values the parser refuses."""

    def test_a_run_directory_outside_the_repository_is_refused(self, runs: Runs) -> None:
        """A prior walk's run_dir may not lead out of the repository root."""
        entry = runs.write("v14")
        entry["run_dir"] = "../elsewhere"
        with pytest.raises(FreshWalkSpecError, match="outside the repository"):
            runs.parsed(runs.spec_bytes([entry]))

    def test_a_reference_walk_that_is_not_a_prior_walk_is_refused(self, runs: Runs) -> None:
        """The reference walk must be one of the listed prior walks."""
        with pytest.raises(FreshWalkSpecError, match="reference_walk"):
            runs.parsed(runs.spec_bytes([runs.write("v13")]))

    def test_an_unsorted_exclusion_list_is_refused(self, runs: Runs) -> None:
        """Stored lists are sorted and distinct, so a comparison with the derivation is exact."""
        data = runs.spec_bytes([runs.write("v14")], excluded={"solo_piano": ["piano/b", "piano/a"]})
        with pytest.raises(FreshWalkSpecError, match="sorted list"):
            runs.parsed(data)


class TestDerivation:
    """Exclusions derived from the earlier walks' bound files."""

    def test_each_walk_contributes_under_its_own_rule(self, runs: Runs) -> None:
        """v14 excludes every examined candidate; v13 only those it decoded or admitted."""
        spec = runs.parsed(runs.spec_bytes([runs.write("v14"), runs.write("v13")]))
        assert derive_exclusions(spec) == {
            "chamber": ("musicnet/1",),
            "solo_piano": ("piano/a", "piano/b", "piano/c"),
        }
        assert checked_exclusions(spec) == spec.excluded

    def test_stored_lists_that_the_trails_do_not_derive_are_refused(self, runs: Runs) -> None:
        """A stored list with an identifier no trail gives stops the run."""
        stored = {**runs.excluded, "chamber": ["musicnet/1", "musicnet/9"]}
        data = runs.spec_bytes([runs.write("v14"), runs.write("v13")], excluded=stored)
        with pytest.raises(FreshWalkSpecError, match="derive other exclusions"):
            checked_exclusions(runs.parsed(data))

    def test_a_trail_edited_after_the_spec_is_refused(self, runs: Runs) -> None:
        """The trail's bytes must have the digest the specification records."""
        spec = runs.parsed(runs.spec_bytes([runs.write("v14"), runs.write("v13")]))
        trail = spec.reference_walk.audit_path
        trail.write_bytes(trail.read_bytes().replace(b"piano/b", b"piano/z"))
        with pytest.raises(FreshWalkSpecError, match="v14 audit trail digest"):
            derive_exclusions(spec)

    def test_a_manifest_binding_another_trail_is_refused(self, runs: Runs) -> None:
        """The manifest must name the same trail digest as the specification."""
        manifest = {
            "protocol_sha256": _sha(runs.protocol.read_bytes()),
            "audit_trail_sha256": "0" * 64,
        }
        spec = runs.parsed(runs.spec_bytes([runs.write("v14", manifest=manifest)]))
        with pytest.raises(FreshWalkSpecError, match="binds another audit trail"):
            derive_exclusions(spec)

    def test_a_manifest_naming_another_protocol_is_refused(self, runs: Runs) -> None:
        """The manifest must name the protocol file the specification records."""
        trail = b'{"x": 1}\n'
        manifest = {"protocol_sha256": "0" * 64, "audit_trail_sha256": _sha(trail)}
        spec = runs.parsed(runs.spec_bytes([runs.write("v14", trail=trail, manifest=manifest)]))
        with pytest.raises(FreshWalkSpecError, match="names another protocol"):
            derive_exclusions(spec)

    def test_an_empty_trail_is_refused(self, runs: Runs) -> None:
        """A trail with no line excludes nothing, which no real walk produces, so it stops."""
        spec = runs.parsed(runs.spec_bytes([runs.write("v14", trail=b"")]))
        with pytest.raises(FreshWalkSpecError, match="audit trail is empty"):
            derive_exclusions(spec)

    def test_an_edited_protocol_file_is_refused(self, runs: Runs) -> None:
        """The protocol file the earlier walk ran under must still have its recorded digest."""
        spec = runs.parsed(runs.spec_bytes([runs.write("v14")]))
        runs.protocol.write_bytes(b'{"version": 15}')
        with pytest.raises(FreshWalkSpecError, match="v14 protocol digest"):
            derive_exclusions(spec)
