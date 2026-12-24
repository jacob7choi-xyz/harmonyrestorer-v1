"""Tests for the state the fresh walk inherits from its reference walk."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from fresh_walk_fakes import ReferenceWalk, make_reference_walk, spec_for

from benchmark.measurements.v2_fresh_walk_prior import (
    PriorState,
    load_reference_manifest,
    prior_state,
)
from benchmark.measurements.v2_fresh_walk_spec import FreshWalkSpecError
from benchmark.protocol import Protocol, load_protocol
from benchmark.systems_stage import HarnessFailure


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The real protocol, once per module."""
    return load_protocol()


@pytest.fixture
def reference(tmp_path: Path, protocol: Protocol) -> ReferenceWalk:
    """A finished reference walk on fakes."""
    return make_reference_walk(tmp_path, protocol)


def _prior(reference: ReferenceWalk) -> PriorState:
    inputs = reference.harness.inputs(reference.universes)
    return prior_state(
        spec_for(reference, {}),
        reference.manifest,
        inputs.training,
        inputs.training_references,
        (),
        inputs.features,
    )


class TestPriorState:
    """Every reference admission blocks a repeat; only the reserve counts toward the cap."""

    def test_every_reference_admission_enters_the_digests_and_references(
        self, reference: ReferenceWalk
    ) -> None:
        """All five admissions, of every partition, are in the digest sets and the screen."""
        prior = _prior(reference)
        admissions = reference.manifest.admissions
        assert len(admissions) == 5
        assert prior.state.admitted_raw == {a.raw_sha256 for a in admissions}
        assert prior.state.admitted_decoded == {a.decoded_pcm_sha256 for a in admissions}
        assert [r.identity.identifier for r in prior.state.admitted_references] == [
            a.identifier for a in admissions
        ]

    def test_only_reserve_admissions_count_toward_the_cluster_cap(
        self, reference: ReferenceWalk
    ) -> None:
        """Piano's two test admissions share the reserve's cluster but are not counted."""
        prior = _prior(reference)
        assert dict(prior.state.cluster_counts) == {
            ("solo_piano", "Pianist A"): 1,
            ("chamber", "Ensemble"): 1,
        }
        assert dict(prior.reserve_counts) == {"solo_piano": 1, "chamber": 1}
        assert [a.partition.value for a in prior.reserve] == ["test_reserve", "test_reserve"]

    def test_the_references_carry_the_features_of_the_canonical_samples(
        self, reference: ReferenceWalk
    ) -> None:
        """Each reference's features are the ones the feature function gives its samples."""
        prior = _prior(reference)
        for ref in prior.state.admitted_references:
            assert ref.features is reference.world.features[ref.identity.identifier]

    def test_an_edited_canonical_file_stops_before_any_state(
        self, reference: ReferenceWalk
    ) -> None:
        """A canonical file that no longer has its digest is refused, naming the admission."""
        edited = reference.manifest.admissions[0]
        edited.canonical_path.write_bytes(edited.canonical_path.read_bytes()[:-8])
        with pytest.raises(FreshWalkSpecError, match=edited.identifier):
            _prior(reference)


class TestReferenceManifest:
    """The reference manifest is bound to the specification before it is parsed."""

    def test_the_bound_manifest_loads(self, reference: ReferenceWalk) -> None:
        """A manifest with the specification's digest parses to the reference walk's admissions."""
        manifest = load_reference_manifest(spec_for(reference, {}), reference.protocol)
        assert manifest.admissions == reference.manifest.admissions

    def test_a_manifest_with_other_bytes_is_refused(self, reference: ReferenceWalk) -> None:
        """One byte added to the manifest makes its digest differ from the specification's."""
        spec = spec_for(reference, {})
        path = reference.layout.manifest_path
        path.write_bytes(path.read_bytes() + b" ")
        with pytest.raises(FreshWalkSpecError, match="reference walk manifest"):
            load_reference_manifest(spec, reference.protocol)

    def test_another_loaded_protocol_is_refused(self, reference: ReferenceWalk) -> None:
        """The loaded protocol must be the one the specification names."""
        other = dataclasses.replace(reference.protocol, source_sha256="0" * 64)
        with pytest.raises(FreshWalkSpecError, match="loaded protocol"):
            load_reference_manifest(spec_for(reference, {}), other)

    def test_an_edited_audit_trail_is_refused_by_the_manifest_check(
        self, reference: ReferenceWalk
    ) -> None:
        """The walk manifest's own trail binding still applies to the reference walk."""
        trail = reference.layout.audit_path
        trail.write_bytes(trail.read_bytes() + b"\n")
        with pytest.raises(HarnessFailure):
            load_reference_manifest(spec_for(reference, {}), reference.protocol)
