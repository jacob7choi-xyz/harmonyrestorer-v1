"""What the fresh walk inherits from the v14 walk before it examines its first candidate.

The fresh partition starts with the v14 walk's `test_reserve` admissions, so those count toward
each cluster's cap. Every v14 admission, of any partition, is also a recording the fresh walk
must not admit again, so all of them enter the digest checks and the duplicate screen. That is
why the walk state is filled here in two parts rather than through `WalkState.record_admission`,
which would count every admission toward the cap.
"""

from __future__ import annotations

import hashlib
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from benchmark.adjudication import AdjudicationRecord
from benchmark.duplicate_screen import RecordingIdentity, Reference
from benchmark.measurements.v2_fresh_walk_spec import FreshWalkSpec, FreshWalkSpecError
from benchmark.protocol import Protocol
from benchmark.runner import CanonicalFile, CanonicalFileError
from benchmark.selection import TrainingIdentities
from benchmark.systems_pipeline import (
    Admission,
    WalkManifest,
    parse_walk_manifest,
    read_walk_manifest_bytes,
)
from benchmark.walk import FeatureFn, WalkState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriorState:
    """The walk state the fresh walk starts from, and the reserve admissions it takes over.

    Attributes:
        state: Every reference walk admission in the digests and references; only the reserve
            admissions in the cluster counts.
        reserve: The reference walk's reserve admissions, in manifest order.
        reserve_counts: How many reserve admissions each stratum takes over.
    """

    state: WalkState
    reserve: tuple[Admission, ...]
    reserve_counts: Mapping[str, int]


def load_reference_manifest(spec: FreshWalkSpec, protocol: Protocol) -> WalkManifest:
    """The reference walk's manifest, bound to the specification and checked as a walk manifest.

    Raises:
        FreshWalkSpecError: If the loaded protocol or the manifest's bytes differ from the
            specification's digests.
        HarnessFailure: If the manifest fails any check of `parse_walk_manifest`.
    """
    if protocol.source_sha256 != spec.protocol_sha256:
        logger.error("Loaded protocol %s is not the specification's", protocol.source_sha256)
        raise FreshWalkSpecError("the loaded protocol is not the one the specification names")
    walk = spec.reference_walk
    raw = read_walk_manifest_bytes(walk.manifest_path)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != walk.manifest_sha256:
        logger.error("Reference walk manifest digest %s, expected %s", actual, walk.manifest_sha256)
        raise FreshWalkSpecError(f"reference walk manifest digest is {actual}")
    return parse_walk_manifest(raw, walk.run_dir, protocol.source_sha256)


def _reference(admission: Admission, features: FeatureFn) -> Reference:
    """The admission as a screen reference, from its canonical samples after their own check."""
    canonical = CanonicalFile(
        path=admission.canonical_path,
        sha256=admission.canonical_sha256,
        samples=admission.samples,
        raw_sha256=admission.raw_sha256,
        decoded_pcm_sha256=admission.decoded_pcm_sha256,
    )
    try:
        samples = np.array(canonical.load(), dtype=np.float64, copy=True)
    except CanonicalFileError as error:
        logger.error("Canonical file for %s failed its check: %s", admission.identifier, error)
        raise FreshWalkSpecError(f"canonical file for {admission.identifier}: {error}") from error
    samples.setflags(write=False)
    identity = RecordingIdentity(
        admission.identifier, admission.raw_sha256, admission.decoded_pcm_sha256
    )
    return Reference(identity, features(samples)[0])


def prior_state(
    spec: FreshWalkSpec,
    manifest: WalkManifest,
    training: TrainingIdentities,
    training_references: Sequence[Reference],
    adjudications: Sequence[AdjudicationRecord],
    features: FeatureFn,
) -> PriorState:
    """The fresh walk's starting state, from the reference walk's admissions.

    Raises:
        FreshWalkSpecError: If an admission's canonical file fails its own check.
    """
    references = [_reference(admission, features) for admission in manifest.admissions]
    reserve = tuple(a for a in manifest.admissions if a.partition.value == spec.reserve_partition)
    state = WalkState(
        training=training,
        training_references=training_references,
        adjudications=tuple(adjudications),
        admitted_raw={a.raw_sha256 for a in manifest.admissions},
        admitted_decoded={a.decoded_pcm_sha256 for a in manifest.admissions},
        admitted_references=references,
        cluster_counts=Counter((a.stratum, a.cluster) for a in reserve),
    )
    counts = Counter(a.stratum for a in reserve)
    logger.info(
        "Prior state: %d reference admissions, reserve %s",
        len(manifest.admissions),
        dict(sorted(counts.items())),
    )
    return PriorState(state, reserve, MappingProxyType(dict(counts)))
