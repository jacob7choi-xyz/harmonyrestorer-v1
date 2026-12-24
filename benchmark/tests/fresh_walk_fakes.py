"""A small reference walk, made with the walk's own driver on fakes, for the fresh walk tests.

The reference walk admits two piano recordings to `test` and one to `test_reserve`, and one
chamber recording to each. Its manifest and canonical files are real files in a temporary
directory, so the fresh walk reads them through the same checks as the v14 run's.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from walk_fakes import (
    CHAMBER_SOURCE,
    Harness,
    World,
    add_piano,
    long_tone_variant,
    shrunk,
    universe_of,
)

from benchmark.candidate_universe import CandidateUniverse, ListedFile
from benchmark.measurements.v2_fresh_walk_spec import ExclusionRule, FreshWalkSpec, PriorWalk
from benchmark.protocol import Protocol
from benchmark.systems_pipeline import WalkManifest, parse_walk_manifest
from benchmark.walk import RunLayout, WalkRun, run_walk

PIANO_PARTITIONS = {"test": 2, "test_reserve": 1}
CHAMBER_PARTITIONS = {"test": 1, "test_reserve": 1}


@dataclass(frozen=True)
class ReferenceWalk:
    """The reference walk's protocol, world, universes, files and parsed manifest."""

    protocol: Protocol
    world: World
    harness: Harness
    layout: RunLayout
    universes: dict[str, CandidateUniverse]
    piano: list[ListedFile]
    chamber: list[ListedFile]
    manifest: WalkManifest


def make_reference_walk(root: Path, protocol: Protocol, extra_piano: int = 0) -> ReferenceWalk:
    """Run the walk driver on fakes under *root*, and parse the manifest it writes.

    The universes hold *extra_piano* piano candidates beyond the three the walk admits, for a
    later walk to examine.
    """
    proto = shrunk(protocol, piano=PIANO_PARTITIONS, chamber=CHAMBER_PARTITIONS)
    run = root / "reference"
    run.mkdir()
    layout = RunLayout(run)
    world = World(run, proto)
    piano = add_piano(world, 3 + extra_piano)
    chamber = [ListedFile(f"{CHAMBER_SOURCE}/{i}", "Ensemble", None, None, None) for i in (1, 2)]
    for index, listed in enumerate(chamber):
        world.add(listed.identifier, long_tone_variant(80 + index), seed=400 + index)
    universes = {
        "solo_piano": universe_of(proto, "solo_piano", piano),
        "chamber": universe_of(proto, "chamber", chamber),
    }
    harness = Harness(world, proto, layout)
    outcome = run_walk(proto, layout, harness.inputs(universes))
    assert isinstance(outcome, WalkRun)
    raw = layout.manifest_path.read_bytes()
    manifest = parse_walk_manifest(raw, run, proto.source_sha256)
    return ReferenceWalk(proto, world, harness, layout, universes, piano, chamber, manifest)


def spec_for(reference: ReferenceWalk, excluded: dict[str, tuple[str, ...]]) -> FreshWalkSpec:
    """A specification whose reference walk is *reference*, with the given exclusions."""
    run = reference.layout.root
    walk = PriorWalk(
        name="reference",
        run_dir=run,
        protocol_path=run / "unused-protocol.json",
        protocol_sha256=reference.protocol.source_sha256,
        manifest_sha256=hashlib.sha256(reference.layout.manifest_path.read_bytes()).hexdigest(),
        audit_trail_sha256=reference.manifest.audit_trail_sha256,
        excludes=ExclusionRule.EVERY_EXAMINED,
    )
    return FreshWalkSpec(
        sha256="f" * 64,
        seed=reference.protocol.selection.seed + 1,
        target_per_stratum=3,
        partition="fresh",
        reserve_partition="test_reserve",
        skip_code="EXCLUDED_BY_PRIOR_WALK",
        protocol_sha256=reference.protocol.source_sha256,
        reference_walk=walk,
        prior_walks=(walk,),
        excluded=MappingProxyType(excluded),
    )
