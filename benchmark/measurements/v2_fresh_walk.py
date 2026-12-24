"""Model v2's fresh walk: the fresh partition of `docs/model-v2-evaluation.md`, built on disk.

The walk runs the benchmark's own predicates (`benchmark.walk.walk_stratum`) under the
specification in `benchmark/manifests/v2_fresh_walk_spec.json`: the specification's seed, a
partition that the reference walk's reserve admissions start, and the earlier walks' candidates
skipped where they fall in the order. Its result is `fresh_manifest.json`, which names the
specification rather than the protocol, so the systems stage cannot read it as a v14 walk.

Usage:
    uv run python -m benchmark.measurements.v2_fresh_walk --dry-run
    uv run python -m benchmark.measurements.v2_fresh_walk --uvr-model-dir data/models/uvr
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from benchmark.atomic_write import write_atomically
from benchmark.candidate_universe import CandidateUniverse, load_universe
from benchmark.fetch import RetriesExhausted, staged_paths
from benchmark.golden_fixture import platform_token
from benchmark.measurements.v2_fresh_walk_prior import (
    PriorState,
    load_reference_manifest,
    prior_state,
)
from benchmark.measurements.v2_fresh_walk_spec import (
    REPO_ROOT,
    FreshWalkSpec,
    FreshWalkSpecError,
    checked_exclusions,
    load_spec,
)
from benchmark.protocol import Protocol, ZenodoArchiveStratum, load_protocol
from benchmark.run_preconditions import verify_run_preconditions
from benchmark.run_walk import (
    EXIT_HALTED,
    EXIT_INVALID,
    EXIT_OK,
    EXIT_REFUSED,
    OPGAN_CHECKPOINT,
    STAGING_DIR,
    UVR_ENV,
    build_inputs,
    new_run_layout,
    prepare_chamber,
    record_failure,
    resolve_uvr_dir,
)
from benchmark.systems_pipeline import Admission, WalkManifest
from benchmark.systems_stage import HarnessFailure
from benchmark.walk import (
    REPORTED_FAILURES,
    AuditTrail,
    AwaitingAdjudication,
    PlacedAdmission,
    RunInvalid,
    RunLayout,
    StratumPlan,
    StratumWalk,
    WalkContext,
    WalkDeps,
    WalkInputs,
    archive_retries_invalid,
    fetch_for,
    walk_stratum,
)

logger = logging.getLogger(__name__)

FRESH_RUNS_ROOT = REPO_ROOT / "data" / "v2_fresh_walk"
FRESH_ADJUDICATIONS_PATH = REPO_ROOT / "data" / "v2_fresh_walk_adjudications.json"
FRESH_MANIFEST_NAME = "fresh_manifest.json"
# Failures that refuse a run before its directory exists, and failures recorded inside one.
_REFUSALS: tuple[type[Exception], ...] = (FreshWalkSpecError, HarnessFailure, *REPORTED_FAILURES)
_RUN_FAILURES: tuple[type[Exception], ...] = (FreshWalkSpecError, *REPORTED_FAILURES)
RESERVE_SOURCE = "reference_walk_reserve"
FRESH_SOURCE = "fresh_walk"


@dataclass(frozen=True)
class FreshRun:
    """A fresh walk that finished validly: the reserve taken over and each stratum's walk."""

    reserve: tuple[Admission, ...]
    strata: tuple[StratumWalk, ...]
    archive_sha256: str | None


def fresh_manifest_path(layout: RunLayout) -> Path:
    """Where the fresh manifest is written, beside the audit trail it binds."""
    return layout.root / FRESH_MANIFEST_NAME


def fresh_plan(spec: FreshWalkSpec, stratum: str, prior: PriorState) -> StratumPlan:
    """The plan for one stratum: the new admissions it needs, and the identifiers it skips.

    Raises:
        FreshWalkSpecError: If the stratum's reserve already exceeds the target.
    """
    needed = spec.target_per_stratum - prior.reserve_counts.get(stratum, 0)
    if needed < 0:
        logger.error(
            "Stratum %s: reserve exceeds the target of %d", stratum, spec.target_per_stratum
        )
        raise FreshWalkSpecError(f"{stratum}: the reserve exceeds the target")
    excluded = dict.fromkeys(spec.excluded.get(stratum, ()), spec.skip_code)
    return StratumPlan(spec.seed, (spec.partition,) * needed, MappingProxyType(excluded))


def fresh_manifest_document(
    spec: FreshWalkSpec,
    protocol: Protocol,
    universes: Mapping[str, CandidateUniverse],
    run: FreshRun,
    audit_trail_sha256: str,
) -> dict[str, Any]:
    """The fresh manifest: the specification's digest, each stratum's counts, every recording.

    It has no `protocol_sha256` key, which the systems stage's manifest reader requires, so it
    cannot be read as a protocol walk. Within each stratum the reserve recordings come first.
    """
    reserve_by = {w.name: [a for a in run.reserve if a.stratum == w.name] for w in run.strata}
    recordings: list[dict[str, Any]] = []
    for walk in run.strata:
        entries = [(RESERVE_SOURCE, _from_reserve(a)) for a in reserve_by[walk.name]]
        entries += [(FRESH_SOURCE, _from_placed(walk.name, p)) for p in walk.placed]
        for position, (source, admission) in enumerate(entries, start=1):
            recordings.append(_recording(source, position, admission))
    return {
        "spec_sha256": spec.sha256,
        "walk_protocol_sha256": protocol.source_sha256,
        "reference_walk_manifest_sha256": spec.reference_walk.manifest_sha256,
        "universe_sha256": {s.name: universes[s.name].sha256 for s in protocol.selection.strata},
        "archive_sha256": run.archive_sha256,
        "audit_trail_sha256": audit_trail_sha256,
        "strata": {
            w.name: {
                "status": w.status,
                "reserve": len(reserve_by[w.name]),
                "admitted": len(w.placed),
                "total": len(reserve_by[w.name]) + len(w.placed),
                "target": spec.target_per_stratum,
            }
            for w in run.strata
        },
        "recordings": recordings,
    }


@dataclass(frozen=True)
class _Recording:
    """The fields a recording entry carries, from a reserve or a fresh admission alike."""

    stratum: str
    identifier: str
    cluster: str
    canonical_path: Path
    canonical_sha256: str
    samples: int
    raw_sha256: str
    decoded_pcm_sha256: str


def _from_reserve(admission: Admission) -> _Recording:
    """A reserve admission, as the reference walk's manifest lists it."""
    return _Recording(
        stratum=admission.stratum,
        identifier=admission.identifier,
        cluster=admission.cluster,
        canonical_path=admission.canonical_path,
        canonical_sha256=admission.canonical_sha256,
        samples=admission.samples,
        raw_sha256=admission.raw_sha256,
        decoded_pcm_sha256=admission.decoded_pcm_sha256,
    )


def _from_placed(stratum: str, placed: PlacedAdmission) -> _Recording:
    """A fresh admission, as the walk placed it."""
    admission = placed.admission
    return _Recording(
        stratum=stratum,
        identifier=admission.identifier,
        cluster=admission.cluster,
        canonical_path=admission.canonical.path,
        canonical_sha256=admission.canonical.sha256,
        samples=admission.canonical.samples,
        raw_sha256=admission.raw_sha256,
        decoded_pcm_sha256=admission.decoded_pcm_sha256,
    )


def _recording(source: str, position: int, admission: _Recording) -> dict[str, Any]:
    """One recording entry of the fresh manifest."""
    return {
        "source": source,
        "stratum": admission.stratum,
        "position": position,
        "identifier": admission.identifier,
        "cluster": admission.cluster,
        "canonical_path": str(admission.canonical_path),
        "canonical_sha256": admission.canonical_sha256,
        "samples": admission.samples,
        "raw_sha256": admission.raw_sha256,
        "decoded_pcm_sha256": admission.decoded_pcm_sha256,
    }


def run_fresh_walk(
    spec: FreshWalkSpec,
    protocol: Protocol,
    layout: RunLayout,
    inputs: WalkInputs,
    prior: PriorState,
) -> FreshRun | RunInvalid | AwaitingAdjudication:
    """Walk each stratum under its fresh plan, then write the fresh manifest.

    The manifest is written only when every stratum was walked without a halt or an invalid
    condition; a halt or an invalid run leaves its own record, as in a protocol walk.

    Args:
        spec: The fresh walk's specification.
        protocol: The loaded protocol, which must be the one the specification names.
        layout: The run directory, already created and empty.
        inputs: The injected functions, training state and universes.
        prior: The state inherited from the reference walk.

    Returns:
        The completed run, or the halt or invalid outcome that stopped it.
    """
    plans = {s.name: fresh_plan(spec, s.name, prior) for s in protocol.selection.strata}
    layout.ensure_dirs()
    ctx = WalkContext(
        protocol=protocol,
        layout=layout,
        audit=AuditTrail(layout.audit_path),
        state=prior.state,
        musicnet_metadata=inputs.musicnet_metadata,
    )
    walks: list[StratumWalk] = []
    for stratum in protocol.selection.strata:
        deps = WalkDeps(fetch_for(stratum, inputs), inputs.canonicalise, inputs.features)
        walk = walk_stratum(ctx, stratum, inputs.universes[stratum.name], deps, plans[stratum.name])
        if not isinstance(walk, StratumWalk):
            return walk
        walks.append(walk)
    run = FreshRun(prior.reserve, tuple(walks), inputs.chamber.archive_sha256)
    document = fresh_manifest_document(spec, protocol, inputs.universes, run, ctx.audit.finish())
    body = json.dumps(document, indent=2, allow_nan=False, ensure_ascii=True)
    write_atomically(fresh_manifest_path(layout), (body + "\n").encode("utf-8"))
    logger.info("Fresh walk complete; manifest written to %s", fresh_manifest_path(layout))
    return run


def load_universes(protocol: Protocol) -> dict[str, CandidateUniverse]:
    """Every stratum's frozen universe, each checked against its pinned digest."""
    return {s.name: load_universe(s) for s in protocol.selection.strata}


def _stratum_report(
    spec: FreshWalkSpec,
    stratum_name: str,
    cap: int,
    universe: CandidateUniverse,
    reserve: Sequence[Admission],
) -> tuple[dict[str, Any], list[Any]]:
    """One stratum's counts, and its candidates that the exclusions leave.

    Raises:
        FreshWalkSpecError: If an exclusion names no candidate of the universe.
    """
    ids = {f.identifier for f in universe.files}
    excluded = set(spec.excluded.get(stratum_name, ()))
    if excluded - ids:
        raise FreshWalkSpecError(f"{stratum_name}: an excluded identifier is not in its universe")
    remaining = [f for f in universe.files if f.identifier not in excluded]
    held = Counter(a.cluster for a in reserve)
    per_cluster = Counter(f.cluster for f in remaining)
    room = sum(min(n, max(0, cap - held[c])) for c, n in per_cluster.items())
    return {
        "candidates": len(universe.files),
        "excluded": len(excluded),
        "remaining": len(remaining),
        "remaining_clusters": len(per_cluster),
        "reserve": len(reserve),
        "needed": spec.target_per_stratum - len(reserve),
        "cap_upper_bound": room,
    }, remaining


def dry_run_report(
    spec: FreshWalkSpec,
    protocol: Protocol,
    reference: WalkManifest,
    universes: Mapping[str, CandidateUniverse],
    staging: Path,
) -> dict[str, Any]:
    """What a run would walk, from the specification and the frozen inputs alone.

    The cap bound counts, per cluster, the remaining candidates up to the cap less the reserve
    recordings already in it, before any eligibility check. Nothing is fetched or written.

    Raises:
        FreshWalkSpecError: If an exclusion names no candidate of its stratum's universe.
    """
    strata: dict[str, Any] = {}
    for stratum in protocol.selection.strata:
        reserve = [
            a
            for a in reference.admissions
            if a.stratum == stratum.name and a.partition.value == spec.reserve_partition
        ]
        report, remaining = _stratum_report(
            spec, stratum.name, stratum.cluster_cap, universes[stratum.name], reserve
        )
        if isinstance(stratum, ZenodoArchiveStratum):
            identifier = f"{stratum.source}/{stratum.archive}"
            report["archive_staged"] = staged_paths(staging, identifier, ".tar.gz")[0].exists()
            report["archive_bytes"] = stratum.archive_bytes
        else:
            unstaged = [
                f for f in remaining if not staged_paths(staging, f.identifier, ".flac")[0].exists()
            ]
            report["staged"] = len(remaining) - len(unstaged)
            report["bytes_to_fetch"] = sum(f.size or 0 for f in unstaged)
            report["unsized"] = sum(1 for f in unstaged if f.size is None)
        strata[stratum.name] = report
    return {"spec_sha256": spec.sha256, "seed": spec.seed, "strata": strata}


def main(argv: Sequence[str] | None = None) -> int:
    """Run the fresh walk, or with --dry-run report what it would walk, and return the exit code.

    Args:
        argv: The arguments, or None for `sys.argv`.
    """
    parser = argparse.ArgumentParser(description="Walk model v2's fresh partition.")
    parser.add_argument("--dry-run", action="store_true", help="report and fetch nothing")
    parser.add_argument("--uvr-model-dir", type=Path, default=None, help=f"defaults to ${UVR_ENV}")
    parser.add_argument("--adjudications", type=Path, default=FRESH_ADJUDICATIONS_PATH)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        protocol = load_protocol()
        spec = load_spec()
        checked_exclusions(spec)
        reference = load_reference_manifest(spec, protocol)
        if args.dry_run:
            report = dry_run_report(
                spec, protocol, reference, load_universes(protocol), STAGING_DIR
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return EXIT_OK
    except _REFUSALS as error:
        logger.error("Fresh walk refused: %s: %s", type(error).__name__, error)
        return EXIT_REFUSED
    return _start(spec, protocol, reference, args.uvr_model_dir, args.adjudications)


def _start(
    spec: FreshWalkSpec,
    protocol: Protocol,
    reference: WalkManifest,
    uvr_argument: Path | None,
    adjudications: Path,
) -> int:
    """The run's preconditions and directory, then the run itself."""
    uvr_dir = resolve_uvr_dir(uvr_argument)
    if uvr_dir is None:
        logger.error("No UVR model directory: pass --uvr-model-dir or set %s", UVR_ENV)
        return EXIT_REFUSED
    abort = verify_run_preconditions(
        protocol,
        runtime_platform=platform_token(),
        opgan_checkpoint=OPGAN_CHECKPOINT,
        uvr_model_dir=uvr_dir,
    )
    if abort is not None:
        logger.error("Run refused, preconditions failed: %s", abort.detail)
        return EXIT_REFUSED
    try:
        layout = new_run_layout(FRESH_RUNS_ROOT, datetime.now(UTC))
    except FileExistsError as error:
        logger.error("Run refused: %s already exists", error.filename)
        return EXIT_REFUSED
    return _run_in(spec, protocol, reference, layout, adjudications)


def _run_in(
    spec: FreshWalkSpec,
    protocol: Protocol,
    reference: WalkManifest,
    layout: RunLayout,
    adjudications: Path,
) -> int:
    """Everything after the run directory exists: archive, references, prior state, the walk."""
    layout.ensure_dirs()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    archive = next(s for s in protocol.selection.strata if isinstance(s, ZenodoArchiveStratum))
    try:
        chamber = prepare_chamber(
            archive,
            protocol.selection,
            protocol.canonicalisation.decode.max_identity_stream_bytes,
            STAGING_DIR,
            layout.chamber_members_dir,
        )
        inputs = build_inputs(protocol, layout, chamber, adjudications, STAGING_DIR)
        prior = prior_state(
            spec,
            reference,
            inputs.training,
            inputs.training_references,
            inputs.adjudications,
            inputs.features,
        )
        return _report(run_fresh_walk(spec, protocol, layout, inputs, prior))
    except RetriesExhausted as error:
        archive_retries_invalid(protocol, layout, error)
        return EXIT_INVALID
    except _RUN_FAILURES as error:
        record_failure(layout, error)
        return EXIT_INVALID


def _report(outcome: FreshRun | RunInvalid | AwaitingAdjudication) -> int:
    """Log the outcome and return its exit code."""
    if isinstance(outcome, FreshRun):
        for walk in outcome.strata:
            logger.info("%s: %s with %d new admissions", walk.name, walk.status, len(walk.placed))
        return EXIT_OK
    if isinstance(outcome, AwaitingAdjudication):
        logger.error("Fresh walk halted: see adjudication_needed.json in the run directory")
        return EXIT_HALTED
    return EXIT_INVALID


if __name__ == "__main__":
    raise SystemExit(main())
