"""Model v2 scoring inputs: the fresh recordings and the three checkpoints, each bound by digest.

The recordings are the fresh partition the fresh walk wrote (`fresh_manifest.json`), read only
if its bytes hash to `FRESH_MANIFEST_SHA256` and it names the pinned walk specification. Every
canonical file must lie inside the fresh run or the reference walk's run, and `CanonicalFile`
checks its bytes when it is loaded.

The systems are v1's served checkpoint and the two selected model v2 checkpoints that
`docs/model-v2-checkpoints.md` records, each pinned by path and SHA-256. The backend's engine
loads a generator with `strict=False` and only logs missing or unexpected keys, so each
checkpoint's generator keys are compared here first and any difference refuses the checkpoint.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from app.config import OPGAN_CHECKPOINT_SHA256
from app.models.op_gan import OpGANGenerator
from app.services.opgan_denoiser import OpGANDenoiserService, read_verified_checkpoint

from benchmark.measurements.v2_fresh_walk import FRESH_MANIFEST_NAME, FRESH_RUNS_ROOT
from benchmark.measurements.v2_fresh_walk_spec import REPO_ROOT, load_spec
from benchmark.run_systems import NamedSystem
from benchmark.runner import CanonicalFile
from benchmark.systems_stage import System

__all__ = [
    "CHECKPOINTS",
    "FRESH_MANIFEST_SHA256",
    "FRESH_RUN_DIR",
    "MIXED",
    "SYNTHETIC",
    "V1",
    "Checkpoint",
    "FreshRecording",
    "NamedSystem",
    "ScoringInputError",
    "build_systems",
    "check_generator_keys",
    "load_fresh_recordings",
    "opgan_system",
    "parse_fresh_manifest",
]

logger = logging.getLogger(__name__)

FRESH_RUN_DIR = FRESH_RUNS_ROOT / "20261224T084649Z"
FRESH_MANIFEST_SHA256 = (
    "0ef8075f78a5eb6b8159814da60e2a6032ae423f436047db9adb17779ca33d94"  # pragma: allowlist secret
)
TRAINING_RUNS = REPO_ROOT / "data" / "training_runs"
V1 = "v1"
SYNTHETIC = "v2_synthetic"
MIXED = "v2_mixed"
COMPLETE = "complete"
# The backend's engine drops these cache buffers, which older checkpoints registered.
_CACHE_SUFFIXES = ("_operator_weights_cache", "_cache_valid")
_MANIFEST_KEYS = frozenset(
    {
        "spec_sha256",
        "walk_protocol_sha256",
        "reference_walk_manifest_sha256",
        "universe_sha256",
        "archive_sha256",
        "audit_trail_sha256",
        "strata",
        "recordings",
    }
)
_RECORDING_KEYS = frozenset(
    {
        "source",
        "stratum",
        "position",
        "identifier",
        "cluster",
        "canonical_path",
        "canonical_sha256",
        "samples",
        "raw_sha256",
        "decoded_pcm_sha256",
    }
)


class ScoringInputError(ValueError):
    """Raised when a scoring input is not the one the measurement is bound to."""


@dataclass(frozen=True)
class Checkpoint:
    """A system's checkpoint: the name its results are recorded under, its file and digest."""

    system: str
    path: Path
    sha256: str


CHECKPOINTS = (
    Checkpoint(V1, REPO_ROOT / "checkpoints" / "final.pt", OPGAN_CHECKPOINT_SHA256),
    Checkpoint(
        SYNTHETIC,
        TRAINING_RUNS / "v2_synthetic_2" / "epoch_0092.pt",
        "8f357e478a786b19673cdaa3e3b79a64c8d28d4cfc332c2f9685a22d41c741ed",  # pragma: allowlist secret
    ),
    Checkpoint(
        MIXED,
        TRAINING_RUNS / "v2_mixed_2" / "epoch_0097.pt",
        "6439737ae1b5aa232b6d91e06188a5140c0fc59c21d2089ceee0324c7427e477",  # pragma: allowlist secret
    ),
)


@dataclass(frozen=True)
class FreshRecording:
    """One recording of the fresh partition: its stratum, performer cluster and canonical file."""

    stratum: str
    identifier: str
    cluster: str
    canonical: CanonicalFile


def _refuse(detail: str) -> ScoringInputError:
    """Log a refused input and return the error to raise."""
    logger.error("Scoring input refused: %s", detail)
    return ScoringInputError(detail)


def _exact(value: Any, keys: frozenset[str], where: str) -> dict[str, Any]:
    """`value` as a JSON object with exactly `keys`.

    Raises:
        ScoringInputError: If it is not an object or its keys differ.
    """
    if not isinstance(value, dict) or set(value) != keys:
        raise _refuse(f"{where} does not have the expected keys")
    return value


def _recording(entry: Any, roots: Sequence[Path]) -> FreshRecording:
    """One manifest entry, with its canonical path required to lie inside one of `roots`.

    Raises:
        ScoringInputError: If the entry's keys differ or its path lies outside every root.
    """
    fields = _exact(entry, _RECORDING_KEYS, "a recording entry")
    path = Path(fields["canonical_path"]).resolve()
    if not any(path.is_relative_to(root.resolve()) for root in roots):
        raise _refuse(f"{fields['identifier']} has a canonical path outside both runs")
    canonical = CanonicalFile(
        path=path,
        sha256=fields["canonical_sha256"],
        samples=fields["samples"],
        raw_sha256=fields["raw_sha256"],
        decoded_pcm_sha256=fields["decoded_pcm_sha256"],
    )
    return FreshRecording(fields["stratum"], fields["identifier"], fields["cluster"], canonical)


def _check_strata(strata: Any, recordings: Sequence[FreshRecording]) -> None:
    """Every stratum complete at its target, with as many recordings as it counts.

    Raises:
        ScoringInputError: If a stratum is not complete, or its counts disagree.
    """
    found = Counter(recording.stratum for recording in recordings)
    if not isinstance(strata, dict) or set(strata) != set(found):
        raise _refuse("the strata do not match the recordings' strata")
    for name, counts in strata.items():
        total = counts.get("total") if isinstance(counts, dict) else None
        complete = isinstance(counts, dict) and counts.get("status") == COMPLETE
        if not complete or total != counts.get("target") or total != found[name]:
            raise _refuse(f"stratum {name} is not complete with the recordings it counts")


def _check_unique(recordings: Sequence[FreshRecording]) -> None:
    """No identifier or canonical digest appears twice.

    Raises:
        ScoringInputError: If one does.
    """
    for values in (
        [r.identifier for r in recordings],
        [r.canonical.sha256 for r in recordings],
    ):
        if len(set(values)) != len(values):
            raise _refuse("a recording appears more than once")


def parse_fresh_manifest(
    data: bytes, *, expected_sha256: str, spec_sha256: str, roots: Sequence[Path]
) -> tuple[FreshRecording, ...]:
    """The fresh partition's recordings, in manifest order, from the manifest's bytes.

    Args:
        data: The manifest's bytes, read once.
        expected_sha256: The digest the bytes must have.
        spec_sha256: The walk specification's digest, which the manifest must name.
        roots: The run directories a canonical path may lie in.

    Raises:
        ScoringInputError: If the digest, the specification, a key, a path, a stratum's
            counts or a recording's uniqueness is not as the walk writes them.
    """
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise _refuse("the fresh manifest does not have the pinned digest")
    document = _exact(json.loads(data), _MANIFEST_KEYS, "the fresh manifest")
    if document["spec_sha256"] != spec_sha256:
        raise _refuse("the fresh manifest names another walk specification")
    if not isinstance(document["recordings"], list):
        raise _refuse("the fresh manifest's recordings are not a list")
    recordings = tuple(_recording(entry, roots) for entry in document["recordings"])
    _check_strata(document["strata"], recordings)
    _check_unique(recordings)
    return recordings


def load_fresh_recordings(
    run_dir: Path = FRESH_RUN_DIR, expected_sha256: str = FRESH_MANIFEST_SHA256
) -> tuple[FreshRecording, ...]:
    """The pinned fresh manifest's recordings, with paths inside it or the reference walk."""
    spec = load_spec()
    data = (run_dir / FRESH_MANIFEST_NAME).read_bytes()
    roots = (run_dir, spec.reference_walk.run_dir)
    recordings = parse_fresh_manifest(
        data, expected_sha256=expected_sha256, spec_sha256=spec.sha256, roots=roots
    )
    logger.info("Read %d fresh recordings from %s", len(recordings), run_dir)
    return recordings


def check_generator_keys(checkpoint: Checkpoint) -> None:
    """Refuse a checkpoint whose digest differs or whose generator keys are not exact.

    Raises:
        CheckpointMismatchError: If the file's digest differs from the pinned one.
        ScoringInputError: If a generator key is missing or unexpected.
    """
    data = read_verified_checkpoint(checkpoint.path, checkpoint.sha256)
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    found = {k for k in state["generator_state_dict"] if not k.endswith(_CACHE_SUFFIXES)}
    expected = set(OpGANGenerator(q=3).state_dict())
    missing, unexpected = expected - found, found - expected
    if missing or unexpected:
        raise _refuse(
            f"{checkpoint.system}: {len(missing)} missing and {len(unexpected)} unexpected "
            "generator keys"
        )


SystemFactory = Callable[[Checkpoint, Path], System]


def opgan_system(checkpoint: Checkpoint, output_dir: Path) -> System:
    """The backend's OpGAN engine on a checked checkpoint, under the checkpoint's name."""
    check_generator_keys(checkpoint)
    engine = OpGANDenoiserService(
        output_dir=output_dir, checkpoint_path=checkpoint.path, expected_sha256=checkpoint.sha256
    )
    return NamedSystem(checkpoint.system, engine)


def build_systems(
    checkpoints: Sequence[Checkpoint], scratch: Path, factory: SystemFactory = opgan_system
) -> tuple[System, ...]:
    """One system per checkpoint, in order, each writing its outputs under `scratch`."""
    return tuple(factory(c, scratch / c.system) for c in checkpoints)
