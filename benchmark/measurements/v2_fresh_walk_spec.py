"""The frozen specification of model v2's fresh walk, and the exclusions it rests on.

`docs/model-v2-evaluation.md` fixes how the fresh partition is built: the v14 walk's
`test_reserve` admissions, then a new walk of the same universes with seed 20261209 that skips
every identifier the v14 walk examined and every identifier the v13 walk decoded or admitted,
until each stratum holds 30 recordings. The specification file records those values with the
digests of the two earlier walks, and its own digest is pinned here, so a run cannot be made
against an edited specification.

The excluded identifiers are stored in the specification and derived again on every run from
the two audit trails, each checked against its manifest and that manifest against its protocol
file. A run whose derivation differs from the stored lists stops before anything is fetched.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = REPO_ROOT / "benchmark" / "manifests" / "v2_fresh_walk_spec.json"
SPEC_SHA256 = (
    "f936f39453c9c129e6d93fc82b89cf23264786442c8eaae66d5656ee42920dff"  # pragma: allowlist secret
)

_SPEC_KEYS = frozenset(
    {
        "name",
        "seed",
        "target_per_stratum",
        "partition",
        "reserve_partition",
        "skip_code",
        "protocol",
        "reference_walk",
        "prior_walks",
        "excluded",
    }
)
_PRIOR_KEYS = frozenset({"name", "run_dir", "protocol", "walk_manifest", "audit_trail", "excludes"})
_DIGEST_KEYS = frozenset({"sha256"})
_PROTOCOL_KEYS = frozenset({"path", "sha256"})


class FreshWalkSpecError(ValueError):
    """The specification, or an earlier walk it names, is missing, altered or malformed."""


class ExclusionRule(StrEnum):
    """Which identifiers of an earlier walk's audit trail the fresh walk skips."""

    EVERY_EXAMINED = "every_examined"
    DECODED_OR_ADMITTED = "decoded_or_admitted"


@dataclass(frozen=True)
class PriorWalk:
    """An earlier walk the fresh walk depends on, with the digests that bind its files."""

    name: str
    run_dir: Path
    protocol_path: Path
    protocol_sha256: str
    manifest_sha256: str
    audit_trail_sha256: str
    excludes: ExclusionRule

    @property
    def manifest_path(self) -> Path:
        """The earlier walk's manifest."""
        return self.run_dir / "walk_manifest.json"

    @property
    def audit_path(self) -> Path:
        """The earlier walk's audit trail."""
        return self.run_dir / "audit_trail.jsonl"


@dataclass(frozen=True)
class FreshWalkSpec:
    """The fresh walk's frozen values, as the specification file gives them."""

    sha256: str
    seed: int
    target_per_stratum: int
    partition: str
    reserve_partition: str
    skip_code: str
    protocol_sha256: str
    reference_walk: PriorWalk
    prior_walks: tuple[PriorWalk, ...]
    excluded: Mapping[str, tuple[str, ...]]


def _refuse(detail: str) -> FreshWalkSpecError:
    """Log *detail* and return the error to raise, so each refusal is logged once."""
    logger.error("Fresh walk specification refused: %s", detail)
    return FreshWalkSpecError(detail)


def _exact(value: Any, keys: frozenset[str], where: str) -> dict[str, Any]:
    """*value* as an object with exactly *keys*."""
    if not isinstance(value, dict) or set(value) != keys:
        raise _refuse(f"{where} must be an object with exactly the keys {sorted(keys)}")
    return value


def _hex64(value: Any, where: str) -> str:
    """*value* as 64 lowercase hex characters."""
    if not isinstance(value, str) or len(value) != 64 or set(value) - set("0123456789abcdef"):
        raise _refuse(f"{where} must be a lowercase SHA-256")
    return value


def _text(value: Any, where: str) -> str:
    """*value* as a non-empty string."""
    if not isinstance(value, str) or not value:
        raise _refuse(f"{where} must be a non-empty string")
    return value


def _positive(value: Any, where: str) -> int:
    """*value* as a positive integer that is not a boolean."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _refuse(f"{where} must be a positive integer")
    return value


def _inside_repo(relative: Any, where: str, repo_root: Path) -> Path:
    """*relative* resolved under *repo_root*, refused if it leads outside it."""
    path = (repo_root / _text(relative, where)).resolve()
    if not path.is_relative_to(repo_root.resolve()):
        raise _refuse(f"{where} leads outside the repository")
    return path


def _prior(value: Any, index: int, repo_root: Path) -> PriorWalk:
    """One earlier walk's entry."""
    where = f"prior_walks[{index}]"
    entry = _exact(value, _PRIOR_KEYS, where)
    protocol = _exact(entry["protocol"], _PROTOCOL_KEYS, f"{where}.protocol")
    try:
        rule = ExclusionRule(entry["excludes"])
    except ValueError as error:
        raise _refuse(f"{where}.excludes names no known rule") from error
    return PriorWalk(
        name=_text(entry["name"], f"{where}.name"),
        run_dir=_inside_repo(entry["run_dir"], f"{where}.run_dir", repo_root),
        protocol_path=_inside_repo(protocol["path"], f"{where}.protocol.path", repo_root),
        protocol_sha256=_hex64(protocol["sha256"], f"{where}.protocol.sha256"),
        manifest_sha256=_hex64(
            _exact(entry["walk_manifest"], _DIGEST_KEYS, where)["sha256"], f"{where}.walk_manifest"
        ),
        audit_trail_sha256=_hex64(
            _exact(entry["audit_trail"], _DIGEST_KEYS, where)["sha256"], f"{where}.audit_trail"
        ),
        excludes=rule,
    )


def _excluded(value: Any) -> Mapping[str, tuple[str, ...]]:
    """The stored exclusion lists, each sorted and without repeats."""
    if not isinstance(value, dict) or not value:
        raise _refuse("excluded must be a non-empty object")
    lists: dict[str, tuple[str, ...]] = {}
    for stratum, identifiers in value.items():
        ok = isinstance(identifiers, list) and all(isinstance(i, str) and i for i in identifiers)
        if not ok or identifiers != sorted(set(identifiers)):
            raise _refuse(f"excluded.{stratum} must be a sorted list of distinct identifiers")
        lists[stratum] = tuple(identifiers)
    return MappingProxyType(lists)


def _decode(data: bytes, expected_sha256: str) -> dict[str, Any]:
    """The specification's JSON object, refused unless its bytes have the pinned digest."""
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise _refuse(f"specification digest is {actual}, expected {expected_sha256}")
    try:
        decoded = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _refuse(f"specification is not UTF-8 JSON: {error}") from error
    return _exact(decoded, _SPEC_KEYS, "specification")


def parse_spec(data: bytes, expected_sha256: str, repo_root: Path = REPO_ROOT) -> FreshWalkSpec:
    """Validate the specification's bytes against the pinned digest and the expected shape.

    Args:
        data: The specification file's bytes.
        expected_sha256: The digest the bytes must have.
        repo_root: The directory the specification's relative paths are resolved under.

    Returns:
        The validated specification.

    Raises:
        FreshWalkSpecError: If the digest differs, or any value has another shape.
    """
    spec = _decode(data, expected_sha256)
    priors = spec["prior_walks"]
    if not isinstance(priors, list) or not priors:
        raise _refuse("prior_walks must be a non-empty list")
    walks = tuple(_prior(entry, i, repo_root) for i, entry in enumerate(priors))
    by_name = {walk.name: walk for walk in walks}
    reference = by_name.get(_text(spec["reference_walk"], "reference_walk"))
    if reference is None or len(by_name) != len(walks):
        raise _refuse("reference_walk must name exactly one of the prior walks")
    protocol = _exact(spec["protocol"], _PROTOCOL_KEYS, "protocol")
    protocol_sha256 = _hex64(protocol["sha256"], "protocol.sha256")
    if protocol_sha256 != reference.protocol_sha256:
        raise _refuse("protocol must be the reference walk's protocol")
    return FreshWalkSpec(
        sha256=expected_sha256,
        seed=_positive(spec["seed"], "seed"),
        target_per_stratum=_positive(spec["target_per_stratum"], "target_per_stratum"),
        partition=_text(spec["partition"], "partition"),
        reserve_partition=_text(spec["reserve_partition"], "reserve_partition"),
        skip_code=_text(spec["skip_code"], "skip_code"),
        protocol_sha256=protocol_sha256,
        reference_walk=reference,
        prior_walks=walks,
        excluded=_excluded(spec["excluded"]),
    )


def load_spec() -> FreshWalkSpec:
    """The committed specification, checked against the digest pinned in this module.

    Raises:
        FreshWalkSpecError: If the file cannot be read, or fails any check of `parse_spec`.
    """
    try:
        data = SPEC_PATH.read_bytes()
    except OSError as error:
        raise _refuse(f"cannot read {SPEC_PATH}: {error}") from error
    return parse_spec(data, SPEC_SHA256)


def _read_bound(path: Path, expected_sha256: str, what: str) -> bytes:
    """The bytes of *path*, refused unless they have *expected_sha256*."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise _refuse(f"cannot read {what} at {path}: {error}") from error
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise _refuse(f"{what} digest is {actual}, expected {expected_sha256}")
    return data


def _json(data: bytes, what: str) -> Any:
    """The JSON value of *data*, refused if it is not UTF-8 JSON."""
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise _refuse(f"{what} is not UTF-8 JSON: {error}") from error


def _trail_lines(walk: PriorWalk) -> list[dict[str, Any]]:
    """The earlier walk's audit lines, each file bound to the digest the one before it names.

    The protocol file and the manifest are checked against the specification, and the trail
    against both the specification and the manifest, so an edit to any of the three is refused.
    """
    _read_bound(walk.protocol_path, walk.protocol_sha256, f"{walk.name} protocol")
    manifest = _json(_read_bound(walk.manifest_path, walk.manifest_sha256, f"{walk.name} manifest"),
                     f"{walk.name} manifest")  # fmt: skip
    if not isinstance(manifest, dict):
        raise _refuse(f"{walk.name} manifest must be an object")
    if manifest.get("protocol_sha256") != walk.protocol_sha256:
        raise _refuse(f"{walk.name} manifest names another protocol")
    if manifest.get("audit_trail_sha256") != walk.audit_trail_sha256:
        raise _refuse(f"{walk.name} manifest binds another audit trail")
    trail = _read_bound(walk.audit_path, walk.audit_trail_sha256, f"{walk.name} audit trail")
    lines = [_json(line, f"{walk.name} audit line") for line in trail.splitlines()]
    if not lines:
        raise _refuse(f"{walk.name} audit trail is empty")
    for line in lines:
        ok = isinstance(line, dict) and isinstance(line.get("details"), dict)
        if not ok or not all(isinstance(line.get(k), str) for k in ("stratum", "identifier")):
            raise _refuse(f"{walk.name} audit trail has a line of another shape")
    return lines


def _selected(rule: ExclusionRule, line: dict[str, Any]) -> bool:
    """Whether *rule* excludes the candidate of this audit line."""
    if rule is ExclusionRule.EVERY_EXAMINED:
        return True
    return (
        line.get("outcome") == "admitted" or line["details"].get("decoded_pcm_sha256") is not None
    )


def derive_exclusions(spec: FreshWalkSpec) -> dict[str, tuple[str, ...]]:
    """The identifiers each stratum skips, derived from the earlier walks' audit trails.

    Raises:
        FreshWalkSpecError: If an earlier walk's protocol, manifest or trail is missing, edited,
            empty, or of another shape.
    """
    by_stratum: dict[str, set[str]] = {}
    for walk in spec.prior_walks:
        for line in _trail_lines(walk):
            if _selected(walk.excludes, line):
                by_stratum.setdefault(line["stratum"], set()).add(line["identifier"])
    return {name: tuple(sorted(ids)) for name, ids in sorted(by_stratum.items())}


def checked_exclusions(spec: FreshWalkSpec) -> Mapping[str, tuple[str, ...]]:
    """The stored exclusion lists, after checking that the audit trails derive the same lists.

    Raises:
        FreshWalkSpecError: If the derivation fails, or gives other lists than the stored ones.
    """
    derived = derive_exclusions(spec)
    if derived != dict(spec.excluded):
        raise _refuse("the earlier walks' audit trails derive other exclusions than the stored")
    logger.info(
        "Exclusions checked: %s",
        ", ".join(f"{name} {len(ids)}" for name, ids in sorted(spec.excluded.items())),
    )
    return spec.excluded
