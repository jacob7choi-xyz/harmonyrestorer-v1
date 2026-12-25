"""The model v2 rule: each arm against v1, per stratum, with a performer-cluster bootstrap.

`docs/model-v2-evaluation.md` fixes the rule. For an arm and a stratum, a recording's difference
is the arm's mean SI-SNR improvement minus v1's on that recording, and the estimate is the mean
of the differences over the stratum. Its interval is a 95% percentile bootstrap that resamples
performer clusters with replacement, with `ITERATIONS` draws and `BOOTSTRAP_SEED`. The same is
computed for the output LSD, the arm's minus v1's. An arm counts as better than v1 only if, in
both strata, the improvement difference is at least `MARGIN_DB`, its interval lies above zero,
and the LSD difference's interval does not lie entirely above zero. A stratum with fewer than
`MIN_CLUSTERS` performer clusters gets no verdict, and the arm then does not count as better.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from benchmark.aggregation import Interval, cluster_bootstrap_means, percentile_interval
from benchmark.measurements.v2_fresh_scoring import IMPROVEMENT, LSD, RecordingResult
from benchmark.measurements.v2_fresh_scoring_inputs import V1

__all__ = [
    "BOOTSTRAP_SEED",
    "CONFIDENCE",
    "ITERATIONS",
    "MARGIN_DB",
    "MIN_CLUSTERS",
    "STRATA",
    "Comparison",
    "RecordingPair",
    "RuleError",
    "Verdict",
    "arm_is_better",
    "compare",
    "recording_pairs",
    "stratum_verdict",
]

BOOTSTRAP_SEED = 20261209
ITERATIONS = 10_000
CONFIDENCE = 0.95
MARGIN_DB = 1.0
MIN_CLUSTERS = 5
STRATA = ("solo_piano", "chamber")


class RuleError(ValueError):
    """Raised when the rule is given inputs it is not defined on."""


class Verdict(StrEnum):
    """An arm's result in one stratum."""

    BETTER = "better"
    NOT_BETTER = "not_better"
    NOT_APPLIED = "not_applied"


@dataclass(frozen=True)
class RecordingPair:
    """One recording's differences, the arm's mean minus v1's, and its performer cluster."""

    cluster: str
    improvement_difference: float
    lsd_difference: float


@dataclass(frozen=True)
class Comparison:
    """One arm against v1 in one stratum: the estimates, their intervals and the verdict."""

    recordings: int
    clusters: int
    improvement_mean: float
    improvement_interval: Interval
    lsd_mean: float
    lsd_interval: Interval
    verdict: Verdict


def stratum_verdict(
    clusters: int, improvement_mean: float, improvement: Interval, lsd: Interval
) -> Verdict:
    """The rule's three conditions in one stratum, or no verdict with too few clusters."""
    if clusters < MIN_CLUSTERS:
        return Verdict.NOT_APPLIED
    passed = improvement_mean >= MARGIN_DB and improvement.low > 0.0 and not lsd.low > 0.0
    return Verdict.BETTER if passed else Verdict.NOT_BETTER


def _members(pairs: Sequence[RecordingPair]) -> list[list[int]]:
    """Each cluster's recording positions, clusters in order of first appearance."""
    members: dict[str, list[int]] = {}
    for position, pair in enumerate(pairs):
        members.setdefault(pair.cluster, []).append(position)
    return list(members.values())


def compare(pairs: Sequence[RecordingPair]) -> Comparison:
    """The estimates, the cluster bootstrap intervals and the verdict for one arm and stratum.

    Raises:
        RuleError: If there are no recordings.
    """
    if not pairs:
        raise RuleError("a comparison with no recordings is not defined")
    estimands = np.array(
        [[p.improvement_difference for p in pairs], [p.lsd_difference for p in pairs]],
        dtype=np.float64,
    )
    members = _members(pairs)
    means = cluster_bootstrap_means(estimands, members, seed=BOOTSTRAP_SEED, iterations=ITERATIONS)
    improvement = percentile_interval(means[0], CONFIDENCE)
    lsd = percentile_interval(means[1], CONFIDENCE)
    improvement_mean = float(estimands[0].mean())
    return Comparison(
        recordings=len(pairs),
        clusters=len(members),
        improvement_mean=improvement_mean,
        improvement_interval=improvement,
        lsd_mean=float(estimands[1].mean()),
        lsd_interval=lsd,
        verdict=stratum_verdict(len(members), improvement_mean, improvement, lsd),
    )


def arm_is_better(per_stratum: Mapping[str, Comparison]) -> bool:
    """Whether the arm passes the rule in both strata.

    Raises:
        RuleError: If the comparisons are not exactly the two strata's.
    """
    if set(per_stratum) != set(STRATA):
        raise RuleError(f"the rule needs exactly the strata {', '.join(STRATA)}")
    return all(per_stratum[name].verdict is Verdict.BETTER for name in STRATA)


def recording_pairs(results: Sequence[RecordingResult], arm: str) -> list[RecordingPair]:
    """Each recording's differences, the arm's means minus v1's, in the results' order."""
    return [
        RecordingPair(
            cluster=result.recording.cluster,
            improvement_difference=result.means[arm][IMPROVEMENT] - result.means[V1][IMPROVEMENT],
            lsd_difference=result.means[arm][LSD] - result.means[V1][LSD],
        )
        for result in results
    ]
