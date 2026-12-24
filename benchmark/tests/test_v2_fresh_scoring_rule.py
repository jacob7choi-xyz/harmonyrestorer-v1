"""Tests for the model v2 rule: paired differences, the cluster bootstrap and the verdicts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmark.aggregation import Interval, cluster_bootstrap_means, percentile_interval
from benchmark.measurements import v2_fresh_scoring_rule as rule
from benchmark.measurements.v2_fresh_scoring import IMPROVEMENT, LSD, RecordingResult
from benchmark.measurements.v2_fresh_scoring_inputs import MIXED, V1, FreshRecording
from benchmark.runner import CanonicalFile

ABOVE = Interval(0.5, 2.0)
REACHES_ZERO = Interval(0.0, 2.0)
BELOW = Interval(-2.0, -0.5)


def _pairs(clusters: int, improvement: float = 2.0, lsd: float = -0.1) -> list[rule.RecordingPair]:
    """Two recordings per cluster, with differences spread around the given means."""
    pairs = []
    for cluster in range(clusters):
        for offset in (-0.2, 0.2):
            pairs.append(
                rule.RecordingPair(f"performer-{cluster}", improvement + offset, lsd + offset / 10)
            )
    return pairs


class TestStratumVerdict:
    """The three conditions of the rule, at their exact boundaries."""

    def test_a_mean_of_exactly_the_margin_passes(self) -> None:
        verdict = rule.stratum_verdict(5, 1.0, ABOVE, BELOW)
        assert verdict is rule.Verdict.BETTER

    def test_a_mean_just_below_the_margin_fails(self) -> None:
        verdict = rule.stratum_verdict(5, np.nextafter(1.0, 0.0), ABOVE, BELOW)
        assert verdict is rule.Verdict.NOT_BETTER

    def test_an_improvement_interval_reaching_zero_fails(self) -> None:
        verdict = rule.stratum_verdict(5, 1.5, REACHES_ZERO, BELOW)
        assert verdict is rule.Verdict.NOT_BETTER

    def test_an_lsd_interval_whose_low_bound_is_zero_still_passes(self) -> None:
        verdict = rule.stratum_verdict(5, 1.5, ABOVE, REACHES_ZERO)
        assert verdict is rule.Verdict.BETTER

    def test_an_lsd_interval_entirely_above_zero_fails(self) -> None:
        verdict = rule.stratum_verdict(5, 1.5, ABOVE, ABOVE)
        assert verdict is rule.Verdict.NOT_BETTER

    def test_four_clusters_give_no_verdict(self) -> None:
        verdict = rule.stratum_verdict(4, 3.0, ABOVE, BELOW)
        assert verdict is rule.Verdict.NOT_APPLIED


class TestCompare:
    """One arm against v1 in one stratum."""

    def test_the_intervals_are_the_rules_cluster_bootstrap(self) -> None:
        """Thirty clusters of continuous values, so that the bootstrap means take enough
        distinct values for the percentiles to depend on the seed; a few clusters give a
        coarse distribution whose percentiles can agree under different seeds."""
        rng = np.random.default_rng(11)
        pairs = [
            rule.RecordingPair(f"performer-{c}", 2.0 + rng.normal(), -0.1 + 0.1 * rng.normal())
            for c in range(30)
            for _ in range(2)
        ]
        members = [[2 * c, 2 * c + 1] for c in range(30)]
        estimands = np.array(
            [[p.improvement_difference for p in pairs], [p.lsd_difference for p in pairs]]
        )

        def intervals(seed: int) -> tuple[Interval, Interval]:
            means = cluster_bootstrap_means(estimands, members, seed=seed, iterations=10_000)
            return percentile_interval(means[0], 0.95), percentile_interval(means[1], 0.95)

        comparison = rule.compare(pairs)

        assert intervals(20261209) != intervals(20260726)
        assert (comparison.improvement_interval, comparison.lsd_interval) == intervals(20261209)
        assert comparison.improvement_mean == pytest.approx(estimands[0].mean())
        assert (comparison.recordings, comparison.clusters) == (60, 30)

    def test_clusters_are_counted_by_performer_not_by_recording(self) -> None:
        comparison = rule.compare(_pairs(4))
        assert (comparison.recordings, comparison.clusters) == (8, 4)
        assert comparison.verdict is rule.Verdict.NOT_APPLIED

    def test_no_recordings_are_refused(self) -> None:
        with pytest.raises(rule.RuleError, match="no recordings"):
            rule.compare([])


class TestArmIsBetter:
    """An arm counts as better than v1 only if it passes in both strata."""

    def _comparison(self, verdict: rule.Verdict) -> rule.Comparison:
        return rule.Comparison(10, 5, 1.5, ABOVE, -0.1, BELOW, verdict)

    def test_passing_both_strata_is_better(self) -> None:
        both = {s: self._comparison(rule.Verdict.BETTER) for s in rule.STRATA}
        assert rule.arm_is_better(both) is True

    @pytest.mark.parametrize("other", [rule.Verdict.NOT_BETTER, rule.Verdict.NOT_APPLIED])
    def test_failing_or_not_applied_in_one_stratum_is_not_better(self, other: rule.Verdict) -> None:
        mixed = {
            "solo_piano": self._comparison(rule.Verdict.BETTER),
            "chamber": self._comparison(other),
        }
        assert rule.arm_is_better(mixed) is False

    def test_a_missing_stratum_is_refused(self) -> None:
        with pytest.raises(rule.RuleError, match="strata"):
            rule.arm_is_better({"solo_piano": self._comparison(rule.Verdict.BETTER)})


def _result(cluster: str, v1: float, arm: float, name: str) -> RecordingResult:
    canonical = CanonicalFile(Path(f"{name}.f64"), "a" * 64, 1, "b" * 64, "c" * 64)
    return RecordingResult(
        recording=FreshRecording("chamber", name, cluster, canonical),
        entries=(),
        means={V1: {IMPROVEMENT: v1, LSD: 2.0}, MIXED: {IMPROVEMENT: arm, LSD: 1.5}},
    )


class TestRecordingPairs:
    """A recording's differences are the arm's mean minus v1's."""

    def test_differences_are_arm_minus_v1_in_order(self) -> None:
        results = [_result("p", 1.0, 3.5, "one"), _result("q", 2.0, 1.0, "two")]
        pairs = rule.recording_pairs(results, MIXED)
        assert pairs == [rule.RecordingPair("p", 2.5, -0.5), rule.RecordingPair("q", -1.0, -0.5)]
