"""Tests for the model v2 LSD band statistics: the bands, a pair's values, means and differences."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from benchmark.measurements import v2_lsd_bands as bands
from benchmark.measurements.v2_fresh_scoring_rule import RecordingPair, compare
from benchmark.metrics import MetricInputError, log_spectral_distance
from benchmark.protocol import LogSpectralDistance, Protocol, load_protocol

RATE = 16000
ARM = "arm"
BASE = "base"
# A bin in the top band, 6.25 kHz, far from every other band's edge.
TOP_BAND_BIN = 400


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen protocol, loaded once for the module."""
    return load_protocol()


@pytest.fixture(scope="module")
def config(protocol: Protocol) -> LogSpectralDistance:
    """The protocol's LSD section."""
    return protocol.metrics.log_spectral_distance


@pytest.fixture(scope="module")
def reference() -> np.ndarray:
    """One second of noise at a level where no STFT bin is near the log offset."""
    return np.random.default_rng(5).normal(0.0, 0.1, RATE)


class TestBands:
    """The six bands and their check against the protocol's transform."""

    def test_the_bands_cover_every_bin_once_in_order(self) -> None:
        covered = [b for band in bands.BANDS for b in range(band.first_bin, band.last_bin + 1)]
        assert covered == list(range(513))

    def test_the_protocol_transform_and_rate_pass_the_check(
        self, protocol: Protocol, config: LogSpectralDistance
    ) -> None:
        bands.check_bands(config, protocol.conditioning.sample_rate)

    def test_another_rate_is_refused(self, config: LogSpectralDistance) -> None:
        with pytest.raises(bands.BandError, match="bins"):
            bands.check_bands(config, 22050)

    def test_another_transform_length_is_refused(
        self, protocol: Protocol, config: LogSpectralDistance
    ) -> None:
        longer = dataclasses.replace(config, n_fft=2048)
        with pytest.raises(bands.BandError, match="bins"):
            bands.check_bands(longer, protocol.conditioning.sample_rate)


class TestPairStatistics:
    """A conditioned pair's values, against signals whose answer is known."""

    def test_the_keys_are_the_full_band_values_and_every_band_statistic(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        values = bands.pair_statistics(reference, reference, config)
        expected = {bands.LSD, bands.LEVEL} | {
            bands.band_key(band, statistic)
            for band in bands.BANDS
            for statistic in bands.BAND_STATISTICS
        }
        assert set(values) == expected
        assert bands.band_key(bands.BANDS[0], bands.SIGNED) == "0_250_hz.signed_db"

    def test_an_identical_pair_has_every_value_zero(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        values = bands.pair_statistics(reference, reference.copy(), config)
        assert all(value == 0.0 for value in values.values())

    def test_the_full_band_lsd_equals_the_protocol_metric_exactly(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        estimate = reference + np.random.default_rng(6).normal(0.0, 0.03, RATE)
        values = bands.pair_statistics(reference, estimate, config)
        assert values[bands.LSD] == log_spectral_distance(reference, estimate, config).value

    def test_a_gain_moves_the_level_and_every_band_by_the_same_decibels(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        values = bands.pair_statistics(reference, 0.5 * reference, config)
        gain_db = 20.0 * math.log10(0.5)
        assert values[bands.LEVEL] == pytest.approx(gain_db, abs=1e-9)
        for band in bands.BANDS:
            assert values[bands.band_key(band, bands.ENERGY_RATIO)] == pytest.approx(
                gain_db, abs=1e-9
            )
            assert values[bands.band_key(band, bands.SIGNED)] == pytest.approx(gain_db, abs=1e-6)

    def test_a_tone_above_4_khz_moves_only_the_top_band(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        samples = np.arange(RATE)
        tone = 0.1 * np.cos(2 * np.pi * TOP_BAND_BIN * samples / 1024) * np.hanning(RATE)
        values = bands.pair_statistics(reference, reference + tone, config)
        top = bands.BANDS[-1]
        assert values[bands.band_key(top, bands.BAND_LSD)] > 0.1
        assert values[bands.band_key(top, bands.SIGNED)] > 0.0
        assert values[bands.band_key(top, bands.ENERGY_RATIO)] > 0.1
        for band in bands.BANDS[:-1]:
            assert values[bands.band_key(band, bands.BAND_LSD)] < 1e-3

    def test_a_silent_estimate_is_refused(
        self, reference: np.ndarray, config: LogSpectralDistance
    ) -> None:
        with pytest.raises(bands.BandError, match="no energy"):
            bands.pair_statistics(reference, np.zeros(RATE), config)

    def test_a_silent_reference_is_refused_as_the_metric_refuses_it(
        self, config: LogSpectralDistance
    ) -> None:
        with pytest.raises(MetricInputError):
            bands.pair_statistics(np.zeros(RATE), np.ones(RATE), config)


def _entries(values: dict[tuple[int, float], float]) -> list[bands.FrameBands]:
    """Entries with one statistic for one source, from (frame, SNR) to value, in key order."""
    return [
        bands.FrameBands(frame, snr, {BASE: {bands.LSD: value}})
        for (frame, snr), value in values.items()
    ]


class TestRecordingBands:
    """A recording's means over its entries and at each SNR."""

    def test_the_means_are_over_all_entries_and_over_each_snrs_entries(self) -> None:
        values = {(0, 5.0): 1.0, (0, 10.0): 2.0, (1, 5.0): 4.0, (1, 10.0): 8.0}
        result = bands.recording_bands("r", "solo_piano", "c", _entries(values))
        assert result.means[BASE][bands.LSD] == float(np.mean([1.0, 2.0, 4.0, 8.0]))
        assert result.snr_means[5.0][BASE][bands.LSD] == float(np.mean([1.0, 4.0]))
        assert result.snr_means[10.0][BASE][bands.LSD] == float(np.mean([2.0, 8.0]))
        assert (result.identifier, result.stratum, result.cluster) == ("r", "solo_piano", "c")

    def test_a_recording_without_entries_is_refused(self) -> None:
        with pytest.raises(bands.BandError, match="no entries"):
            bands.recording_bands("r", "solo_piano", "c", [])


def _recording(cluster: str, base: float, arm: float, snr_gap: float) -> bands.RecordingBands:
    """A recording whose arm is `arm - base` above the base, and `snr_gap` more at 20 dB."""
    return bands.RecordingBands(
        identifier=f"{cluster}-{base}",
        stratum="solo_piano",
        cluster=cluster,
        means={BASE: {bands.LSD: base}, ARM: {bands.LSD: arm}},
        snr_means={
            5.0: {BASE: {bands.LSD: base}, ARM: {bands.LSD: arm}},
            20.0: {BASE: {bands.LSD: base}, ARM: {bands.LSD: arm + snr_gap}},
        },
    )


RECORDINGS = [
    _recording("p1", 20.0, 20.3, 0.1),
    _recording("p1", 21.0, 21.1, 0.2),
    _recording("p2", 19.0, 19.6, 0.3),
    _recording("p3", 22.0, 21.9, 0.4),
    _recording("p3", 18.5, 18.9, 0.5),
]


class TestArmDifferences:
    """The arm-minus-baseline differences and their cluster bootstrap intervals."""

    def test_the_lsd_difference_and_interval_equal_the_rules_exactly(self) -> None:
        overall, _ = bands.arm_differences(RECORDINGS, ARM, BASE)
        pairs = [
            RecordingPair(r.cluster, 0.0, r.means[ARM][bands.LSD] - r.means[BASE][bands.LSD])
            for r in RECORDINGS
        ]
        expected = compare(pairs)
        difference = overall[bands.LSD]
        assert difference.mean == expected.lsd_mean
        assert (difference.low, difference.high) == (
            expected.lsd_interval.low,
            expected.lsd_interval.high,
        )

    def test_each_snr_has_its_own_full_band_lsd_difference(self) -> None:
        _, per_snr = bands.arm_differences(RECORDINGS, ARM, BASE)
        assert set(per_snr) == {5.0, 20.0}
        assert per_snr[20.0].mean == pytest.approx(per_snr[5.0].mean + 0.3, abs=1e-12)
        assert per_snr[5.0].low <= per_snr[5.0].mean <= per_snr[5.0].high

    def test_no_recordings_is_refused(self) -> None:
        with pytest.raises(bands.BandError, match="no recordings"):
            bands.arm_differences([], ARM, BASE)


def test_source_means_are_over_the_recordings_means() -> None:
    means = bands.source_means(RECORDINGS)
    assert means[BASE][bands.LSD] == float(np.mean([20.0, 21.0, 19.0, 22.0, 18.5]))
    assert set(means) == {BASE, ARM}
