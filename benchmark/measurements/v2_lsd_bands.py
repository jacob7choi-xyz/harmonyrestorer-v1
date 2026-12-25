"""Model v2 LSD by band: the statistics `docs/model-v2-lsd-bands.md` fixes, as pure functions.

Each conditioned pair of a clean frame and an estimate gets the full-band LSD, the level
difference over the whole pair, and three values in each of six octave bands of the protocol's
STFT: the band LSD, the signed mean log-magnitude difference and the band energy ratio. Each
recording's values are averaged over its frames and SNRs, and over its frames at each SNR, as
the scoring takes its means. Each arm is compared with v1 per recording, with the rule's
performer-cluster bootstrap. Every value here is descriptive and decides nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from benchmark.aggregation import cluster_bootstrap_means, percentile_interval
from benchmark.measurements.v2_fresh_scoring_rule import BOOTSTRAP_SEED, CONFIDENCE, ITERATIONS
from benchmark.metrics import DB_MULTIPLIER, stft_magnitude, validated_pair
from benchmark.posthoc import band_distance_from_magnitudes
from benchmark.protocol import LogSpectralDistance

__all__ = [
    "BANDS",
    "BAND_LSD",
    "BAND_STATISTICS",
    "ENERGY_RATIO",
    "LEVEL",
    "LSD",
    "MIXTURE",
    "SIGNED",
    "Band",
    "BandError",
    "Difference",
    "FrameBands",
    "RecordingBands",
    "Statistics",
    "arm_differences",
    "band_key",
    "check_bands",
    "pair_statistics",
    "recording_bands",
    "source_means",
]

MIXTURE = "mixture"
# The full-band LSD key. Band keys carry the band name, so BAND_LSD does not collide with it.
LSD = "lsd"
LEVEL = "level_db"
BAND_LSD = "lsd"
SIGNED = "signed_db"
ENERGY_RATIO = "energy_ratio_db"
BAND_STATISTICS = (BAND_LSD, SIGNED, ENERGY_RATIO)
_ENERGY_DB = 10.0

logger = logging.getLogger(__name__)

Statistics = dict[str, float]


class BandError(ValueError):
    """Raised when a statistic is not defined on its input; nothing is written."""


@dataclass(frozen=True)
class Band:
    """One octave band: its edges in hertz and its STFT bins, both inclusive."""

    name: str
    low_hz: float
    high_hz: float
    first_bin: int
    last_bin: int


# At 16 kHz with a 1024-point transform each bin is 15.625 Hz wide. The top band keeps the
# Nyquist bin, so the six bands cover all 513 bins once.
BANDS = (
    Band("0_250_hz", 0.0, 250.0, 0, 15),
    Band("250_500_hz", 250.0, 500.0, 16, 31),
    Band("500_1000_hz", 500.0, 1000.0, 32, 63),
    Band("1000_2000_hz", 1000.0, 2000.0, 64, 127),
    Band("2000_4000_hz", 2000.0, 4000.0, 128, 255),
    Band("4000_8000_hz", 4000.0, 8000.0, 256, 512),
)


def band_key(band: Band, statistic: str) -> str:
    """The key of one band statistic in a `Statistics` mapping."""
    return f"{band.name}.{statistic}"


def check_bands(config: LogSpectralDistance, sample_rate: int) -> None:
    """Check that the bands' bins are their edges at this transform and rate.

    Raises:
        BandError: If a band's bins do not match its edges, or the bands do not cover every
            bin of the transform once.
    """
    width = sample_rate / config.n_fft
    top = config.n_fft // 2
    for band in BANDS:
        last = top if band is BANDS[-1] else band.high_hz / width - 1
        if (band.first_bin, band.last_bin) != (band.low_hz / width, last):
            logger.error(
                "Band %s does not match a %d-point transform at %d Hz",
                band.name,
                config.n_fft,
                sample_rate,
            )
            raise BandError(
                f"band {band.name} has bins {band.first_bin} to {band.last_bin}, which are not "
                f"its edges at {sample_rate} Hz with a {config.n_fft}-point transform"
            )
    covered = [b for band in BANDS for b in range(band.first_bin, band.last_bin + 1)]
    if covered != list(range(top + 1)):
        logger.error("The bands do not cover bins 0 to %d once", top)
        raise BandError(f"the bands do not cover bins 0 to {top} once in order")


def pair_statistics(
    reference: npt.NDArray[np.float64],
    estimate: npt.NDArray[np.float64],
    config: LogSpectralDistance,
) -> Statistics:
    """Every statistic of one conditioned pair.

    Raises:
        MetricInputError: If the pair is not scoreable, as for the protocol's LSD.
        BandError: If the estimate has no energy in the whole pair or in a band, or the
            reference has none in a band.
    """
    clean, restored = validated_pair(reference, estimate)
    clean_magnitude = stft_magnitude(clean, config)
    estimate_magnitude = stft_magnitude(restored, config)
    offset = config.log_magnitude.offset
    multiplier = DB_MULTIPLIER[config.log_magnitude.operation]
    values: Statistics = {
        LSD: band_distance_from_magnitudes(
            clean_magnitude,
            estimate_magnitude,
            offset=offset,
            multiplier=multiplier,
            last_bin=clean_magnitude.shape[1] - 1,
        ),
        LEVEL: _energy_ratio_db(float(np.sum(restored**2)), float(np.sum(clean**2)), "the pair"),
    }
    for band in BANDS:
        values.update(_band_values(clean_magnitude, estimate_magnitude, band, offset, multiplier))
    return values


def _band_values(
    clean_magnitude: npt.NDArray[np.float64],
    estimate_magnitude: npt.NDArray[np.float64],
    band: Band,
    offset: float,
    multiplier: float,
) -> Statistics:
    """One band's LSD, signed log-magnitude difference and energy ratio."""
    kept = slice(band.first_bin, band.last_bin + 1)
    clean_db = multiplier * np.log10(clean_magnitude[:, kept] + offset)
    estimate_db = multiplier * np.log10(estimate_magnitude[:, kept] + offset)
    return {
        band_key(band, BAND_LSD): band_distance_from_magnitudes(
            clean_magnitude,
            estimate_magnitude,
            offset=offset,
            multiplier=multiplier,
            first_bin=band.first_bin,
            last_bin=band.last_bin,
        ),
        band_key(band, SIGNED): float(np.mean(estimate_db - clean_db)),
        band_key(band, ENERGY_RATIO): _energy_ratio_db(
            float(np.sum(estimate_magnitude[:, kept] ** 2)),
            float(np.sum(clean_magnitude[:, kept] ** 2)),
            f"band {band.name}",
        ),
    }


def _energy_ratio_db(estimate_energy: float, clean_energy: float, where: str) -> float:
    """The estimate's energy over the clean frame's, in dB.

    Raises:
        BandError: If either energy is zero, where the ratio has no finite value.
    """
    if not (estimate_energy > 0.0 and clean_energy > 0.0):
        logger.error("%s has no energy in the estimate or the clean frame", where)
        raise BandError(f"{where} has no energy in the estimate or the clean frame")
    return _ENERGY_DB * float(np.log10(estimate_energy / clean_energy))


@dataclass(frozen=True)
class FrameBands:
    """One frame at one SNR: each source's statistics, the mixture's among them."""

    frame: int
    snr_db: float
    values: Mapping[str, Statistics]


@dataclass(frozen=True)
class RecordingBands:
    """One recording's means of each source's statistics, over all entries and per SNR."""

    identifier: str
    stratum: str
    cluster: str
    means: Mapping[str, Statistics]
    snr_means: Mapping[float, Mapping[str, Statistics]]


def recording_bands(
    identifier: str, stratum: str, cluster: str, entries: Sequence[FrameBands]
) -> RecordingBands:
    """A recording's means, each over its entries in order, as the scoring takes them.

    Raises:
        BandError: If there are no entries.
    """
    if not entries:
        logger.error("Recording %s has no entries", identifier)
        raise BandError(f"{identifier} has no entries")
    snrs = sorted({entry.snr_db for entry in entries})
    return RecordingBands(
        identifier=identifier,
        stratum=stratum,
        cluster=cluster,
        means=_entry_means(entries),
        snr_means={snr: _entry_means([e for e in entries if e.snr_db == snr]) for snr in snrs},
    )


def _entry_means(entries: Sequence[FrameBands]) -> dict[str, Statistics]:
    """Each source's mean of each statistic over the entries, in their order."""
    first = entries[0].values
    return {
        source: {
            key: float(np.mean([entry.values[source][key] for entry in entries]))
            for key in first[source]
        }
        for source in first
    }


def source_means(recordings: Sequence[RecordingBands]) -> dict[str, Statistics]:
    """Each source's mean of each statistic over the recordings' means; descriptive."""
    first = recordings[0].means
    return {
        source: {
            key: float(np.mean([r.means[source][key] for r in recordings])) for key in first[source]
        }
        for source in first
    }


@dataclass(frozen=True)
class Difference:
    """An arm's mean difference from v1 over recordings, and its cluster bootstrap interval."""

    mean: float
    low: float
    high: float


def arm_differences(
    recordings: Sequence[RecordingBands], arm: str, baseline: str
) -> tuple[dict[str, Difference], dict[float, Difference]]:
    """Each statistic's difference, arm minus baseline, and the full-band LSD's at each SNR.

    Raises:
        BandError: If there are no recordings.
    """
    if not recordings:
        logger.error("A difference was asked for over no recordings")
        raise BandError("a difference over no recordings is not defined")
    members = _members(recordings)
    keys = sorted(recordings[0].means[baseline])
    overall = _differences(
        [[r.means[arm][k] - r.means[baseline][k] for r in recordings] for k in keys], members
    )
    snrs = sorted(recordings[0].snr_means)
    per_snr = _differences(
        [
            [r.snr_means[s][arm][LSD] - r.snr_means[s][baseline][LSD] for r in recordings]
            for s in snrs
        ],
        members,
    )
    return dict(zip(keys, overall, strict=True)), dict(zip(snrs, per_snr, strict=True))


def _members(recordings: Sequence[RecordingBands]) -> list[list[int]]:
    """Each cluster's recording positions, clusters in order of first appearance, as the rule."""
    members: dict[str, list[int]] = {}
    for position, recording in enumerate(recordings):
        members.setdefault(recording.cluster, []).append(position)
    return list(members.values())


def _differences(rows: Sequence[Sequence[float]], members: list[list[int]]) -> list[Difference]:
    """Each row's mean and its cluster bootstrap interval, with the rule's seed and draws."""
    estimands = np.array(rows, dtype=np.float64)
    means = cluster_bootstrap_means(estimands, members, seed=BOOTSTRAP_SEED, iterations=ITERATIONS)
    differences = []
    for row in range(estimands.shape[0]):
        interval = percentile_interval(means[row], CONFIDENCE)
        differences.append(Difference(float(estimands[row].mean()), interval.low, interval.high))
    return differences
