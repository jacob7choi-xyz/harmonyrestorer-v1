"""Tests for the measurement of v1 on real 78 rpm transfers."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from benchmark.measurements import v1_real_78 as rm
from benchmark.measurements.v2_lsd_bands import BANDS, ENERGY_RATIO, band_key
from benchmark.protocol import Protocol, load_protocol

_RATE = 16000
_FRAMES = 8
_HIGH_HZ = 4000.0

Samples = npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def protocol() -> Protocol:
    """The frozen benchmark protocol."""
    return load_protocol()


def _noise(frames: int, levels: list[float] | None = None, seed: int = 0) -> Samples:
    """White noise in 2-second frames, each at its own level, so every band has energy."""
    rng = np.random.default_rng(seed)
    levels = levels or [0.1] * frames
    parts = [level * rng.standard_normal(rm.FRAME_SAMPLES) for level in levels]
    return np.concatenate(parts)


def _treble_cut(signal: Samples) -> Samples:
    """Lower everything from 4 kHz up by 20 dB, as a model that dulls the treble would.

    The cut is made frame by frame: one transform over the whole signal would ring across
    time and carry the loud frames' treble into the quiet ones.
    """
    frames = signal.reshape(-1, rm.FRAME_SAMPLES)
    spectrum = np.fft.rfft(frames, axis=1)
    frequencies = np.fft.rfftfreq(rm.FRAME_SAMPLES, 1.0 / _RATE)
    spectrum[:, frequencies >= _HIGH_HZ] *= 0.1
    return np.fft.irfft(spectrum, n=rm.FRAME_SAMPLES, axis=1).reshape(-1)


def _split(signal: Samples) -> tuple[Samples, Samples]:
    """The frame-by-frame parts of *signal* below 3 kHz and from 4 kHz.

    The gap keeps the STFT window from leaking the loud low part into the top band.
    """
    frames = signal.reshape(-1, rm.FRAME_SAMPLES)
    spectrum = np.fft.rfft(frames, axis=1)
    frequencies = np.fft.rfftfreq(rm.FRAME_SAMPLES, 1.0 / _RATE)
    low_part, high_part = spectrum.copy(), spectrum.copy()
    low_part[:, frequencies >= 3000.0] = 0.0
    high_part[:, frequencies < _HIGH_HZ] = 0.0
    parts = (np.fft.irfft(s, n=rm.FRAME_SAMPLES, axis=1).reshape(-1) for s in (low_part, high_part))
    low_signal, high_signal = parts
    return low_signal, high_signal


def _ratio(subset: dict[str, float], band_index: int) -> float:
    return subset[band_key(BANDS[band_index], ENERGY_RATIO)]


class TestFrameChanges:
    """Per-frame band changes of an output against its own input."""

    def test_an_unchanged_output_has_no_band_change(self, protocol: Protocol) -> None:
        x = _noise(_FRAMES)
        changes = rm.frame_changes(x, x.copy(), protocol)
        assert changes.skipped == 0
        assert len(changes.frames) == _FRAMES
        summary = rm.band_summary(changes)
        for band_index in range(len(BANDS)):
            assert _ratio(summary["all"], band_index) == pytest.approx(0.0, abs=1e-9)

    def test_a_treble_cut_shows_only_in_the_top_band(self, protocol: Protocol) -> None:
        x = _noise(_FRAMES)
        summary = rm.band_summary(rm.frame_changes(x, _treble_cut(x), protocol))
        # The STFT window leaks a little energy from just below 4 kHz into the top band.
        assert _ratio(summary["all"], 5) == pytest.approx(-20.0, abs=1.5)
        for band_index in range(5):
            assert _ratio(summary["all"], band_index) == pytest.approx(0.0, abs=0.5)

    def test_loud_and_quiet_frames_are_the_top_and_bottom_quarters(
        self, protocol: Protocol
    ) -> None:
        levels = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.6]
        x = _noise(_FRAMES, levels)
        changes = rm.frame_changes(x, x.copy(), protocol)
        loud, quiet = rm.loud_and_quiet(changes)
        assert sorted(f.rms for f in loud) == sorted(f.rms for f in changes.frames)[-2:]
        assert sorted(f.rms for f in quiet) == sorted(f.rms for f in changes.frames)[:2]

    def test_a_silent_frame_is_left_out_and_counted(self, protocol: Protocol) -> None:
        x = _noise(_FRAMES)
        x[: rm.FRAME_SAMPLES] = 0.0
        changes = rm.frame_changes(x, x.copy(), protocol)
        assert changes.skipped == 1
        assert len(changes.frames) == _FRAMES - 1

    def test_a_short_last_frame_is_left_out(self, protocol: Protocol) -> None:
        x = np.concatenate([_noise(_FRAMES), _noise(1)[: rm.FRAME_SAMPLES // 2]])
        changes = rm.frame_changes(x, x.copy(), protocol)
        assert len(changes.frames) == _FRAMES
        assert changes.skipped == 0


class TestReadings:
    """The readings fixed in docs/v1-real-78-changes.md, applied to the mean over sides."""

    def _summaries(
        self, protocol: Protocol, model: Callable[[Samples], Samples]
    ) -> list[dict[str, dict[str, float]]]:
        levels = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.6]
        summaries = []
        for seed in range(3):
            x = _noise(_FRAMES, levels, seed)
            summaries.append(rm.band_summary(rm.frame_changes(x, model(x), protocol)))
        return summaries

    def test_a_treble_cut_matches_the_muffled_reading(self, protocol: Protocol) -> None:
        readings = rm.m1_readings(rm.across_sides(self._summaries(protocol, _treble_cut)))
        assert readings["top_band_cut_most_in_loud_frames"] is True
        assert readings["top_band_cut_alike_in_loud_and_quiet"] is True
        assert readings["top_band_cut_less_in_loud_frames"] is False
        assert readings["bands_with_added_energy"] == []

    def test_an_unchanged_output_matches_no_cut_reading(self, protocol: Protocol) -> None:
        readings = rm.m1_readings(rm.across_sides(self._summaries(protocol, lambda x: x.copy())))
        assert readings["top_band_cut_most_in_loud_frames"] is False
        assert readings["bands_with_added_energy"] == []

    def test_a_top_band_that_follows_loudness_is_read_as_music(self, protocol: Protocol) -> None:
        readings = rm.m1_readings(rm.across_sides(self._summaries(protocol, _treble_cut)))
        # The loud frames are 0.5 and 0.6, the quiet 0.01 and 0.02: about 31 dB apart.
        assert readings["top_band_input_contrast_db"] == pytest.approx(31.0, abs=1.0)
        assert readings["top_band_carries_little_music"] is False

    def test_a_top_band_of_steady_noise_is_read_as_carrying_little_music(
        self, protocol: Protocol
    ) -> None:
        levels = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.5, 0.6]
        summaries = []
        for seed in range(3):
            low, _ = _split(_noise(_FRAMES, levels, seed))
            _, hiss = _split(_noise(_FRAMES, None, seed + 10))
            x = low + 0.1 * hiss
            summaries.append(rm.band_summary(rm.frame_changes(x, _treble_cut(x), protocol)))
        readings = rm.m1_readings(rm.across_sides(summaries))
        assert readings["top_band_input_contrast_db"] == pytest.approx(0.0, abs=1.0)
        assert readings["top_band_carries_little_music"] is True
        # The cut still shows, which is why the contrast is read beside it.
        assert readings["top_band_cut_most_in_loud_frames"] is True

    def test_a_band_with_added_energy_is_named(self, protocol: Protocol) -> None:
        readings = rm.m1_readings(rm.across_sides(self._summaries(protocol, lambda x: 2.0 * x)))
        assert readings["bands_with_added_energy"] == [band.name for band in BANDS]


class TestLevelResponse:
    """Whether the input level changes the output beyond a change of scale."""

    def test_gains_reach_each_level_from_the_side_peak(self) -> None:
        gains = rm.level_gains(0.5, 0.95)
        assert gains["own"] == 1.0
        assert gains["training"] == pytest.approx(1.9)
        assert gains["minus_20_db"] == pytest.approx(1.9 * 10 ** (-20 / 20))

    def test_a_silent_side_is_refused(self) -> None:
        with pytest.raises(rm.RealMeasureError, match="peak"):
            rm.level_gains(0.0, 0.95)

    def test_a_model_that_only_scales_does_not_trigger_the_rule(self, protocol: Protocol) -> None:
        response = rm.level_response(lambda s: 0.5 * s, _noise(4), protocol)
        cap = protocol.metrics.si_snr.cap_db
        assert all(entry["si_snr_db"] >= cap - 1e-6 for entry in response.values())
        # SI-SNR ignores scale, so the band energies check that each output is divided by
        # its gain before it is compared.
        for entry in response.values():
            assert all(abs(r) < 1e-9 for r in entry["energy_ratio_db"].values())
        assert rm.level_changes_output([response]) is False

    def test_a_model_that_clips_triggers_the_rule(self, protocol: Protocol) -> None:
        response = rm.level_response(lambda s: np.clip(s, -0.05, 0.05), _noise(4), protocol)
        assert response["minus_20_db"]["si_snr_db"] < rm.LEVEL_THRESHOLD_DB
        assert rm.level_changes_output([response]) is True

    def test_the_reference_level_is_not_compared_with_itself(self, protocol: Protocol) -> None:
        response = rm.level_response(lambda s: s, _noise(4), protocol)
        assert set(response) == {"own", "minus_6_db", "minus_12_db", "minus_20_db"}


def _acquisition(tmp_path: Path, path_in_record: str, content: bytes, digest: str) -> Path:
    acquire = tmp_path / "acquire"
    (acquire / "sources").mkdir(parents=True)
    (acquire / "sources" / "side.flac").write_bytes(content)
    record = {
        "items": [{"identifier": "78_side", "flac": {"path": path_in_record, "sha256": digest}}]
    }
    (acquire / "acquisition.json").write_text(json.dumps(record))
    return acquire


class TestLoadSides:
    """Only the recorded files, with their recorded digests, are read."""

    def test_a_matching_file_is_loaded(self, tmp_path: Path) -> None:
        content = b"fLaC side"
        acquire = _acquisition(
            tmp_path, "sources/side.flac", content, hashlib.sha256(content).hexdigest()
        )
        (side,) = rm.load_sides(acquire)
        assert side.identifier == "78_side"
        assert side.path == (acquire / "sources" / "side.flac").resolve()

    def test_a_digest_mismatch_is_refused(self, tmp_path: Path) -> None:
        acquire = _acquisition(tmp_path, "sources/side.flac", b"fLaC side", "0" * 64)
        with pytest.raises(rm.RealMeasureError, match="SHA-256"):
            rm.load_sides(acquire)

    def test_a_path_outside_the_sources_folder_is_refused(self, tmp_path: Path) -> None:
        content = b"fLaC side"
        acquire = _acquisition(
            tmp_path, "../outside.flac", content, hashlib.sha256(content).hexdigest()
        )
        (acquire.parent / "outside.flac").write_bytes(content)
        with pytest.raises(rm.RealMeasureError, match="sources"):
            rm.load_sides(acquire)


def _stereo_decode(source: Path, destination: Path) -> None:
    """Stand-in for the site's decode: the test side is already 16 kHz, written as stereo."""
    samples = np.load(source)
    sf.write(destination, np.stack([samples, samples], axis=1), _RATE, subtype="PCM_16")


class _Engine:
    """Stand-in for the OpGAN service: restores a WAV with a given function."""

    def __init__(self, out_dir: Path, model: Callable[[Samples], Samples]) -> None:
        self._out_dir = out_dir
        self._model = model
        self.calls = 0

    def denoise(self, input_path: Path) -> Path:
        self.calls += 1
        samples, _ = sf.read(input_path, dtype="float64")
        if samples.ndim == 2:
            samples = samples.mean(axis=1)
        out = self._out_dir / f"{input_path.stem}_out.wav"
        sf.write(out, self._model(samples), _RATE, subtype="PCM_16")
        return out


class TestMeasureSide:
    """One side through the site's path: decode, restore at each level, scratch removed."""

    def _side(self, tmp_path: Path) -> rm.Side:
        source = tmp_path / "side.npy"
        np.save(source, _noise(_FRAMES))
        return rm.Side("78_side", source, "0" * 64)

    def test_a_side_is_restored_once_for_m1_and_once_per_level(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        engine = _Engine(tmp_path, lambda s: s)
        env = rm.Environment(protocol=protocol, decode=_stereo_decode, restore=engine.denoise)
        result = rm.measure_side(self._side(tmp_path), env, tmp_path / "scratch")
        assert engine.calls == 1 + 5
        assert result["m1"]["skipped_frames"] == 0
        assert set(result["m2"]["levels"]) == {"own", "minus_6_db", "minus_12_db", "minus_20_db"}

    def test_a_failing_engine_stops_the_run_and_leaves_no_scratch(
        self, protocol: Protocol, tmp_path: Path
    ) -> None:
        def fail(_path: Path) -> Path:
            raise RuntimeError("inference failed")

        env = rm.Environment(protocol=protocol, decode=_stereo_decode, restore=fail)
        root = tmp_path / "root"
        root.mkdir()
        with pytest.raises(RuntimeError, match="inference failed"):
            rm.measure_sides([self._side(tmp_path)], env, root)
        assert list(root.iterdir()) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
class TestSiteDecode:
    """A side ffmpeg cannot decode ends the run as a refusal, with nothing decoded left."""

    def test_an_undecodable_side_is_refused(self, tmp_path: Path) -> None:
        source = tmp_path / "side.flac"
        source.write_bytes(b"fLaC but not a stream")
        destination = tmp_path / "decoded.wav"
        with pytest.raises(rm.RealMeasureError, match="cannot be decoded"):
            rm._site_decode(source, destination)
        assert not destination.exists()


class TestMain:
    """The command refuses before writing anything."""

    def test_an_existing_output_directory_is_refused(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        assert rm.main(["--acquire-dir", str(tmp_path), "--out-dir", str(out)]) == 1
        assert list(out.iterdir()) == []

    def test_a_dry_run_with_a_mismatched_side_writes_nothing(self, tmp_path: Path) -> None:
        acquire = _acquisition(tmp_path, "sources/side.flac", b"fLaC side", "0" * 64)
        out = tmp_path / "out"
        assert rm.main(["--acquire-dir", str(acquire), "--out-dir", str(out), "--dry-run"]) == 1
        assert not out.exists()
