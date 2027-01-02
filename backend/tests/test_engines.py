"""Tests for the per-engine peak output bytes."""

import pytest
from app.config import DenoiserEngine
from app.services.engines import input_sample_rate, peak_output_bytes


@pytest.mark.parametrize("duration_s", [1, 600])
def test_opgan_peak_covers_the_output_the_result_and_the_original(duration_s: int) -> None:
    """OpGAN reserves three 16 kHz mono 16-bit WAVs, each with 1024 bytes of header
    slack: the engine's output, the job's result, and the job's original."""
    three_wavs = 3 * (duration_s * 16_000 * 2 + 1024)
    assert peak_output_bytes(DenoiserEngine.OPGAN, duration_s) == three_wavs


def test_uvr_peak_covers_the_measured_run() -> None:
    """UVR's figure covers the peak measured on a real 65.65 s PCM_32 input.

    81,056,990 bytes were present at once across the output directory and the
    system temp directory: both stems plus pydub's two staging files.
    """
    measured_peak_bytes = 81_056_990
    assert peak_output_bytes(DenoiserEngine.UVR, 66) >= measured_peak_bytes


def test_opgan_input_rate_is_the_rate_opgan_reads() -> None:
    """Uploads for OpGAN are decoded to the rate its service resamples to."""
    from app.services import opgan_denoiser

    assert input_sample_rate(DenoiserEngine.OPGAN) == opgan_denoiser._TARGET_SR


def test_uvr_input_rate_is_audio_separators_default() -> None:
    """Uploads for UVR are decoded to the rate audio-separator loads audio at, since
    DenoiserService does not pass a sample_rate."""
    import inspect

    from audio_separator.separator import Separator

    default = inspect.signature(Separator.__init__).parameters["sample_rate"].default
    assert input_sample_rate(DenoiserEngine.UVR) == default
