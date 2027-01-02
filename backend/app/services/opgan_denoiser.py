"""Audio denoising service using trained OpGAN model.

Loads a trained OpGAN checkpoint and restores noisy audio using
overlap-add chunking. Resamples input to 16kHz mono for processing;
output is always written at 16kHz.
"""

from __future__ import annotations

import hashlib
import io
import logging
import threading
import time
from pathlib import Path

import numpy as np
import torch

from app.config import OPGAN_OUTPUT_LEAD_SAMPLES
from app.models.chunking import chunk_audio, overlap_add
from app.models.op_gan import OpGANGenerator
from app.services.wav_io import load_mono, write_wav_atomic

logger = logging.getLogger(__name__)

_TARGET_SR = 16_000
_BATCH_SIZE = 8  # frames per GPU batch
# Zeros appended before the fractional shift, so it draws on silence, not the other end
_SHIFT_PADDING = 64


class CheckpointMismatchError(Exception):
    """Raised when the checkpoint's SHA-256 differs from the expected digest."""


def read_verified_checkpoint(path: Path, expected_sha256: str) -> bytes:
    """Read a checkpoint once and check its SHA-256 against the expected digest.

    In one scratch run, a checkpoint with the same keys and different weights loaded
    without a warning, so this compares the file's digest rather than its keys.

    Args:
        path: Path to the checkpoint.
        expected_sha256: Lowercase hex SHA-256 the checkpoint must have.

    Returns:
        The checkpoint bytes, for loading without reading the file again.

    Raises:
        OSError: If the file cannot be read.
        CheckpointMismatchError: If the digest differs from the expected one.
    """
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        logger.error(
            "OpGAN checkpoint %s has SHA-256 %s, expected %s",
            path,
            actual,
            expected_sha256,
        )
        raise CheckpointMismatchError(f"OpGAN checkpoint digest mismatch: {path.name}")
    return data


class OpGANDenoiserService:
    """Audio denoising using trained OpGAN model.

    Lazily loads the checkpoint on first call. Resamples input audio to
    16kHz mono for processing. Output is always 16kHz regardless of the
    original sample rate.
    """

    def __init__(
        self,
        output_dir: Path,
        checkpoint_path: Path,
        *,
        expected_sha256: str,
        input_peak: float | None = None,
    ) -> None:
        """Initialize the OpGAN denoiser service.

        Args:
            output_dir: Directory to write denoised output files.
            checkpoint_path: Path to the trained OpGAN checkpoint (.pt).
            expected_sha256: Lowercase hex SHA-256 the checkpoint must have to be loaded.
            input_peak: Peak each input is scaled to before inference, with the output
                scaled back by the same gain. None restores the input at its own level.

        Raises:
            ValueError: If input_peak is not in (0, 1].
        """
        if input_peak is not None and not 0.0 < input_peak <= 1.0:
            logger.error("Refusing input_peak %s outside (0, 1]", input_peak)
            raise ValueError(f"input_peak must be in (0, 1], got {input_peak}")
        self.input_peak = input_peak
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.expected_sha256 = expected_sha256
        self._lock = threading.Lock()
        self._generator: OpGANGenerator | None = None
        self._device: torch.device | None = None

    def _select_device(self) -> torch.device:
        """Select the best available device."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info("Using CUDA: %s", torch.cuda.get_device_name(0))
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("Using MPS (Apple Silicon)")
        else:
            device = torch.device("cpu")
            logger.info("Using CPU")
        return device

    def _get_generator(self) -> tuple[OpGANGenerator, torch.device]:
        """Lazy-load the OpGAN generator model.

        Returns:
            Tuple of (generator, device).

        Raises:
            FileNotFoundError: If checkpoint doesn't exist.
            CheckpointMismatchError: If the checkpoint's digest differs from the expected one.
            KeyError: If checkpoint is missing generator_state_dict.
        """
        if self._generator is not None:
            return self._generator, self._device  # type: ignore[return-value]

        with self._lock:
            # Re-check after acquiring lock (double-checked locking)
            if self._generator is not None:
                return self._generator, self._device

            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"OpGAN checkpoint not found: {self.checkpoint_path.name}")

            logger.info("Loading OpGAN model from %s...", self.checkpoint_path)
            data = read_verified_checkpoint(self.checkpoint_path, self.expected_sha256)
            device = self._select_device()
            # Loaded from the bytes that were hashed, so the file cannot change in between
            checkpoint = torch.load(io.BytesIO(data), map_location=device, weights_only=True)

            generator = OpGANGenerator(q=3)
            # Filter cache buffers from older checkpoints that registered them
            state_dict = {
                k: v
                for k, v in checkpoint["generator_state_dict"].items()
                if not k.endswith(("_operator_weights_cache", "_cache_valid"))
            }
            load_result = generator.load_state_dict(state_dict, strict=False)
            if load_result.missing_keys:
                logger.warning("Checkpoint missing keys: %s", load_result.missing_keys)
            if load_result.unexpected_keys:
                logger.warning("Checkpoint unexpected keys: %s", load_result.unexpected_keys)
            generator.to(device)
            generator.eval()

            self._device = device
            self._generator = generator
            logger.info("OpGAN model loaded (epoch %d)", checkpoint.get("epoch", -1))

        return self._generator, self._device

    @torch.no_grad()
    def _restore_audio(self, audio: np.ndarray) -> np.ndarray:
        """Restore a single audio signal using the trained generator.

        Frames are batched for GPU throughput. Output is clamped to [-1, 1]
        to prevent clipping artifacts in the output WAV.

        Args:
            audio: 1D float32 array at 16kHz.

        Returns:
            Restored audio as 1D float32 array, same length as input.
        """
        generator, device = self._get_generator()
        original_length = len(audio)
        chunks = chunk_audio(audio)

        total_batches = (len(chunks) + _BATCH_SIZE - 1) // _BATCH_SIZE
        processed = []
        for batch_idx, batch_start in enumerate(range(0, len(chunks), _BATCH_SIZE)):
            batch = chunks[batch_start : batch_start + _BATCH_SIZE]
            logger.debug("Batch %d/%d (%d frames)", batch_idx + 1, total_batches, len(batch))
            frames = (
                torch.stack([torch.from_numpy(frame) for _, frame in batch]).unsqueeze(1).to(device)
            )  # [B, 1, frame_len]

            restored = generator(frames)  # [B, 1, frame_len]

            for i, (start, _) in enumerate(batch):
                out = restored[i].squeeze(0).cpu().numpy()
                processed.append((start, out))

        result = overlap_add(processed, original_length)
        np.clip(result, -1.0, 1.0, out=result)
        return result

    def _restore_at_input_peak(self, audio: np.ndarray) -> np.ndarray:
        """Restore *audio* at input_peak, then return it at its own level.

        The model was trained on recordings scaled to one peak, and its output does not
        scale with its input, so an upload is restored at that peak and scaled back. A
        silent input, which no gain reaches the peak from, is restored as given.

        Args:
            audio: 1D float32 array at 16kHz.

        Returns:
            Restored audio as 1D float32 array, same length as input, in [-1, 1].
        """
        peak = float(np.max(np.abs(audio)))
        if self.input_peak is None or peak == 0.0:
            return self._restore_audio(audio)
        gain = self.input_peak / peak
        logger.info("Scaling input by %.1f dB to peak %.2f", 20 * np.log10(gain), self.input_peak)
        restored = self._restore_audio((audio * gain).astype(np.float32)) / np.float32(gain)
        np.clip(restored, -1.0, 1.0, out=restored)
        return restored

    def write_original(self, input_path: Path) -> Path:
        """Write the input as this engine reads it, lined up with its output.

        The samples are the ones denoise restores, before any scaling, moved earlier
        by OPGAN_OUTPUT_LEAD_SAMPLES so that a blend of the two does not cancel
        between them. They are clipped to full scale and written as a 16kHz 16-bit
        WAV in the output directory.

        Args:
            input_path: Path to the input audio file.

        Returns:
            Path to the original, in the output directory.

        Raises:
            RuntimeError: If the output path would leave the output directory.
        """
        audio = load_mono(input_path, _TARGET_SR)
        aligned = _advance(audio.astype(np.float64), OPGAN_OUTPUT_LEAD_SAMPLES)
        np.clip(aligned, -1.0, 1.0, out=aligned)
        output_path = (self.output_dir / f"{input_path.stem}_opgan_original.wav").resolve()
        if not output_path.is_relative_to(self.output_dir):
            raise RuntimeError("Output path escapes output directory")
        write_wav_atomic(output_path, aligned.astype(np.float32), _TARGET_SR)
        return output_path

    def denoise(self, input_path: Path) -> Path:
        """Run OpGAN denoising on *input_path* and return the cleaned output path.

        Loads the audio, resamples to 16kHz mono, runs inference, and
        writes the restored output at 16kHz to the output directory.

        Args:
            input_path: Path to the input audio file.

        Returns:
            Path to the denoised output file (always 16kHz WAV).

        Raises:
            FileNotFoundError: If input file or checkpoint doesn't exist.
            RuntimeError: If inference fails.
        """
        logger.info("Denoising: %s", input_path)

        audio = load_mono(input_path, _TARGET_SR)

        start_time = time.perf_counter()
        restored = self._restore_at_input_peak(audio)
        elapsed = time.perf_counter() - start_time

        # Release GPU memory between jobs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        output_name = f"{input_path.stem}_opgan.wav"
        output_path = (self.output_dir / output_name).resolve()
        if not output_path.is_relative_to(self.output_dir):
            raise RuntimeError("Output path escapes output directory")

        write_wav_atomic(output_path, restored, _TARGET_SR)

        duration = len(audio) / _TARGET_SR
        logger.info(
            "Denoised %s (%.1fs audio in %.2fs, %.1fx realtime)",
            input_path.name,
            duration,
            elapsed,
            duration / max(elapsed, 0.001),
        )
        return output_path


def _advance(audio: np.ndarray, samples: float) -> np.ndarray:
    """Return *audio* moved earlier by *samples*, which may be a fraction of one.

    The shift is a linear phase applied to the spectrum of the zero-padded signal, so
    it is exact for every frequency below Nyquist; the padding is cut off again.
    """
    padded = audio.size + _SHIFT_PADDING
    spectrum = np.fft.rfft(audio, n=padded)
    cycles_per_sample = np.fft.rfftfreq(padded)
    spectrum *= np.exp(2j * np.pi * cycles_per_sample * samples)
    return np.fft.irfft(spectrum, n=padded)[: audio.size]
