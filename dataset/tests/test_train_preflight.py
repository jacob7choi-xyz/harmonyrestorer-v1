"""Tests for the checks dataset/train.py makes before a training run writes anything."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from app.models.op_gan import OpGANDiscriminator, OpGANGenerator

from dataset import train as train_module
from dataset.train import TrainingSetupError, main, train

_FRAME_SAMPLES = 32_000
_RATE = 16_000


def _pairs(root: Path, frames: int = 2) -> Path:
    """A pair directory in the clean/ and noisy/ layout, one noisy variant per frame."""
    rng = np.random.default_rng(0)
    for folder in ("clean", "noisy"):
        (root / folder).mkdir(parents=True)
    for index in range(frames):
        clean = (0.1 * rng.standard_normal(_FRAME_SAMPLES)).astype(np.float32)
        sf.write(root / "clean" / f"f{index}.wav", clean, _RATE, subtype="FLOAT")
        sf.write(root / "noisy" / f"f{index}__v00.wav", clean, _RATE, subtype="FLOAT")
    return root


def _checkpoint_at(path: Path, epoch: int) -> Path:
    """A training checkpoint saved by train.py's own writer, at `epoch`."""
    generator, discriminator = OpGANGenerator(q=3), OpGANDiscriminator(q=2)
    train_module._save_checkpoint(
        path,
        generator,
        discriminator,
        torch.optim.AdamW(generator.parameters()),
        torch.optim.AdamW(discriminator.parameters()),
        epoch,
        1.0,
    )
    return path


class TestCheckpointDirectory:
    """A run writes only into a directory it creates."""

    def test_an_existing_directory_is_refused_and_left_as_it_was(self, tmp_path: Path) -> None:
        """A directory holding a checkpoint, as checkpoints/ does, is refused and not touched."""
        pairs = _pairs(tmp_path / "pairs")
        served = tmp_path / "checkpoints"
        served.mkdir()
        (served / "final.pt").write_bytes(b"v1 checkpoint")

        with pytest.raises(TrainingSetupError, match="exists; a training run writes into a new"):
            train(pairs, served, epochs=1)

        assert sorted(p.name for p in served.iterdir()) == ["final.pt"]
        assert (served / "final.pt").read_bytes() == b"v1 checkpoint"

    def test_an_empty_existing_directory_is_refused(self, tmp_path: Path) -> None:
        """An existing directory is refused even when it is empty, and stays empty."""
        pairs = _pairs(tmp_path / "pairs")
        empty = tmp_path / "run"
        empty.mkdir()

        with pytest.raises(TrainingSetupError, match="exists"):
            train(pairs, empty, epochs=1)

        assert list(empty.iterdir()) == []

    def test_the_command_line_requires_a_checkpoint_directory(self, tmp_path: Path) -> None:
        """The option has no default, so a run cannot fall back to checkpoints/."""
        pairs = _pairs(tmp_path / "pairs")

        with pytest.raises(SystemExit):
            main(["--pairs", str(pairs)])

    def test_the_command_line_exits_1_for_an_existing_directory(self, tmp_path: Path) -> None:
        """A refused run gives exit code 1 and writes nothing."""
        pairs = _pairs(tmp_path / "pairs")
        served = tmp_path / "checkpoints"
        served.mkdir()

        code = main(["--pairs", str(pairs), "--checkpoint-dir", str(served), "--epochs", "1"])

        assert code == 1
        assert list(served.iterdir()) == []


class TestResume:
    """A resumed run needs a checkpoint file and epochs left to train."""

    def test_a_missing_resume_file_is_refused_before_any_directory_is_made(
        self, tmp_path: Path
    ) -> None:
        """A missing file used to be skipped, starting a new run from scratch."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="is not a checkpoint file"):
            train(pairs, run, epochs=1, resume_path=tmp_path / "absent.pt")

        assert not run.exists()

    def test_a_directory_given_as_the_resume_file_is_refused(self, tmp_path: Path) -> None:
        """A directory passes an exists() check but is not a checkpoint."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="is not a checkpoint file"):
            train(pairs, run, epochs=1, resume_path=tmp_path)

        assert not run.exists()

    def test_a_checkpoint_at_the_target_epoch_is_refused_and_nothing_is_written(
        self, tmp_path: Path
    ) -> None:
        """Resuming with no epochs left used to log an error and exit 0."""
        pairs = _pairs(tmp_path / "pairs")
        old = _checkpoint_at(tmp_path / "old" / "epoch_0003.pt", epoch=3)
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="is at epoch 3; 3 epochs leave nothing"):
            train(pairs, run, epochs=3, resume_path=old)

        assert not run.exists()

    def test_the_command_line_exits_1_when_no_epochs_are_left(self, tmp_path: Path) -> None:
        """The same refusal through main gives exit code 1."""
        pairs = _pairs(tmp_path / "pairs")
        old = _checkpoint_at(tmp_path / "old" / "epoch_0003.pt", epoch=3)
        run = tmp_path / "run"

        code = main(
            [
                "--pairs",
                str(pairs),
                "--checkpoint-dir",
                str(run),
                "--epochs",
                "2",
                "--resume",
                str(old),
            ]
        )

        assert code == 1
        assert not run.exists()
