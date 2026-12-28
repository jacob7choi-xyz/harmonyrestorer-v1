"""Tests for the checks dataset/train.py makes before a training run writes anything."""

from __future__ import annotations

import json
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
        """A missing file is refused, so it cannot start a new run from scratch."""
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
        """Resuming with no epochs left is an error, raised before anything is written."""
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


class _StopAfterSetup(Exception):
    """Raised in place of the first training epoch, after the run's config is written."""


def _stop_at_first_epoch(*_args: object, **_kwargs: object) -> dict[str, float]:
    raise _StopAfterSetup


def _v2_run(root: Path) -> tuple[Path, Path, Path]:
    """A run root with one arm's training and validation sides, as dataset/v2_pairs.py lays out."""
    return root, _pairs(root / "mixed" / "training"), _pairs(root / "mixed" / "validation")


class TestVerifiedSource:
    """A separate validation directory is read only from a run that verify checks first."""

    def test_a_validation_directory_without_a_verified_run_is_refused(self, tmp_path: Path) -> None:
        """The validation directory, the run's root and its SHA-256 come together."""
        _, training, validation = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="are given together"):
            train(training, run, epochs=1, val_pairs_dir=validation)

        assert not run.exists()

    def test_a_run_root_without_its_sha256_is_refused(self, tmp_path: Path) -> None:
        """The root alone cannot be verified."""
        root, training, validation = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="are given together"):
            train(training, run, epochs=1, val_pairs_dir=validation, verify_root=root)

        assert not run.exists()

    def test_a_split_fraction_with_a_validation_directory_is_refused(self, tmp_path: Path) -> None:
        """val_split splits one directory, so it has no meaning beside a validation directory."""
        root, training, validation = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="val_split splits one directory"):
            train(
                training,
                run,
                epochs=1,
                val_split=0.1,
                val_pairs_dir=validation,
                verify_root=root,
                run_sha256="0" * 64,
            )

        assert not run.exists()

    def test_training_pairs_outside_the_run_are_refused(self, tmp_path: Path) -> None:
        """Pairs that verify did not check are not read."""
        root, _, validation = _v2_run(tmp_path / "pairs")
        outside = _pairs(tmp_path / "other")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="is not inside the verified run"):
            train(
                outside,
                run,
                epochs=1,
                val_pairs_dir=validation,
                verify_root=root,
                run_sha256="0" * 64,
            )

        assert not run.exists()

    def test_one_directory_for_training_and_validation_is_refused(self, tmp_path: Path) -> None:
        """Validating on the training pairs would measure nothing held out."""
        root, training, _ = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="for both training and validation"):
            train(
                training,
                run,
                epochs=1,
                val_pairs_dir=training,
                verify_root=root,
                run_sha256="0" * 64,
            )

        assert not run.exists()

    def test_a_checkpoint_directory_inside_the_run_is_refused(self, tmp_path: Path) -> None:
        """Checkpoints written inside the run would make a later verify refuse it."""
        root, training, validation = _v2_run(tmp_path / "pairs")
        run = root / "checkpoints"

        with pytest.raises(TrainingSetupError, match="inside the verified run"):
            train(
                training,
                run,
                epochs=1,
                val_pairs_dir=validation,
                verify_root=root,
                run_sha256="0" * 64,
            )

        assert not run.exists()

    def test_a_run_that_verify_refuses_stops_before_any_pair_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The run has no run.json, so the real verify refuses it; main exits 1."""
        root, training, validation = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        def no_read(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("a pair was read before verify passed")

        monkeypatch.setattr(train_module, "AnalogAudioDataset", no_read)
        code = main(
            [
                "--pairs",
                str(training),
                "--val-pairs",
                str(validation),
                "--verify-root",
                str(root),
                "--run-sha256",
                "0" * 64,
                "--checkpoint-dir",
                str(run),
                "--epochs",
                "1",
            ]
        )

        assert code == 1
        assert "run.json is not a regular file" in caplog.text
        assert not run.exists()

    def test_v2_pairs_given_without_their_run_are_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A directory holding pairs.jsonl is from a v2 run and is not read unverified."""
        _, training, _ = _v2_run(tmp_path / "pairs")
        (training / "pairs.jsonl").write_text("{}\n")
        run = tmp_path / "run"

        def no_read(*_args: object, **_kwargs: object) -> None:
            raise AssertionError("an unverified v2 pair was read")

        monkeypatch.setattr(train_module, "AnalogAudioDataset", no_read)
        with pytest.raises(TrainingSetupError, match="is from a v2 pair run"):
            train(training, run, epochs=1)

        assert not run.exists()

    def test_a_missing_validation_directory_is_refused_before_verify(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A mistyped directory inside the root is refused at once, not after verify."""
        root, training, _ = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"

        def no_verify(*_args: object, **_kwargs: object) -> int:
            raise AssertionError("verify ran for a directory that does not exist")

        monkeypatch.setattr(train_module, "verify", no_verify)
        with pytest.raises(TrainingSetupError, match="is not a directory of pairs"):
            train(
                training,
                run,
                epochs=1,
                val_pairs_dir=root / "mixed" / "validaton",
                verify_root=root,
                run_sha256="0" * 64,
            )

        assert not run.exists()

    def test_a_missing_pair_directory_is_refused(self, tmp_path: Path) -> None:
        """A missing --pairs directory is refused before anything is made."""
        run = tmp_path / "run"

        with pytest.raises(TrainingSetupError, match="is not a directory of pairs"):
            train(tmp_path / "absent", run, epochs=1)

        assert not run.exists()

    def test_a_verified_run_reads_both_sides_after_verify_and_records_the_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """verify runs first, both directories are read, and the config names the run."""
        root, training, validation = _v2_run(tmp_path / "pairs")
        run = tmp_path / "run"
        events: list[object] = []
        real_dataset = train_module.AnalogAudioDataset

        def fake_verify(checked_root: Path, sha256: str) -> int:
            events.append(("verify", checked_root, sha256))
            return 7

        def recording_dataset(path: Path) -> object:
            events.append(("read", path))
            return real_dataset(path)

        monkeypatch.setattr(train_module, "verify", fake_verify)
        monkeypatch.setattr(train_module, "AnalogAudioDataset", recording_dataset)
        monkeypatch.setattr(train_module, "train_epoch", _stop_at_first_epoch)
        with pytest.raises(_StopAfterSetup):
            train(
                training,
                run,
                epochs=1,
                batch_size=1,
                val_pairs_dir=validation,
                verify_root=root,
                run_sha256="a" * 64,
            )

        assert events == [("verify", root, "a" * 64), ("read", training), ("read", validation)]
        config = json.loads((run / "train_config.json").read_text())
        assert config["val_split"] is None
        assert config["val_pairs_dir"] == str(validation)
        assert config["verify_root"] == str(root)
        assert config["run_sha256"] == "a" * 64
        assert config["verified_files"] == 7
        assert (config["train_size"], config["val_size"]) == (2, 2)
        assert config["provenance"]["torch"] == torch.__version__
        assert len(config["provenance"]["git_head"]) == 40

    def test_one_directory_records_the_fraction_split_off(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a validation directory the run splits --pairs and records no verified run."""
        pairs = _pairs(tmp_path / "pairs", frames=10)
        run = tmp_path / "run"

        monkeypatch.setattr(train_module, "train_epoch", _stop_at_first_epoch)
        with pytest.raises(_StopAfterSetup):
            train(pairs, run, epochs=1, batch_size=1)

        config = json.loads((run / "train_config.json").read_text())
        assert config["val_split"] == 0.1
        assert (config["train_size"], config["val_size"]) == (9, 1)
        assert config["val_pairs_dir"] is None
        assert config["run_sha256"] is None
        assert config["verified_files"] is None
        assert config["provenance"]["torch"] == torch.__version__
