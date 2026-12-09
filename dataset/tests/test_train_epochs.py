"""Tests for what dataset/train.py seeds, saves and records for each epoch of a run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from dataset import train as train_module
from dataset.train import main, train

_FRAME_SAMPLES = 32_000
_RATE = 16_000


def _pairs(root: Path, frames: int = 10) -> Path:
    """A pair directory in the clean/ and noisy/ layout, one noisy variant per frame."""
    rng = np.random.default_rng(0)
    for folder in ("clean", "noisy"):
        (root / folder).mkdir(parents=True)
    for index in range(frames):
        clean = (0.1 * rng.standard_normal(_FRAME_SAMPLES)).astype(np.float32)
        sf.write(root / "clean" / f"f{index}.wav", clean, _RATE, subtype="FLOAT")
        sf.write(root / "noisy" / f"f{index}__v00.wav", clean, _RATE, subtype="FLOAT")
    return root


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every run here is on the CPU, so the same tests hold on CI and on an MPS machine."""
    monkeypatch.setattr(train_module, "_select_device", lambda: torch.device("cpu"))


class _StopAtFirstEpoch(Exception):
    """Raised in place of the first epoch, carrying what the run had built by then."""

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        loader_state: torch.Tensor | None,
        order: list[int],
    ) -> None:
        super().__init__()
        self.weights = weights
        self.loader_state = loader_state
        self.order = order


def _capture_first_epoch(generator: torch.nn.Module, *args: object, **_kwargs: object) -> None:
    """Stands in for train_epoch: keeps the initial weights, the loader's own generator state
    before anything draws from it, and the order its sampler gives when listed once."""
    dataloader = args[4]
    assert isinstance(dataloader, torch.utils.data.DataLoader)
    weights = {name: value.clone() for name, value in generator.state_dict().items()}
    state = None if dataloader.generator is None else dataloader.generator.get_state()
    raise _StopAtFirstEpoch(weights, state, list(dataloader.sampler))


def _start(pairs: Path, run: Path, seed: int | None) -> _StopAtFirstEpoch:
    """Start a run and stop it where its first epoch would begin."""
    with pytest.raises(_StopAtFirstEpoch) as stopped:
        train(pairs, run, epochs=1, batch_size=1, seed=seed)
    return stopped.value


def _same_weights(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[name], b[name]) for name in a)


class TestSeed:
    """A seed fixes the initial weights and the pair order; the CPU is what is tested here."""

    def test_the_same_seed_gives_the_same_weights_and_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two runs with one seed start from equal weights and shuffle the pairs alike."""
        pairs = _pairs(tmp_path / "pairs")
        monkeypatch.setattr(train_module, "train_epoch", _capture_first_epoch)

        first = _start(pairs, tmp_path / "a", seed=20261208)
        torch.manual_seed(0)  # draws between runs must not reach the second run
        torch.rand(1000)
        second = _start(pairs, tmp_path / "b", seed=20261208)

        assert _same_weights(first.weights, second.weights)
        assert first.loader_state is not None and second.loader_state is not None
        assert torch.equal(first.loader_state, second.loader_state)
        assert first.order == second.order
        assert sorted(first.order) == list(range(9))

    def test_the_order_does_not_depend_on_draws_made_while_the_models_are_built(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Extra draws during model building change the weights but not the pair order."""
        pairs = _pairs(tmp_path / "pairs")
        monkeypatch.setattr(train_module, "train_epoch", _capture_first_epoch)
        plain = _start(pairs, tmp_path / "a", seed=20261208)
        real_generator = train_module.OpGANGenerator

        def drawing_generator(q: int) -> torch.nn.Module:
            torch.rand(1000)
            return real_generator(q=q)

        monkeypatch.setattr(train_module, "OpGANGenerator", drawing_generator)
        drawn = _start(pairs, tmp_path / "b", seed=20261208)

        assert not _same_weights(plain.weights, drawn.weights)
        assert plain.order == drawn.order

    def test_different_seeds_give_different_weights_and_order(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seed is what fixes them, not something else the run does."""
        pairs = _pairs(tmp_path / "pairs")
        monkeypatch.setattr(train_module, "train_epoch", _capture_first_epoch)

        first = _start(pairs, tmp_path / "a", seed=1)
        second = _start(pairs, tmp_path / "b", seed=2)

        assert not _same_weights(first.weights, second.weights)
        assert first.order != second.order

    def test_the_seed_is_recorded_in_the_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The command line passes the seed through, and the config names it."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        monkeypatch.setattr(train_module, "train_epoch", _capture_first_epoch)

        with pytest.raises(_StopAtFirstEpoch):
            main(["--pairs", str(pairs), "--checkpoint-dir", str(run), "--seed", "20261208"])

        assert json.loads((run / "train_config.json").read_text())["seed"] == 20261208

    def test_an_unseeded_run_records_no_seed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without --seed the run is unseeded, as before, and says so."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        monkeypatch.setattr(train_module, "train_epoch", _capture_first_epoch)

        _start(pairs, run, seed=None)

        assert json.loads((run / "train_config.json").read_text())["seed"] is None

    def test_a_negative_seed_is_refused_before_anything_is_made(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The command line refuses it, and no run directory is made."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"

        with pytest.raises(SystemExit):
            main(["--pairs", str(pairs), "--checkpoint-dir", str(run), "--seed", "-1"])

        assert "--seed must not be negative" in capsys.readouterr().err
        assert not run.exists()


def _losses(total: float, temporal: float = 1.0, spectral: float = 1.0) -> dict[str, float]:
    """One epoch's averaged losses, in the shape train_epoch and validate return."""
    return {"g_total": total, "g_adv": 0.25, "g_temp": temporal, "g_spec": spectral, "d_loss": 0.5}


def _script(
    monkeypatch: pytest.MonkeyPatch, validation: list[dict[str, float]]
) -> list[dict[str, float]]:
    """Stub out the work of each epoch: training returns fixed losses, validation the next ones."""
    remaining = list(validation)
    monkeypatch.setattr(train_module, "train_epoch", lambda *_a, **_k: _losses(9.0))
    monkeypatch.setattr(train_module, "validate", lambda *_a, **_k: remaining.pop(0))
    return remaining


def _epoch_of(path: Path) -> int:
    epoch = torch.load(path, map_location="cpu", weights_only=True)["epoch"]
    assert isinstance(epoch, int)
    return epoch


class TestCheckpoints:
    """Every epoch is saved, and every checkpoint is on disk before it takes its name."""

    def test_every_epoch_has_its_own_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 3-epoch run leaves epoch_0001.pt to epoch_0003.pt, each at its own epoch."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(monkeypatch, [_losses(3.0), _losses(2.0), _losses(1.0)])

        train(pairs, run, epochs=3, batch_size=1)

        for epoch in (1, 2, 3):
            assert _epoch_of(run / f"epoch_{epoch:04d}.pt") == epoch
        assert _epoch_of(run / "final.pt") == 3

    def test_every_checkpoint_is_fsynced_just_before_it_takes_its_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each replace onto a .pt name comes right after an fsync of a non-empty file."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(monkeypatch, [_losses(1.0)])
        real_fsync, real_replace = train_module.os.fsync, Path.replace
        events: list[tuple[str, int | str]] = []

        def recording_fsync(fd: int) -> None:
            events.append(("fsync", train_module.os.fstat(fd).st_size))
            real_fsync(fd)

        def recording_replace(self: Path, target: Path) -> Path:
            events.append(("replace", Path(target).name))
            return real_replace(self, target)

        monkeypatch.setattr(train_module.os, "fsync", recording_fsync)
        monkeypatch.setattr(Path, "replace", recording_replace)
        train(pairs, run, epochs=1, batch_size=1)

        checkpoint_replaces = [
            index
            for index, (kind, name) in enumerate(events)
            if kind == "replace" and str(name).endswith(".pt")
        ]
        for index in checkpoint_replaces:
            kind, size = events[index - 1]
            assert kind == "fsync"
            assert isinstance(size, int) and size > 0
        assert {events[index][1] for index in checkpoint_replaces} == {
            "best.pt",
            "epoch_0001.pt",
            "final.pt",
        }

    def test_a_failed_fsync_leaves_no_checkpoint_and_no_temporary_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A checkpoint that could not be made durable is not given its name."""
        target = tmp_path / "ckpt" / "epoch_0001.pt"

        def failing_fsync(_fd: int) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(train_module.os, "fsync", failing_fsync)
        generator = train_module.OpGANGenerator(q=3)
        discriminator = train_module.OpGANDiscriminator(q=2)
        with pytest.raises(OSError, match="disk full"):
            train_module._save_checkpoint(
                target,
                generator,
                discriminator,
                torch.optim.AdamW(generator.parameters()),
                torch.optim.AdamW(discriminator.parameters()),
                1,
                1.0,
            )

        assert list(target.parent.iterdir()) == []
