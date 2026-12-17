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


def _history(run: Path) -> list[dict[str, object]]:
    lines = (run / "history.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _load(path: Path) -> dict[str, object]:
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    assert isinstance(loaded, dict)
    return loaded


class TestSelection:
    """best.pt follows the evaluation rule's metric, not the validation total."""

    def test_the_metric_uses_the_criterion_weights_and_leaves_out_the_adversarial_term(
        self,
    ) -> None:
        """lambda_temporal x temporal + lambda_spectral x spectral, whatever the total says."""
        criterion = train_module.OpGANLoss(lambda_temporal=2, lambda_spectral=3)

        metric = train_module.selection_metric(_losses(99.0, temporal=1.5, spectral=0.5), criterion)

        assert metric == pytest.approx(2 * 1.5 + 3 * 0.5)

    def test_best_follows_the_metric_where_the_total_points_elsewhere(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Epoch 2 has the lowest total; epoch 1 the lowest 10 x temporal + 5 x spectral."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(
            monkeypatch,
            [
                _losses(100.0, temporal=1.0, spectral=1.0),  # metric 15
                _losses(50.0, temporal=1.5, spectral=1.0),  # metric 20
                _losses(70.0, temporal=1.2, spectral=1.0),  # metric 17
            ],
        )

        train(pairs, run, epochs=3, batch_size=1)

        best = _load(run / "best.pt")
        assert best["epoch"] == 1
        assert best["best_val_loss"] == pytest.approx(15.0)

    def test_a_tie_keeps_the_earliest_epoch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two epochs with the same metric: best.pt stays at the first."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(
            monkeypatch,
            [_losses(100.0, temporal=1.0, spectral=1.0), _losses(50.0, temporal=1.0, spectral=1.0)],
        )

        train(pairs, run, epochs=2, batch_size=1)

        assert _load(run / "best.pt")["epoch"] == 1


class TestHistory:
    """Every epoch's losses and metric are recorded, after its checkpoint."""

    def test_each_epoch_has_one_line_matching_its_checkpoint(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Three epochs give three lines, and each checkpoint holds its own line."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        validation = [
            _losses(100.0, temporal=1.0, spectral=1.0),
            _losses(50.0, temporal=1.5, spectral=1.0),
            _losses(70.0, temporal=1.2, spectral=1.0),
        ]
        _script(monkeypatch, list(validation))

        train(pairs, run, epochs=3, batch_size=1)

        history = _history(run)
        assert [line["epoch"] for line in history] == [1, 2, 3]
        assert [line["selection_metric"] for line in history] == pytest.approx([15.0, 20.0, 17.0])
        assert [line["validation"] for line in history] == validation
        assert all(line["train"] == _losses(9.0) for line in history)
        assert all(isinstance(line["seconds"], float) for line in history)
        for line in history:
            assert _load(run / f"epoch_{line['epoch']:04d}.pt")["epoch_record"] == line
        config = json.loads((run / "train_config.json").read_text())
        assert config["selection_metric"]["lambda_temporal"] == 10
        assert config["selection_metric"]["lambda_spectral"] == 5

    def test_a_failed_checkpoint_writes_no_line_for_its_epoch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If epoch 2's checkpoint cannot be saved, the record stops at epoch 1."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(monkeypatch, [_losses(9.0, temporal=1.0), _losses(9.0, temporal=0.5)])
        real_save = train_module._save_checkpoint

        def failing_save(path: Path, *args: object, **kwargs: object) -> None:
            if path.name == "epoch_0002.pt":
                raise OSError("disk full")
            real_save(path, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(train_module, "_save_checkpoint", failing_save)
        with pytest.raises(OSError, match="disk full"):
            train(pairs, run, epochs=2, batch_size=1)

        assert [line["epoch"] for line in _history(run)] == [1]
        assert not (run / "epoch_0002.pt").exists()
        assert _load(run / "best.pt")["epoch"] == 1


class TestResumedHistory:
    """A resumed run records its own epochs and keeps the best it continues from."""

    def test_a_resumed_part_records_only_its_own_epochs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The part's record starts at its first epoch; a worse epoch writes no best.pt."""
        pairs = _pairs(tmp_path / "pairs")
        first, resumed = tmp_path / "run", tmp_path / "run_r1"
        _script(
            monkeypatch,
            [
                _losses(9.0, temporal=1.0, spectral=1.0),  # metric 15
                _losses(9.0, temporal=0.8, spectral=1.0),  # metric 13
                _losses(9.0, temporal=2.0, spectral=1.0),  # metric 25
            ],
        )
        train(pairs, first, epochs=2, batch_size=1)

        train(pairs, resumed, epochs=3, batch_size=1, resume_path=first / "epoch_0002.pt")

        assert [line["epoch"] for line in _history(resumed)] == [3]
        assert _load(resumed / "epoch_0003.pt")["best_val_loss"] == pytest.approx(13.0)
        assert not (resumed / "best.pt").exists()

    def test_a_checkpoint_without_the_metric_starts_best_again(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A checkpoint from before the metric holds a total, which is not compared."""
        pairs = _pairs(tmp_path / "pairs")
        first, resumed = tmp_path / "run", tmp_path / "run_r1"
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        train(pairs, first, epochs=1, batch_size=1)
        old = _load(first / "epoch_0001.pt")
        old.pop("selection_metric", None)
        old.pop("epoch_record", None)
        old["best_val_loss"] = 0.001  # lower than any metric the next epoch gives
        torch.save(old, tmp_path / "old.pt")

        train(pairs, resumed, epochs=2, batch_size=1, resume_path=tmp_path / "old.pt")

        assert "does not record validation_temporal_spectral" in caplog.text
        assert _load(resumed / "best.pt")["epoch"] == 2


def _poison_second_epoch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Training whose second epoch leaves NaN in the generator, as a collapsed AMP scale does."""
    calls: list[int] = []

    def poisoning_epoch(generator: torch.nn.Module, *_a: object, **_k: object) -> dict[str, float]:
        calls.append(1)
        if len(calls) == 2:
            with torch.no_grad():
                next(generator.parameters()).fill_(float("nan"))
        return _losses(9.0)

    monkeypatch.setattr(train_module, "train_epoch", poisoning_epoch)
    monkeypatch.setattr(train_module, "validate", lambda *_a, **_k: _losses(9.0))


def _collapse(scaler: torch.amp.GradScaler, model: torch.nn.Module) -> None:
    """Overflow every step until the scale is 0, as a run of float16 overflows would."""
    optimizer = torch.optim.AdamW(model.parameters())
    while scaler.get_scale() > 0:
        optimizer.zero_grad()
        scaler.scale((model(torch.ones(1, 2)) * float("inf")).sum()).backward()
        scaler.step(optimizer)
        scaler.update()


class TestDivergence:
    """A run that has diverged stops before it saves the epoch, so no checkpoint holds it."""

    def test_a_non_finite_metric_stops_the_run_before_the_epoch_is_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Epoch 2's metric is NaN: epoch 1 stays the last checkpoint, record and best."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _script(monkeypatch, [_losses(9.0), _losses(9.0, temporal=float("nan")), _losses(9.0)])

        with pytest.raises(train_module.TrainingDivergedError, match="selection metric"):
            train(pairs, run, epochs=3, batch_size=1)

        assert (run / "epoch_0001.pt").exists()
        assert not (run / "epoch_0002.pt").exists()
        assert [line["epoch"] for line in _history(run)] == [1]
        assert _load(run / "best.pt")["epoch"] == 1
        assert not (run / "final.pt").exists()

    def test_non_finite_weights_stop_the_run_before_the_epoch_is_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NaN weights after epoch 2 are not saved, and epoch 1's checkpoint stays finite."""
        pairs = _pairs(tmp_path / "pairs")
        run = tmp_path / "run"
        _poison_second_epoch(monkeypatch)

        with pytest.raises(train_module.TrainingDivergedError, match="generator"):
            train(pairs, run, epochs=3, batch_size=1)

        assert not (run / "epoch_0002.pt").exists()
        weights = _load(run / "epoch_0001.pt")["generator_state_dict"]
        assert isinstance(weights, dict)
        assert all(torch.isfinite(value).all() for value in weights.values())

    def test_a_collapsed_scale_is_caught_before_and_after_it_poisons_the_weights(self) -> None:
        """At scale 0 one finite step writes NaN weights; both states are reported."""
        model = torch.nn.Linear(2, 1)
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0**16)
        _collapse(scaler, model)
        models = {"generator": model}

        assert any("scale" in problem for problem in train_module.divergence(models, 1.0, scaler))

        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.zero_grad()
        scaler.scale(model(torch.ones(1, 2)).sum()).backward()
        scaler.step(optimizer)
        assert not all(torch.isfinite(p).all() for p in model.parameters())
        assert any("generator" in problem for problem in train_module.divergence(models, 1.0, None))

    def test_a_healthy_epoch_reports_nothing(self) -> None:
        """Finite weights, a finite metric and a scale the timing run reached are not flagged."""
        scaler = torch.amp.GradScaler("cpu", init_scale=256.0)

        assert train_module.divergence({"generator": torch.nn.Linear(2, 1)}, 0.2, scaler) == []

    def test_main_exits_with_its_own_code_and_logs_an_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A diverged run is told apart from a refused one, so a restart is not tried."""
        pairs = _pairs(tmp_path / "pairs")
        _script(monkeypatch, [_losses(9.0, temporal=float("nan")), _losses(9.0)])
        run = str(tmp_path / "run")

        code = main(["--pairs", str(pairs), "--checkpoint-dir", run, "--epochs", "2"])

        assert code == train_module.EXIT_DIVERGED
        assert code not in (0, 1)
        assert any(r.levelname == "ERROR" and "diverged" in r.message for r in caplog.records)

    def test_a_resume_from_non_finite_weights_is_refused_before_anything_is_made(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A checkpoint holding NaN weights is not trained on, and no directory is created."""
        pairs = _pairs(tmp_path / "pairs")
        first, resumed = tmp_path / "run", tmp_path / "run_r1"
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        train(pairs, first, epochs=1, batch_size=1)
        bad = _load(first / "epoch_0001.pt")
        weights = bad["generator_state_dict"]
        assert isinstance(weights, dict)
        next(iter(weights.values())).fill_(float("nan"))
        torch.save(bad, tmp_path / "bad.pt")

        with pytest.raises(train_module.TrainingSetupError, match="non-finite"):
            train(pairs, resumed, epochs=2, batch_size=1, resume_path=tmp_path / "bad.pt")

        assert not resumed.exists()


def _run_with(tmp_path: Path, scaler: torch.amp.GradScaler | None) -> train_module._Run:
    """A run's saving state as train builds it, with real models and the given scaler."""
    generator, discriminator = (
        train_module.OpGANGenerator(q=3),
        train_module.OpGANDiscriminator(q=2),
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    return train_module._Run(
        run_dir,
        generator,
        discriminator,
        torch.optim.AdamW(generator.parameters()),
        torch.optim.AdamW(discriminator.parameters()),
        scaler,
    )


def _record(epoch: int) -> train_module._EpochRecord:
    return train_module._EpochRecord(epoch, 1.0, _losses(9.0), _losses(9.0), 15.0)


class TestDivergedEpochIsNotSaved:
    """The end of an epoch checks the scaler and both models before anything is written."""

    def test_a_collapsed_scale_stops_the_epoch_before_its_checkpoint(self, tmp_path: Path) -> None:
        """The scaler CUDA runs use, collapsed: no checkpoint and no history line are written."""
        scaler = torch.amp.GradScaler("cpu", init_scale=2.0**16)
        _collapse(scaler, torch.nn.Linear(2, 1))
        run = _run_with(tmp_path, scaler)

        with pytest.raises(train_module.TrainingDivergedError, match="gradient scale"):
            train_module._end_epoch(run, _record(4), float("inf"))

        assert list(run.checkpoint_dir.iterdir()) == []
        assert run.history == []

    def test_non_finite_discriminator_weights_stop_the_epoch(self, tmp_path: Path) -> None:
        """The discriminator is checked as well as the generator."""
        run = _run_with(tmp_path, None)
        with torch.no_grad():
            next(run.discriminator.parameters()).fill_(float("inf"))

        with pytest.raises(train_module.TrainingDivergedError, match="discriminator"):
            train_module._end_epoch(run, _record(4), float("inf"))

        assert list(run.checkpoint_dir.iterdir()) == []

    def test_a_healthy_scale_lets_the_epoch_be_saved(self, tmp_path: Path) -> None:
        """At the scale the T4 timing run ended on, 256, the epoch is saved as before."""
        run = _run_with(tmp_path, torch.amp.GradScaler("cpu", init_scale=256.0))

        train_module._end_epoch(run, _record(4), float("inf"))

        assert (run.checkpoint_dir / "epoch_0004.pt").exists()


def _verified_run(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """Two arms' training sides and one validation side in a run root that verify accepts."""
    monkeypatch.setattr(train_module, "verify", lambda *_a, **_k: 1)
    synthetic = _pairs(root / "synthetic" / "training")
    mixed = _pairs(root / "mixed" / "training")
    return synthetic, mixed, _pairs(root / "mixed" / "validation")


class TestRunIdentity:
    """Every checkpoint names the run it belongs to, and a resume must match it."""

    def test_a_verified_run_records_its_sides_relative_to_the_run_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Paths inside the verified run are relative, so the record holds on another machine."""
        root = tmp_path / "pairs_v2"
        synthetic, _mixed, validation = _verified_run(root, monkeypatch)
        _script(monkeypatch, [_losses(9.0)])

        train(
            synthetic,
            tmp_path / "run",
            epochs=1,
            batch_size=1,
            val_pairs_dir=validation,
            verify_root=root,
            run_sha256="a" * 64,
            seed=7,
        )

        assert _load(tmp_path / "run" / "epoch_0001.pt")["run_identity"] == {
            "run_sha256": "a" * 64,
            "pairs": "synthetic/training",
            "val_pairs": "mixed/validation",
            "seed": 7,
        }

    def test_a_resume_into_the_other_arm_is_refused_before_anything_is_made(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A synthetic checkpoint given to a mixed run is not trained on."""
        root = tmp_path / "pairs_v2"
        synthetic, mixed, validation = _verified_run(root, monkeypatch)
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        sides = {"val_pairs_dir": validation, "verify_root": root, "run_sha256": "a" * 64}
        train(synthetic, tmp_path / "syn", epochs=1, batch_size=1, seed=7, **sides)

        with pytest.raises(train_module.TrainingSetupError, match="pairs"):
            train(
                mixed,
                tmp_path / "mix_r1",
                epochs=2,
                batch_size=1,
                seed=7,
                resume_path=tmp_path / "syn" / "epoch_0001.pt",
                **sides,
            )

        assert not (tmp_path / "mix_r1").exists()

    def test_a_resume_with_another_seed_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seed is part of the run, so a part with another seed would be another run."""
        pairs = _pairs(tmp_path / "pairs")
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        train(pairs, tmp_path / "run", epochs=1, batch_size=1, seed=7)

        with pytest.raises(train_module.TrainingSetupError, match="seed"):
            train(
                pairs,
                tmp_path / "run_r1",
                epochs=2,
                batch_size=1,
                seed=8,
                resume_path=tmp_path / "run" / "epoch_0001.pt",
            )

        assert not (tmp_path / "run_r1").exists()

    def test_a_verified_run_refuses_a_checkpoint_that_names_no_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A checkpoint from before run identities cannot be shown to match, so it is refused."""
        root = tmp_path / "pairs_v2"
        synthetic, _mixed, validation = _verified_run(root, monkeypatch)
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        sides = {"val_pairs_dir": validation, "verify_root": root, "run_sha256": "a" * 64}
        train(synthetic, tmp_path / "run", epochs=1, batch_size=1, **sides)
        old = _load(tmp_path / "run" / "epoch_0001.pt")
        old.pop("run_identity", None)
        torch.save(old, tmp_path / "old.pt")

        with pytest.raises(train_module.TrainingSetupError, match="names no run"):
            train(
                synthetic,
                tmp_path / "run_r1",
                epochs=2,
                batch_size=1,
                resume_path=tmp_path / "old.pt",
                **sides,
            )

        assert not (tmp_path / "run_r1").exists()

    def test_an_unverified_run_resumes_an_older_checkpoint_with_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Runs on unverified pairs keep resuming checkpoints made before identities existed."""
        pairs = _pairs(tmp_path / "pairs")
        _script(monkeypatch, [_losses(9.0), _losses(9.0)])
        train(pairs, tmp_path / "run", epochs=1, batch_size=1)
        old = _load(tmp_path / "run" / "epoch_0001.pt")
        old.pop("run_identity", None)
        torch.save(old, tmp_path / "old.pt")

        train(pairs, tmp_path / "run_r1", epochs=2, batch_size=1, resume_path=tmp_path / "old.pt")

        assert (tmp_path / "run_r1" / "epoch_0002.pt").exists()
        assert "names no run" in caplog.text


class TestEpochSeed:
    """Each epoch's randomness comes from the seed and the epoch, so a restart does not replay."""

    def test_a_resumed_part_draws_as_the_uninterrupted_run_does(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A part resumed at epoch 3 shuffles and draws as epoch 3 of an unbroken run."""
        pairs = _pairs(tmp_path / "pairs")
        draws: list[tuple[list[int], torch.Tensor]] = []

        def recording_epoch(*args: object, **_kwargs: object) -> dict[str, float]:
            dataloader = args[5]
            assert isinstance(dataloader, torch.utils.data.DataLoader)
            draws.append((list(dataloader.sampler), torch.rand(3)))
            return _losses(9.0)

        monkeypatch.setattr(train_module, "train_epoch", recording_epoch)
        monkeypatch.setattr(train_module, "validate", lambda *_a, **_k: _losses(9.0))
        train(pairs, tmp_path / "whole", epochs=3, batch_size=1, seed=5)
        whole = list(draws)
        draws.clear()
        train(pairs, tmp_path / "part", epochs=2, batch_size=1, seed=5)
        draws.clear()

        train(
            pairs,
            tmp_path / "part_r1",
            epochs=3,
            batch_size=1,
            seed=5,
            resume_path=tmp_path / "part" / "epoch_0002.pt",
        )

        assert whole[0][0] != whole[1][0]
        assert draws[0][0] == whole[2][0]
        assert torch.equal(draws[0][1], whole[2][1])
