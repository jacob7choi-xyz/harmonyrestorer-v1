"""Tests for dataset/run_parts.py: which part of a model v2 run comes next, and running it."""

from __future__ import annotations

import fcntl
import signal
import sys
from pathlib import Path

import pytest

from dataset import run_parts
from dataset.run_parts import Step, StepKind, plan, run_arms


def _part(root: Path, name: str, epochs: tuple[int, ...] = ()) -> Path:
    """A part directory holding empty checkpoints for the given epochs, as train.py names them."""
    part = root / name
    part.mkdir(parents=True)
    for epoch in epochs:
        (part / f"epoch_{epoch:04d}.pt").write_bytes(b"")
    return part


class TestPlan:
    """The next step follows from the part directories alone."""

    def test_a_fresh_run_starts_the_first_arm(self, tmp_path: Path) -> None:
        """Nothing on disk: the first arm starts in its base directory."""
        assert plan(tmp_path, "2", 100) == Step(
            StepKind.START, "synthetic", tmp_path / "v2_synthetic_2"
        )

    def test_a_stopped_part_resumes_from_its_newest_checkpoint_into_the_next_part(
        self, tmp_path: Path
    ) -> None:
        """Epochs 1 to 3 in the base directory: resume from epoch 3 into _r1."""
        _part(tmp_path, "v2_synthetic_2", (1, 2, 3))

        assert plan(tmp_path, "2", 100) == Step(
            StepKind.RESUME,
            "synthetic",
            tmp_path / "v2_synthetic_2_r1",
            tmp_path / "v2_synthetic_2" / "epoch_0003.pt",
        )

    def test_the_newest_checkpoint_is_found_across_parts_by_epoch(self, tmp_path: Path) -> None:
        """Parts are compared by epoch number, and a part numbered 10 sorts after 9."""
        _part(tmp_path, "v2_synthetic_2", (1, 2))
        for number, epoch in enumerate(range(3, 12), start=1):
            _part(tmp_path, f"v2_synthetic_2_r{number}", (epoch,))

        step = plan(tmp_path, "2", 100)

        assert step.resume_from == tmp_path / "v2_synthetic_2_r9" / "epoch_0011.pt"
        assert step.checkpoint_dir == tmp_path / "v2_synthetic_2_r10"

    def test_a_part_without_a_checkpoint_is_skipped_once(self, tmp_path: Path) -> None:
        """A stop inside a part's first epoch leaves an empty part; the next resumes past it."""
        _part(tmp_path, "v2_synthetic_2", (1, 2))
        _part(tmp_path, "v2_synthetic_2_r1")

        assert plan(tmp_path, "2", 100) == Step(
            StepKind.RESUME,
            "synthetic",
            tmp_path / "v2_synthetic_2_r2",
            tmp_path / "v2_synthetic_2" / "epoch_0002.pt",
        )

    def test_a_stop_before_any_checkpoint_starts_the_arm_again_in_a_new_part(
        self, tmp_path: Path
    ) -> None:
        """No checkpoint anywhere: the arm starts from epoch 1, in _r1 because train.py
        refuses an existing directory."""
        _part(tmp_path, "v2_synthetic_2")

        assert plan(tmp_path, "2", 100) == Step(
            StepKind.START, "synthetic", tmp_path / "v2_synthetic_2_r1"
        )

    def test_two_parts_in_a_row_without_progress_stop_the_run(self, tmp_path: Path) -> None:
        """Two newest parts that saved nothing look like a loop, so no third part starts."""
        _part(tmp_path, "v2_synthetic_2", (1,))
        _part(tmp_path, "v2_synthetic_2_r1")
        _part(tmp_path, "v2_synthetic_2_r2")

        step = plan(tmp_path, "2", 100)

        assert step.kind is StepKind.STOP
        assert "v2_synthetic_2" in step.reason

    def test_a_finished_arm_moves_on_to_the_next(self, tmp_path: Path) -> None:
        """The last epoch's checkpoint ends an arm; the second arm then starts."""
        _part(tmp_path, "v2_synthetic_2", (99,))
        _part(tmp_path, "v2_synthetic_2_r1", (100,))

        assert plan(tmp_path, "2", 100) == Step(StepKind.START, "mixed", tmp_path / "v2_mixed_2")

    def test_both_arms_finished_is_done(self, tmp_path: Path) -> None:
        """Every arm at its last epoch: nothing is left to run."""
        _part(tmp_path, "v2_synthetic_2", (2,))
        _part(tmp_path, "v2_mixed_2", (2,))

        assert plan(tmp_path, "2", 2).kind is StepKind.DONE

    def test_other_runs_and_files_are_not_parts(self, tmp_path: Path) -> None:
        """Another tag, the stopped local run, logs and stray files do not count."""
        _part(tmp_path, "v2_synthetic_1", (1, 2, 3))
        _part(tmp_path, "v2_synthetic_drill", (1,))
        _part(tmp_path, "v2_synthetic_2_rx", (5,))
        (tmp_path / "v2_synthetic_2.log").write_text("")
        (tmp_path / "v2_synthetic_2_r1").write_text("")

        assert plan(tmp_path, "2", 100) == Step(
            StepKind.START, "synthetic", tmp_path / "v2_synthetic_2"
        )

    def test_only_checkpoint_names_train_py_writes_count(self, tmp_path: Path) -> None:
        """best.pt, final.pt and a temporary file left by a stopped save are not epochs."""
        part = _part(tmp_path, "v2_synthetic_2", (2,))
        for name in ("best.pt", "final.pt", ".epoch_0003.abc123.pt.tmp", "epoch_3.pt"):
            (part / name).write_bytes(b"")

        assert plan(tmp_path, "2", 100).resume_from == part / "epoch_0002.pt"

    def test_a_tag_that_is_not_a_plain_name_is_refused(self, tmp_path: Path) -> None:
        """The tag becomes part of a directory name, so it cannot hold a path."""
        with pytest.raises(ValueError, match="tag"):
            plan(tmp_path, "../x", 100)


def _command(step: Step) -> list[str]:
    return ["train", step.arm or "", str(step.checkpoint_dir), str(step.resume_from)]


class _Trainer:
    """Stands in for train.py: makes the part directory and the epochs each call is given."""

    def __init__(self, outcomes: list[tuple[tuple[int, ...], int]]) -> None:
        self.outcomes = list(outcomes)
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], log: Path) -> int:
        self.commands.append(command)
        epochs, code = self.outcomes.pop(0)
        _part(Path(command[2]).parent, Path(command[2]).name, epochs)
        log.write_text("trained\n")
        return code


class TestRunArms:
    """Running parts until the run is done, stopped or held, with a marker for each end."""

    def test_both_arms_run_to_the_end_and_the_run_is_marked_done(self, tmp_path: Path) -> None:
        """Each finished part leads to the next step until nothing is left."""
        trainer = _Trainer([((1, 2), 0), ((1, 2), 0)])

        code = run_arms(tmp_path, "2", 2, _command, trainer)

        assert code == run_parts.EXIT_DONE
        assert [c[1] for c in trainer.commands] == ["synthetic", "mixed"]
        assert (tmp_path / "runner_2.done").exists()
        assert (tmp_path / "v2_synthetic_2.log").read_text() == "trained\n"

    def test_a_diverged_part_stops_the_run_and_is_not_resumed(self, tmp_path: Path) -> None:
        """Exit code 3 from train.py is final: the run is marked stopped, with the reason."""
        trainer = _Trainer([((1,), run_parts.EXIT_DIVERGED)])

        code = run_arms(tmp_path, "2", 2, _command, trainer)

        assert code == run_parts.EXIT_STOPPED
        assert len(trainer.commands) == 1
        assert "diverged" in (tmp_path / "runner_2.stopped").read_text()

    def test_any_other_failure_stops_the_run_rather_than_retrying(self, tmp_path: Path) -> None:
        """A crash, a refusal or a kill by signal is not retried; the code is recorded."""
        trainer = _Trainer([((), -9)])

        code = run_arms(tmp_path, "2", 2, _command, trainer)

        assert code == run_parts.EXIT_STOPPED
        assert "-9" in (tmp_path / "runner_2.stopped").read_text()
        assert not (tmp_path / "runner_2.done").exists()

    def test_a_stopped_run_is_held_until_its_marker_is_removed(self, tmp_path: Path) -> None:
        """After a stop, starting the VM to look at it runs nothing."""
        (tmp_path / "runner_2.stopped").write_text("train.py exited 1\n")
        trainer = _Trainer([])

        assert run_arms(tmp_path, "2", 2, _command, trainer) == run_parts.EXIT_HELD
        assert trainer.commands == []

    def test_a_finished_run_is_held_rather_than_ended_again(self, tmp_path: Path) -> None:
        """Starting the VM after the run is done runs nothing and leaves the VM up to inspect."""
        (tmp_path / "runner_2.done").write_text("both arms finished\n")
        trainer = _Trainer([])

        assert run_arms(tmp_path, "2", 2, _command, trainer) == run_parts.EXIT_HELD
        assert trainer.commands == []

    def test_a_loop_of_parts_without_progress_is_stopped_before_another_starts(
        self, tmp_path: Path
    ) -> None:
        """Parts left empty by restarts end the run, and no train.py is launched."""
        _part(tmp_path, "v2_synthetic_2")
        _part(tmp_path, "v2_synthetic_2_r1")
        trainer = _Trainer([])

        assert run_arms(tmp_path, "2", 2, _command, trainer) == run_parts.EXIT_STOPPED
        assert trainer.commands == []
        assert "without a new checkpoint" in (tmp_path / "runner_2.stopped").read_text()

    def test_each_part_start_touches_the_heartbeat(self, tmp_path: Path) -> None:
        """The watchdog counts a part's start as progress, before its first epoch is saved."""
        trainer = _Trainer([((1, 2), 0), ((1, 2), 0)])

        run_arms(tmp_path, "2", 2, _command, trainer)

        assert (tmp_path / "runner_2.heartbeat").exists()


class TestTrainCommand:
    """The command each part runs is the one docs/model-v2-compute.md fixes."""

    def test_a_resumed_part_names_the_fixed_settings_and_its_checkpoint(
        self, tmp_path: Path
    ) -> None:
        """Pairs, validation side, verified run, settings, seed, directory and resume."""
        step = Step(StepKind.RESUME, "mixed", tmp_path / "v2_mixed_2_r1", tmp_path / "e.pt")

        command = run_parts.train_command(step, 100)

        assert command[1:3] == ["-m", "dataset.train"]
        flags = dict(zip(command[3::2], command[4::2], strict=True))
        assert flags == {
            "--pairs": "data/pairs_v2_2/mixed/training",
            "--val-pairs": "data/pairs_v2_2/mixed/validation",
            "--verify-root": "data/pairs_v2_2",
            "--run-sha256": run_parts.RUN_SHA256,
            "--epochs": "100",
            "--batch-size": "16",
            "--lr-gen": "0.0002",
            "--lr-disc": "0.0002",
            "--seed": "20261208",
            "--checkpoint-dir": str(tmp_path / "v2_mixed_2_r1"),
            "--resume": str(tmp_path / "e.pt"),
        }

    def test_a_started_part_has_no_resume(self, tmp_path: Path) -> None:
        """A start, including one again from epoch 1, passes no --resume."""
        step = Step(StepKind.START, "synthetic", tmp_path / "v2_synthetic_2")

        assert "--resume" not in run_parts.train_command(step, 100)

    def test_the_run_sha256_is_the_one_the_compute_document_pins(self) -> None:
        """The pinned value is read from the document, so the two cannot drift apart."""
        doc = Path(__file__).resolve().parents[2] / "docs" / "model-v2-compute.md"

        assert len(run_parts.RUN_SHA256) == 64
        assert f"--run-sha256 {run_parts.RUN_SHA256}" in doc.read_text()

    def test_the_settings_are_the_ones_the_compute_document_fixes(self) -> None:
        """Seed, batch size and learning rate match the settings table."""
        doc = (Path(__file__).resolve().parents[2] / "docs" / "model-v2-compute.md").read_text()

        assert f"| Seed | {run_parts.SEED}, for both arms |" in doc
        assert f"| Batch size | {run_parts.BATCH_SIZE} |" in doc
        assert run_parts.LEARNING_RATE == 2e-4
        assert "| Generator and discriminator learning rate | 2e-4 each |" in doc


class TestLaunch:
    """The real launcher: a child process, its output in a new log, its exit code returned."""

    def test_the_exit_code_and_output_come_back(self, tmp_path: Path) -> None:
        """A part's own exit code is returned, and what it printed is in its log."""
        command = [sys.executable, "-c", "print('epoch 1'); raise SystemExit(3)"]

        assert run_parts.launch(command, tmp_path / "p.log") == 3
        assert (tmp_path / "p.log").read_text().endswith("epoch 1\n")

    def test_a_part_killed_by_a_signal_returns_a_negative_code(self, tmp_path: Path) -> None:
        """The runner treats this as a failure, not as a restart of the VM."""
        command = [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"]

        assert run_parts.launch(command, tmp_path / "p.log") == -9

    def test_a_log_left_by_an_interrupted_attempt_is_added_to(self, tmp_path: Path) -> None:
        """A restart before train.py made the part directory leaves its log; the next attempt
        at that part appends under its own header instead of failing on the name."""
        (tmp_path / "p.log").write_text("earlier attempt\n")

        assert run_parts.launch([sys.executable, "-c", "print('x')"], tmp_path / "p.log") == 0

        text = (tmp_path / "p.log").read_text()
        assert text.startswith("earlier attempt\n")
        assert "attempt started" in text
        assert text.endswith("x\n")


def _never_launched(command: list[str], log: Path) -> int:
    pytest.fail(f"a part was launched: {command}")


class TestInterruptionsAndGuards:
    """A shutdown is not a failure; a missing GPU and a second runner are refused."""

    def test_a_part_ended_by_sigterm_leaves_no_marker(self, tmp_path: Path) -> None:
        """A VM shutting down sends SIGTERM; the next boot must resume, not be held."""
        trainer = _Trainer([((1,), -signal.SIGTERM)])

        code = run_arms(tmp_path, "2", 2, _command, trainer)

        assert code == run_parts.EXIT_INTERRUPTED
        assert not (tmp_path / "runner_2.stopped").exists()
        assert run_arms(tmp_path, "2", 2, _command, _Trainer([((2,), 0), ((1, 2), 0)])) == 0

    def test_a_run_without_cuda_is_stopped_before_any_part(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Training on the CPU on a GPU machine would bill the GPU for nothing."""
        monkeypatch.setattr(run_parts, "launch", _never_launched)
        monkeypatch.setattr(run_parts.torch.cuda, "is_available", lambda: False)

        code = run_parts.main(["--runs-root", str(tmp_path), "--tag", "2", "--epochs", "2"])

        assert code == run_parts.EXIT_STOPPED
        assert "CUDA" in (tmp_path / "runner_2.stopped").read_text()
        assert not (tmp_path / "v2_synthetic_2.log").exists()

    def test_a_torch_build_other_than_the_pinned_one_is_stopped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A venv synced back to the lock's CPU build is caught even if a GPU is present."""
        monkeypatch.setattr(run_parts, "launch", _never_launched)
        monkeypatch.setattr(run_parts.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(run_parts.torch, "__version__", "2.14.1+cpu")

        code = run_parts.main(["--runs-root", str(tmp_path), "--tag", "2", "--epochs", "2"])

        assert code == run_parts.EXIT_STOPPED
        assert "2.14.1+cpu" in (tmp_path / "runner_2.stopped").read_text()

    def test_a_second_runner_on_the_same_run_is_held(self, tmp_path: Path) -> None:
        """A manual start while the service runs cannot launch a part beside it."""
        tmp_path.mkdir(exist_ok=True)
        with (tmp_path / "runner_2.lock").open("w") as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            trainer = _Trainer([])

            assert run_arms(tmp_path, "2", 2, _command, trainer) == run_parts.EXIT_HELD

        assert trainer.commands == []
