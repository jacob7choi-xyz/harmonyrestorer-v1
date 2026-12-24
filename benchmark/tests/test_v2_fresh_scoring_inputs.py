"""Tests for the model v2 scoring inputs: the fresh manifest and the three checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from app.models.op_gan import OpGANGenerator
from app.services.opgan_denoiser import CheckpointMismatchError

from benchmark.measurements import v2_fresh_scoring_inputs as inputs
from benchmark.measurements.v2_fresh_walk_spec import REPO_ROOT

SPEC = "a" * 64


def _canonical(root: Path, name: str) -> dict[str, Any]:
    """A canonical file under `root` and the fields a manifest entry names for it."""
    root.mkdir(parents=True, exist_ok=True)
    offset = int(hashlib.sha256(name.encode()).hexdigest()[:4], 16) / 2**16
    data = (np.linspace(-0.5, 0.5, 64) * offset).astype("<f8").tobytes()
    path = root / f"{name}.f64"
    path.write_bytes(data)
    return {
        "canonical_path": str(path),
        "canonical_sha256": hashlib.sha256(data).hexdigest(),
        "samples": 64,
    }


def _document(fresh: Path, reference: Path) -> dict[str, Any]:
    """A manifest of two strata, each one reserve recording and one fresh one."""
    recordings = []
    for stratum in ("solo_piano", "chamber"):
        for position, (source, root) in enumerate(
            (("reference_walk_reserve", reference), ("fresh_walk", fresh)), start=1
        ):
            name = f"{stratum}-{position}"
            recordings.append(
                {
                    "source": source,
                    "stratum": stratum,
                    "position": position,
                    "identifier": name,
                    "cluster": f"{stratum}-performer-{position}",
                    **_canonical(root, name),
                    "raw_sha256": hashlib.sha256(b"raw" + name.encode()).hexdigest(),
                    "decoded_pcm_sha256": hashlib.sha256(b"pcm" + name.encode()).hexdigest(),
                }
            )
    counts = {"status": "complete", "reserve": 1, "admitted": 1, "total": 2, "target": 2}
    return {
        "spec_sha256": SPEC,
        "walk_protocol_sha256": "b" * 64,
        "reference_walk_manifest_sha256": "c" * 64,
        "universe_sha256": {"solo_piano": "d" * 64, "chamber": "e" * 64},
        "archive_sha256": "f" * 64,
        "audit_trail_sha256": "0" * 64,
        "strata": {"solo_piano": dict(counts), "chamber": dict(counts)},
        "recordings": recordings,
    }


def _parse(document: dict[str, Any], roots: tuple[Path, ...]) -> tuple[inputs.FreshRecording, ...]:
    data = json.dumps(document).encode()
    return inputs.parse_fresh_manifest(
        data, expected_sha256=hashlib.sha256(data).hexdigest(), spec_sha256=SPEC, roots=roots
    )


class TestParseFreshManifest:
    """The fresh manifest is read only as the walk wrote it, with every path inside a run."""

    def test_a_written_manifest_gives_its_recordings_in_order(self, tmp_path: Path) -> None:
        fresh, reference = tmp_path / "fresh", tmp_path / "v14"
        document = _document(fresh, reference)

        recordings = _parse(document, (fresh, reference))

        assert [r.identifier for r in recordings] == [
            "solo_piano-1",
            "solo_piano-2",
            "chamber-1",
            "chamber-2",
        ]
        first, entry = recordings[0], document["recordings"][0]
        assert (first.stratum, first.cluster) == ("solo_piano", "solo_piano-performer-1")
        assert first.canonical.path == Path(entry["canonical_path"]).resolve()
        assert first.canonical.sha256 == entry["canonical_sha256"]
        assert first.canonical.samples == 64
        assert first.canonical.raw_sha256 == entry["raw_sha256"]

    def test_bytes_with_another_digest_are_refused(self, tmp_path: Path) -> None:
        data = json.dumps(_document(tmp_path / "f", tmp_path / "r")).encode()
        with pytest.raises(inputs.ScoringInputError, match="digest"):
            inputs.parse_fresh_manifest(
                data, expected_sha256="1" * 64, spec_sha256=SPEC, roots=(tmp_path,)
            )

    def test_a_manifest_of_another_specification_is_refused(self, tmp_path: Path) -> None:
        document = _document(tmp_path / "f", tmp_path / "r")
        document["spec_sha256"] = "9" * 64
        with pytest.raises(inputs.ScoringInputError, match="specification"):
            _parse(document, (tmp_path / "f", tmp_path / "r"))

    def test_a_path_outside_both_runs_is_refused(self, tmp_path: Path) -> None:
        fresh, reference = tmp_path / "fresh", tmp_path / "v14"
        document = _document(fresh, reference)
        outside = _canonical(tmp_path / "elsewhere", "solo_piano-2")
        document["recordings"][1]["canonical_path"] = str(fresh / ".." / "elsewhere" / "x.f64")
        assert Path(outside["canonical_path"]).parent == (fresh / ".." / "elsewhere").resolve()
        with pytest.raises(inputs.ScoringInputError, match="outside"):
            _parse(document, (fresh, reference))

    def test_an_incomplete_stratum_is_refused(self, tmp_path: Path) -> None:
        document = _document(tmp_path / "f", tmp_path / "r")
        document["strata"]["chamber"]["status"] = "exhausted"
        with pytest.raises(inputs.ScoringInputError, match="chamber"):
            _parse(document, (tmp_path / "f", tmp_path / "r"))

    def test_counts_that_disagree_with_the_recordings_are_refused(self, tmp_path: Path) -> None:
        document = _document(tmp_path / "f", tmp_path / "r")
        del document["recordings"][3]
        with pytest.raises(inputs.ScoringInputError, match="chamber"):
            _parse(document, (tmp_path / "f", tmp_path / "r"))

    def test_a_repeated_recording_is_refused(self, tmp_path: Path) -> None:
        document = _document(tmp_path / "f", tmp_path / "r")
        document["recordings"][1]["canonical_sha256"] = document["recordings"][0][
            "canonical_sha256"
        ]
        with pytest.raises(inputs.ScoringInputError, match="more than once"):
            _parse(document, (tmp_path / "f", tmp_path / "r"))

    def test_an_unknown_key_is_refused(self, tmp_path: Path) -> None:
        document = _document(tmp_path / "f", tmp_path / "r")
        document["recordings"][0]["gain"] = 1.0
        with pytest.raises(inputs.ScoringInputError, match="keys"):
            _parse(document, (tmp_path / "f", tmp_path / "r"))


class TestCheckpoints:
    """The three checkpoints, pinned by path and digest as the record states them."""

    def test_the_v2_pins_are_the_recorded_selected_checkpoints(self) -> None:
        record = (REPO_ROOT / "docs" / "model-v2-checkpoints.md").read_text(encoding="utf-8")
        rows = {
            line.split("|")[3].strip(" `"): line.split("|")[4].strip(" `")
            for line in record.splitlines()
            if line.startswith("|") and "| selected |" in line
        }
        pinned = {
            str(c.path.relative_to(inputs.TRAINING_RUNS)): c.sha256
            for c in inputs.CHECKPOINTS
            if c.system != inputs.V1
        }
        assert pinned == rows
        assert [c.system for c in inputs.CHECKPOINTS] == [inputs.V1, inputs.SYNTHETIC, inputs.MIXED]


def _checkpoint(tmp_path: Path, drop: str | None = None) -> inputs.Checkpoint:
    """A checkpoint holding a freshly built generator's state, with one key left out if named."""
    state = OpGANGenerator(q=3).state_dict()
    if drop is not None:
        del state[drop]
    path = tmp_path / "generator.pt"
    torch.save({"epoch": 1, "generator_state_dict": state}, path)
    return inputs.Checkpoint("arm", path, hashlib.sha256(path.read_bytes()).hexdigest())


class TestCheckGeneratorKeys:
    """A checkpoint is used only if its digest matches and its generator keys are exact."""

    def test_a_matching_checkpoint_passes(self, tmp_path: Path) -> None:
        inputs.check_generator_keys(_checkpoint(tmp_path))

    def test_a_missing_key_is_refused(self, tmp_path: Path) -> None:
        name = next(iter(OpGANGenerator(q=3).state_dict()))
        with pytest.raises(inputs.ScoringInputError, match="1 missing"):
            inputs.check_generator_keys(_checkpoint(tmp_path, drop=name))

    def test_another_digest_is_refused(self, tmp_path: Path) -> None:
        checkpoint = _checkpoint(tmp_path)
        wrong = inputs.Checkpoint(checkpoint.system, checkpoint.path, "1" * 64)
        with pytest.raises(CheckpointMismatchError):
            inputs.check_generator_keys(wrong)


class TestBuildSystems:
    """Systems are built in checkpoint order, and a refused checkpoint builds nothing."""

    def test_systems_carry_their_checkpoint_names_in_order(self, tmp_path: Path) -> None:
        built: list[str] = []

        def factory(checkpoint: inputs.Checkpoint, output_dir: Path) -> inputs.NamedSystem:
            built.append(checkpoint.system)
            return inputs.NamedSystem(checkpoint.system, engine=_NoEngine())

        systems = inputs.build_systems(inputs.CHECKPOINTS, tmp_path, factory)

        assert [s.name for s in systems] == built == [inputs.V1, inputs.SYNTHETIC, inputs.MIXED]

    def test_a_checkpoint_with_another_digest_leaves_no_engine_output_folder(
        self, tmp_path: Path
    ) -> None:
        checkpoint = _checkpoint(tmp_path)
        wrong = inputs.Checkpoint(checkpoint.system, checkpoint.path, "1" * 64)
        with pytest.raises(CheckpointMismatchError):
            inputs.build_systems((wrong,), tmp_path / "scratch", inputs.opgan_system)
        assert not (tmp_path / "scratch").exists()


class _NoEngine:
    """An engine that must not be called."""

    def denoise(self, input_path: Path) -> Path:
        raise AssertionError("not called in these tests")
