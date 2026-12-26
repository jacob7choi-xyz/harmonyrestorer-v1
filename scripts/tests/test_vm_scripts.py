"""Tests for the training VM's scripts in scripts/vm/.

The shell scripts run with stand-ins for gcloud, systemctl and flock on PATH. Each stand-in
logs its arguments, so a test can check which calls were made and which were not, without
touching Google Cloud or the machine. flock is a stand-in because macOS has none.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from types import ModuleType

import pytest

VM = Path(__file__).resolve().parents[1] / "vm"
REPO = VM.parents[1]

GCLOUD_STUB = r"""#!/usr/bin/env bash
echo "gcloud $*" >> "$STUB_LOG"
args=("$@")
last="${args[${#args[@]}-1]}"
case " $* " in
  *" storage cat "*)
    object="$STUB_BUCKET/${last#gs://*/}"
    [ "${STUB_CHUNKED:-}" = 1 ] || { cat "$object"; exit; }
    size=$(($(wc -c < "$object"))) i=0
    while [ $((i * 1024)) -lt "$size" ]; do
      dd if="$object" bs=1024 skip="$i" count=1 2> /dev/null
      sleep 0.01
      i=$((i + 1))
    done ;;
  *" storage cp "*)
    src="${args[${#args[@]}-2]}"
    if [[ "$src" == gs://* ]]; then cp "$STUB_BUCKET/${src#gs://*/}" "$last"; exit 0; fi
    [ "${STUB_FAIL_COPY:-}" = 1 ] && exit 1
    mkdir -p "$(dirname "$STUB_BUCKET/${last#gs://*/}")"
    cp "$src" "$STUB_BUCKET/${last#gs://*/}" ;;
esac
"""

LOGGING_STUB = """#!/usr/bin/env bash
echo "{name} $*" >> "$STUB_LOG"
"""


def _stubs(tmp_path: Path) -> dict[str, str]:
    """PATH with the stand-ins first, and the variables they read."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (
        ("gcloud", GCLOUD_STUB),
        ("systemctl", LOGGING_STUB.format(name="systemctl")),
        ("flock", LOGGING_STUB.format(name="flock")),
    ):
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    (tmp_path / "bucket").mkdir()
    return {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(tmp_path / "calls.log"),
        "STUB_BUCKET": str(tmp_path / "bucket"),
    }


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def _run(
    script: str, args: list[str], env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(VM / script), *args],
        cwd=cwd,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )


def _runs_tree(root: Path) -> Path:
    """A run's parts as train.py and the runner leave them, with another run beside them."""
    runs = root / "data" / "training_runs"
    files = [
        "v2_synthetic_2/epoch_0001.pt",
        "v2_synthetic_2/epoch_0002.pt",
        "v2_synthetic_2/train_config.json",
        "v2_synthetic_2/history.jsonl",
        "v2_synthetic_2/best.pt",
        "v2_synthetic_2/.epoch_0003.x1.pt.tmp",
        "v2_synthetic_2_r1/epoch_0003.pt",
        "v2_mixed_2/epoch_0001.pt",
        "v2_synthetic_2.log",
        "runner_2.stopped",
        "v2_synthetic_1/epoch_0001.pt",
        "v2_synthetic_2_rx/epoch_0009.pt",
    ]
    for name in files:
        (runs / name).parent.mkdir(parents=True, exist_ok=True)
        (runs / name).write_text(name)
    return runs


def _uploaded(tmp_path: Path) -> set[str]:
    runs = tmp_path / "bucket" / "runs"
    return {str(p.relative_to(runs)) for p in runs.rglob("*") if p.is_file()}


class TestUpload:
    """upload.sh copies a run's finished files once each, and the rest only at the end."""

    def test_during_the_run_only_complete_files_of_this_run_are_copied(
        self, tmp_path: Path
    ) -> None:
        """Epoch checkpoints and configs of the tag's parts; nothing rewritten, nothing else."""
        _runs_tree(tmp_path)
        env = _stubs(tmp_path)

        result = _run("upload.sh", ["proj", "bkt", "2"], env, tmp_path)

        assert result.returncode == 0, result.stderr
        assert _uploaded(tmp_path) == {
            "v2_synthetic_2/epoch_0001.pt",
            "v2_synthetic_2/epoch_0002.pt",
            "v2_synthetic_2/train_config.json",
            "v2_synthetic_2_r1/epoch_0003.pt",
            "v2_mixed_2/epoch_0001.pt",
        }
        copies = [c for c in _calls(tmp_path) if c.startswith("gcloud")]
        assert all(c.startswith("gcloud --project proj storage cp --no-clobber ") for c in copies)

    def test_a_second_pass_sends_nothing_again(self, tmp_path: Path) -> None:
        """A copied file is recorded and not sent on the next pass."""
        _runs_tree(tmp_path)
        env = _stubs(tmp_path)
        _run("upload.sh", ["proj", "bkt", "2"], env, tmp_path)
        before = len([c for c in _calls(tmp_path) if c.startswith("gcloud")])

        _run("upload.sh", ["proj", "bkt", "2"], env, tmp_path)

        assert len([c for c in _calls(tmp_path) if c.startswith("gcloud")]) == before

    def test_a_failed_copy_is_reported_and_tried_again(self, tmp_path: Path) -> None:
        """A copy that fails is not recorded, so the next pass sends it."""
        _runs_tree(tmp_path)
        env = _stubs(tmp_path)

        failed = _run("upload.sh", ["proj", "bkt", "2"], {**env, "STUB_FAIL_COPY": "1"}, tmp_path)
        assert failed.returncode == 1
        assert "tried again on the next pass" in failed.stderr
        assert _uploaded(tmp_path) == set()

        assert _run("upload.sh", ["proj", "bkt", "2"], env, tmp_path).returncode == 0
        assert "v2_synthetic_2/epoch_0001.pt" in _uploaded(tmp_path)

    def test_the_final_pass_adds_records_logs_and_markers(self, tmp_path: Path) -> None:
        """At the end, history, best, part logs and the runner's marker are copied too."""
        _runs_tree(tmp_path)
        env = _stubs(tmp_path)

        result = _run("upload.sh", ["proj", "bkt", "2", "final"], env, tmp_path)

        assert result.returncode == 0, result.stderr
        assert {
            "v2_synthetic_2/history.jsonl",
            "v2_synthetic_2/best.pt",
            "v2_synthetic_2.log",
            "runner_2.stopped",
        } <= _uploaded(tmp_path)
        assert not any("v2_synthetic_1" in name or "_rx" in name for name in _uploaded(tmp_path))
        assert not any(name.endswith(".tmp") for name in _uploaded(tmp_path))

    def test_a_tag_that_is_not_a_plain_name_is_refused(self, tmp_path: Path) -> None:
        """The tag is part of a glob and an object name, so it cannot hold a path."""
        _runs_tree(tmp_path)

        result = _run("upload.sh", ["proj", "bkt", "../x"], _stubs(tmp_path), tmp_path)

        assert result.returncode == 2
        assert _calls(tmp_path) == []


def _after_run(tmp_path: Path, exit_code: str, status: str, upload_code: int = 0) -> list[str]:
    """Run after_run.sh as systemd would, with a stand-in upload.sh in a stand-in repo."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "vm").mkdir(parents=True)
    upload = repo / "scripts" / "vm" / "upload.sh"
    upload.write_text(f'#!/usr/bin/env bash\necho "upload $*" >> "$STUB_LOG"\nexit {upload_code}\n')
    upload.chmod(0o755)
    env = {
        **_stubs(tmp_path),
        "HR_REPO": str(repo),
        "HR_AS_USER": "",
        "EXIT_CODE": exit_code,
        "EXIT_STATUS": status,
        "PROJECT": "proj",
        "BUCKET": "bkt",
        "TAG": "2",
    }
    result = _run("after_run.sh", [], env, tmp_path)
    assert result.returncode == 0, result.stderr
    return _calls(tmp_path)


class TestAfterRun:
    """after_run.sh powers off after a finished or failed run, and never while held."""

    @pytest.mark.parametrize("status", ["0", "10", "1"], ids=["done", "stopped", "runner-crashed"])
    def test_an_ended_run_is_copied_then_the_vm_powers_off(
        self, tmp_path: Path, status: str
    ) -> None:
        """Done, stopped, or a crash of the runner itself: final copy first, then power off."""
        assert _after_run(tmp_path, "exited", status) == [
            "upload proj bkt 2 final",
            "systemctl poweroff",
        ]

    @pytest.mark.parametrize(
        ("exit_code", "status"),
        [("exited", "11"), ("exited", "12"), ("killed", "TERM")],
        ids=["held", "interrupted", "killed"],
    )
    def test_a_held_or_shutting_down_runner_leaves_the_vm_alone(
        self, tmp_path: Path, exit_code: str, status: str
    ) -> None:
        """Held: the VM was started to look at it. Interrupted or killed: it is shutting down."""
        assert _after_run(tmp_path, exit_code, status) == []

    def test_a_failed_final_copy_still_powers_off(self, tmp_path: Path) -> None:
        """The files stay on the VM's disk; leaving the GPU billed would not save them."""
        assert _after_run(tmp_path, "exited", "0", upload_code=1)[-1] == "systemctl poweroff"


def _load_watchdog() -> ModuleType:
    spec = importlib.util.spec_from_file_location("vm_watchdog", VM / "watchdog.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _age(path: Path, seconds_ago: float) -> None:
    stamp = time.time() - seconds_ago
    os.utime(path, (stamp, stamp))


class TestWatchdog:
    """The newest sign of progress decides whether the run has stalled."""

    def test_the_boot_counts_when_nothing_else_has_happened(self, tmp_path: Path) -> None:
        """A VM that never got a run is measured from its boot."""
        watchdog = _load_watchdog()

        assert watchdog.last_progress(tmp_path / "missing", "2", 1000.0) == 1000.0

    def test_the_newest_checkpoint_or_marker_of_this_run_counts(self, tmp_path: Path) -> None:
        """Epoch files of the run's parts and its heartbeat count; other runs do not."""
        watchdog = _load_watchdog()
        runs = _runs_tree(tmp_path)
        for path in runs.rglob("*"):
            _age(path, 50_000)
        _age(runs / "v2_synthetic_2_r1" / "epoch_0003.pt", 600)
        _age(runs / "v2_synthetic_1" / "epoch_0001.pt", 10)
        _age(runs / "v2_synthetic_2" / "history.jsonl", 10)

        newest = watchdog.last_progress(runs, "2", 0.0)

        assert time.time() - newest == pytest.approx(600, abs=5)

    def test_a_run_past_its_limit_is_stalled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Main returns the stalled code past the limit and 0 within it."""
        watchdog = _load_watchdog()
        monkeypatch.setattr(watchdog, "boot_time", lambda: time.time() - 7200)

        assert watchdog.main([str(tmp_path), "2", "3600"]) == watchdog.EXIT_STALLED
        assert watchdog.main([str(tmp_path), "2", "10800"]) == 0


def _watchdog_sh(tmp_path: Path, check_code: int) -> tuple[int, list[str]]:
    """Run watchdog.sh with a stand-in check that exits with `check_code`."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "vm").mkdir(parents=True)
    (repo / "scripts" / "vm" / "watchdog.py").write_text(f"raise SystemExit({check_code})\n")
    env = {**_stubs(tmp_path), "HR_REPO": str(repo), "HR_PYTHON": sys.executable, "TAG": "2"}
    result = _run("watchdog.sh", [], env, tmp_path)
    return result.returncode, _calls(tmp_path)


class TestWatchdogScript:
    """watchdog.sh powers off on a stall only, not when its own check fails."""

    def test_a_stall_powers_the_vm_off(self, tmp_path: Path) -> None:
        assert _watchdog_sh(tmp_path, 3) == (0, ["systemctl poweroff"])

    def test_progress_leaves_the_vm_running(self, tmp_path: Path) -> None:
        assert _watchdog_sh(tmp_path, 0) == (0, [])

    def test_a_failed_check_is_reported_without_powering_off(self, tmp_path: Path) -> None:
        assert _watchdog_sh(tmp_path, 1) == (1, [])


def _pair_tars(tmp_path: Path, extra: str | None = None) -> dict[str, str]:
    """The four arm tars in a stand-in bucket, and the hash list fetch_pairs.sh checks."""
    source = tmp_path / "source"
    bucket = tmp_path / "bucket" / "pairs"
    bucket.mkdir(parents=True)
    for name in ("run.json", "files.sha256"):
        (bucket / name).write_text(name)
    lines = []
    for arm in ("synthetic", "mixed"):
        for side in ("validation", "training"):
            member = source / arm / side / "clean" / "f.wav"
            member.parent.mkdir(parents=True, exist_ok=True)
            member.write_text(f"{arm} {side}")
            if extra and arm == "mixed" and side == "training":
                (member.parent / extra).write_text("metadata")
            tar = bucket / f"{arm}_{side}.tar"
            with tarfile.open(tar, "w") as archive:
                archive.add(source / arm / side, arcname=f"{arm}/{side}")
            lines.append(f"{hashlib.sha256(tar.read_bytes()).hexdigest()}  {tar.name}\n")
    hashes = tmp_path / "tars.sha256"
    hashes.write_text("".join(lines))
    return {"HR_TAR_HASHES": str(hashes), "HR_PAIRS": str(tmp_path / "pairs_v2_2")}


class TestFetchPairs:
    """fetch_pairs.sh gives the pairs their name only after every tar matched and extracted."""

    def test_every_tar_is_checked_and_extracted_into_place(self, tmp_path: Path) -> None:
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path)}

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 0, result.stderr
        pairs = tmp_path / "pairs_v2_2"
        assert (pairs / "mixed" / "training" / "clean" / "f.wav").read_text() == "mixed training"
        assert (pairs / "run.json").exists() and (pairs / "files.sha256").exists()
        assert not (tmp_path / "pairs_v2_2.partial").exists()
        assert result.stdout.count("matches its recorded sha256") == 4

    def test_a_tar_streamed_in_pieces_is_checked_and_extracted(self, tmp_path: Path) -> None:
        """A download can reach the pipe in pieces, after tar has stopped reading.

        bsdtar stops at the end-of-archive marker and leaves the padding after it unread. The
        stand-in sends each tar in 1 KiB pieces, so that padding arrives after tar has exited.
        """
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path), "STUB_CHUNKED": "1"}

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 0, result.stderr
        pairs = tmp_path / "pairs_v2_2"
        assert (pairs / "mixed" / "training" / "clean" / "f.wav").read_text() == "mixed training"
        assert result.stdout.count("matches its recorded sha256") == 4

    def test_a_tar_that_does_not_match_its_hash_leaves_no_pairs(self, tmp_path: Path) -> None:
        """A changed tar stops the fetch; the pairs never take their name."""
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path)}
        hashes = Path(env["HR_TAR_HASHES"])
        hashes.write_text(re.sub(r"^[0-9a-f]{64}", "0" * 64, hashes.read_text(), count=1))

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 1
        assert "expected " + "0" * 64 in result.stderr
        assert not (tmp_path / "pairs_v2_2").exists()

    def test_a_tar_that_does_not_extract_stops_the_fetch(self, tmp_path: Path) -> None:
        """tar can fail on a stream whose hash matches, a full disk for one; the fetch stops.

        A tar cut short before it was hashed stands in for that failure: its hash matches,
        so tar is the only check that can refuse it. The cut falls inside a member's data,
        because GNU tar extracted a tar cut just after its last member's data with no error.
        """
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path)}
        first = tmp_path / "bucket" / "pairs" / "synthetic_validation.tar"
        with tarfile.open(first) as archive:
            member = archive.getmember("synthetic/validation/clean/f.wav")
        first.write_bytes(first.read_bytes()[: member.offset_data + member.size // 2])
        hashes = Path(env["HR_TAR_HASHES"])
        digest = hashlib.sha256(first.read_bytes()).hexdigest()
        hashes.write_text(re.sub(r"^[0-9a-f]{64}", digest, hashes.read_text(), count=1))

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode != 0
        assert "tar:" in result.stderr
        assert "matches its recorded sha256" not in result.stdout
        assert not (tmp_path / "pairs_v2_2").exists()

    def test_macos_metadata_in_a_tar_leaves_no_pairs(self, tmp_path: Path) -> None:
        """An AppleDouble file would make verify refuse the run; it is refused here first.

        GNU tar, on the VM, extracts it and the script's own check names it. The macOS tar
        tries to apply it as metadata and fails earlier; either way nothing takes the name.
        """
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path, extra="._f.wav")}

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 1
        assert "._f.wav" in result.stderr or "Failed to restore metadata" in result.stderr
        assert not (tmp_path / "pairs_v2_2").exists()

    def test_a_finder_file_in_a_tar_is_caught_by_the_script(self, tmp_path: Path) -> None:
        """.DS_Store extracts as a plain file with both tars, so the script's check names it."""
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path, extra=".DS_Store")}

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 1
        assert "macOS metadata file in the pairs" in result.stderr
        assert not (tmp_path / "pairs_v2_2").exists()

    def test_existing_pairs_are_not_replaced(self, tmp_path: Path) -> None:
        env = {**_stubs(tmp_path), **_pair_tars(tmp_path)}
        (tmp_path / "pairs_v2_2").mkdir()

        result = _run("fetch_pairs.sh", ["proj", "bkt"], env, tmp_path)

        assert result.returncode == 1
        assert _calls(tmp_path) == []


class TestPinsAndUnits:
    """Values the VM scripts repeat from elsewhere in the repository stay the same."""

    def test_setup_pins_the_same_uv_as_ci(self) -> None:
        """setup.sh and the CI workflow install the same uv version with the same checksum."""
        setup = (VM / "setup.sh").read_text()
        ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
        version = re.search(r'UV_VERSION="([^"]+)"', setup)
        checksum = re.search(r'UV_SHA256="([0-9a-f]{64})"', setup)
        assert version and checksum
        assert f'version: "{version.group(1)}"' in ci
        assert f'checksum: "{checksum.group(1)}"' in ci

    def test_setup_checks_the_torch_build_the_runner_requires(self) -> None:
        """setup.sh and dataset/run_parts.py name the same CUDA torch build."""
        runner = (REPO / "dataset" / "run_parts.py").read_text()
        build = re.search(r'TORCH_BUILD = "([^"]+)"', runner)
        assert build
        assert f'TORCH_BUILD="{build.group(1)}"' in (VM / "setup.sh").read_text()
        assert (
            f"torch=={build.group(1).split('+')[0]}+" in (VM / "torch_cu126_hashed.txt").read_text()
        )

    def test_the_training_unit_runs_the_runner_with_its_own_interpreter(self) -> None:
        """No uv run (it would sync the CPU torch back) and no -I (it would drop the repo)."""
        unit = (VM / "hr-train.service").read_text()
        start = re.search(r"^ExecStart=(.*)$", unit, re.MULTILINE)
        assert start
        assert start.group(1).startswith("/opt/hr/repo/.venv/bin/python -m dataset.run_parts ")
        assert "--tag ${TAG}" in start.group(1) and "--epochs ${EPOCHS}" in start.group(1)
        assert "ExecStopPost=+/opt/hr/repo/scripts/vm/after_run.sh" in unit
        assert "Restart=no" in unit

    def test_every_script_a_unit_or_script_calls_exists(self) -> None:
        """Paths named in the units and setup.sh point at files in scripts/vm/."""
        named = set()
        for path in VM.iterdir():
            if path.is_file():
                named |= set(re.findall(r"scripts/vm/([\w.-]+)", path.read_text()))
        assert named
        assert all((VM / name).is_file() for name in named), named

    @pytest.mark.parametrize(
        "script",
        ["setup.sh", "upload.sh", "after_run.sh", "watchdog.sh", "fetch_pairs.sh"],
    )
    def test_each_shell_script_parses(self, script: str) -> None:
        result = subprocess.run(["bash", "-n", str(VM / script)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
