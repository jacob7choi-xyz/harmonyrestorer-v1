"""Tests for the advisory waiver in scripts/gate_python.sh.

The gate defines the waiver and its checks in one block. These tests read that block from
the script itself and run its functions in bash, so they check what the gate runs rather
than a copy of it.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
GATE = REPO / "scripts" / "gate_python.sh"
_BLOCK = r'sed -n "/^WAIVED_PILLOW_ADVISORY=/,/^# End of advisory waivers\./p" "$1"'


def _run(call: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run one call against the gate's waiver block, evaluated by bash in cwd."""
    command = (
        f'eval "$({_BLOCK})"; '
        "declare -F assert_imagemath_unreferenced >/dev/null || exit 99; "
        f"{call}"
    )
    result = subprocess.run(
        ["bash", "-c", command, "bash", str(GATE)],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
    )
    assert result.returncode != 99, "the waiver block is missing from the gate"
    return result


def _requirements(tmp_path: Path, pillow_line: str) -> Path:
    """A frozen requirements file as the gate writes it, with the given pillow line."""
    path = tmp_path / "req.txt"
    path.write_text(f"numpy==2.3.5\n{pillow_line}torch==2.14.1\n", encoding="utf-8")
    return path


def _version_call(req: Path) -> str:
    return (
        'assert_waived_version "$WAIVED_PILLOW_ADVISORY" "$WAIVED_PILLOW_PACKAGE" '
        f'"$WAIVED_PILLOW_VERSION" "{req}"'
    )


def test_the_bound_pillow_version_passes(tmp_path: Path) -> None:
    """The waiver holds for the one version its reasoning was made about."""
    result = _run(_version_call(_requirements(tmp_path, "pillow==13.0.0\n")), tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr


def test_another_pillow_version_reopens_the_advisory(tmp_path: Path) -> None:
    """A different version is not covered, and the message names what changed."""
    result = _run(_version_call(_requirements(tmp_path, "pillow==13.0.1\n")), tmp_path)
    assert result.returncode == 1
    assert "pillow is 13.0.1" in result.stdout
    assert "waived only for 13.0.0" in result.stdout


def test_an_absent_pillow_reopens_the_advisory(tmp_path: Path) -> None:
    """A requirements file without pillow fails rather than passing vacuously."""
    result = _run(_version_call(_requirements(tmp_path, "")), tmp_path)
    assert result.returncode == 1
    assert "pillow is absent" in result.stdout


def _workspace(tmp_path: Path, tracked: str, installed: str) -> tuple[Path, Path]:
    """A git checkout with one tracked file, and a site-packages with Pillow and one more."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "module.py").write_text(tracked, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "module.py"], cwd=repo, check=True)
    site = tmp_path / "site-packages"
    (site / "PIL").mkdir(parents=True)
    (site / "PIL" / "ImageMath.py").write_text("class ImageMath: ...\n", encoding="utf-8")
    (site / "other").mkdir()
    (site / "other" / "use.py").write_text(installed, encoding="utf-8")
    return repo, site


def test_the_tripwire_passes_when_only_pillow_names_imagemath(tmp_path: Path) -> None:
    """Pillow's own module is expected; nothing else naming it leaves the waiver standing."""
    repo, site = _workspace(tmp_path, "import numpy\n", "import PIL.Image\n")
    result = _run(f'assert_imagemath_unreferenced "{site}"', repo)
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_tracked_reference_trips_the_waiver(tmp_path: Path) -> None:
    """Tracked source naming ImageMath ends the reachability basis."""
    repo, site = _workspace(tmp_path, "from PIL import ImageMath\n", "import PIL.Image\n")
    result = _run(f'assert_imagemath_unreferenced "{site}"', repo)
    assert result.returncode == 1
    assert "tracked source" in result.stdout


def test_an_installed_reference_trips_the_waiver(tmp_path: Path) -> None:
    """An installed package outside Pillow naming ImageMath ends the basis too."""
    repo, site = _workspace(tmp_path, "import numpy\n", "from PIL import ImageMath\n")
    result = _run(f'assert_imagemath_unreferenced "{site}"', repo)
    assert result.returncode == 1
    assert "installed package" in result.stdout


def test_a_missing_site_packages_fails_closed(tmp_path: Path) -> None:
    """A directory that cannot be searched is a failure, not an empty search result."""
    repo, _ = _workspace(tmp_path, "import numpy\n", "import PIL.Image\n")
    result = _run(f'assert_imagemath_unreferenced "{tmp_path / "absent"}"', repo)
    assert result.returncode == 1
    assert "does not exist and could not be searched" in result.stdout


def test_a_search_error_fails_closed(tmp_path: Path) -> None:
    """A file grep cannot read is a failed search, not a search that found nothing."""
    repo, site = _workspace(tmp_path, "import numpy\n", "import PIL.Image\n")
    unreadable = site / "other" / "locked.py"
    unreadable.write_text("import PIL.Image\n", encoding="utf-8")
    unreadable.chmod(0)
    if os.access(unreadable, os.R_OK):
        unreadable.chmod(0o600)
        pytest.skip("this user can read a mode-0 file, so no search error can be planted")
    try:
        result = _run(f'assert_imagemath_unreferenced "{site}"', repo)
    finally:
        unreadable.chmod(0o600)
    assert result.returncode == 1
    assert "could not be searched" in result.stdout
    assert "now names ImageMath" not in result.stdout


def test_a_directory_named_pil_inside_another_package_is_searched(tmp_path: Path) -> None:
    """Only Pillow's own top-level PIL is skipped, not any directory that shares its name."""
    repo, site = _workspace(tmp_path, "import numpy\n", "import PIL.Image\n")
    nested = site / "other" / "PIL"
    nested.mkdir()
    (nested / "use.py").write_text("from PIL import ImageMath\n", encoding="utf-8")
    result = _run(f'assert_imagemath_unreferenced "{site}"', repo)
    assert result.returncode == 1
    assert "installed package" in result.stdout


def test_every_given_site_packages_is_searched(tmp_path: Path) -> None:
    """A reference in the second directory, as platlib would be, trips the waiver."""
    repo, site = _workspace(tmp_path, "import numpy\n", "import PIL.Image\n")
    platlib = tmp_path / "platlib"
    (platlib / "compiled").mkdir(parents=True)
    (platlib / "compiled" / "use.py").write_text("from PIL import ImageMath\n", encoding="utf-8")
    result = _run(f'assert_imagemath_unreferenced "{site}" "{platlib}"', repo)
    assert result.returncode == 1
    assert "installed package" in result.stdout


def _code_lines() -> list[str]:
    """The gate's lines with comment lines left out, so a flag in a comment does not count."""
    lines = GATE.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if not line.lstrip().startswith("#")]


def test_the_audit_ignores_only_the_waived_advisory() -> None:
    """pip-audit is told to ignore one advisory, through the waiver's own variable.

    This reads the gate's text. That pip-audit honours the flag is shown by the gate's
    audit step passing while pip-audit reports the advisory without it.
    """
    flags = [m for line in _code_lines() for m in re.findall(r"--ignore-vuln\s+(\S+)", line)]
    assert flags == ['"$WAIVED_PILLOW_ADVISORY"']


def test_the_audit_searches_both_purelib_and_platlib() -> None:
    """The gate passes both install directories to the tripwire, read from the gate's text."""
    calls = [line.strip() for line in _code_lines() if "assert_imagemath_unreferenced " in line]
    assert calls == ['assert_imagemath_unreferenced "$purelib" "$platlib" || return 1']
