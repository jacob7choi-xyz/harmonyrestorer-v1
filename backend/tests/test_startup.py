"""Tests for what the application logs and loads at startup."""

import asyncio
import logging
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from app.config import settings
from app.main import _cleanup_loop, app
from app.services.jobs import job_manager
from fastapi.testclient import TestClient


def test_startup_logs_the_ffmpeg_version(caplog: pytest.LogCaptureFixture) -> None:
    """The ffmpeg build is logged at startup, since the image does not pin it and
    decode results differ slightly between builds."""
    with caplog.at_level(logging.INFO, logger="app.main"), TestClient(app):
        pass
    assert any("ffmpeg version" in r.getMessage() for r in caplog.records)


def test_startup_logs_an_error_when_ffmpeg_is_missing(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ffmpeg every upload fails with 500, so its absence is logged at ERROR."""
    monkeypatch.setattr("app.main.ffmpeg_version", lambda timeout_s: None)
    with caplog.at_level(logging.INFO, logger="app.main"), TestClient(app):
        pass
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("ffmpeg" in r.getMessage() for r in errors)


async def test_a_failed_cleanup_pass_is_logged_and_the_loop_goes_on(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One failed pass is logged at ERROR and the next pass still runs; cancelling stops it."""
    monkeypatch.setattr(settings, "cleanup_interval_seconds", 0)
    passes = AsyncMock(side_effect=[RuntimeError("store unreachable"), 0, asyncio.CancelledError])
    monkeypatch.setattr(job_manager, "cleanup_expired", passes)

    with caplog.at_level(logging.ERROR, logger="app.main"), pytest.raises(asyncio.CancelledError):
        await _cleanup_loop(app)

    assert passes.await_count == 3
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["Error during job cleanup"]
    assert errors[0].exc_info is not None and isinstance(errors[0].exc_info[1], RuntimeError)


def test_importing_the_app_does_not_load_the_uvr_package(tmp_path: Path) -> None:
    """With the default OpGAN engine, importing the app leaves audio-separator unloaded.

    It is needed only for UVR jobs. On two Lambda cold starts measured on 2026-11-08
    (PYTHONPROFILEIMPORTTIME), its import took about 1.2 and 1.7 s beyond torch. A fresh
    process is used because other tests may already have imported it into this one.
    """
    backend_dir = Path(__file__).resolve().parents[1]
    env = {
        **os.environ,
        "UPLOAD_DIR": str(tmp_path / "uploads"),
        "PROCESSED_DIR": str(tmp_path / "processed"),
        # Set explicitly: config.py loads backend/.env, which could select UVR
        "DENOISER_ENGINE": "opgan",
    }
    probe = "import sys, app.main; print('audio_separator' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False"
