"""Tests for the denoise API endpoints."""

import asyncio
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf
from app.config import DenoiserEngine, settings
from app.main import app
from app.services.audio_decode import decoded_size_cap
from app.services.engines import input_sample_rate, peak_output_bytes
from app.services.job_store import JobStore

from tests.conftest import _clear_job_store, _fake_decode

SMALL_WAV = b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 32

# Valid magic bytes per format for content-type validation tests
SAMPLE_BYTES: dict[str, bytes] = {
    ".wav": SMALL_WAV,
    ".mp3": b"ID3" + b"\x00" * 40,
    ".flac": b"fLaC" + b"\x00" * 40,
    ".ogg": b"OggS" + b"\x00" * 40,
    ".m4a": b"\x00" * 4 + b"ftyp" + b"\x00" * 36,
    ".aac": b"\xff\xf1" + b"\x00" * 40,
}


def _store() -> JobStore:
    """The job store the app is using."""
    store: JobStore = app.state.job_store
    return store


def _job_counts() -> dict[str, int]:
    """Jobs per status in the app's job store."""
    return asyncio.run(_store().counts())


def _add_completed_job(job_id: str, client_ip: str) -> None:
    """Put a COMPLETED job for *client_ip* in the app's job store."""

    async def add() -> None:
        store = _store()
        await store.create(job_id, client_ip, "audio")
        await store.start(job_id)
        await store.complete(job_id, 1.0, f"/api/v1/download/{job_id}")

    asyncio.run(add())


# --- Upload ---


def test_upload_returns_job_id(client, mock_denoiser) -> None:
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.status_code == 200
    data = r.json()
    assert "job_id" in data
    assert data["status"] == "completed"


def test_upload_leaves_no_temp_files(client, mock_denoiser) -> None:
    """Atomic upload write: no .tmp files survive after a successful upload.

    The upload is written via temp file + atomic rename. The background task
    (run synchronously by TestClient) then deletes the renamed file. This test
    proves no partial .tmp files are left behind at any stage.
    """
    before_tmp = set(settings.upload_dir.glob("*.tmp"))

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.status_code == 200

    new_tmp = set(settings.upload_dir.glob("*.tmp")) - before_tmp
    assert not new_tmp, f"Orphaned temp files after upload: {[f.name for f in new_tmp]}"


def test_upload_write_failure_cleans_up_temp_file(client, monkeypatch, mock_decode) -> None:
    """If writing the upload fails, no traces remain in the upload dir and 500 is returned."""
    before = set(settings.upload_dir.iterdir())

    def fail_fsync(fd: int) -> None:
        raise OSError("simulated write failure")

    monkeypatch.setattr("app.routes.denoise.os.fsync", fail_fsync)

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )

    after = set(settings.upload_dir.iterdir())

    assert r.status_code == 500
    assert "Failed to save file" in r.json()["detail"]
    assert after == before, f"Upload dir changed after write failure: {after - before}"


def test_upload_rejects_unsupported_format(client) -> None:
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400
    assert "Unsupported format" in r.json()["detail"]


def test_upload_rejects_oversized_file(client) -> None:
    """Oversized uploads return 413 and do not create a job or temp file."""
    with patch.object(settings, "max_upload_bytes", 10):
        r = client.post(
            "/api/v1/denoise",
            files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
        )
    assert r.status_code == 413
    assert _job_counts() == {}


def test_upload_accepts_file_at_size_limit(client, mock_denoiser, monkeypatch) -> None:
    """A file exactly at max_upload_bytes is accepted."""
    monkeypatch.setattr(settings, "max_upload_bytes", len(SMALL_WAV))
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.status_code == 200
    assert sum(_job_counts().values()) == 1


def test_upload_rejects_file_one_byte_over_limit(client, monkeypatch) -> None:
    """A file one byte over max_upload_bytes is rejected with 413 and no job is created."""
    monkeypatch.setattr(settings, "max_upload_bytes", len(SMALL_WAV) - 1)
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.status_code == 413
    assert _job_counts() == {}


def test_upload_rejects_missing_file(client) -> None:
    r = client.post("/api/v1/denoise")
    assert r.status_code == 422  # FastAPI validation error


@pytest.mark.parametrize("ext", [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"])
def test_upload_accepts_all_supported_formats(client, mock_denoiser, ext) -> None:
    """Every format listed in settings.supported_formats should be accepted."""
    content = SAMPLE_BYTES[ext]
    r = client.post(
        "/api/v1/denoise",
        files={"file": (f"audio{ext}", content, "audio/octet-stream")},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "completed"


def test_upload_returns_failed_status_when_processing_fails(
    client, mock_decode, monkeypatch
) -> None:
    """A processing failure is a 200 with status failed, and the input is cleaned up.

    The transitional contract keeps failure reporting on the job API rather
    than converting inference errors into HTTP 5xx.
    """
    from app.services.jobs import job_manager

    failing = Mock()
    failing.denoise.side_effect = RuntimeError("model exploded")
    monkeypatch.setattr(job_manager, "_denoiser", failing)

    before_files = set(settings.upload_dir.iterdir())
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )

    assert r.status_code == 200
    assert r.json()["status"] == "failed"
    # The input file must not linger after a failed job
    assert set(settings.upload_dir.iterdir()) == before_files


def test_download_immediately_after_upload(client, mock_denoiser) -> None:
    """Processing completes within the upload request, so download works with no polling."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.json()["status"] == "completed"

    d = client.get(f"/api/v1/download/{r.json()['job_id']}")
    assert d.status_code == 200


def test_download_filename_uses_original_name(client, mock_denoiser) -> None:
    """The download is named after the uploaded file with a _restored suffix."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("My Lonely Heart.wav", SMALL_WAV, "audio/wav")},
    )
    d = client.get(f"/api/v1/download/{r.json()['job_id']}")

    assert d.status_code == 200
    # Starlette emits an RFC 5987 encoded filename; decode before comparing
    from urllib.parse import unquote

    assert "My Lonely Heart_restored.wav" in unquote(d.headers["content-disposition"])


def test_download_filename_sanitizes_hostile_names(client, mock_denoiser) -> None:
    """Path tricks and unsafe characters never reach the download header."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("../../etc/pass#wd$!.wav", SMALL_WAV, "audio/wav")},
    )
    d = client.get(f"/api/v1/download/{r.json()['job_id']}")

    assert d.status_code == 200
    disposition = d.headers["content-disposition"]
    assert "passwd_restored.wav" in disposition
    assert "/" not in disposition.split("filename")[1]
    assert ".." not in disposition


def test_download_filename_falls_back_when_nothing_safe_remains(client, mock_denoiser) -> None:
    """A name with no safe characters gets the generic audio stem."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("....wav", SMALL_WAV, "audio/wav")},
    )
    d = client.get(f"/api/v1/download/{r.json()['job_id']}")

    assert d.status_code == 200
    assert "audio_restored.wav" in d.headers["content-disposition"]


def test_upload_rejected_when_artifact_budget_exhausted(client, mock_decode, monkeypatch) -> None:
    """A full byte budget rejects the upload with 503 and leaves nothing:
    no job, no files, and the inference slot is restored."""
    from app.routes import denoise as denoise_module
    from app.services.artifacts import ArtifactBudget

    tiny = ArtifactBudget(limit_bytes=1, directories=[])
    monkeypatch.setattr(denoise_module, "artifact_budget", tiny)

    files_before = set(settings.upload_dir.iterdir())
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )

    assert r.status_code == 503
    assert "storage" in r.json()["detail"].lower()
    assert r.headers.get("retry-after") == "60"
    assert _job_counts() == {}
    assert set(settings.upload_dir.iterdir()) == files_before
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


@pytest.mark.parametrize("engine", list(DenoiserEngine))
def test_upload_reserves_the_configured_engine_peak(
    client, mock_denoiser, monkeypatch, engine: DenoiserEngine
) -> None:
    """The upload reserves its input bytes plus the configured engine's peak
    output bytes at the maximum accepted duration."""
    from app.routes import denoise as denoise_module
    from app.services.artifacts import ArtifactBudget

    budget = ArtifactBudget(limit_bytes=10**12, directories=[])
    reserve = budget.try_reserve
    requested: list[int] = []

    def recording_reserve(amount: int) -> bool:
        requested.append(amount)
        return reserve(amount)

    monkeypatch.setattr(budget, "try_reserve", recording_reserve)
    monkeypatch.setattr(denoise_module, "artifact_budget", budget)
    monkeypatch.setattr(settings, "denoiser_engine", engine)

    r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

    assert r.status_code == 200
    max_s = settings.max_audio_duration_seconds
    expected = decoded_size_cap(input_sample_rate(engine), max_s) + peak_output_bytes(engine, max_s)
    assert requested == [len(SMALL_WAV) + expected]


def test_lifecycle_start_failure_rolls_back_the_job_transaction(
    client, mock_decode, monkeypatch
) -> None:
    """A create_task failure at the ownership-transfer boundary leaves nothing.

    The client never received the job_id, so this is a failed transaction,
    not a failed job: no record, no input file, and the admission slot is
    restored for the next upload.
    """
    import asyncio as asyncio_module

    from app.routes import denoise as denoise_module

    real_create_task = asyncio_module.create_task

    def selective_boom(coro, **kwargs):  # type: ignore[no-untyped-def]
        if getattr(coro, "__name__", "") == "_run_inference":
            coro.close()
            raise RuntimeError("loop unavailable")
        return real_create_task(coro, **kwargs)

    monkeypatch.setattr(denoise_module.asyncio, "create_task", selective_boom)

    files_before = set(settings.upload_dir.iterdir())
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )

    assert r.status_code == 500
    assert _job_counts() == {}
    assert set(settings.upload_dir.iterdir()) == files_before
    # Admission capacity restored
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_download_rejects_unknown_format(client, mock_denoiser) -> None:
    """Formats outside the allowlist are rejected before any file access."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    d = client.get(f"/api/v1/download/{r.json()['job_id']}?format=exe")

    assert d.status_code == 400
    assert "Unsupported format" in d.json()["detail"]


def _completed_job(client) -> str:
    """Upload a file that the stand-in engine restores, and return its job ID."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("Old Song.wav", SMALL_WAV, "audio/wav")},
    )
    assert r.json()["status"] == "completed"
    return r.json()["job_id"]


def test_download_of_the_original_serves_the_jobs_original(client, mock_denoiser) -> None:
    """track=original serves the original the engine kept, named for the upload."""
    from urllib.parse import unquote

    from app.routes import denoise as denoise_module

    job_id = _completed_job(client)
    d = client.get(f"/api/v1/download/{job_id}?track=original")

    assert d.status_code == 200
    assert d.content == b"RIFF" + b"\x01" * 100
    assert d.headers["content-type"] == "audio/wav"
    assert "Old Song_original.wav" in unquote(d.headers["content-disposition"])
    assert job_id not in denoise_module.job_manager._downloading


def test_download_of_the_restored_track_is_the_default(client, mock_denoiser) -> None:
    """track=restored serves the same file as a download without a track."""
    job_id = _completed_job(client)

    named = client.get(f"/api/v1/download/{job_id}?track=restored")
    default = client.get(f"/api/v1/download/{job_id}")

    assert named.status_code == 200
    assert named.content == default.content == b"RIFF" + b"\x00" * 100


@pytest.mark.parametrize("track", ["dry", "ORIGINAL ", "", "original;rm", "../original"])
def test_download_of_an_unknown_track_is_refused(client, mock_denoiser, track: str) -> None:
    """Only the two named tracks are served; anything else is a 400 before any file access."""
    job_id = _completed_job(client)
    d = client.get(f"/api/v1/download/{job_id}", params={"track": track})

    assert d.status_code == 400
    assert "Unsupported track" in d.json()["detail"]


def test_download_of_the_original_in_another_format_is_refused(client, mock_denoiser) -> None:
    """The original is kept as WAV only, so no conversion of it is started."""
    job_id = _completed_job(client)
    d = client.get(f"/api/v1/download/{job_id}?track=original&format=mp3")

    assert d.status_code == 400
    assert "WAV" in d.json()["detail"]


def test_download_of_a_missing_original_is_a_404(client, mock_denoiser) -> None:
    """A job whose original is gone answers 404, not 500, and releases its hold."""
    from app.routes import denoise as denoise_module

    job_id = _completed_job(client)
    client.app.state.file_store.original_path(job_id).unlink()

    d = client.get(f"/api/v1/download/{job_id}?track=original")

    assert d.status_code == 404
    assert job_id not in denoise_module.job_manager._downloading


def test_download_converts_to_requested_format(client, mock_denoiser, monkeypatch) -> None:
    """A non-wav format is served with matching name and media type."""
    from app.routes import denoise as denoise_module

    def fake_transcode(wav_path, fmt):  # type: ignore[no-untyped-def]
        converted = wav_path.with_suffix(f".{fmt}")
        converted.write_bytes(b"encoded")
        return converted

    monkeypatch.setattr(denoise_module, "transcode_output", fake_transcode)

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("song.wav", SMALL_WAV, "audio/wav")},
    )
    d = client.get(f"/api/v1/download/{r.json()['job_id']}?format=mp3")

    assert d.status_code == 200
    assert d.headers["content-type"].startswith("audio/mpeg")
    assert "song_restored.mp3" in d.headers["content-disposition"]


def test_download_conversion_busy_returns_503_with_retry_after(
    client, mock_denoiser, monkeypatch
) -> None:
    """A busy conversion slot maps to 503 with Retry-After, guard released."""
    from app.routes import denoise as denoise_module
    from app.services.jobs import job_manager
    from app.services.transcode import TranscodeBusyError

    def busy_transcode(wav_path, fmt):  # type: ignore[no-untyped-def]
        if fmt == "wav":
            return wav_path
        raise TranscodeBusyError("Another conversion is in progress")

    monkeypatch.setattr(denoise_module, "transcode_output", busy_transcode)

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("song.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]
    d = client.get(f"/api/v1/download/{job_id}?format=mp3")

    assert d.status_code == 503
    assert d.headers.get("retry-after") == "15"
    assert job_id not in job_manager._downloading
    assert client.get(f"/api/v1/download/{job_id}").status_code == 200


def test_download_holds_the_guard_while_converting(client, mock_denoiser, monkeypatch) -> None:
    """A download holds the cleanup guard while its format conversion runs, then releases it."""
    from app.routes import denoise as denoise_module
    from app.services.jobs import job_manager

    held_during_conversion: list[bool] = []

    def recording_transcode(wav_path, fmt):  # type: ignore[no-untyped-def]
        held_during_conversion.append(wav_path.name.split("_")[0] in job_manager._downloading)
        return wav_path

    monkeypatch.setattr(denoise_module, "transcode_output", recording_transcode)
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("song.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]

    d = client.get(f"/api/v1/download/{job_id}")

    assert d.status_code == 200
    assert held_during_conversion == [True]
    assert job_id not in job_manager._downloading


def test_download_conversion_failure_returns_500_and_releases_guard(
    client, mock_denoiser, monkeypatch
) -> None:
    """A failed conversion reports 500 and does not leave the job download-locked."""
    from app.routes import denoise as denoise_module
    from app.services.jobs import job_manager
    from app.services.transcode import TranscodeError

    def failing_transcode(wav_path, fmt):  # type: ignore[no-untyped-def]
        if fmt == "wav":
            return wav_path
        raise TranscodeError("encoder unavailable")

    monkeypatch.setattr(denoise_module, "transcode_output", failing_transcode)

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("song.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]
    d = client.get(f"/api/v1/download/{job_id}?format=ogg")

    assert d.status_code == 500
    assert d.json()["detail"] == "Format conversion failed"
    # Guard released: a wav download still succeeds afterwards
    assert job_id not in job_manager._downloading
    assert client.get(f"/api/v1/download/{job_id}").status_code == 200


def test_status_response_does_not_leak_download_stem(client, mock_denoiser) -> None:
    """download_stem is internal-only, like client_ip."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("secret project name.wav", SMALL_WAV, "audio/wav")},
    )
    s = client.get(f"/api/v1/status/{r.json()['job_id']}")

    assert s.status_code == 200
    assert "download_stem" not in s.json()


def test_upload_rejected_when_inference_busy(client, mock_denoiser) -> None:
    """Busy admission is an immediate 503 with no job record and no new files."""
    from app.routes import denoise as denoise_module

    assert denoise_module.admission.try_acquire()
    try:
        files_before = set(settings.upload_dir.iterdir())

        r = client.post(
            "/api/v1/denoise",
            files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
        )

        assert r.status_code == 503
        assert r.headers.get("retry-after") == "30"
        assert _job_counts() == {}
        assert set(settings.upload_dir.iterdir()) == files_before
    finally:
        denoise_module.admission.release()


def test_upload_processes_exactly_once(client, mock_denoiser, monkeypatch) -> None:
    """The synchronous path runs processing once, with no scheduled background task."""
    from app.services.jobs import job_manager

    calls: list[str] = []
    original_run_denoiser = job_manager.run_denoiser

    def counting_run_denoiser(job_id, input_path, files) -> float:
        calls.append(job_id)
        return original_run_denoiser(job_id, input_path, files)

    monkeypatch.setattr(job_manager, "run_denoiser", counting_run_denoiser)

    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )

    assert r.status_code == 200
    assert calls == [r.json()["job_id"]]


# --- Status ---


def test_status_after_processing(client, mock_denoiser) -> None:
    """Processing completes within the upload request, so status is terminal immediately."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]

    r = client.get(f"/api/v1/status/{job_id}")
    assert r.status_code == 200
    assert r.json()["status"] == "completed"
    assert r.json()["progress"] == 100
    assert r.json()["download_url"] == f"/api/v1/download/{job_id}"


def test_status_invalid_uuid(client) -> None:
    r = client.get("/api/v1/status/not-a-uuid")
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid job ID"


@pytest.mark.parametrize("route", ["status", "download"])
@pytest.mark.parametrize(
    "job_id",
    [
        "{00000000-0000-0000-0000-000000000000}",
        "urn:uuid:00000000-0000-0000-0000-000000000000",
        "0000000A-0000-0000-0000-000000000000",
        "00000000000000000000000000000000",
    ],
)
def test_non_canonical_job_ids_are_refused(client, route: str, job_id: str) -> None:
    """Only the form the server generates is a job ID, as on the upload routes."""
    r = client.get(f"/api/v1/{route}/{job_id}")
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid job ID"


def test_status_nonexistent_job(client) -> None:
    r = client.get("/api/v1/status/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


# --- Download ---


def test_download_completed_job(client, mock_denoiser) -> None:
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]

    r = client.get(f"/api/v1/download/{job_id}")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"


def test_download_not_completed(client) -> None:
    """A job that is still PROCESSING cannot be downloaded."""
    job_id = "00000000-0000-0000-0000-000000000001"

    async def add_processing_job() -> None:
        await _store().create(job_id, "", "audio")
        await _store().start(job_id)

    asyncio.run(add_processing_job())

    r = client.get(f"/api/v1/download/{job_id}")
    assert r.status_code == 400


def test_download_invalid_uuid(client) -> None:
    r = client.get("/api/v1/download/not-a-valid-uuid")
    assert r.status_code == 400


# --- Duration validation ---


def test_a_client_at_its_job_cap_is_refused_before_the_upload_is_decoded(
    client, mock_decode, monkeypatch
) -> None:
    """A client at its per-IP cap gets 429 without paying for a decode, and nothing is left.

    Uses max_jobs_per_ip=1 with one existing COMPLETED job from the same client.
    """
    from app.routes import denoise as denoise_module

    monkeypatch.setattr(settings, "max_jobs_per_ip", 1)
    _clear_job_store(app)
    # "testclient" is the peer host Starlette's TestClient reports via request.client.host
    _add_completed_job("existing", "testclient")
    upload_files_before = set(settings.upload_dir.iterdir())

    r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

    assert r.status_code == 429
    assert "Too many active jobs" in r.json()["detail"]
    mock_decode.assert_not_called()
    assert _job_counts() == {"completed": 1}
    assert set(settings.upload_dir.iterdir()) == upload_files_before
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_a_full_server_refuses_an_upload_before_decoding_it(
    client, mock_decode, monkeypatch
) -> None:
    """At the global cap an upload gets 503 without paying for a decode, and nothing is left."""
    from app.routes import denoise as denoise_module

    monkeypatch.setattr(settings, "max_total_jobs", 1)
    monkeypatch.setattr(settings, "max_jobs_per_ip", 1)
    _clear_job_store(app)
    _add_completed_job("existing", "other-client")
    upload_files_before = set(settings.upload_dir.iterdir())

    r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

    assert r.status_code == 503
    assert "Server is busy" in r.json()["detail"]
    mock_decode.assert_not_called()
    assert _job_counts() == {"completed": 1}
    assert set(settings.upload_dir.iterdir()) == upload_files_before
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def _decode_while_another_job_takes_the_last_place(client_ip: str):  # type: ignore[no-untyped-def]
    """A decode stand-in that, while it runs, lets a competing job take the last place."""

    def decode(source, destination, **kwargs):  # type: ignore[no-untyped-def]
        duration = _fake_decode(source, destination, **kwargs)
        _add_completed_job("competitor", client_ip)
        return duration

    return decode


def test_per_ip_cap_reached_during_the_decode_returns_429_and_leaves_nothing(
    client, mock_decode, monkeypatch
) -> None:
    """The cap is checked again when the job is recorded, after the decode.

    The early check passes, a competing job from the same client takes its last place
    while the upload decodes, and the job record is refused: 429, no new job, the
    decoded input removed, and the admission slot and byte reservation released.
    """
    from app.routes import denoise as denoise_module

    monkeypatch.setattr(settings, "max_jobs_per_ip", 1)
    _clear_job_store(app)
    mock_decode.side_effect = _decode_while_another_job_takes_the_last_place("testclient")
    budget = denoise_module.artifact_budget
    reserved_before = budget._reserved
    upload_files_before = set(settings.upload_dir.iterdir())

    r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

    assert r.status_code == 429
    assert "Too many active jobs" in r.json()["detail"]
    mock_decode.assert_called_once()
    assert _job_counts() == {"completed": 1}
    assert set(settings.upload_dir.iterdir()) == upload_files_before
    assert budget._reserved == reserved_before
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_global_cap_reached_during_the_decode_returns_503_and_leaves_nothing(
    client, mock_decode, monkeypatch
) -> None:
    """As for the per-IP cap, with a competing job from another client filling the server."""
    from app.routes import denoise as denoise_module

    monkeypatch.setattr(settings, "max_total_jobs", 1)
    monkeypatch.setattr(settings, "max_jobs_per_ip", 1)
    _clear_job_store(app)
    mock_decode.side_effect = _decode_while_another_job_takes_the_last_place("other-client")
    budget = denoise_module.artifact_budget
    reserved_before = budget._reserved
    upload_files_before = set(settings.upload_dir.iterdir())

    r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

    assert r.status_code == 503
    assert "Server is busy" in r.json()["detail"]
    mock_decode.assert_called_once()
    assert _job_counts() == {"completed": 1}
    assert set(settings.upload_dir.iterdir()) == upload_files_before
    assert budget._reserved == reserved_before
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_download_after_job_cleanup(client, mock_denoiser) -> None:
    """Download should return 404 after the job has been cleaned up."""
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]

    # Simulate cleanup removing the job
    asyncio.run(_store().delete(job_id))

    r = client.get(f"/api/v1/download/{job_id}")
    assert r.status_code == 404


def test_expired_job_returns_404_before_cleanup_deletes_it(client, mock_denoiser) -> None:
    """From its TTL onwards a job reads as absent on status and download (ADR 010),
    while its record is still stored for cleanup to delete."""
    from app.services.job_store import InMemoryJobStore

    from tests.job_store_contract import FakeWallClock

    clock = FakeWallClock()
    app.state.job_store = InMemoryJobStore(
        settings.max_total_jobs,
        settings.max_jobs_per_ip,
        settings.job_ttl_seconds,
        clock=clock,
    )
    r = client.post(
        "/api/v1/denoise",
        files={"file": ("test.wav", SMALL_WAV, "audio/wav")},
    )
    job_id = r.json()["job_id"]
    assert client.get(f"/api/v1/status/{job_id}").status_code == 200

    clock.advance(settings.job_ttl_seconds + 1)

    assert client.get(f"/api/v1/status/{job_id}").status_code == 404
    assert client.get(f"/api/v1/download/{job_id}").status_code == 404
    assert asyncio.run(_store().expired_ids()) == [job_id]


def _ffmpeg(*args: str) -> None:
    """Build a real test input with ffmpeg, which CI installs."""
    import subprocess

    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *args], check=True)


def _tone_wav(path, seconds: float) -> None:
    import numpy as np

    t = np.arange(round(seconds * 16_000)) / 16_000
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), 16_000)


@pytest.fixture()
def stub_denoiser():
    """A denoiser stand-in that records its input and writes a small WAV, so the upload
    path runs with real decoding but without a model."""
    from unittest.mock import MagicMock

    from app.services.jobs import job_manager

    denoiser = MagicMock()
    denoiser.inputs = []

    def fake_denoise(input_path):
        info = sf.info(str(input_path))
        denoiser.inputs.append((input_path.suffix, info.samplerate, info.channels, info.duration))
        output = settings.processed_dir / f"{input_path.stem}_out.wav"
        _tone_wav(output, 0.1)
        return output

    denoiser.denoise.side_effect = fake_denoise
    job_manager._denoiser = denoiser
    yield denoiser
    job_manager._denoiser = None


class TestUploadDecoding:
    """Uploads are decoded once and measured by their decoded length."""

    def test_vbr_mp3_longer_than_the_cap_is_rejected_by_its_decoded_length(
        self, client, stub_denoiser, monkeypatch, tmp_path
    ) -> None:
        """A VBR MP3 without a Xing header reads as shorter than it is through
        soundfile. Measured by its decoded length, a 30 s file does not pass a 25 s
        cap, and the rejected upload leaves no job and no file."""
        wav = tmp_path / "tone.wav"
        _tone_wav(wav, 30.0)
        mp3 = tmp_path / "vbr.mp3"
        _ffmpeg("-i", str(wav), "-c:a", "libmp3lame", "-q:a", "2", "-write_xing", "0", str(mp3))
        assert sf.info(str(mp3)).duration < 25.0  # what the metadata-based check read
        monkeypatch.setattr(settings, "max_audio_duration_seconds", 25)
        uploads_before = set(settings.upload_dir.iterdir())

        r = client.post(
            "/api/v1/denoise", files={"file": ("vbr.mp3", mp3.read_bytes(), "audio/mpeg")}
        )

        assert r.status_code == 400
        assert "too long" in r.json()["detail"].lower()
        assert _job_counts() == {}
        assert set(settings.upload_dir.iterdir()) == uploads_before
        stub_denoiser.denoise.assert_not_called()

    @pytest.mark.parametrize(
        ("extension", "codec_args"),
        [
            (".wav", ["-c:a", "pcm_s16le"]),
            (".flac", ["-c:a", "flac"]),
            (".ogg", None),  # written with soundfile; not every ffmpeg build has libvorbis
            (".mp3", ["-c:a", "libmp3lame"]),
            (".m4a", ["-c:a", "aac", "-f", "mp4"]),
            (".aac", ["-c:a", "aac", "-f", "adts"]),
        ],
    )
    def test_each_format_reaches_the_engine_as_a_wav_at_its_rate(
        self, client, stub_denoiser, tmp_path, extension: str, codec_args: list[str] | None
    ) -> None:
        """Every accepted format is decoded, and the engine reads a WAV at its own rate.
        M4A and AAC failed with the default engine before, because OpGAN read the
        upload with soundfile."""
        wav = tmp_path / "tone.wav"
        _tone_wav(wav, 1.0)
        src = tmp_path / f"in{extension}"
        if codec_args is None:
            audio, _ = sf.read(str(wav), dtype="float32")
            sf.write(
                str(src), np.stack([audio, audio], axis=1), 16_000, format="OGG", subtype="VORBIS"
            )
        else:
            _ffmpeg("-i", str(wav), "-ar", "44100", "-ac", "2", *codec_args, str(src))

        r = client.post("/api/v1/denoise", files={"file": (src.name, src.read_bytes(), "audio/x")})

        assert r.status_code == 200, r.text
        assert r.json()["status"] == "completed"
        suffix, rate, channels, duration = stub_denoiser.inputs[0]
        assert suffix == ".wav"
        assert rate == input_sample_rate(settings.denoiser_engine)
        assert channels == 2
        assert duration == pytest.approx(1.0, abs=0.15)

    def _assert_nothing_left(self, uploads_before: set) -> None:
        """No job, no upload file, and the admission slot and reservation released."""
        from app.routes import denoise as denoise_module

        assert _job_counts() == {}
        assert set(settings.upload_dir.iterdir()) == uploads_before
        assert denoise_module.artifact_budget._reserved == 0
        assert denoise_module.admission.try_acquire() is True
        denoise_module.admission.release()

    def test_wav_over_the_cap_is_rejected_and_leaves_nothing(
        self, client, stub_denoiser, monkeypatch, tmp_path
    ) -> None:
        """A real WAV longer than the cap is rejected with 400."""
        wav = tmp_path / "long.wav"
        _tone_wav(wav, 3.0)
        monkeypatch.setattr(settings, "max_audio_duration_seconds", 2)
        before = set(settings.upload_dir.iterdir())

        r = client.post(
            "/api/v1/denoise", files={"file": ("long.wav", wav.read_bytes(), "audio/wav")}
        )

        assert r.status_code == 400
        assert "too long" in r.json()["detail"].lower()
        self._assert_nothing_left(before)
        stub_denoiser.denoise.assert_not_called()

    def test_undecodable_upload_is_rejected_and_leaves_nothing(self, client, stub_denoiser) -> None:
        """Bytes with the right magic but no audio are rejected with 400."""
        before = set(settings.upload_dir.iterdir())

        r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

        assert r.status_code == 400
        assert "decode" in r.json()["detail"].lower()
        self._assert_nothing_left(before)
        stub_denoiser.denoise.assert_not_called()

    def test_unavailable_decoder_is_a_server_error_and_leaves_nothing(
        self, client, stub_denoiser, monkeypatch, caplog
    ) -> None:
        """A missing ffmpeg or a timeout is the server's failure: 500, logged at ERROR,
        not a 400 telling the user to re-export the file."""
        import logging

        from app.services.audio_decode import DecoderUnavailableError

        def unavailable(*args, **kwargs):
            raise DecoderUnavailableError("ffmpeg is not installed")

        monkeypatch.setattr("app.routes.denoise.decode_to_wav", unavailable)
        before = set(settings.upload_dir.iterdir())

        with caplog.at_level(logging.ERROR, logger="app.routes.denoise"):
            r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

        assert r.status_code == 500
        assert any(rec.levelno == logging.ERROR for rec in caplog.records)
        self._assert_nothing_left(before)

    def test_unexpected_decode_error_is_a_server_error_and_leaves_nothing(
        self, client, stub_denoiser, monkeypatch
    ) -> None:
        """An unexpected exception while decoding returns 500 and creates no job."""

        def broken(*args, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr("app.routes.denoise.decode_to_wav", broken)
        before = set(settings.upload_dir.iterdir())

        r = client.post("/api/v1/denoise", files={"file": ("test.wav", SMALL_WAV, "audio/wav")})

        assert r.status_code == 500
        self._assert_nothing_left(before)


async def test_cancelled_request_waits_for_the_decode_and_removes_its_output(
    monkeypatch, tmp_path
) -> None:
    """If the request is cancelled while ffmpeg runs, _decode_upload does not return
    until the decode stops, and removes what it wrote, so the caller does not release
    the admission slot or the reservation while the decode still uses them."""
    import asyncio
    import threading

    from app.routes import denoise as denoise_module

    release = threading.Event()
    started = threading.Event()

    def slow_decode(source, destination, **kwargs):
        started.set()
        release.wait(timeout=10)
        _tone_wav(destination, 0.1)
        return 0.1

    monkeypatch.setattr(denoise_module, "decode_to_wav", slow_decode)
    destination = tmp_path / "out.wav"
    task = asyncio.ensure_future(
        denoise_module._decode_upload(tmp_path / "in.wav", destination, "wav", 16_000)
    )
    while not started.is_set():
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()  # still waiting for ffmpeg

    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not destination.exists()
