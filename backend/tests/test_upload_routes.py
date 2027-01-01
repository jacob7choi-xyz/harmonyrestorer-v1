"""Tests for the upload grant routes (docs/adr/011-upload-grants.md)."""

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.config import settings
from app.main import app
from app.services.upload_grants import (
    StoredUpload,
    UploadGrant,
    UploadStoreError,
    UploadTooLargeError,
)

from tests.conftest import _clear_job_store
from tests.test_denoise import SMALL_WAV, _add_completed_job, _job_counts

GRANT_PATH = "/api/v1/uploads"


class FakeUploadGrants:
    """In-memory UploadGrants: objects keyed by upload ID, with recorded calls."""

    def __init__(self) -> None:
        self.objects: dict[str, tuple[bytes, str | None, datetime]] = {}
        self.issued: list[tuple[str, str, int]] = []
        self.deleted: list[str] = []
        self.declared_size: dict[str, int] = {}

    def put(
        self, upload_id: str, data: bytes, extension: str | None = ".wav", age_s: int = 0
    ) -> None:
        modified = datetime.now(UTC) - timedelta(seconds=age_s)
        self.objects[upload_id] = (data, extension, modified)

    def issue(self, upload_id: str, extension: str, max_bytes: int) -> UploadGrant:
        self.issued.append((upload_id, extension, max_bytes))
        return UploadGrant("https://bucket.example/", {"key": f"uploads/{upload_id}"}, 300)

    def inspect(self, upload_id: str) -> StoredUpload | None:
        if upload_id not in self.objects:
            return None
        data, extension, modified = self.objects[upload_id]
        size = self.declared_size.get(upload_id, len(data))
        return StoredUpload(size=size, extension=extension, last_modified=modified)

    def read_header(self, upload_id: str, count: int) -> bytes:
        return self.objects[upload_id][0][:count]

    def fetch(self, upload_id: str, destination: Path, max_bytes: int) -> None:
        data = self.objects[upload_id][0]
        if len(data) > max_bytes:
            raise UploadTooLargeError(upload_id)
        destination.write_bytes(data)

    def delete(self, upload_id: str) -> None:
        self.deleted.append(upload_id)
        self.objects.pop(upload_id, None)


@pytest.fixture()
def grants(client, monkeypatch) -> FakeUploadGrants:  # type: ignore[no-untyped-def]
    fake = FakeUploadGrants()
    monkeypatch.setattr(app.state, "upload_grants", fake)
    return fake


def _start(client, upload_id: str):  # type: ignore[no-untyped-def]
    return client.post(f"{GRANT_PATH}/{upload_id}/denoise")


# --- Grants off ---


def test_both_routes_are_absent_when_grants_are_off(client) -> None:  # type: ignore[no-untyped-def]
    assert app.state.upload_grants is None
    assert client.post(GRANT_PATH, json={"filename": "a.wav"}).status_code == 404
    assert _start(client, str(uuid.uuid4())).status_code == 404


# --- Grant route ---


def test_grant_for_a_supported_file(client, grants: FakeUploadGrants) -> None:  # type: ignore[no-untyped-def]
    r = client.post(GRANT_PATH, json={"filename": "Primrose.MP3"})
    assert r.status_code == 200
    body = r.json()
    assert str(uuid.UUID(body["upload_id"])) == body["upload_id"]
    assert body["url"] == "https://bucket.example/"
    assert body["fields"] == {"key": f"uploads/{body['upload_id']}"}
    assert (body["expires_in"], body["max_bytes"]) == (300, settings.max_upload_bytes)
    assert grants.issued == [(body["upload_id"], ".mp3", settings.max_upload_bytes)]


def test_grant_refuses_an_unsupported_extension(client, grants: FakeUploadGrants) -> None:  # type: ignore[no-untyped-def]
    r = client.post(GRANT_PATH, json={"filename": "notes.txt"})
    assert r.status_code == 400
    assert r.json()["detail"] == "Unsupported format: .txt"
    assert grants.issued == []


def test_grant_route_is_rate_limited(client, grants: FakeUploadGrants, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.services.rate_limit import InMemoryRateLimiter

    monkeypatch.setattr(app.state, "grant_rate_limiter", InMemoryRateLimiter(2, 60))
    codes = [client.post(GRANT_PATH, json={"filename": "a.wav"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# --- Start route: refusals before admission ---


def test_start_refuses_a_non_canonical_id(client, grants: FakeUploadGrants) -> None:  # type: ignore[no-untyped-def]
    r = _start(client, str(uuid.uuid4()).upper())
    assert r.status_code == 400
    assert r.json()["detail"] == "Invalid upload ID"


def test_start_of_a_missing_upload_is_404(client, grants: FakeUploadGrants) -> None:  # type: ignore[no-untyped-def]
    r = _start(client, str(uuid.uuid4()))
    assert r.status_code == 404
    assert _job_counts() == {}


@pytest.mark.parametrize(
    ("setup", "status", "detail"),
    [
        (
            "too_large",
            413,
            f"File too large (max {settings.max_upload_bytes / (1024 * 1024):.0f} MB)",
        ),
        ("no_extension", 400, "Unsupported format"),
        ("bad_extension", 400, "Unsupported format"),
        ("expired", 410, "Upload expired. Upload the file again."),
        ("wrong_magic", 400, "File content does not match .wav format"),
    ],
)
def test_start_refusals_delete_the_object(  # type: ignore[no-untyped-def]
    client, grants: FakeUploadGrants, setup: str, status: int, detail: str
) -> None:
    upload_id = str(uuid.uuid4())
    data, extension, age = SMALL_WAV, ".wav", 0
    if setup == "too_large":
        grants.declared_size[upload_id] = settings.max_upload_bytes + 1
    elif setup == "no_extension":
        extension = None
    elif setup == "bad_extension":
        extension = ".exe"
    elif setup == "expired":
        age = settings.upload_start_seconds + 1
    elif setup == "wrong_magic":
        data = b"NOTAWAV" + b"\x00" * 64
    grants.put(upload_id, data, extension, age)

    r = _start(client, upload_id)

    assert r.status_code == status
    assert r.json()["detail"].startswith(detail)
    assert grants.deleted == [upload_id]
    assert _job_counts() == {}


# --- Start route: admission, budget and success ---


def test_busy_admission_keeps_the_object_for_a_retry(
    client, grants: FakeUploadGrants, mock_denoiser
) -> None:  # type: ignore[no-untyped-def]
    from app.routes import denoise as denoise_module

    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)
    assert denoise_module.admission.try_acquire()
    try:
        busy = _start(client, upload_id)
    finally:
        denoise_module.admission.release()
    assert busy.status_code == 503
    assert busy.headers.get("retry-after") == "30"
    assert grants.deleted == []

    retried = _start(client, upload_id)
    assert retried.status_code == 200
    assert retried.json()["status"] == "completed"


@pytest.mark.parametrize(
    ("max_total_jobs", "existing_client", "status", "detail"),
    [
        (10, "testclient", 429, "Too many active jobs"),
        (1, "other-client", 503, "Server is busy"),
    ],
    ids=["client_at_its_cap", "server_full"],
)
def test_a_job_cap_refusal_keeps_the_object_for_a_retry(  # type: ignore[no-untyped-def]
    client,
    grants: FakeUploadGrants,
    mock_decode,
    monkeypatch,
    max_total_jobs,
    existing_client,
    status,
    detail,
) -> None:
    """The caps are checked before the object is fetched, so a refusal leaves it in place."""
    monkeypatch.setattr(settings, "max_total_jobs", max_total_jobs)
    monkeypatch.setattr(settings, "max_jobs_per_ip", 1)
    _clear_job_store(app)
    _add_completed_job("existing", existing_client)
    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)

    r = _start(client, upload_id)

    assert r.status_code == status
    assert detail in r.json()["detail"]
    assert grants.deleted == []
    assert upload_id in grants.objects
    mock_decode.assert_not_called()
    assert _job_counts() == {"completed": 1}


def test_full_budget_keeps_the_object(client, grants: FakeUploadGrants, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from app.routes import denoise as denoise_module
    from app.services.artifacts import ArtifactBudget

    monkeypatch.setattr(
        denoise_module, "artifact_budget", ArtifactBudget(limit_bytes=1, directories=[])
    )
    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)
    r = _start(client, upload_id)
    assert r.status_code == 503
    assert r.headers.get("retry-after") == "60"
    assert grants.deleted == []
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_start_runs_the_job_and_deletes_the_object(  # type: ignore[no-untyped-def]
    client, grants: FakeUploadGrants, mock_denoiser, monkeypatch
) -> None:
    from app.routes import denoise as denoise_module
    from app.services.artifacts import ArtifactBudget

    budget = ArtifactBudget(limit_bytes=10**12, directories=[])
    reserved: list[int] = []
    reserve = budget.try_reserve
    monkeypatch.setattr(budget, "try_reserve", lambda n: reserved.append(n) or reserve(n))
    monkeypatch.setattr(denoise_module, "artifact_budget", budget)
    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)

    r = _start(client, upload_id)

    assert r.status_code == 200
    assert r.json()["status"] == "completed"
    assert grants.deleted == [upload_id]
    # The reservation uses the cap, not the object's size (ADR 011, decision 3)
    expected = denoise_module._reservation_bytes(settings.max_upload_bytes, 16_000)
    assert reserved == [expected]

    replay = _start(client, upload_id)
    assert replay.status_code == 404


def test_an_object_larger_than_declared_is_refused_and_deleted(  # type: ignore[no-untyped-def]
    client, grants: FakeUploadGrants, mock_denoiser, monkeypatch
) -> None:
    monkeypatch.setattr(settings, "max_upload_bytes", len(SMALL_WAV))
    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV + b"\x00")
    grants.declared_size[upload_id] = len(SMALL_WAV)

    r = _start(client, upload_id)

    assert r.status_code == 500
    assert r.json()["detail"] == "Failed to save file"
    assert grants.deleted == [upload_id]
    assert _job_counts() == {}


def test_an_upload_changed_after_its_check_is_409_and_deleted(  # type: ignore[no-untyped-def]
    client, grants: FakeUploadGrants, mock_denoiser, monkeypatch
) -> None:
    from app.routes import denoise as denoise_module

    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)

    def replaced(upload_id: str, destination: Path, max_bytes: int) -> None:
        # The object was posted again to the same grant after the header was read
        destination.write_bytes(b"\x00" * len(SMALL_WAV))

    monkeypatch.setattr(grants, "fetch", replaced)
    files_before = set(settings.upload_dir.iterdir())

    r = _start(client, upload_id)

    assert r.status_code == 409
    assert r.json()["detail"] == "Upload changed after it was checked. Upload the file again."
    assert grants.deleted == [upload_id]
    assert _job_counts() == {}
    assert set(settings.upload_dir.iterdir()) == files_before
    mock_denoiser.denoise.assert_not_called()
    assert denoise_module.admission.try_acquire() is True
    denoise_module.admission.release()


def test_a_start_already_in_progress_is_409(client, grants: FakeUploadGrants) -> None:  # type: ignore[no-untyped-def]
    from app.routes import uploads as uploads_module

    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)
    uploads_module._starting.add(upload_id)
    try:
        r = _start(client, upload_id)
    finally:
        uploads_module._starting.discard(upload_id)
    assert r.status_code == 409
    assert grants.deleted == []


def test_storage_errors_are_503_and_keep_the_object(
    client, grants: FakeUploadGrants, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    upload_id = str(uuid.uuid4())
    grants.put(upload_id, SMALL_WAV)

    def broken(_: str) -> StoredUpload | None:
        raise UploadStoreError("down")

    monkeypatch.setattr(grants, "inspect", broken)
    r = _start(client, upload_id)
    assert r.status_code == 503
    assert grants.deleted == []


def test_start_counts_against_the_upload_limit(
    client, grants: FakeUploadGrants, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from app.services.rate_limit import InMemoryRateLimiter

    monkeypatch.setattr(app.state, "rate_limiter", InMemoryRateLimiter(1, 60))
    codes = [_start(client, str(uuid.uuid4())).status_code for _ in range(2)]
    assert codes == [404, 429]
