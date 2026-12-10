"""Tests for the S3 upload grants adapter (ADR 011), using botocore's Stubber."""

import base64
import io
import json
from datetime import UTC, datetime, timedelta

import boto3
import pytest
from app.config import UploadGrantsBackend, settings
from app.services.upload_grants import (
    S3UploadGrants,
    StoredUpload,
    UploadStoreError,
    UploadTooLargeError,
    build_upload_grants,
)
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import Stubber

BUCKET = "harmony-uploads"
UPLOAD_ID = "3f2b8a4e-9c1d-4e7a-8b6f-0a1b2c3d4e5f"
KEY = f"uploads/{UPLOAD_ID}"
MAX_BYTES = 52_428_800


@pytest.fixture()
def client():  # type: ignore[no-untyped-def]
    """An S3 client with fixed test credentials; presigning needs no network."""
    session = boto3.session.Session(
        aws_access_key_id="test-access-key-id",
        aws_secret_access_key="test-secret-not-a-real-key",  # pragma: allowlist secret
        region_name="us-east-1",
    )
    return session.client("s3", config=Config(signature_version="s3v4"))


@pytest.fixture()
def grants(client) -> S3UploadGrants:  # type: ignore[no-untyped-def]
    return S3UploadGrants(client, BUCKET, grant_seconds=300)


def _policy(fields: dict[str, str]) -> dict:  # type: ignore[type-arg]
    """The decoded POST policy document from a grant's form fields."""
    return json.loads(base64.b64decode(fields["policy"]))


class TestIssue:
    """A grant is fixed to one key, a size range and an extension, and is signed with SigV4."""

    def test_policy_fixes_key_size_and_extension(self, grants: S3UploadGrants) -> None:
        grant = grants.issue(UPLOAD_ID, ".mp3", MAX_BYTES)
        conditions = _policy(grant.fields)["conditions"]
        assert {"bucket": BUCKET} in conditions
        assert {"key": KEY} in conditions
        assert ["content-length-range", 1, MAX_BYTES] in conditions
        assert {"x-amz-meta-ext": ".mp3"} in conditions
        assert {"x-amz-algorithm": "AWS4-HMAC-SHA256"} in conditions
        assert grant.fields["key"] == KEY
        assert grant.fields["x-amz-meta-ext"] == ".mp3"
        assert "x-amz-signature" in grant.fields
        assert BUCKET in grant.url

    def test_policy_expires_after_the_grant_lifetime(self, grants: S3UploadGrants) -> None:
        before = datetime.now(UTC)
        grant = grants.issue(UPLOAD_ID, ".wav", MAX_BYTES)
        expiration = datetime.strptime(
            _policy(grant.fields)["expiration"], "%Y-%m-%dT%H:%M:%SZ"
        ).replace(tzinfo=UTC)
        assert grant.expires_in == 300
        assert timedelta(seconds=298) <= expiration - before <= timedelta(seconds=302)

    def test_a_non_canonical_upload_id_is_refused(self, grants: S3UploadGrants) -> None:
        with pytest.raises(ValueError, match="canonical UUID"):
            grants.issue(UPLOAD_ID.upper(), ".mp3", MAX_BYTES)


class TestInspect:
    """inspect reads size, extension and age, and returns None for a missing object."""

    def test_present_object(self, client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
        modified = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
        with Stubber(client) as stub:
            stub.add_response(
                "head_object",
                {"ContentLength": 7_200_000, "Metadata": {"ext": ".mp3"}, "LastModified": modified},
                {"Bucket": BUCKET, "Key": KEY},
            )
            stored = grants.inspect(UPLOAD_ID)
            stub.assert_no_pending_responses()
        assert stored == StoredUpload(size=7_200_000, extension=".mp3", last_modified=modified)

    def test_missing_object_is_none(self, client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
        with Stubber(client) as stub:
            stub.add_client_error(
                "head_object",
                service_error_code="404",
                http_status_code=404,
                expected_params={"Bucket": BUCKET, "Key": KEY},
            )
            assert grants.inspect(UPLOAD_ID) is None

    def test_other_errors_are_raised(self, client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
        with Stubber(client) as stub:
            stub.add_client_error("head_object", service_error_code="403", http_status_code=403)
            with pytest.raises(UploadStoreError):
                grants.inspect(UPLOAD_ID)


class TestReadHeader:
    """read_header returns the object's first bytes with a ranged GET."""

    def test_first_bytes_are_returned(self, client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
        head = b"ID3" + b"\x00" * 61
        with Stubber(client) as stub:
            stub.add_response(
                "get_object",
                {"Body": StreamingBody(io.BytesIO(head), len(head))},
                {"Bucket": BUCKET, "Key": KEY, "Range": "bytes=0-63"},
            )
            assert grants.read_header(UPLOAD_ID, 64) == head
            stub.assert_no_pending_responses()

    def test_storage_errors_are_raised(self, client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
        with Stubber(client) as stub:
            stub.add_client_error("get_object", service_error_code="403", http_status_code=403)
            with pytest.raises(UploadStoreError):
                grants.read_header(UPLOAD_ID, 64)


class TestFetch:
    """fetch streams the object to a file under a hard byte cap."""

    @staticmethod
    def _body(data: bytes) -> StreamingBody:
        return StreamingBody(io.BytesIO(data), len(data))

    def test_object_within_the_cap_is_written(  # type: ignore[no-untyped-def]
        self, client, grants: S3UploadGrants, tmp_path
    ) -> None:
        data = b"ID3" + b"\x00" * 5000
        destination = tmp_path / "raw.mp3"
        with Stubber(client) as stub:
            stub.add_response(
                "get_object", {"Body": self._body(data)}, {"Bucket": BUCKET, "Key": KEY}
            )
            grants.fetch(UPLOAD_ID, destination, max_bytes=len(data))
        assert destination.read_bytes() == data

    def test_object_over_the_cap_raises_and_leaves_no_file(  # type: ignore[no-untyped-def]
        self, client, grants: S3UploadGrants, tmp_path
    ) -> None:
        data = b"\x00" * 1001
        destination = tmp_path / "raw.wav"
        with Stubber(client) as stub:
            stub.add_response("get_object", {"Body": self._body(data)})
            with pytest.raises(UploadTooLargeError):
                grants.fetch(UPLOAD_ID, destination, max_bytes=1000)
        assert not destination.exists()


def test_delete_removes_the_object(client, grants: S3UploadGrants) -> None:  # type: ignore[no-untyped-def]
    with Stubber(client) as stub:
        stub.add_response("delete_object", {}, {"Bucket": BUCKET, "Key": KEY})
        grants.delete(UPLOAD_ID)
        stub.assert_no_pending_responses()


class TestBuild:
    """The builder returns no adapter when grants are off."""

    def test_none_builds_nothing(self) -> None:
        assert build_upload_grants(UploadGrantsBackend.NONE) is None

    def test_s3_builds_the_adapter_for_the_configured_bucket(self, monkeypatch, tmp_path) -> None:
        # Keep the developer's own AWS configuration out of the test
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent-config"))
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent-credentials"))
        monkeypatch.delenv("AWS_PROFILE", raising=False)
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key-id")
        monkeypatch.setenv(
            "AWS_SECRET_ACCESS_KEY",
            "test-secret-not-a-real-key",  # pragma: allowlist secret
        )
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
        monkeypatch.setattr(settings, "upload_bucket", BUCKET)
        built = build_upload_grants(UploadGrantsBackend.S3)
        assert isinstance(built, S3UploadGrants)
        assert built.bucket == BUCKET


def test_install_adapters_attaches_no_upload_grants_by_default() -> None:
    """With UPLOAD_GRANTS at its default, the app has no upload grants adapter."""
    from app.composition import install_adapters
    from fastapi import FastAPI

    app = FastAPI()
    install_adapters(app)

    assert app.state.upload_grants is None
