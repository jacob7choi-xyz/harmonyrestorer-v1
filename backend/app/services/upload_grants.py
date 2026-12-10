"""Uploads that go straight to storage through short-lived grants (docs/adr/011-upload-grants.md).

The browser asks the backend for a grant, posts the file to storage with it, and then asks
the backend to start the job. The grant fixes the object's key, its size range and its
extension, and carries the extension in the object's metadata, so the backend keeps no
record of issued grants. The start route re-reads the object before trusting it.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, assert_never

from app.config import UploadGrantsBackend, settings
from app.services.file_store import _checked_job_id

logger = logging.getLogger(__name__)

_KEY_PREFIX = "uploads/"
_EXTENSION_METADATA = "ext"
_READ_CHUNK_BYTES = 1024 * 1024
# HeadObject reports a missing object with these codes; anything else is an error
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


class UploadStoreError(Exception):
    """Storage refused or failed a request other than reporting a missing object."""


class UploadTooLargeError(Exception):
    """The stored object is larger than the upload cap."""


@dataclass(frozen=True)
class UploadGrant:
    """What the browser needs to post one file to storage.

    Attributes:
        url: The form's action URL.
        fields: Form fields to send with the file, including the signed policy.
        expires_in: Seconds the grant stays usable, at most.
    """

    url: str
    fields: dict[str, str]
    expires_in: int


@dataclass(frozen=True)
class StoredUpload:
    """An uploaded object as storage reports it.

    Attributes:
        size: Size in bytes.
        extension: The extension the grant fixed, or None if the object has none.
        last_modified: When storage finished writing it.
    """

    size: int
    extension: str | None
    last_modified: datetime


class UploadGrants(Protocol):
    """Issue upload grants and read, fetch and delete what was uploaded with them."""

    def issue(self, upload_id: str, extension: str, max_bytes: int) -> UploadGrant:
        """Return a grant for one object, of 1 to *max_bytes* bytes, with *extension*."""
        ...

    def inspect(self, upload_id: str) -> StoredUpload | None:
        """Return the uploaded object's size, extension and age, or None if absent."""
        ...

    def read_header(self, upload_id: str, count: int) -> bytes:
        """Return at most the object's first *count* bytes."""
        ...

    def fetch(self, upload_id: str, destination: Path, max_bytes: int) -> None:
        """Write the object to *destination*, refusing more than *max_bytes* bytes."""
        ...

    def delete(self, upload_id: str) -> None:
        """Delete the object; deleting an absent object is not an error."""
        ...


def _key(upload_id: str) -> str:
    """The object key for *upload_id*, which must be a canonical UUID."""
    try:
        return _KEY_PREFIX + _checked_job_id(upload_id)
    except ValueError as err:
        raise ValueError(f"Upload ID is not a canonical UUID: {upload_id!r}") from err


class S3UploadGrants:
    """Upload grants as S3 presigned POSTs, on one bucket under the uploads/ prefix."""

    def __init__(self, client: Any, bucket: str, grant_seconds: int) -> None:
        """Use *client*, an S3 client signing with Signature Version 4, for *bucket*."""
        self._client = client
        self.bucket = bucket
        self._grant_seconds = grant_seconds

    def issue(self, upload_id: str, extension: str, max_bytes: int) -> UploadGrant:
        """Return a presigned POST fixed to the key, the size range and the extension."""
        meta = f"x-amz-meta-{_EXTENSION_METADATA}"
        post = self._client.generate_presigned_post(
            Bucket=self.bucket,
            Key=_key(upload_id),
            Fields={meta: extension},
            Conditions=[{meta: extension}, ["content-length-range", 1, max_bytes]],
            ExpiresIn=self._grant_seconds,
        )
        return UploadGrant(
            url=post["url"], fields=dict(post["fields"]), expires_in=self._grant_seconds
        )

    def inspect(self, upload_id: str) -> StoredUpload | None:
        """Read the object's size, extension metadata and last-modified time."""
        try:
            head = self._client.head_object(Bucket=self.bucket, Key=_key(upload_id))
        except self._client.exceptions.ClientError as err:
            if str(err.response.get("Error", {}).get("Code")) in _MISSING_CODES:
                return None
            raise UploadStoreError(f"Could not read upload {upload_id}") from err
        return StoredUpload(
            size=int(head["ContentLength"]),
            extension=head.get("Metadata", {}).get(_EXTENSION_METADATA),
            last_modified=head["LastModified"],
        )

    def read_header(self, upload_id: str, count: int) -> bytes:
        """Return at most the object's first *count* bytes, with a ranged GET."""
        try:
            response = self._client.get_object(
                Bucket=self.bucket, Key=_key(upload_id), Range=f"bytes=0-{count - 1}"
            )
        except self._client.exceptions.ClientError as err:
            raise UploadStoreError(f"Could not read upload {upload_id}") from err
        body = response["Body"]
        try:
            # S3 may ignore a range it cannot satisfy and send more; keep only what was asked
            data: bytes = body.read(count)
        finally:
            body.close()
        return data

    def fetch(self, upload_id: str, destination: Path, max_bytes: int) -> None:
        """Stream the object into *destination* and fsync it, stopping past *max_bytes*."""
        try:
            body = self._client.get_object(Bucket=self.bucket, Key=_key(upload_id))["Body"]
        except self._client.exceptions.ClientError as err:
            raise UploadStoreError(f"Could not fetch upload {upload_id}") from err
        written = 0
        try:
            with open(destination, "wb") as handle:
                for chunk in iter(lambda: body.read(_READ_CHUNK_BYTES), b""):
                    written += len(chunk)
                    if written > max_bytes:
                        raise UploadTooLargeError(f"Upload {upload_id} exceeds {max_bytes} bytes")
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:  # broad: removes the partial file, then re-raises
            destination.unlink(missing_ok=True)
            raise
        finally:
            body.close()

    def delete(self, upload_id: str) -> None:
        """Delete the object. S3 reports success for a key that does not exist."""
        try:
            self._client.delete_object(Bucket=self.bucket, Key=_key(upload_id))
        except self._client.exceptions.ClientError as err:
            raise UploadStoreError(f"Could not delete upload {upload_id}") from err


def build_upload_grants(backend: UploadGrantsBackend) -> UploadGrants | None:
    """Build the configured upload grants adapter, or None when grants are off.

    boto3 is imported only here, so a deployment with grants off never loads it.
    """
    match backend:
        case UploadGrantsBackend.NONE:
            return None
        case UploadGrantsBackend.S3:
            import boto3
            from botocore.config import Config

            if settings.upload_bucket is None:
                # Settings already refuse s3 without a bucket; checked again so the
                # adapter can never be built without one
                raise ValueError("UPLOAD_BUCKET is required when UPLOAD_GRANTS=s3")
            client = boto3.client("s3", config=Config(signature_version="s3v4"))
            return S3UploadGrants(client, settings.upload_bucket, settings.upload_grant_seconds)
        case _:
            assert_never(backend)
