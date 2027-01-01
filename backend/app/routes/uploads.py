"""Uploads through short-lived storage grants (docs/adr/011-upload-grants.md).

POST /api/v1/uploads returns a grant to post one file straight to storage. POST
/api/v1/uploads/{upload_id}/denoise then checks the stored object and runs it through the
same admission, decode and inference phases as POST /api/v1/denoise. Both routes answer
404 when no upload grants adapter is configured.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TypeVar

from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from app.client_identity import client_identity
from app.config import settings
from app.routes.denoise import (
    _MAX_MB,
    _reply,
    _require_magic,
    _run_admitted,
    _Upload,
    _validated_extension,
)
from app.schemas import DenoiseUploadResponse, UploadGrantRequest, UploadGrantResponse
from app.services.upload_grants import StoredUpload, UploadGrants, UploadStoreError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["uploads"])

# Enough of the object's start for the magic-byte check and demuxer_for
_HEADER_BYTES = 64
# Upload IDs whose start is in progress. One process serves every request while the
# function has reserved concurrency 1 (ADR 009), so this set sees every start.
_starting: set[str] = set()

_T = TypeVar("_T")


def _grants(request: Request) -> UploadGrants:
    """The configured upload grants adapter; 404 when grants are off."""
    grants: UploadGrants | None = request.app.state.upload_grants
    if grants is None:
        raise HTTPException(status_code=404, detail="Not Found")
    return grants


def _checked_upload_id(upload_id: str) -> str:
    """Return *upload_id* if it is a canonical UUID string, else refuse with 400."""
    try:
        canonical = str(uuid.UUID(upload_id))
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Invalid upload ID") from err
    if canonical != upload_id:
        raise HTTPException(status_code=400, detail="Invalid upload ID")
    return upload_id


async def _storage(call: Callable[..., _T], *args: object) -> _T:
    """Run a storage call in a worker thread; a storage failure becomes 503."""
    try:
        return await run_in_threadpool(call, *args)
    except UploadStoreError as err:
        logger.error("Upload storage call failed: %s", err, exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="Upload storage is unavailable. Try again shortly.",
            headers={"Retry-After": "30"},
        ) from err


def _refusal(stored: StoredUpload) -> HTTPException | None:
    """The reply for an object that must not be processed, or None if it may be."""
    if stored.size > settings.max_upload_bytes:
        return HTTPException(status_code=413, detail=f"File too large (max {_MAX_MB:.0f} MB)")
    if stored.extension not in settings.supported_formats:
        return HTTPException(status_code=400, detail=f"Unsupported format: {stored.extension}")
    age = datetime.now(UTC) - stored.last_modified
    if age > timedelta(seconds=settings.upload_start_seconds):
        return HTTPException(status_code=410, detail="Upload expired. Upload the file again.")
    return None


async def _checked_upload(grants: UploadGrants, upload_id: str, client_ip: str) -> _Upload:
    """Check the stored object before admission and describe it for _run_admitted.

    A refused object is deleted. The object itself is fetched only after admission,
    by write_raw, which always deletes it and then checks it still starts with the
    bytes checked here.
    """
    stored = await _storage(grants.inspect, upload_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Upload not found")
    refusal = _refusal(stored)
    if refusal is None:
        header = await _storage(grants.read_header, upload_id, _HEADER_BYTES)
        try:
            _require_magic(header, str(stored.extension))
        except HTTPException as exc:
            refusal = exc
    if refusal is not None:
        await _storage(grants.delete, upload_id)
        raise refusal
    extension = str(stored.extension)

    async def write_raw(raw_path: Path) -> None:
        try:
            await run_in_threadpool(grants.fetch, upload_id, raw_path, settings.max_upload_bytes)
        finally:
            await run_in_threadpool(grants.delete, upload_id)
        with open(raw_path, "rb") as handle:
            changed = handle.read(len(header)) != header
        if changed:
            # Posted again to the same grant after the header was read
            logger.info("Rejected upload %s: changed after it was checked", upload_id)
            raise HTTPException(
                status_code=409,
                detail="Upload changed after it was checked. Upload the file again.",
            )

    return _Upload(
        client_ip=client_ip,
        extension=extension,
        # The grant carries no client filename, so downloads use the default stem
        filename=f"audio{extension}",
        header=header,
        size=stored.size,
        write_raw=write_raw,
        # Reserve the cap, so the reservation cannot change between check and fetch
        reservation_size=settings.max_upload_bytes,
    )


@router.post("/uploads", response_model=UploadGrantResponse)
async def grant_upload(request: Request, body: UploadGrantRequest) -> UploadGrantResponse:
    """Return a grant to post one file of a supported format straight to storage."""
    grants = _grants(request)
    extension = _validated_extension(body.filename)
    upload_id = str(uuid.uuid4())
    grant = grants.issue(upload_id, extension, settings.max_upload_bytes)
    # The grant's fields carry its signature, so they are never logged
    logger.info("Issued upload grant %s (%s)", upload_id, extension)
    return UploadGrantResponse(
        upload_id=upload_id,
        url=grant.url,
        fields=grant.fields,
        expires_in=grant.expires_in,
        max_bytes=settings.max_upload_bytes,
    )


@router.post("/uploads/{upload_id}/denoise", response_model=DenoiseUploadResponse)
async def start_upload(request: Request, upload_id: str) -> DenoiseUploadResponse:
    """Check a granted upload, then denoise it as POST /api/v1/denoise does.

    A job cap refusal found before the fetch (429 or 503), and admission or
    storage-budget refusals (503), leave the object, so the start can be retried. A
    cap reached while the object is fetched and decoded, and every other refusal,
    delete it. A start for an upload whose start is already in progress is refused
    with 409.
    """
    grants = _grants(request)
    upload_id = _checked_upload_id(upload_id)
    if upload_id in _starting:
        raise HTTPException(status_code=409, detail="This upload is already being processed.")
    _starting.add(upload_id)
    try:
        upload = await _checked_upload(grants, upload_id, client_identity(request) or "")
        store, job_id, task = await _run_admitted(request, upload)
    finally:
        _starting.discard(upload_id)
    return await _reply(store, job_id, task)
