"""Audio denoising endpoints."""

import asyncio
import logging
import os
import re
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from app.client_identity import client_identity
from app.config import settings
from app.schemas import DenoiseUploadResponse, DownloadTrack, JobStatus, JobStatusEnum
from app.services.admission import InferenceAdmission
from app.services.artifacts import artifact_budget
from app.services.audio_decode import (
    AudioDecodeError,
    AudioTooLongError,
    DecoderUnavailableError,
    decode_to_wav,
    decoded_size_cap,
    demuxer_for,
)
from app.services.engines import input_sample_rate, peak_output_bytes
from app.services.file_store import FileStore, _checked_job_id
from app.services.job_store import IPJobCapError, JobCapError, JobStore
from app.services.jobs import job_manager
from app.services.transcode import (
    DOWNLOAD_FORMATS,
    TranscodeBusyError,
    TranscodeError,
    transcode_output,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["denoise"])

admission = InferenceAdmission(settings.inference_concurrency)

# Strong references keep lifecycle tasks alive after a cancelled request;
# the event loop itself holds only weak references to tasks.
_inference_tasks: set[asyncio.Task[None]] = set()


def _observe_inference_task(task: asyncio.Task[None]) -> None:
    """Drop the registry reference and surface unexpected lifecycle failures."""
    _inference_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        # _process_job converts worker errors to a FAILED job, so an
        # exception escaping the lifecycle means the pipeline itself is
        # broken, not just one job.
        logger.error("Inference lifecycle task failed unexpectedly", exc_info=exc)


async def _run_inference(
    store: JobStore, files: FileStore, job_id: str, input_path: Path, reservation_bytes: int
) -> None:
    """Run one inference; release its slot and byte reservation on completion.

    Both resources are owned by this task, not the HTTP handler: a
    cancelled request must not free inference capacity or budget headroom
    while the worker thread is still executing. The reservation is
    released after the worker has materialized or removed its files, so
    subsequent budget scans see the persisted truth.
    """
    try:
        await _process_job(store, files, job_id, input_path)
    finally:
        admission.release()
        artifact_budget.release(reservation_bytes)


async def _process_job(store: JobStore, files: FileStore, job_id: str, input_path: Path) -> None:
    """Take a job from QUEUED to COMPLETED or FAILED, denoising in a worker thread.

    Job status changes happen here, on the event loop; the worker thread
    only denoises and moves files. Any exception from the worker becomes a
    FAILED job instead of propagating: this is an intentional, documented
    fail-open boundary so one bad file can never take down the pipeline,
    and the upload handler reads the outcome from the job record.
    Exceptions from the status changes themselves are not caught and reach
    _observe_inference_task.

    If this task is cancelled while the worker runs, the thread keeps
    running and no status is recorded, so the job stays PROCESSING. A
    status written here at that point could contradict the files the
    thread has yet to write or remove.
    """
    if not await store.start(job_id):
        logger.error("Job %s was not queued when processing started", job_id)
        input_path.unlink(missing_ok=True)
        return
    try:
        processing_time = await run_in_threadpool(
            job_manager.run_denoiser, job_id, input_path, files
        )
    except Exception as e:
        logger.error("Job %s failed: %s", job_id, e, exc_info=True)
        await store.fail(job_id)
        return
    if not await store.complete(job_id, processing_time, f"{router.prefix}/download/{job_id}"):
        logger.error("Job %s left PROCESSING before it completed; removing its output", job_id)
        files.delete_results(job_id)
        return
    logger.info("Completed job %s in %.1fs", job_id, processing_time)


_MAX_MB = settings.max_upload_bytes / (1024 * 1024)
_MAX_DURATION_MIN = settings.max_audio_duration_seconds / 60

# Magic byte signatures for supported audio formats
_MAGIC_BYTES: dict[str, list[tuple[int, bytes]]] = {
    ".wav": [(0, b"RIFF")],
    ".mp3": [(0, b"\xff\xfb"), (0, b"\xff\xf3"), (0, b"\xff\xf2"), (0, b"ID3")],
    ".flac": [(0, b"fLaC")],
    ".ogg": [(0, b"OggS")],
    ".m4a": [(4, b"ftyp")],
    ".aac": [(0, b"\xff\xf1"), (0, b"\xff\xf9"), (4, b"ftyp")],
}


def _validate_audio_magic(content: bytes, extension: str) -> bool:
    """Check that file content matches expected magic bytes for the extension.

    Args:
        content: Raw file bytes (at least first 12 bytes needed).
        extension: Lowercase file extension including dot (e.g. ".wav").

    Returns:
        True if any known signature matches, False otherwise.
    """
    signatures = _MAGIC_BYTES.get(extension)
    if signatures is None:
        return False
    for offset, magic in signatures:
        end = offset + len(magic)
        if len(content) >= end and content[offset:end] == magic:
            return True
    return False


async def _decode_upload(raw: Path, destination: Path, demuxer: str, sample_rate: int) -> float:
    """Decode the upload in a worker thread and return its decoded duration.

    ffmpeg cannot be interrupted from here. If the request is cancelled while it runs,
    this waits for it to stop and removes its output before letting the cancellation
    through, because the caller's finally then releases the admission slot and the
    byte reservation, which must not happen while the decode still uses them.

    Args:
        raw: The upload as received.
        destination: Path for the decoded WAV.
        demuxer: ffmpeg demuxer from demuxer_for.
        sample_rate: Rate the configured engine reads input at.

    Returns:
        Duration in seconds, from the decoded frame count.
    """
    decode = asyncio.ensure_future(
        run_in_threadpool(
            decode_to_wav,
            raw,
            destination,
            demuxer=demuxer,
            sample_rate=sample_rate,
            max_seconds=settings.max_audio_duration_seconds,
            timeout_s=settings.decode_timeout_seconds,
        )
    )
    try:
        return await asyncio.shield(decode)
    except asyncio.CancelledError:
        await asyncio.wait({decode})
        if not decode.cancelled() and decode.exception() is None:
            destination.unlink(missing_ok=True)
        raise


def _validate_job_id(job_id: str) -> None:
    """Refuse anything but the canonical UUID form the server generates, with 400."""
    try:
        _checked_job_id(job_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail="Invalid job ID") from err


_STEM_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9 ._-]+")
_MAX_STEM_LENGTH = 80


def _sanitize_download_stem(filename: str) -> str:
    """Reduce a client filename to a header-safe download stem.

    Client filenames are never used in filesystem paths; this stem appears
    only in the download Content-Disposition header, restricted to a
    conservative character set so header injection is impossible.

    Args:
        filename: Raw client-supplied filename.

    Returns:
        A safe stem, or "audio" when nothing safe remains.
    """
    stem = Path(filename).stem
    stem = _STEM_UNSAFE_CHARS.sub("", stem).strip(" .")
    return stem[:_MAX_STEM_LENGTH] or "audio"


def _validated_extension(filename: str) -> str:
    """The upload's lowercase extension, refused with 400 unless it is supported."""
    # Only the final suffix counts, so path tricks in the name are ignored
    file_ext = Path(filename).suffix.lower()
    if file_ext not in settings.supported_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format: {file_ext}",
        )
    return file_ext


async def _read_capped(file: UploadFile) -> bytes:
    """Read the upload, refusing with 413 when it exceeds the size cap."""
    # Read at most max_upload_bytes + 1 so the server never allocates an unbounded
    # body in application memory. Exactly one extra byte is read to distinguish
    # "at the limit" from "over the limit" without a second read.
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File too large (max {_MAX_MB:.0f} MB)",
        )
    return content


def _require_magic(content: bytes, file_ext: str) -> None:
    """Refuse with 400 when the content does not match the declared format."""
    if not _validate_audio_magic(content, file_ext):
        raise HTTPException(
            status_code=400,
            detail=f"File content does not match {file_ext} format",
        )


def _acquire_admission() -> None:
    """Take the inference slot, or refuse with 503 when it is busy.

    Fail-fast admission before any application-owned artifact exists. Inference runs
    inside the request, so inference capacity is the scarce resource protected here;
    busy rejection creates no tempfile and no job record (framework multipart spooling
    may already have occurred before the handler ran).
    """
    if not admission.try_acquire():
        # The client address is not logged: it can identify a person, and the rate limiter
        # already counts requests per client
        logger.warning("Inference capacity busy; rejecting upload")
        raise HTTPException(
            status_code=503,
            detail="Server is busy processing another file. Try again shortly.",
            headers={"Retry-After": "30"},
        )


def _reservation_bytes(upload_size: int, sample_rate: int) -> int:
    """Bytes one job's lifecycle is expected to hold at once.

    The upload as received, its decoded WAV at the size cap, and the configured
    engine's peak output, all at the maximum accepted duration.
    """
    max_seconds = settings.max_audio_duration_seconds
    return (
        upload_size
        + decoded_size_cap(sample_rate, max_seconds)
        + peak_output_bytes(settings.denoiser_engine, max_seconds)
    )


@dataclass(frozen=True)
class _Upload:
    """An upload that has passed the checks made before admission.

    Attributes:
        client_ip: Client identity the job is recorded under.
        extension: Lowercase extension including the dot, already allowlisted.
        filename: The client's filename, used only for the download stem.
        header: The upload's first bytes, at least enough for demuxer_for.
        size: The upload's size in bytes.
        write_raw: Writes the upload, as received, to the given path and fsyncs it.
            It may refuse the upload with its own HTTPException, which is passed on.
        reservation_size: Upload bytes to reserve in the artifact budget, if not *size*;
            an upload read from storage reserves the cap (ADR 011, decision 3).
    """

    client_ip: str
    extension: str
    filename: str
    header: bytes
    size: int
    write_raw: Callable[[Path], Awaitable[None]]
    reservation_size: int | None = None


async def _save_and_decode(
    upload: _Upload, job_id: str, input_path: Path, sample_rate: int
) -> None:
    """Write the raw upload, decode it into *input_path*, and remove the raw file.

    Fail closed: the only duration accepted is the decoded one, so no upload reaches
    inference without its decoded length checked against the cap.
    """
    tmp_fd, tmp_path_str = tempfile.mkstemp(
        prefix=f".{job_id}.", suffix=f"{upload.extension}.tmp", dir=settings.upload_dir
    )
    os.close(tmp_fd)
    raw_path = Path(tmp_path_str)
    try:
        await upload.write_raw(raw_path)
        demuxer = demuxer_for(upload.extension, upload.header)
        duration = await _decode_upload(raw_path, input_path, demuxer, sample_rate)
        logger.info("Saved upload %s (%d bytes, %.1fs decoded)", job_id, upload.size, duration)
    except AudioTooLongError as exc:
        logger.info("Rejected upload %s: %s", job_id, exc)
        raise HTTPException(
            status_code=400,
            detail=f"Audio too long. Max {_MAX_DURATION_MIN:.0f} minutes.",
        ) from exc
    except AudioDecodeError as exc:
        logger.info("Rejected upload %s: %s", job_id, exc)
        raise HTTPException(
            status_code=400,
            detail="Could not decode the audio. Re-export the file and try again.",
        ) from exc
    except DecoderUnavailableError as exc:
        # The server could not decode, which is not the uploader's fault
        logger.error("Decoder unavailable for upload %s: %s", job_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Upload processing failed") from exc
    except HTTPException:
        raise
    except Exception as err:
        logger.exception("Failed to save upload %s", job_id)
        raise HTTPException(status_code=500, detail="Failed to save file") from err
    finally:
        raw_path.unlink(missing_ok=True)


def _cap_refusal(exc: IPJobCapError | JobCapError) -> HTTPException:
    """The reply to an upload refused by a job cap: 429 for the client's, 503 for the server's."""
    # The client is not named: the exception's message holds its address
    if isinstance(exc, IPJobCapError):
        logger.info("Refused an upload: the client is at its job cap")
        return HTTPException(
            status_code=429,
            detail="Too many active jobs for your IP. Try again later.",
        )
    logger.info("Refused an upload: the server is at its job cap")
    return HTTPException(status_code=503, detail="Server is busy. Try again later.")


async def _ensure_capacity(store: JobStore, client_ip: str) -> None:
    """Refuse an upload with 429 or 503 before any work when a job cap is already reached."""
    try:
        await store.ensure_capacity(client_ip)
    except (IPJobCapError, JobCapError) as exc:
        raise _cap_refusal(exc) from exc


async def _record_job(store: JobStore, job_id: str, upload: _Upload, input_path: Path) -> None:
    """Create the job record; on refusal, remove the decoded input and reply 429 or 503.

    The caps were checked before the decode, but another job can take the last
    place during it, so create checks them again and its refusal is final.
    """
    try:
        await store.create(
            job_id,
            client_ip=upload.client_ip,
            download_stem=_sanitize_download_stem(upload.filename),
        )
    except (IPJobCapError, JobCapError) as exc:
        input_path.unlink(missing_ok=True)
        raise _cap_refusal(exc) from exc
    except Exception:
        # Any other failure to record the job still leaves the decoded
        # upload with no owner; remove it, then let the error handler reply
        input_path.unlink(missing_ok=True)
        raise


async def _start_lifecycle(
    request: Request, store: JobStore, job_id: str, input_path: Path, reservation: int
) -> asyncio.Task[None]:
    """Start the inference task, which from then on owns the slot and the reservation."""
    try:
        files: FileStore = request.app.state.file_store
        task = asyncio.create_task(_run_inference(store, files, job_id, input_path, reservation))
    except Exception as err:
        # Transaction rollback at the ownership-transfer boundary: the
        # client never received this job_id, so no record or file may
        # survive; the caller's finally returns the admission slot
        await store.delete(job_id)
        input_path.unlink(missing_ok=True)
        logger.exception("Failed to start inference lifecycle for %s", job_id)
        raise HTTPException(status_code=500, detail="Failed to start processing") from err
    return task


async def _run_admitted(
    request: Request, upload: _Upload
) -> tuple[JobStore, str, asyncio.Task[None]]:
    """Check the job caps, admit the upload, decode it, record the job and start inference.

    The caps are checked first, so an upload over a cap costs no decode and a granted
    upload is not yet fetched. The admission slot and the byte reservation are held
    here until the inference task takes them over; any failure before that point
    releases both.

    Returns:
        The job store, the new job's ID, and its inference task.
    """
    store: JobStore = request.app.state.job_store
    await _ensure_capacity(store, upload.client_ip)
    _acquire_admission()
    job_id = str(uuid.uuid4())
    # Engines read only the decoded WAV, never the upload as received
    input_path = settings.upload_dir / f"{job_id}.wav"
    sample_rate = input_sample_rate(settings.denoiser_engine)
    reserved_upload = upload.size if upload.reservation_size is None else upload.reservation_size
    reservation = _reservation_bytes(reserved_upload, sample_rate)
    slot_transferred = False
    reservation_made = False
    try:
        if not artifact_budget.try_reserve(reservation):
            raise HTTPException(
                status_code=503,
                detail="Server storage is at capacity. Try again shortly.",
                headers={"Retry-After": "60"},
            )
        reservation_made = True
        await _save_and_decode(upload, job_id, input_path, sample_rate)
        await _record_job(store, job_id, upload, input_path)
        task = await _start_lifecycle(request, store, job_id, input_path, reservation)
        slot_transferred = True
        _inference_tasks.add(task)
        task.add_done_callback(_observe_inference_task)
    finally:
        if not slot_transferred:
            admission.release()
            if reservation_made:
                artifact_budget.release(reservation)
    return store, job_id, task


async def _reply(store: JobStore, job_id: str, task: asyncio.Task[None]) -> DenoiseUploadResponse:
    """Wait for the inference task, then answer with the job's final status."""
    # Shield: a cancelled request must not cancel the inference lifecycle.
    await asyncio.shield(task)

    job = await store.get(job_id)
    if job is None:
        # Reachable only if the job expired between completing and this read
        return DenoiseUploadResponse(
            job_id=job_id,
            status=JobStatusEnum.COMPLETED,
            message="Denoising complete",
        )
    return DenoiseUploadResponse(job_id=job_id, status=job.status, message=job.message)


@router.post("/denoise", response_model=DenoiseUploadResponse)
async def denoise_audio(
    request: Request,
    file: UploadFile = File(...),
) -> DenoiseUploadResponse:
    """Upload an audio file and denoise it within the request.

    Transitional contract: processing completes before this endpoint
    responds, while the status and download endpoints are retained so
    existing polling clients keep working unchanged. A processing failure
    returns HTTP 200 with status "failed", matching the job API.

    Cancellation: if the request is cancelled mid-inference the worker
    thread cannot be interrupted; the detached lifecycle task keeps the
    admission slot until the thread finishes, bounding orphaned work to
    the configured inference concurrency. In-flight work and in-memory
    job state do not survive process or instance termination.
    """
    client_ip = client_identity(request) or ""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    file_ext = _validated_extension(file.filename)
    content = await _read_capped(file)
    _require_magic(content, file_ext)

    async def write_raw(raw_path: Path) -> None:
        with open(raw_path, "wb") as f:
            f.write(content)
            os.fsync(f.fileno())

    upload = _Upload(client_ip, file_ext, file.filename, content, len(content), write_raw)
    store, job_id, task = await _run_admitted(request, upload)
    return await _reply(store, job_id, task)


@router.get("/status/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str, request: Request) -> JobStatus:
    """Get processing job status."""
    _validate_job_id(job_id)
    store: JobStore = request.app.state.job_store
    job = await store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


_WAV = "wav"


def _checked_download(track: str, format: str) -> tuple[DownloadTrack, str]:
    """Return the requested track and format, or refuse the request with 400.

    The format is matched after trimming and lower-casing, as it always has been.
    The track must be one of the names exactly. The original is kept as WAV only.
    """
    fmt = format.strip().lower()
    if fmt not in DOWNLOAD_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Choose one of: {', '.join(sorted(DOWNLOAD_FORMATS))}",
        )
    if track not in {t.value for t in DownloadTrack}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported track. Choose one of: {', '.join(sorted(DownloadTrack))}",
        )
    if track == DownloadTrack.ORIGINAL and fmt != _WAV:
        raise HTTPException(status_code=400, detail="The original is available as WAV only")
    return DownloadTrack(track), fmt


async def _serve_path(files: FileStore, job_id: str, track: DownloadTrack, fmt: str) -> Path:
    """The file to send for the track and format, converting the result if needed.

    Raises:
        HTTPException: 404 if the file is gone, 503 if no conversion can start,
            500 if a conversion fails.
    """
    path = (
        files.original_path(job_id)
        if track == DownloadTrack.ORIGINAL
        else files.result_path(job_id)
    )
    if not path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    if track == DownloadTrack.ORIGINAL:
        return path
    try:
        return await run_in_threadpool(transcode_output, path, fmt)
    except TranscodeBusyError as err:
        raise HTTPException(
            status_code=503,
            detail="Another conversion is in progress. Try again shortly.",
            headers={"Retry-After": "15"},
        ) from err
    except TranscodeError as err:
        logger.error("Download conversion failed for %s: %s", job_id, err)
        raise HTTPException(status_code=500, detail="Format conversion failed") from err


@router.get("/download/{job_id}")
async def download_audio(
    job_id: str,
    request: Request,
    format: str = Query(_WAV),
    track: str = Query(DownloadTrack.RESTORED.value),
) -> FileResponse:
    """Download a job's restored audio in the requested format, or its original.

    The restoration is always rendered at 16kHz mono; the format choice
    changes the container and encoding, not the audio resolution. Non-WAV
    formats are converted on first request and cached for the job's lifetime.
    track=original serves the input as the engine read it, lined up with the
    restoration so the two can be blended, as a WAV only.
    """
    _validate_job_id(job_id)
    chosen, fmt = _checked_download(track, format)
    store: JobStore = request.app.state.job_store
    job = await store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status != JobStatusEnum.COMPLETED:
        raise HTTPException(status_code=400, detail="Processing not completed")

    # Guard against cleanup deleting the file mid-transfer. Nothing is awaited
    # between reading the job above and taking the hold (see mark_downloading).
    job_manager.mark_downloading(job_id)

    try:
        serve_path = await _serve_path(request.app.state.file_store, job_id, chosen, fmt)
        return FileResponse(
            path=serve_path,
            filename=f"{job.download_stem}_{chosen.value}.{fmt}",
            media_type=DOWNLOAD_FORMATS[fmt],
            background=BackgroundTask(job_manager.unmark_downloading, job_id),
        )
    except Exception:
        job_manager.unmark_downloading(job_id)
        raise
