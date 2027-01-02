"""Pydantic request/response models."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class JobStatusEnum(StrEnum):
    """Valid states for a processing job."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class DownloadTrack(StrEnum):
    """Which of a job's files a download serves."""

    RESTORED = "restored"
    ORIGINAL = "original"


class JobStatus(BaseModel):
    """Processing job status returned by status/download endpoints."""

    job_id: str
    status: JobStatusEnum
    progress: int = Field(ge=-1, le=100)
    message: str
    created_at: datetime
    completed_at: datetime | None = None
    download_url: str | None = None
    processing_time: float | None = None
    client_ip: str = Field(
        default="",
        exclude=True,
        description="Internal-only client key (IPv4 address or IPv6 /64) used for per-client job caps.",
    )
    download_stem: str = Field(
        default="audio",
        exclude=True,
        description="Internal-only sanitized stem for the download filename.",
    )


class UploadGrantRequest(BaseModel):
    """The file an upload grant is asked for; only its extension is used."""

    filename: str = Field(min_length=1, max_length=255)


class UploadGrantResponse(BaseModel):
    """A grant to post one file straight to storage (ADR 011)."""

    upload_id: str
    url: str
    fields: dict[str, str]
    expires_in: int
    max_bytes: int


class DenoiseUploadResponse(BaseModel):
    """Response returned when an audio file is uploaded for denoising."""

    job_id: str
    status: JobStatusEnum
    message: str
