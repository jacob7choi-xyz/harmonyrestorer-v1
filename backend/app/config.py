"""Application settings loaded from environment variables."""

import os
import re
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
_VALID_LOG_FORMATS: frozenset[str] = frozenset({"text", "json"})


class DenoiserEngine(StrEnum):
    """Denoising engines the backend can run, selected with DENOISER_ENGINE."""

    OPGAN = "opgan"
    UVR = "uvr"


class RateLimiterBackend(StrEnum):
    """Where the upload rate limit is counted, selected with RATE_LIMITER."""

    MEMORY = "memory"


class ClientIdentitySource(StrEnum):
    """Where the client address comes from, selected with CLIENT_IDENTITY."""

    # The connection's address, which uvicorn's proxy-headers setting may take from a
    # trusted proxy's X-Forwarded-For
    CONNECTION = "connection"
    # http.sourceIp in the x-amzn-request-context header the Lambda Web Adapter sets
    LAMBDA_REQUEST_CONTEXT = "lambda_request_context"


class JobStoreBackend(StrEnum):
    """Where job records are kept, selected with JOB_STORE."""

    MEMORY = "memory"


class FileStoreBackend(StrEnum):
    """Where job result files are kept, selected with FILE_STORE."""

    LOCAL = "local"


class UploadGrantsBackend(StrEnum):
    """Whether uploads may go straight to storage through grants (ADR 011), UPLOAD_GRANTS."""

    NONE = "none"
    S3 = "s3"


# Lower-case letters, digits and inner hyphens, 3 to 63 characters. S3 also allows dots,
# but a dotted name does not match the wildcard certificate of virtual-hosted URLs, so
# dots are refused here.
_UPLOAD_BUCKET_NAME = re.compile(r"[a-z0-9][a-z0-9-]{1,61}[a-z0-9]")
_UPLOAD_GRANT_SECONDS_RANGE = (60, 900)


# UVR model names checked to run here. UVR-DeNoise ran end to end in images built from
# this Dockerfile. Names of two other audio-separator types are kept out on evidence: the
# MDX architecture module failed to import in those images (torchvision's compiled
# extension did not load), and the Demucs loader calls torch.load with
# weights_only=False on downloaded files. Other types, such as MDXC, are kept out because
# they were not tested here. This limits the name only: audio-separator decides a model's
# architecture from a list it fetches over the network, so the check is a local
# allowlist rather than a lookup.
_DEFAULT_UVR_MODEL = "UVR-DeNoise.pth"
_SUPPORTED_UVR_MODELS: frozenset[str] = frozenset({_DEFAULT_UVR_MODEL})

# SHA-256 of the trained checkpoint, checked before it is loaded. It is a constant rather
# than an environment variable so that serving a different model needs a code change.
# A test keeps it equal to checkpoint_sha256 in benchmark/manifests/training_corpus.json.
OPGAN_CHECKPOINT_SHA256 = (
    "7c47dd70703d3431c363001300ead8d9628a2e69b5e7f0a43fe38a3bfc613a80"  # pragma: allowlist secret
)

# Peak every training recording was scaled to before it was cut into frames
# (dataset/preprocess.py, normalize), so it belongs to the checkpoint like its digest. The
# live engine scales each upload to it before inference; a test keeps the two equal.
OPGAN_TRAINING_PEAK = 0.95

# Samples by which the checkpoint's output leads its input. Measured on 2027-01-02 on 10
# real 78 rpm transfers (docs/v1-real-78-changes.md): 0.524 to 0.547 across sides in each octave band
# from 250 Hz to 2 kHz, rising to 0.57 to 0.78 above, so the shift lines up the bands that
# carry most of the music. The original kept for blending is moved earlier by this much.
OPGAN_OUTPUT_LEAD_SAMPLES = 0.54


class Settings:
    """Central configuration. Override any value via env vars or .env file."""

    def __init__(self) -> None:
        self.base_dir: Path = Path(__file__).parent.parent

        # Directories
        self.upload_dir = Path(os.getenv("UPLOAD_DIR", str(self.base_dir / "uploads")))
        self.processed_dir = Path(os.getenv("PROCESSED_DIR", str(self.base_dir / "processed")))

        # Audio
        self.supported_formats = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
        self.max_audio_duration_seconds = int(
            os.getenv("MAX_AUDIO_DURATION_SECONDS", str(10 * 60))  # 10 minutes
        )
        if self.max_audio_duration_seconds < 1:
            raise ValueError("MAX_AUDIO_DURATION_SECONDS must be at least 1")
        engine = os.getenv("DENOISER_ENGINE", DenoiserEngine.OPGAN)
        try:
            # Exact match on the value; case is not normalized
            self.denoiser_engine = DenoiserEngine(engine)
        except ValueError as e:
            raise ValueError(
                f"Invalid DENOISER_ENGINE={engine!r}, "
                f"must be one of {sorted(member.value for member in DenoiserEngine)}"
            ) from e
        # Checked whatever the engine, so a bad value surfaces at startup rather than on
        # the first UVR job, which would fail while /health still reports healthy.
        self.uvr_model_name = os.getenv("UVR_MODEL_NAME", _DEFAULT_UVR_MODEL)
        if self.uvr_model_name not in _SUPPORTED_UVR_MODELS:
            raise ValueError(
                f"Invalid UVR_MODEL_NAME={self.uvr_model_name!r}, "
                f"must be one of {sorted(_SUPPORTED_UVR_MODELS)}"
            )
        # Wall-clock limit for decoding one upload with ffmpeg. A full decode of 600 s of
        # MP3 or M4A took 0.4 to 0.9 s on macOS and in the emulated linux/amd64 image.
        self.decode_timeout_seconds = int(os.getenv("DECODE_TIMEOUT_SECONDS", "60"))
        if self.decode_timeout_seconds < 1:
            raise ValueError("DECODE_TIMEOUT_SECONDS must be at least 1")
        self.opgan_checkpoint = Path(
            os.getenv("OPGAN_CHECKPOINT", str(self.base_dir.parent / "checkpoints" / "final.pt"))
        )

        # Security
        self.max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))
        if self.max_upload_bytes < 1:
            raise ValueError("MAX_UPLOAD_BYTES must be at least 1")
        self.rate_limit_max_requests = int(os.getenv("RATE_LIMIT_MAX_REQUESTS", "10"))
        if self.rate_limit_max_requests < 1:
            raise ValueError("RATE_LIMIT_MAX_REQUESTS must be at least 1")
        self.rate_limit_window_seconds = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
        if self.rate_limit_window_seconds < 1:
            raise ValueError("RATE_LIMIT_WINDOW_SECONDS must be at least 1")
        # Downloads are counted separately from uploads. With ADR 009's Lambda settings
        # (MAX_JOBS_PER_IP=3, JOB_TTL_SECONDS=1200) one client can hold up to about 9 jobs
        # an hour, and the default allows about six downloads for each.
        self.download_rate_limit_max_requests = int(
            os.getenv("DOWNLOAD_RATE_LIMIT_MAX_REQUESTS", "60")
        )
        if self.download_rate_limit_max_requests < 1:
            raise ValueError("DOWNLOAD_RATE_LIMIT_MAX_REQUESTS must be at least 1")
        self.download_rate_limit_window_seconds = int(
            os.getenv("DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS", "3600")
        )
        if self.download_rate_limit_window_seconds < 1:
            raise ValueError("DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS must be at least 1")
        limiter = os.getenv("RATE_LIMITER", RateLimiterBackend.MEMORY)
        try:
            # Exact match on the value; case is not normalized
            self.rate_limiter = RateLimiterBackend(limiter)
        except ValueError as e:
            raise ValueError(
                f"Invalid RATE_LIMITER={limiter!r}, "
                f"must be one of {sorted(member.value for member in RateLimiterBackend)}"
            ) from e
        identity = os.getenv("CLIENT_IDENTITY", ClientIdentitySource.CONNECTION)
        try:
            # Exact match on the value; case is not normalized
            self.client_identity_source = ClientIdentitySource(identity)
        except ValueError as e:
            raise ValueError(
                f"Invalid CLIENT_IDENTITY={identity!r}, "
                f"must be one of {sorted(member.value for member in ClientIdentitySource)}"
            ) from e
        # Lambda runtimes set AWS_LAMBDA_FUNCTION_NAME, a reserved variable. Behind the Lambda
        # Web Adapter every request comes from the adapter's address, which uvicorn trusts for
        # X-Forwarded-For (Dockerfile CMD), so connection mode could let callers choose their
        # own identity. Only this direction is enforced: the docs read do not confirm the
        # variable is set for a container image on a non-AWS base.
        if (
            os.getenv("AWS_LAMBDA_FUNCTION_NAME")
            and self.client_identity_source is ClientIdentitySource.CONNECTION
        ):
            raise ValueError(
                "CLIENT_IDENTITY=connection is not allowed on AWS Lambda; "
                "set CLIENT_IDENTITY=lambda_request_context (docs/adr/009-pay-per-use-hosting.md)"
            )
        self.cors_origins: list[str] = [
            o.strip()
            for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
            if o.strip()
        ]

        # Health
        self.min_disk_bytes: int = int(
            os.getenv("MIN_DISK_BYTES", str(100 * 1024 * 1024))  # 100 MB
        )
        if self.min_disk_bytes < 0:
            raise ValueError("MIN_DISK_BYTES must be 0 or greater")

        # Job lifecycle
        self.job_ttl_seconds = int(os.getenv("JOB_TTL_SECONDS", str(60 * 60)))  # 1 hour
        if self.job_ttl_seconds < 1:
            raise ValueError("JOB_TTL_SECONDS must be at least 1")
        self.cleanup_interval_seconds = int(os.getenv("CLEANUP_INTERVAL_SECONDS", str(5 * 60)))
        if self.cleanup_interval_seconds < 1:
            raise ValueError("CLEANUP_INTERVAL_SECONDS must be at least 1")
        self.max_total_jobs = int(os.getenv("MAX_TOTAL_JOBS", "100"))
        if self.max_total_jobs < 1:
            raise ValueError("MAX_TOTAL_JOBS must be at least 1")
        self.max_jobs_per_ip = int(os.getenv("MAX_JOBS_PER_IP", "3"))
        if self.max_jobs_per_ip < 1:
            raise ValueError("MAX_JOBS_PER_IP must be at least 1")
        if self.max_jobs_per_ip > self.max_total_jobs:
            raise ValueError("MAX_JOBS_PER_IP cannot exceed MAX_TOTAL_JOBS")
        self.download_ttl_seconds = int(os.getenv("DOWNLOAD_TTL_SECONDS", "300"))
        if self.download_ttl_seconds < 1:
            raise ValueError("DOWNLOAD_TTL_SECONDS must be at least 1")
        store = os.getenv("JOB_STORE", JobStoreBackend.MEMORY)
        try:
            # Exact match on the value; case is not normalized
            self.job_store = JobStoreBackend(store)
        except ValueError as e:
            raise ValueError(
                f"Invalid JOB_STORE={store!r}, "
                f"must be one of {sorted(member.value for member in JobStoreBackend)}"
            ) from e
        file_store = os.getenv("FILE_STORE", FileStoreBackend.LOCAL)
        try:
            # Exact match on the value; case is not normalized
            self.file_store = FileStoreBackend(file_store)
        except ValueError as e:
            raise ValueError(
                f"Invalid FILE_STORE={file_store!r}, "
                f"must be one of {sorted(member.value for member in FileStoreBackend)}"
            ) from e
        # Process-local bound on concurrently executing inferences; the
        # deployment runs one application worker per instance, so this is
        # also the instance-wide bound.
        self.inference_concurrency = int(os.getenv("INFERENCE_CONCURRENCY", "1"))
        if self.inference_concurrency < 1:
            raise ValueError("INFERENCE_CONCURRENCY must be at least 1")
        # Byte budget for managed artifacts. The Cloud Run filesystem is
        # memory-backed, so this bounds instance memory, not disk. Default
        # derived from the 4 GiB instance: measured inference peak plus
        # transients plus a 1 GiB safety reserve leaves ~1.5 GiB.
        self.max_artifact_bytes = int(os.getenv("MAX_ARTIFACT_BYTES", str(1536 * 1024 * 1024)))
        if self.max_artifact_bytes < 1:
            raise ValueError("MAX_ARTIFACT_BYTES must be at least 1")
        self._load_upload_grants()

        # Server
        self.log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper()
        if self.log_level not in _VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid LOG_LEVEL={self.log_level!r}, must be one of {sorted(_VALID_LOG_LEVELS)}"
            )
        self.log_format = os.getenv("LOG_FORMAT", "text").strip().lower()
        if self.log_format not in _VALID_LOG_FORMATS:
            raise ValueError(
                f"Invalid LOG_FORMAT={self.log_format!r}, must be one of {sorted(_VALID_LOG_FORMATS)}"
            )
        self.enable_docs: bool = os.getenv("ENABLE_DOCS", "false").strip().lower() == "true"

        # Ensure directories exist
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def _load_upload_grants(self) -> None:
        """Read UPLOAD_GRANTS, UPLOAD_BUCKET and the grant windows (ADR 011).

        Raises:
            ValueError: If a value is unknown or out of range, or s3 has no valid bucket.
        """
        mode = os.getenv("UPLOAD_GRANTS", UploadGrantsBackend.NONE)
        try:
            # Exact match on the value; case is not normalized
            self.upload_grants = UploadGrantsBackend(mode)
        except ValueError as e:
            raise ValueError(
                f"Invalid UPLOAD_GRANTS={mode!r}, "
                f"must be one of {sorted(member.value for member in UploadGrantsBackend)}"
            ) from e
        bucket = os.getenv("UPLOAD_BUCKET") or None
        if self.upload_grants is UploadGrantsBackend.S3 and bucket is None:
            raise ValueError("UPLOAD_BUCKET is required when UPLOAD_GRANTS=s3")
        if bucket is not None and not _UPLOAD_BUCKET_NAME.fullmatch(bucket):
            raise ValueError(
                f"Invalid UPLOAD_BUCKET={bucket!r}: lower-case letters, digits and inner "
                "hyphens, 3 to 63 characters"
            )
        self.upload_bucket: str | None = bucket
        low, high = _UPLOAD_GRANT_SECONDS_RANGE
        self.upload_grant_seconds = int(os.getenv("UPLOAD_GRANT_SECONDS", "300"))
        if not low <= self.upload_grant_seconds <= high:
            raise ValueError(f"UPLOAD_GRANT_SECONDS must be between {low} and {high}")
        self.upload_start_seconds = int(os.getenv("UPLOAD_START_SECONDS", "900"))
        if self.upload_start_seconds < self.upload_grant_seconds:
            raise ValueError("UPLOAD_START_SECONDS must be at least UPLOAD_GRANT_SECONDS")


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()


settings = get_settings()
