"""Tests for Settings validation: every env var that has a validation guard."""

import pytest
from app.config import (
    ClientIdentitySource,
    DenoiserEngine,
    FileStoreBackend,
    JobStoreBackend,
    RateLimiterBackend,
    Settings,
    UploadGrantsBackend,
)


def _base_dirs(monkeypatch, tmp_path) -> None:
    """Pin upload and processed dirs to tmp_path so acceptance tests stay hermetic."""
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("PROCESSED_DIR", str(tmp_path / "processed"))


# --- Numeric rejection ---


@pytest.mark.parametrize(
    ("env_name", "message"),
    [
        ("MAX_AUDIO_DURATION_SECONDS", "MAX_AUDIO_DURATION_SECONDS must be at least 1"),
        ("MAX_UPLOAD_BYTES", "MAX_UPLOAD_BYTES must be at least 1"),
        ("RATE_LIMIT_MAX_REQUESTS", "RATE_LIMIT_MAX_REQUESTS must be at least 1"),
        ("RATE_LIMIT_WINDOW_SECONDS", "RATE_LIMIT_WINDOW_SECONDS must be at least 1"),
        (
            "DOWNLOAD_RATE_LIMIT_MAX_REQUESTS",
            "DOWNLOAD_RATE_LIMIT_MAX_REQUESTS must be at least 1",
        ),
        (
            "DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS",
            "DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS must be at least 1",
        ),
        ("JOB_TTL_SECONDS", "JOB_TTL_SECONDS must be at least 1"),
        ("CLEANUP_INTERVAL_SECONDS", "CLEANUP_INTERVAL_SECONDS must be at least 1"),
        ("MAX_TOTAL_JOBS", "MAX_TOTAL_JOBS must be at least 1"),
        ("MAX_JOBS_PER_IP", "MAX_JOBS_PER_IP must be at least 1"),
        ("DOWNLOAD_TTL_SECONDS", "DOWNLOAD_TTL_SECONDS must be at least 1"),
        ("INFERENCE_CONCURRENCY", "INFERENCE_CONCURRENCY must be at least 1"),
        ("MAX_ARTIFACT_BYTES", "MAX_ARTIFACT_BYTES must be at least 1"),
        ("DECODE_TIMEOUT_SECONDS", "DECODE_TIMEOUT_SECONDS must be at least 1"),
    ],
)
def test_numeric_settings_reject_zero(monkeypatch, env_name, message) -> None:
    """Settings raises ValueError when any numeric setting is set to zero."""
    monkeypatch.setenv(env_name, "0")
    with pytest.raises(ValueError, match=message):
        Settings()


# --- Numeric acceptance at minimum boundary ---


@pytest.mark.parametrize(
    "env_name",
    [
        "MAX_AUDIO_DURATION_SECONDS",
        "MAX_UPLOAD_BYTES",
        "RATE_LIMIT_MAX_REQUESTS",
        "RATE_LIMIT_WINDOW_SECONDS",
        "DOWNLOAD_RATE_LIMIT_MAX_REQUESTS",
        "DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS",
        "JOB_TTL_SECONDS",
        "CLEANUP_INTERVAL_SECONDS",
        "DECODE_TIMEOUT_SECONDS",
    ],
)
def test_numeric_settings_accept_one(monkeypatch, tmp_path, env_name) -> None:
    """Settings accepts 1 as the minimum valid value for independent numeric settings."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv(env_name, "1")
    Settings()  # must not raise


# --- MIN_DISK_BYTES ---


def test_min_disk_bytes_rejects_negative(monkeypatch) -> None:
    """MIN_DISK_BYTES rejects negative values."""
    monkeypatch.setenv("MIN_DISK_BYTES", "-1")
    with pytest.raises(ValueError, match="MIN_DISK_BYTES must be 0 or greater"):
        Settings()


def test_min_disk_bytes_accepts_zero(monkeypatch, tmp_path) -> None:
    """MIN_DISK_BYTES=0 is valid and disables the disk-space guard."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("MIN_DISK_BYTES", "0")
    Settings()  # must not raise


# --- Job cap cross-constraint ---


def test_max_jobs_per_ip_cannot_exceed_max_total_jobs(monkeypatch) -> None:
    """MAX_JOBS_PER_IP > MAX_TOTAL_JOBS raises ValueError."""
    monkeypatch.setenv("MAX_TOTAL_JOBS", "2")
    monkeypatch.setenv("MAX_JOBS_PER_IP", "3")
    with pytest.raises(ValueError, match="MAX_JOBS_PER_IP cannot exceed MAX_TOTAL_JOBS"):
        Settings()


def test_job_cap_settings_accept_boundary_values(monkeypatch, tmp_path) -> None:
    """MAX_TOTAL_JOBS=1, MAX_JOBS_PER_IP=1, DOWNLOAD_TTL_SECONDS=1 is a valid config."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("MAX_TOTAL_JOBS", "1")
    monkeypatch.setenv("MAX_JOBS_PER_IP", "1")
    monkeypatch.setenv("DOWNLOAD_TTL_SECONDS", "1")
    Settings()  # must not raise


# --- LOG_LEVEL ---


def test_log_level_rejects_unknown_value(monkeypatch) -> None:
    """An unrecognized LOG_LEVEL raises ValueError."""
    monkeypatch.setenv("LOG_LEVEL", "VERBOSE")
    with pytest.raises(ValueError, match="Invalid LOG_LEVEL"):
        Settings()


@pytest.mark.parametrize("level", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
def test_log_level_accepts_valid_values(monkeypatch, tmp_path, level) -> None:
    """Each valid log level is accepted without error."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("LOG_LEVEL", level)
    Settings()  # must not raise


def test_log_level_normalizes_lowercase(monkeypatch, tmp_path) -> None:
    """LOG_LEVEL=debug is normalized to DEBUG and accepted."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert Settings().log_level == "DEBUG"


# --- LOG_FORMAT ---


def test_log_format_rejects_unknown_value(monkeypatch) -> None:
    """An unrecognized LOG_FORMAT raises ValueError."""
    monkeypatch.setenv("LOG_FORMAT", "xml")
    with pytest.raises(ValueError, match="Invalid LOG_FORMAT"):
        Settings()


@pytest.mark.parametrize("fmt", ["text", "json"])
def test_log_format_accepts_valid_values(monkeypatch, tmp_path, fmt) -> None:
    """Each valid log format is accepted without error."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("LOG_FORMAT", fmt)
    Settings()  # must not raise


def test_log_format_normalizes_uppercase(monkeypatch, tmp_path) -> None:
    """LOG_FORMAT=JSON is normalized to json and accepted."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("LOG_FORMAT", "JSON")
    assert Settings().log_format == "json"


# --- DENOISER_ENGINE ---


@pytest.mark.parametrize(
    "engine",
    [
        "UVR",  # matching is exact; unlike LOG_LEVEL, case is not normalized
        "demucs",  # not an engine this backend provides
    ],
)
def test_denoiser_engine_rejects_unknown_value(monkeypatch, engine) -> None:
    """A DENOISER_ENGINE other than opgan or uvr raises ValueError."""
    monkeypatch.setenv("DENOISER_ENGINE", engine)
    with pytest.raises(ValueError, match="Invalid DENOISER_ENGINE"):
        Settings()


@pytest.mark.parametrize("engine", ["opgan", "uvr"])
def test_denoiser_engine_accepts_valid_values(monkeypatch, tmp_path, engine) -> None:
    """Each supported engine is accepted and stored as its enum member."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("DENOISER_ENGINE", engine)
    assert Settings().denoiser_engine is DenoiserEngine(engine)


def test_denoiser_engine_defaults_to_opgan(monkeypatch, tmp_path) -> None:
    """With DENOISER_ENGINE unset, the engine is opgan."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("DENOISER_ENGINE", raising=False)
    assert Settings().denoiser_engine is DenoiserEngine.OPGAN


# --- RATE_LIMITER ---


def test_rate_limiter_rejects_unknown_value(monkeypatch) -> None:
    """A RATE_LIMITER other than memory raises ValueError when settings load."""
    monkeypatch.setenv("RATE_LIMITER", "redis")
    with pytest.raises(ValueError, match="Invalid RATE_LIMITER"):
        Settings()


def test_rate_limiter_defaults_to_memory(monkeypatch, tmp_path) -> None:
    """With RATE_LIMITER unset, the backend is memory."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("RATE_LIMITER", raising=False)
    assert Settings().rate_limiter is RateLimiterBackend.MEMORY


# --- Download rate limit ---


def test_download_rate_limit_defaults_to_60_per_hour(monkeypatch, tmp_path) -> None:
    """With the download limit settings unset, a client gets 60 downloads per 3,600 s."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("DOWNLOAD_RATE_LIMIT_MAX_REQUESTS", raising=False)
    monkeypatch.delenv("DOWNLOAD_RATE_LIMIT_WINDOW_SECONDS", raising=False)
    loaded = Settings()
    assert loaded.download_rate_limit_max_requests == 60
    assert loaded.download_rate_limit_window_seconds == 3600


# --- CLIENT_IDENTITY ---


def test_client_identity_rejects_unknown_value(monkeypatch) -> None:
    """A CLIENT_IDENTITY other than the listed sources raises ValueError when settings load."""
    monkeypatch.setenv("CLIENT_IDENTITY", "x_forwarded_for")
    with pytest.raises(ValueError, match="Invalid CLIENT_IDENTITY"):
        Settings()


def test_client_identity_defaults_to_connection(monkeypatch, tmp_path) -> None:
    """With CLIENT_IDENTITY unset, the address comes from the connection."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("CLIENT_IDENTITY", raising=False)
    assert Settings().client_identity_source is ClientIdentitySource.CONNECTION


def test_client_identity_accepts_lambda_request_context(monkeypatch, tmp_path) -> None:
    """CLIENT_IDENTITY=lambda_request_context selects the Lambda request context."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("CLIENT_IDENTITY", "lambda_request_context")
    assert Settings().client_identity_source is ClientIdentitySource.LAMBDA_REQUEST_CONTEXT


@pytest.mark.parametrize("identity", [None, "connection"], ids=["unset", "explicit"])
def test_connection_identity_is_refused_on_lambda(monkeypatch, tmp_path, identity) -> None:
    """On Lambda the connection address is the adapter's, so connection mode is refused."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "harmonyrestorer-backend")
    if identity is None:
        monkeypatch.delenv("CLIENT_IDENTITY", raising=False)
    else:
        monkeypatch.setenv("CLIENT_IDENTITY", identity)
    with pytest.raises(ValueError, match="CLIENT_IDENTITY=connection is not allowed on AWS Lambda"):
        Settings()


def test_lambda_request_context_is_accepted_on_lambda(monkeypatch, tmp_path) -> None:
    """On Lambda, the request context mode loads."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("AWS_LAMBDA_FUNCTION_NAME", "harmonyrestorer-backend")
    monkeypatch.setenv("CLIENT_IDENTITY", "lambda_request_context")
    assert Settings().client_identity_source is ClientIdentitySource.LAMBDA_REQUEST_CONTEXT


def test_connection_identity_is_accepted_off_lambda(monkeypatch, tmp_path) -> None:
    """Off Lambda, connection mode loads as before."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.setenv("CLIENT_IDENTITY", "connection")
    assert Settings().client_identity_source is ClientIdentitySource.CONNECTION


# --- JOB_STORE ---


def test_job_store_rejects_unknown_value(monkeypatch) -> None:
    """A JOB_STORE other than memory raises ValueError when settings load."""
    monkeypatch.setenv("JOB_STORE", "dynamodb")
    with pytest.raises(ValueError, match="Invalid JOB_STORE"):
        Settings()


def test_job_store_defaults_to_memory(monkeypatch, tmp_path) -> None:
    """With JOB_STORE unset, the backend is memory."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("JOB_STORE", raising=False)
    assert Settings().job_store is JobStoreBackend.MEMORY


# --- FILE_STORE ---


def test_file_store_rejects_unknown_value(monkeypatch) -> None:
    """A FILE_STORE other than local raises ValueError when settings load."""
    monkeypatch.setenv("FILE_STORE", "s3")
    with pytest.raises(ValueError, match="Invalid FILE_STORE"):
        Settings()


def test_file_store_defaults_to_local(monkeypatch, tmp_path) -> None:
    """With FILE_STORE unset, the backend is local."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("FILE_STORE", raising=False)
    assert Settings().file_store is FileStoreBackend.LOCAL


# --- UVR_MODEL_NAME ---


@pytest.mark.parametrize(
    "model_name",
    [
        "UVR-MDX-NET-Inst_full_292.onnx",  # MDX: its architecture module fails to import
        "htdemucs_ft.yaml",  # Demucs: loads its weights with weights_only=False
        "UVR-Denoise.pth",  # a case typo of the supported name
    ],
)
def test_uvr_model_name_rejects_unsupported_value(monkeypatch, model_name) -> None:
    """A UVR model outside the supported set raises ValueError."""
    monkeypatch.setenv("UVR_MODEL_NAME", model_name)
    with pytest.raises(ValueError, match="Invalid UVR_MODEL_NAME"):
        Settings()


def test_uvr_model_name_accepts_default(monkeypatch, tmp_path) -> None:
    """The default UVR model is accepted."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("UVR_MODEL_NAME", raising=False)
    assert Settings().uvr_model_name == "UVR-DeNoise.pth"


# --- CORS origins ---


@pytest.mark.parametrize("raw", ["", " , "])
def test_cors_origins_without_an_origin_parse_to_empty(monkeypatch, tmp_path, raw) -> None:
    """An empty value, or only separators and spaces, lists no origins."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("CORS_ORIGINS", raw)
    assert Settings().cors_origins == []


# --- Upload grants (ADR 011) ---


def test_upload_grants_default_to_none(monkeypatch, tmp_path) -> None:
    """With UPLOAD_GRANTS unset, grants are off and no bucket is needed."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.delenv("UPLOAD_GRANTS", raising=False)
    monkeypatch.delenv("UPLOAD_BUCKET", raising=False)
    loaded = Settings()
    assert loaded.upload_grants is UploadGrantsBackend.NONE
    assert loaded.upload_bucket is None


def test_upload_grants_reject_unknown_value(monkeypatch, tmp_path) -> None:
    """An UPLOAD_GRANTS other than none or s3 raises ValueError when settings load."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_GRANTS", "gcs")
    with pytest.raises(ValueError, match="Invalid UPLOAD_GRANTS"):
        Settings()


def test_s3_upload_grants_need_a_bucket(monkeypatch, tmp_path) -> None:
    """UPLOAD_GRANTS=s3 without UPLOAD_BUCKET raises ValueError when settings load."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_GRANTS", "s3")
    monkeypatch.delenv("UPLOAD_BUCKET", raising=False)
    with pytest.raises(ValueError, match="UPLOAD_BUCKET is required"):
        Settings()


@pytest.mark.parametrize(
    "bucket",
    [
        "ab",  # shorter than 3
        "a" * 64,  # longer than 63
        "Uploads-bucket",  # upper case
        "uploads.bucket",  # dots are refused here (virtual-hosted TLS)
        "-uploads",  # must start with a letter or digit
        "uploads-",  # must end with a letter or digit
        "uploads_bucket",  # underscore
    ],
)
def test_upload_bucket_rejects_invalid_names(monkeypatch, tmp_path, bucket) -> None:
    """A bucket name outside lower-case letters, digits and inner hyphens, 3 to 63 long, raises."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_GRANTS", "s3")
    monkeypatch.setenv("UPLOAD_BUCKET", bucket)
    with pytest.raises(ValueError, match="Invalid UPLOAD_BUCKET"):
        Settings()


@pytest.mark.parametrize(
    ("grant", "start", "message"),
    [
        ("59", "900", "UPLOAD_GRANT_SECONDS must be between 60 and 900"),
        ("901", "901", "UPLOAD_GRANT_SECONDS must be between 60 and 900"),
        ("300", "299", "UPLOAD_START_SECONDS must be at least UPLOAD_GRANT_SECONDS"),
    ],
)
def test_upload_grant_windows_are_bounded(monkeypatch, tmp_path, grant, start, message) -> None:
    """The grant lifetime stays within 60 to 900 s, and the start window covers it."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_GRANTS", "s3")
    monkeypatch.setenv("UPLOAD_BUCKET", "harmony-uploads")
    monkeypatch.setenv("UPLOAD_GRANT_SECONDS", grant)
    monkeypatch.setenv("UPLOAD_START_SECONDS", start)
    with pytest.raises(ValueError, match=message):
        Settings()


def test_s3_upload_grants_load_with_defaults(monkeypatch, tmp_path) -> None:
    """A valid bucket with the windows unset loads the ADR 011 defaults."""
    _base_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_GRANTS", "s3")
    monkeypatch.setenv("UPLOAD_BUCKET", "harmony-uploads-1")
    monkeypatch.delenv("UPLOAD_GRANT_SECONDS", raising=False)
    monkeypatch.delenv("UPLOAD_START_SECONDS", raising=False)
    loaded = Settings()
    assert loaded.upload_grants is UploadGrantsBackend.S3
    assert loaded.upload_bucket == "harmony-uploads-1"
    assert (loaded.upload_grant_seconds, loaded.upload_start_seconds) == (300, 900)
