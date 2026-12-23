"""API authentication, sliding-window rate limiting, upload validation, and error sanitization helpers."""

from __future__ import annotations

import hmac
import os
import tempfile
import threading
import time
from collections import defaultdict

from fastapi import HTTPException, Request, Response, UploadFile

from src.config import settings
from src.security import SUPPORTED_UPLOAD_EXTENSIONS, sanitize_upload_filename

SUPPORTED_EXTENSIONS = SUPPORTED_UPLOAD_EXTENSIONS
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming read chunk size

_RATE_LOCK = threading.Lock()
_REQUEST_WINDOWS: dict[str, list[float]] = defaultdict(list)


def public_api_error_message(exc: Exception, fallback: str) -> str:
    """Returns a static client-safe error message without exposing internal exception details or stack traces."""
    msg_lower = str(exc).lower()
    if "invalid_api_key" in msg_lower or "invalid api key" in msg_lower or ("401" in msg_lower and "auth" in msg_lower):
        return "Upstream LLM authentication failed. Verify server GROQ_API_KEY configuration."
    if "rate_limit_exceeded" in msg_lower or "429" in msg_lower:
        return "Upstream LLM rate limit exceeded. Please try again shortly."
    return fallback


def is_within_dir(candidate_path: str, base_dir: str) -> bool:
    """Checks containment inside base_dir using os.path.commonpath to prevent prefix bypasses."""
    abs_base = os.path.abspath(base_dir)
    abs_target = os.path.abspath(candidate_path)
    try:
        return os.path.commonpath([abs_base, abs_target]) == abs_base
    except ValueError:
        return False


def resolve_safe_data_path(user_input_path: str, data_dir: str) -> str:
    """Validates user-provided document paths strictly against verified files inside data_dir."""
    clean_name = os.path.basename(user_input_path.strip())
    ext = os.path.splitext(clean_name)[1].lower()
    if not clean_name or ext not in SUPPORTED_EXTENSIONS:
        supported_list = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Invalid document path. Supported formats in data/: {supported_list}.",
        )

    if os.path.isdir(data_dir):
        for existing_file in os.listdir(data_dir):
            if existing_file == clean_name:
                verified_path = os.path.normpath(os.path.join(data_dir, existing_file))
                if is_within_dir(verified_path, data_dir):
                    return verified_path

    raise HTTPException(
        status_code=404,
        detail=f"Document '{clean_name}' not found in data directory.",
    )


async def save_upload_to_data_dir(
    file: UploadFile,
    data_dir: str,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    chunk_bytes: int = UPLOAD_CHUNK_BYTES,
) -> str:
    """Validates, streams up to max_upload_bytes, and atomically stores an upload in data_dir."""
    raw_filename = file.filename or "upload.pdf"
    try:
        clean_name = sanitize_upload_filename(raw_filename, SUPPORTED_EXTENSIONS)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    os.makedirs(data_dir, exist_ok=True)
    destination_path = os.path.normpath(os.path.join(data_dir, clean_name))
    if not is_within_dir(destination_path, data_dir):
        raise HTTPException(status_code=400, detail="Security error: Invalid target destination.")

    total_bytes = 0
    fd, temp_upload_path = tempfile.mkstemp(prefix=".upload_", suffix=".tmp", dir=data_dir)
    try:
        with os.fdopen(fd, "wb") as tmp_file:
            while True:
                chunk = await file.read(chunk_bytes)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_upload_bytes:
                    raise HTTPException(status_code=413, detail="File exceeds maximum 50 MB upload limit.")
                tmp_file.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        os.replace(temp_upload_path, destination_path)
    except Exception:
        if os.path.exists(temp_upload_path):
            os.unlink(temp_upload_path)
        raise
    return destination_path


def verify_api_auth(request: Request) -> None:
    """Validates Bearer or X-API-Key credentials when API_AUTH_TOKEN is configured."""
    expected_token = (settings.API_AUTH_TOKEN or "").strip()
    if not expected_token:
        return

    provided = ""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    elif request.headers.get("x-api-key"):
        provided = request.headers.get("x-api-key", "").strip()

    if not provided or not hmac.compare_digest(provided, expected_token):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: Missing or invalid API authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def rate_limit_headers(rpm_limit: int, remaining: int) -> dict[str, str]:
    """Builds the rate limit headers exposed on allowed and rejected responses."""
    return {
        "X-RateLimit-Limit": str(rpm_limit),
        "X-RateLimit-Remaining": str(remaining),
    }


def enforce_rate_limit(request: Request, response: Response) -> None:
    """Enforces sliding-window per-IP RPM limits when API_RATE_LIMIT_RPM > 0.

    Allowed responses carry X-RateLimit-Limit and X-RateLimit-Remaining
    headers. FastAPI merges headers set on the injected response into the
    final response, except when an endpoint returns a response directly
    (such as streaming) or raises an HTTPException, so the values are also
    stored on request.state for the timing middleware in src.api to apply
    on every path, including the 429 raised here.
    """
    rpm_limit = int(getattr(settings, "API_RATE_LIMIT_RPM", 0) or 0)
    if rpm_limit <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0
    with _RATE_LOCK:
        if len(_REQUEST_WINDOWS) > 512:
            stale_ips = [ip for ip, stamps in _REQUEST_WINDOWS.items() if not any(ts > cutoff for ts in stamps)]
            for ip in stale_ips:
                _REQUEST_WINDOWS.pop(ip, None)

        recent = [ts for ts in _REQUEST_WINDOWS[client_ip] if ts > cutoff]
        if len(recent) >= rpm_limit:
            _REQUEST_WINDOWS[client_ip] = recent
            remaining = 0
            exceeded = True
        else:
            recent.append(now)
            _REQUEST_WINDOWS[client_ip] = recent
            remaining = rpm_limit - len(recent)
            exceeded = False

    request.state.rate_limit_limit = rpm_limit
    request.state.rate_limit_remaining = remaining
    response.headers.update(rate_limit_headers(rpm_limit, remaining))

    if exceeded:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({rpm_limit} requests per minute).",
            headers={**rate_limit_headers(rpm_limit, remaining), "Retry-After": "60"},
        )
