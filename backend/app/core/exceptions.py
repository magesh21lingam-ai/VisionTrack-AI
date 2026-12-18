"""Custom application exceptions and FastAPI error handlers."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)


class VisionTrackError(Exception):
    """Base application exception carrying structured HTTP error metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "internal_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.details = details


class BadRequestError(VisionTrackError):
    """Raised when input parameters or uploaded media fail business validation."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=400, error_code="bad_request", details=details)


class NotFoundError(VisionTrackError):
    """Raised when a requested media item, job, or report does not exist."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=404, error_code="not_found", details=details)


class ConflictError(VisionTrackError):
    """Raised when an operation conflicts with the current state of a job or resource."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=409, error_code="conflict", details=details)


class PayloadTooLargeError(VisionTrackError):
    """Raised when an uploaded file exceeds configured size limits."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=413, error_code="payload_too_large", details=details)


class UnsupportedMediaError(VisionTrackError):
    """Raised when an uploaded file has an unsupported format or invalid signature."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=415, error_code="unsupported_media_type", details=details)


class ServiceUnavailableError(VisionTrackError):
    """Raised when a required model artifact or backend capability is not available."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=503, error_code="service_unavailable", details=details)


class FeatureNotImplementedError(VisionTrackError):
    """Raised when an optional deferred capability is disabled or not yet integrated."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, status_code=501, error_code="not_implemented", details=details)


def _error_payload(
    code: str,
    message: str,
    details: dict[str, Any] | list[Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return body


def register_exception_handlers(app: FastAPI) -> None:
    """Attach clean JSON exception handlers to the FastAPI application."""

    @app.exception_handler(VisionTrackError)
    async def handle_app_error(request: Request, exc: VisionTrackError) -> JSONResponse:
        logger.warning(
            "Application error on %s %s: %s",
            request.method,
            request.url.path,
            exc.message,
            extra={"error_code": exc.error_code, "status_code": exc.status_code},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(exc.error_code, exc.message, exc.details),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        sanitized_errors = [
            {
                "location": [str(part) for part in err.get("loc", ())],
                "message": err.get("msg", "Invalid value"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        logger.warning(
            "Request validation failed on %s %s",
            request.method,
            request.url.path,
            extra={"error_count": len(sanitized_errors)},
        )
        return JSONResponse(
            status_code=422,
            content=_error_payload(
                "validation_error",
                "Request validation failed.",
                sanitized_errors,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(f"http_{exc.status_code}", str(exc.detail)),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled server error on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content=_error_payload(
                "internal_server_error",
                "An unexpected internal error occurred.",
            ),
        )
