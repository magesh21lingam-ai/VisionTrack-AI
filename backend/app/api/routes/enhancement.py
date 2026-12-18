"""Disabled-by-default enhancement status and stub routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.analysis import EnhancementRequest, EnhancementStatusResponse
from app.services.enhancement_service import EnhancementService
from app.services.storage_service import StorageService

router = APIRouter(prefix="/enhancement", tags=["Image Enhancement"])


def get_enhancement_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> EnhancementService:
    """Provide an EnhancementService bound to application settings and storage."""
    return EnhancementService(settings=settings, storage_service=StorageService(settings))


@router.get(
    "/status",
    response_model=EnhancementStatusResponse,
    summary="Get optional enhancement integration status",
    description="Reports feature flags, local availability, and AI restoration caveats.",
)
def get_enhancement_status(
    enhancement_service: Annotated[EnhancementService, Depends(get_enhancement_service)],
) -> EnhancementStatusResponse:
    """Return status of optional SAM 2 / Real-ESRGAN / GFPGAN integrations."""
    return enhancement_service.get_status()


@router.post(
    "/enhance",
    summary="Request optional AI image enhancement (disabled by default)",
    description="Validates media existence and returns 501 Not Implemented while enhancement is disabled.",
)
def request_enhancement(
    payload: EnhancementRequest,
    enhancement_service: Annotated[EnhancementService, Depends(get_enhancement_service)],
) -> None:
    """Reject disabled enhancement requests cleanly with 501 Not Implemented."""
    enhancement_service.request_enhancement(payload)
