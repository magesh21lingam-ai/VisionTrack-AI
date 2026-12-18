"""Visibility assessment route mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.analysis import VisibilityAnalyzeRequest, VisibilityAnalyzeResponse
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.visibility_service import VisibilityService

router = APIRouter(prefix="/visibility", tags=["Visibility Assessment"])


def get_visibility_service(
    settings: Annotated[Settings, Depends(get_settings)],
) -> VisibilityService:
    """Provide a VisibilityService bound to storage and report persistence."""
    return VisibilityService(
        settings=settings,
        storage_service=StorageService(settings),
        report_service=ReportService(settings),
    )


@router.post(
    "/analyze",
    response_model=VisibilityAnalyzeResponse,
    summary="Assess blur, resolution, lighting, and heuristic obstruction",
    description=(
        "Computes deterministic blur, resolution, brightness/contrast, and uniform-patch "
        "obstruction heuristics on full images, ROI crops, or detected object regions."
    ),
)
def analyze_visibility(
    payload: VisibilityAnalyzeRequest,
    visibility_service: Annotated[VisibilityService, Depends(get_visibility_service)],
) -> VisibilityAnalyzeResponse:
    """Run visibility assessment and persist a JSON report."""
    return visibility_service.analyze_visibility(payload)
