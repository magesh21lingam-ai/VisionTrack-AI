"""Approximate HSV colour analysis and detection-report filtering routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.schemas.analysis import (
    ColorAnalyzeRequest,
    ColorAnalyzeResponse,
    ColorFilterRequest,
    ColorFilterResponse,
)
from app.services.color_service import ColorService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

router = APIRouter(prefix="/color", tags=["Colour Analysis"])


def get_color_service(settings: Annotated[Settings, Depends(get_settings)]) -> ColorService:
    """Provide a ColorService bound to storage and report persistence."""
    return ColorService(
        settings=settings,
        storage_service=StorageService(settings),
        report_service=ReportService(settings),
    )


@router.post(
    "/analyze",
    response_model=ColorAnalyzeResponse,
    summary="Estimate dominant colours on an image or ROI crop",
    description=(
        "Computes approximate HSV colour distribution shares for an uploaded image or ROI crop "
        "with explicit lighting and reflection caveats."
    ),
)
def analyze_color(
    payload: ColorAnalyzeRequest,
    color_service: Annotated[ColorService, Depends(get_color_service)],
) -> ColorAnalyzeResponse:
    """Estimate dominant colours on an image or ROI."""
    return color_service.analyze_image_color(payload)


@router.post(
    "/filter",
    response_model=ColorFilterResponse,
    summary="Filter image detection report objects by target colour",
    description=(
        "Inspects bounding box crops from an existing `image_detection` report, filters objects "
        "matching the requested colour threshold, and optionally saves an annotated output."
    ),
)
def filter_by_color(
    payload: ColorFilterRequest,
    color_service: Annotated[ColorService, Depends(get_color_service)],
) -> ColorFilterResponse:
    """Filter detections in a saved report by target colour."""
    return color_service.filter_report_by_color(payload)
