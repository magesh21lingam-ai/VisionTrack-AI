"""Persisted analysis report listing and retrieval routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query

from app.core.config import Settings, get_settings
from app.schemas.report import ReportListResponse
from app.services.report_service import ReportService

router = APIRouter(prefix="/reports", tags=["Reports"])


def get_report_service(settings: Annotated[Settings, Depends(get_settings)]) -> ReportService:
    """Provide a ReportService bound to current settings."""
    return ReportService(settings)


@router.get(
    "",
    response_model=ReportListResponse,
    summary="List persisted analysis reports",
    description="Returns paginated analysis report summaries ordered newest first.",
)
def list_reports(
    report_service: Annotated[ReportService, Depends(get_report_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    report_type: Annotated[str | None, Query()] = None,
) -> ReportListResponse:
    """List persisted analysis reports with optional `report_type` filter."""
    return report_service.list_reports(limit=limit, offset=offset, report_type=report_type)


@router.get(
    "/{report_id}",
    summary="Get a persisted analysis report",
    description="Returns the full JSON payload for a stored analysis report by `report_id`.",
)
def get_report(
    report_id: str,
    report_service: Annotated[ReportService, Depends(get_report_service)],
) -> dict[str, Any]:
    """Retrieve a single analysis report JSON payload or return 404."""
    return report_service.get_report(report_id)
