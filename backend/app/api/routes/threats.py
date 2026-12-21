"""Human-reviewed potential-threat alert routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Body, Depends, Query, Response

from app.core.config import Settings, get_settings
from app.schemas.analysis import (
    AlertStatus,
    ThreatAlertEvidenceResponse,
    ThreatAlertListResponse,
    ThreatAlertRecord,
    ThreatAlertReviewRequest,
    ThreatConfigResponse,
    ThreatScanRequest,
    ThreatScanResponse,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.threat_service import ThreatService

router = APIRouter(prefix="/threats", tags=["Threat Alerts"])


def get_threat_service(settings: Annotated[Settings, Depends(get_settings)]) -> ThreatService:
    """Provide a ThreatService bound to report and storage persistence."""
    return ThreatService(
        settings=settings,
        report_service=ReportService(settings),
        storage_service=StorageService(settings),
    )


@router.get(
    "/config",
    response_model=ThreatConfigResponse,
    summary="Get default threat watchlist configuration",
    description="Returns the default COCO-supported watchlist classes and human-review safety caveat.",
)
def get_threat_config(
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
) -> ThreatConfigResponse:
    """Return default watchlist classes and dataset/review caveat."""
    return threat_service.get_config()


@router.post(
    "/scan/{report_id}",
    response_model=ThreatScanResponse,
    summary="Scan an existing detection report for potential watchlist alerts",
    description=(
        "Evaluates detections in a saved `image_detection` or `video_detection` report against "
        "watchlist classes, creating deduplicated `pending` alerts for human review."
    ),
)
def scan_report_for_threats(
    report_id: str,
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
    payload: Annotated[ThreatScanRequest | None, Body()] = None,
) -> ThreatScanResponse:
    """Scan a saved detection report and create deduplicated pending alerts."""
    return threat_service.scan_report(report_id, payload or ThreatScanRequest())


@router.get(
    "/alerts",
    response_model=ThreatAlertListResponse,
    summary="List persisted potential-threat alerts",
    description="Returns paginated potential-threat alerts ordered newest first.",
)
def list_threat_alerts(
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    status: Annotated[AlertStatus | None, Query()] = None,
) -> ThreatAlertListResponse:
    """List potential-threat alerts with optional status filter."""
    return threat_service.list_alerts(limit=limit, offset=offset, status=status)


@router.get(
    "/alerts/{alert_id}",
    response_model=ThreatAlertRecord,
    summary="Get a potential-threat alert",
    description="Returns a single persisted threat alert record by `alert_id`.",
)
def get_threat_alert(
    alert_id: str,
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
) -> ThreatAlertRecord:
    """Retrieve a single threat alert record or 404."""
    return threat_service.get_alert(alert_id)


@router.patch(
    "/alerts/{alert_id}/review",
    response_model=ThreatAlertRecord,
    summary="Record human verification decision for a threat alert",
    description="Finalizes a `pending` alert as `confirmed` or `dismissed` with reviewer metadata.",
)
def review_threat_alert(
    alert_id: str,
    payload: ThreatAlertReviewRequest,
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
) -> ThreatAlertRecord:
    """Persist a human operator review decision on a pending threat alert."""
    return threat_service.review_alert(
        alert_id,
        decision=payload.decision,
        reviewer_name=payload.reviewer_name,
        review_note=payload.review_note,
    )


@router.get(
    "/alerts/{alert_id}/evidence",
    response_model=ThreatAlertEvidenceResponse,
    summary="Get visual evidence metadata for a threat alert",
    description=(
        "Returns timestamp, frame dimensions, snapshot URL, zoom crop URL, and annotated/original "
        "media URLs without running ML inference."
    ),
)
def get_threat_alert_evidence(
    alert_id: str,
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
) -> ThreatAlertEvidenceResponse:
    """Retrieve read-only visual evidence metadata for an alert or 404."""
    return threat_service.get_alert_evidence(alert_id)


@router.get(
    "/alerts/{alert_id}/frame",
    summary="Render JPEG visual evidence snapshot or zoom crop for a threat alert",
    description=(
        "Decodes the alert's source image or exact video frame via OpenCV and returns either "
        "`mode=full` (frame with alert box) or `mode=crop` (20%-padded object crop) as JPEG."
    ),
    responses={200: {"content": {"image/jpeg": {}}}},
)
def get_threat_alert_frame(
    alert_id: str,
    threat_service: Annotated[ThreatService, Depends(get_threat_service)],
    mode: Annotated[Literal["full", "crop"], Query()] = "full",
) -> Response:
    """Serve read-only JPEG frame evidence or zoom crop for human review."""
    jpeg_bytes = threat_service.render_alert_frame_jpeg(alert_id, mode=mode)
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )
