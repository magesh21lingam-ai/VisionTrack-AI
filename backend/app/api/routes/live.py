"""Browser-webcam single-flight Live Monitoring routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import PayloadTooLargeError
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.live import (
    LiveFrameResponse,
    LiveMode,
    LiveSnapshotAlertResponse,
    LiveStatusResponse,
    LiveStopResponse,
)
from app.services.live_service import MAX_LIVE_FRAME_BYTES, LiveService
from app.services.mediapipe_service import MediaPipeService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.threat_service import ThreatService

router = APIRouter(prefix="/live", tags=["Live Monitoring"])


def get_live_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> LiveService:
    """Return app-scoped LiveService singleton preserving live lock & active mode across requests."""
    existing: LiveService | None = getattr(request.app.state, "live_service", None)
    if existing is None:
        storage = StorageService(settings)
        reports = ReportService(settings)
        existing = LiveService(
            settings=settings,
            model_manager=model_manager,
            storage_service=storage,
            report_service=reports,
            mediapipe_service=MediaPipeService(
                settings=settings,
                model_manager=model_manager,
                storage_service=storage,
                report_service=reports,
            ),
            threat_service=ThreatService(
                settings=settings,
                report_service=reports,
                storage_service=storage,
            ),
        )
        request.app.state.live_service = existing
    return existing


@router.get(
    "/status",
    response_model=LiveStatusResponse,
    summary="Get Live Monitoring mode and model status",
    description="Returns MAX_ACTIVE_MODELS, active live mode/model, busy lock flag, and available CPU modes.",
)
def get_live_status(
    live_service: Annotated[LiveService, Depends(get_live_service)],
) -> LiveStatusResponse:
    """Return current Live Monitoring engine status."""
    return live_service.get_status()


@router.post(
    "/frame",
    response_model=LiveFrameResponse,
    summary="Analyze a single browser webcam frame in memory",
    description=(
        "Decodes an uploaded JPEG/PNG webcam frame in memory with zero temp disk writes, enforces "
        "MAX_ACTIVE_MODELS=1 single-flight execution, and returns detections or finger states."
    ),
)
async def process_live_frame(
    live_service: Annotated[LiveService, Depends(get_live_service)],
    file: Annotated[UploadFile, File(description="JPEG/PNG webcam frame (<= 2 MB).")],
    mode: Annotated[LiveMode, Form()] = "objects",
    conf: Annotated[float, Form()] = 0.25,
    imgsz: Annotated[int, Form()] = 640,
    custom_classes: Annotated[str, Form()] = "",
    watchlist: Annotated[str, Form()] = "",
    min_hand_conf: Annotated[float, Form()] = 0.25,
    max_hands: Annotated[int, Form()] = 2,
) -> LiveFrameResponse:
    """Process one live webcam frame using the selected single active model."""
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            chunk = await file.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_LIVE_FRAME_BYTES:
                raise PayloadTooLargeError(
                    "Live frame exceeds maximum allowed size of 2 MB.",
                    details={"max_bytes": MAX_LIVE_FRAME_BYTES, "actual_bytes": total},
                )
            chunks.append(chunk)
    finally:
        await file.close()

    frame_bytes = b"".join(chunks)

    return live_service.process_live_frame(
        frame_bytes=frame_bytes,
        mode=mode,
        conf=conf,
        imgsz=imgsz,
        custom_classes=custom_classes,
        watchlist=watchlist,
        min_hand_conf=min_hand_conf,
        max_hands=max_hands,
    )


@router.post(
    "/stop",
    response_model=LiveStopResponse,
    summary="Stop live monitoring and release the active model",
    description="Idempotently unloads any active live model to reclaim CPU memory when stopping the camera.",
)
def stop_live_monitoring(
    live_service: Annotated[LiveService, Depends(get_live_service)],
) -> LiveStopResponse:
    """Unload any loaded live model cleanly."""
    return live_service.stop()


@router.post(
    "/snapshot-alert",
    response_model=LiveSnapshotAlertResponse,
    summary="Save a live danger snapshot into Threat Review Queue",
    description=(
        "Persists the current webcam frame and flagged danger detection as an image_detection "
        "report + pending alert record for human verification."
    ),
)
async def create_live_snapshot_alert(
    live_service: Annotated[LiveService, Depends(get_live_service)],
    file: Annotated[UploadFile, File(description="JPEG/PNG webcam snapshot image.")],
    mode: Annotated[LiveMode, Form()] = "objects",
    class_name: Annotated[str, Form()] = ...,
    confidence: Annotated[float, Form()] = ...,
    x1: Annotated[float, Form()] = ...,
    y1: Annotated[float, Form()] = ...,
    x2: Annotated[float, Form()] = ...,
    y2: Annotated[float, Form()] = ...,
) -> LiveSnapshotAlertResponse:
    """Save an explicit or cooldown-gated webcam danger snapshot as a pending review alert."""
    return await live_service.save_snapshot_alert(
        upload_file=file,
        mode=mode,
        class_name=class_name,
        confidence=confidence,
        bbox=[x1, y1, x2, y2],
    )
