"""MediaPipe Tasks routes for face privacy blur and hand/finger analysis mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.mediapipe_tasks import (
    FaceAnalyzeRequest,
    FaceAnalyzeResponse,
    HandAnalyzeRequest,
    HandAnalyzeResponse,
)
from app.services.mediapipe_service import MediaPipeService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

router = APIRouter(tags=["MediaPipe Analysis"])


def get_mediapipe_service(
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> MediaPipeService:
    """Provide a MediaPipeService bound to lazy ModelManager, storage, and report persistence."""
    return MediaPipeService(
        settings=settings,
        model_manager=model_manager,
        storage_service=StorageService(settings),
        report_service=ReportService(settings),
    )


@router.post(
    "/face/analyze",
    response_model=FaceAnalyzeResponse,
    summary="Detect faces and optionally apply privacy blur",
    description=(
        "Runs MediaPipe FaceDetector (Tasks API) locally on CPU, optionally blurs detected face "
        "regions on an annotated copy without modifying original uploads, and persists a report."
    ),
)
def analyze_faces(
    payload: FaceAnalyzeRequest,
    mediapipe_service: Annotated[MediaPipeService, Depends(get_mediapipe_service)],
) -> FaceAnalyzeResponse:
    """Execute synchronous MediaPipe face detection in FastAPI's threadpool."""
    return mediapipe_service.analyze_faces(payload)


@router.post(
    "/hands/analyze",
    response_model=HandAnalyzeResponse,
    summary="Detect hand landmarks and per-finger extension states",
    description=(
        "Runs MediaPipe HandLandmarker (Tasks API) locally on CPU to detect 21 hand landmarks, "
        "handedness, and per-finger extended/curled states."
    ),
)
def analyze_hands(
    payload: HandAnalyzeRequest,
    mediapipe_service: Annotated[MediaPipeService, Depends(get_mediapipe_service)],
) -> HandAnalyzeResponse:
    """Execute synchronous MediaPipe hand landmark detection in FastAPI's threadpool."""
    return mediapipe_service.analyze_hands(payload)
