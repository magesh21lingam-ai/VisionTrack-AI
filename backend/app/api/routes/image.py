"""Image object detection routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.detection import (
    AnalyzeAllRequest,
    AnalyzeAllResponse,
    ImageAnalysisRequest,
    ImageAnalysisResponse,
)
from app.services.color_service import ColorService
from app.services.detection_service import DetectionService
from app.services.mediapipe_service import MediaPipeService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.visibility_service import VisibilityService

router = APIRouter(prefix="/image", tags=["Image Analysis"])


def get_detection_service(
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> DetectionService:
    """Provide a DetectionService wired to storage, report persistence, and lazy ModelManager."""
    return DetectionService(
        settings=settings,
        model_manager=model_manager,
        storage_service=StorageService(settings),
        report_service=ReportService(settings),
    )


@router.post(
    "/analyze",
    response_model=ImageAnalysisResponse,
    summary="Analyze an uploaded image with YOLO26n",
    description=(
        "Runs CPU-based YOLO26n object detection on an uploaded image, saves an annotated copy "
        "in `outputs/`, persists an analysis report in `reports/`, and returns real detections."
    ),
)
def analyze_image(
    payload: ImageAnalysisRequest,
    detection_service: Annotated[DetectionService, Depends(get_detection_service)],
) -> ImageAnalysisResponse:
    """Execute synchronous CPU image detection in FastAPI's threadpool."""
    return detection_service.analyze_image(payload)


@router.post(
    "/analyze-all",
    response_model=AnalyzeAllResponse,
    summary="Run unified sequential image analysis (clear + faint + faces + hands + visibility + colour)",
    description=(
        "Sequentially runs YOLO26n, optional YOLOE-26s Prompt-Free, MediaPipe FaceDetector and "
        "HandLandmarker, visibility assessment, and HSV colour analysis while respecting MAX_ACTIVE_MODELS=1, "
        "rendering all kept detections onto one composite annotated output image."
    ),
)
def analyze_image_all(
    payload: AnalyzeAllRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
    detection_service: Annotated[DetectionService, Depends(get_detection_service)],
) -> AnalyzeAllResponse:
    """Execute the sequential all-in-one CPU image pipeline in FastAPI's threadpool."""
    storage = StorageService(settings)
    reports = ReportService(settings)
    return detection_service.analyze_all(
        payload,
        mediapipe_service=MediaPipeService(settings, model_manager, storage, reports),
        visibility_service=VisibilityService(settings, storage, reports),
        color_service=ColorService(settings, storage, reports),
    )
