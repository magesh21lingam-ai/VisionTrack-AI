"""Image object detection routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.detection import ImageAnalysisRequest, ImageAnalysisResponse
from app.services.detection_service import DetectionService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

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
