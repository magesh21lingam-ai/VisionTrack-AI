"""Video analysis submission route mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.schemas.video import VideoAnalysisRequest, VideoJobResponse
from app.services.job_service import JobService, get_job_service

router = APIRouter(prefix="/video", tags=["Video Analysis"])


@router.post(
    "/analyze",
    response_model=VideoJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue frame-by-frame video object detection",
    description=(
        "Validates an uploaded video, extracts container metadata on execution, and queues "
        "a single-worker frame-by-frame YOLO26n detection job returning a pollable `job_id`."
    ),
)
def analyze_video(
    payload: VideoAnalysisRequest,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Enqueue a background video analysis job and return its initial status."""
    return job_service.submit_video_job(payload)
