"""Multi-object ByteTrack video tracking route mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.schemas.tracking import VideoTrackingRequest
from app.schemas.video import VideoJobResponse
from app.services.job_service import JobService, get_job_service

router = APIRouter(prefix="/video", tags=["Video Tracking"])


@router.post(
    "/track",
    response_model=VideoJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue ByteTrack multi-object video tracking",
    description=(
        "Validates an uploaded video and queues frame-by-frame YOLO26n + ByteTrack tracking "
        "(`tracker='bytetrack.yaml'`, `persist=True`) with optional trajectories and class filtering."
    ),
)
def track_video(
    payload: VideoTrackingRequest,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Enqueue a background ByteTrack multi-object tracking job."""
    return job_service.submit_tracking_job(payload)
