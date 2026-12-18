"""Selected-target tracking route mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, status

from app.schemas.target_tracking import TargetTrackingRequest
from app.schemas.video import VideoJobResponse
from app.services.job_service import JobService, get_job_service

router = APIRouter(prefix="/tracking", tags=["Selected-Target Tracking"])


@router.post(
    "/target",
    response_model=VideoJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Queue selected-target tracking on an uploaded video",
    description=(
        "Locks onto a specific detection via `track_id` or `roi_bbox` and tracks it across "
        "frames using ByteTrack plus HSV H-S histogram appearance reacquisition, with pause/resume/stop controls."
    ),
)
def track_selected_target(
    payload: TargetTrackingRequest,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Enqueue a selected-target tracking background job."""
    return job_service.submit_target_tracking_job(payload)
