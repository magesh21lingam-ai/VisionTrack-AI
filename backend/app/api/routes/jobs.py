"""Background video job status, listing, and cancellation routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.schemas.video import VideoJobListResponse, VideoJobResponse
from app.services.job_service import JobService, get_job_service

router = APIRouter(prefix="/jobs", tags=["Jobs"])


@router.get(
    "",
    response_model=VideoJobListResponse,
    summary="List background video jobs",
    description="Returns paginated background video analysis jobs ordered newest first.",
)
def list_jobs(
    job_service: Annotated[JobService, Depends(get_job_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> VideoJobListResponse:
    """Return paginated background job records."""
    return job_service.list_jobs(limit=limit, offset=offset)


@router.get(
    "/{job_id}",
    response_model=VideoJobResponse,
    summary="Get background video job status",
    description="Returns live progress, codec info, and result URLs for a video job.",
)
def get_job(
    job_id: str,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Return a single job snapshot or 404 if not found."""
    return job_service.get_job(job_id)


@router.post(
    "/{job_id}/pause",
    response_model=VideoJobResponse,
    summary="Pause a queued or running video job",
    description="Pauses background video processing between frames while preserving state.",
)
def pause_job(
    job_id: str,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Pause a queued or running video job."""
    return job_service.pause_job(job_id)


@router.post(
    "/{job_id}/resume",
    response_model=VideoJobResponse,
    summary="Resume a paused video job",
    description="Resumes a paused background video processing job.",
)
def resume_job(
    job_id: str,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Resume a paused video job."""
    return job_service.resume_job(job_id)


@router.post(
    "/{job_id}/cancel",
    response_model=VideoJobResponse,
    summary="Cancel a queued, running, or paused video job",
    description="Signals cooperative cancellation for a queued, running, or paused video processing job.",
)
def cancel_job(
    job_id: str,
    job_service: Annotated[JobService, Depends(get_job_service)],
) -> VideoJobResponse:
    """Request cancellation on a video job and return updated state."""
    return job_service.cancel_job(job_id)
