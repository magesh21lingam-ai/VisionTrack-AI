"""Thread-safe in-memory background job manager backed by a single-worker ThreadPoolExecutor."""

from __future__ import annotations

import inspect
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import uuid4

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.core.exceptions import BadRequestError, ConflictError, NotFoundError, VisionTrackError
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.target_tracking import TargetTrackingRequest
from app.schemas.tracking import VideoTrackingRequest
from app.schemas.video import JobType, VideoAnalysisRequest, VideoJobListResponse, VideoJobResponse
from app.services.hybrid_single_object_service import HybridSingleObjectService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.target_tracking_service import TargetTrackingService
from app.services.tracking_service import TrackingService
from app.services.video_service import VideoProcessOutcome, VideoService, _ordered_codec_candidates

logger = logging.getLogger(__name__)

_JOB_STATE_INIT_LOCK = threading.Lock()


class JobService:
    """Manages queued/running single-worker background video analysis jobs."""

    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        *,
        processor: Callable[..., VideoProcessOutcome] | None = None,
    ) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._storage = StorageService(settings)
        self._reports = ReportService(settings)
        self._video_service = VideoService(
            settings=settings,
            model_manager=model_manager,
            storage_service=self._storage,
            report_service=self._reports,
        )
        self._tracking_service = TrackingService(
            settings=settings,
            model_manager=model_manager,
            storage_service=self._storage,
            report_service=self._reports,
        )
        self._target_tracking_service = TargetTrackingService(
            settings=settings,
            model_manager=model_manager,
            storage_service=self._storage,
            report_service=self._reports,
        )
        self._hybrid_service = HybridSingleObjectService(
            settings=settings,
            model_manager=model_manager,
            storage_service=self._storage,
            report_service=self._reports,
        )
        self._processor = processor or self._video_service.process_video_job

        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, VideoJobResponse] = OrderedDict()
        self._cancel_events: dict[str, threading.Event] = {}
        self._pause_events: dict[str, threading.Event] = {}
        self._started_jobs: set[str] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="visiontrack-video")
        self._shutdown_called = False

    @staticmethod
    def _validate_hybrid_request(request: VideoAnalysisRequest | VideoTrackingRequest) -> None:
        if (
            request.include_faces
            or request.include_hands
            or request.object_color_enabled
            or request.color_filter
            or request.custom_hex_colors
        ):
            raise BadRequestError(
                "Hybrid Dark-Object Tracking (Beta) cannot be combined with MediaPipe or Colour Filter overlays."
            )

    def submit_video_job(self, request: VideoAnalysisRequest) -> VideoJobResponse:
        """Validate target video media and enqueue a background detection job."""
        if request.hybrid_contrast_mode:
            self._validate_hybrid_request(request)
            return self._enqueue_job(
                request=request,
                job_type="video_detection",
                processor=lambda req, **kw: self._hybrid_service.process_hybrid_job(
                    req, job_type="video_detection", **kw
                ),
            )
        return self._enqueue_job(
            request=request,
            job_type="video_detection",
            processor=self._processor,
        )

    def submit_tracking_job(self, request: VideoTrackingRequest) -> VideoJobResponse:
        """Validate target video media and enqueue a ByteTrack multi-object tracking job."""
        if request.hybrid_contrast_mode:
            self._validate_hybrid_request(request)
            return self._enqueue_job(
                request=request,
                job_type="video_tracking",
                processor=lambda req, **kw: self._hybrid_service.process_hybrid_job(
                    req, job_type="video_tracking", **kw
                ),
            )
        return self._enqueue_job(
            request=request,
            job_type="video_tracking",
            processor=self._tracking_service.process_video_tracking_job,
        )

    def submit_target_tracking_job(self, request: TargetTrackingRequest) -> VideoJobResponse:
        """Validate target ROI/selection_frame bounds and enqueue a selected-target tracking job."""
        record = self._storage.get_record(request.media_id)
        if record.media_type == "video":
            upload_path = self._storage.resolve_file_path("uploads", record.stored_filename)
            metadata = record.metadata
            if metadata.width is None or metadata.height is None or metadata.frame_count is None:
                from app.services.video_service import extract_video_metadata

                metadata = extract_video_metadata(upload_path)
                self._storage.update_media_metadata(record.media_id, metadata)

            if metadata.frame_count is not None and request.selection_frame >= metadata.frame_count:
                raise VisionTrackError(
                    f"selection_frame={request.selection_frame} exceeds video frame_count={metadata.frame_count}.",
                    status_code=422,
                    error_code="validation_error",
                    details={
                        "selection_frame": request.selection_frame,
                        "frame_count": metadata.frame_count,
                    },
                )
            if request.roi_bbox is not None and metadata.width is not None and metadata.height is not None:
                from app.services.target_tracking_service import clamp_roi_bbox_to_frame

                clamped_roi = clamp_roi_bbox_to_frame(
                    request.roi_bbox,
                    width=metadata.width,
                    height=metadata.height,
                )
                if clamped_roi != request.roi_bbox:
                    request = request.model_copy(update={"roi_bbox": clamped_roi})

        return self._enqueue_job(
            request=request,
            job_type="target_tracking",
            processor=self._target_tracking_service.process_target_tracking_job,
        )

    def _enqueue_job(
        self,
        *,
        request: VideoAnalysisRequest | VideoTrackingRequest | TargetTrackingRequest,
        job_type: JobType,
        processor: Callable[..., VideoProcessOutcome],
    ) -> VideoJobResponse:
        record = self._storage.get_record(request.media_id)
        if record.media_type != "video":
            raise BadRequestError(
                "Video analysis requires an uploaded video.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )
        _ordered_codec_candidates(request.preferred_codec)

        now = datetime.now(UTC).isoformat()
        job_id = uuid4().hex
        report_id = uuid4().hex
        cancel_event = threading.Event()
        pause_event = threading.Event()
        pause_event.set()

        job = VideoJobResponse(
            job_id=job_id,
            media_id=record.media_id,
            job_type=job_type,
            status="queued",
            target_status="searching" if job_type == "target_tracking" else None,
            report_id=None,
            total_frames=record.metadata.frame_count,
            created_at=now,
            updated_at=now,
        )

        with self._lock:
            if self._shutdown_called:
                raise VisionTrackError("Server is shutting down and cannot accept new video jobs.")
            self._jobs[job_id] = job
            self._cancel_events[job_id] = cancel_event
            self._pause_events[job_id] = pause_event
            snapshot = job.model_copy(deep=True)

        self._executor.submit(
            self._run_job, job_id, report_id, request, cancel_event, pause_event, processor
        )
        logger.info(
            "Queued video job",
            extra={"job_id": job_id, "job_type": job_type, "media_id": record.media_id},
        )
        return snapshot

    def _run_job(
        self,
        job_id: str,
        report_id: str,
        request: VideoAnalysisRequest | VideoTrackingRequest | TargetTrackingRequest,
        cancel_event: threading.Event,
        pause_event: threading.Event,
        processor: Callable[..., VideoProcessOutcome],
    ) -> None:
        while not pause_event.is_set():
            if cancel_event.is_set():
                self._mark_cancelled(job_id)
                return
            pause_event.wait(timeout=0.05)

        if cancel_event.is_set():
            self._mark_cancelled(job_id)
            return

        with self._lock:
            self._started_jobs.add(job_id)
        self._update_job(job_id, status="running", paused=False)

        def _on_progress(**fields: Any) -> None:
            self._update_job(job_id, **fields)

        kwargs: dict[str, Any] = {
            "cancel_event": cancel_event,
            "progress_callback": _on_progress,
            "report_id": report_id,
        }
        if "pause_event" in inspect.signature(processor).parameters:
            kwargs["pause_event"] = pause_event

        try:
            outcome = processor(request, **kwargs)
        except Exception as exc:
            logger.exception("Video analysis job failed", extra={"job_id": job_id})
            message = exc.message if isinstance(exc, VisionTrackError) else str(exc) or "Video processing failed."
            now = datetime.now(UTC).isoformat()
            self._update_job(
                job_id,
                status="failed",
                paused=False,
                error=message,
                completed_at=now,
            )
            return

        now = datetime.now(UTC).isoformat()
        if outcome.status == "cancelled" or cancel_event.is_set():
            self._update_job(
                job_id,
                status="cancelled",
                paused=False,
                processed_frames=outcome.processed_frames,
                sampled_frames=outcome.sampled_frames,
                total_frames=outcome.total_frames,
                progress_pct=0.0,
                fps_effective=outcome.fps_effective,
                elapsed_seconds=outcome.elapsed_seconds,
                codec_used=outcome.codec_used,
                backend_used=outcome.backend_used,
                output_url=None,
                playback_warning=outcome.playback_warning,
                completed_at=now,
            )
            return

        completion_updates: dict[str, Any] = {
            "status": "completed",
            "paused": False,
            "report_id": outcome.report_id,
            "processed_frames": outcome.processed_frames,
            "sampled_frames": outcome.sampled_frames,
            "total_frames": outcome.total_frames,
            "progress_pct": outcome.progress_pct,
            "fps_effective": outcome.fps_effective,
            "elapsed_seconds": outcome.elapsed_seconds,
            "codec_used": outcome.codec_used,
            "backend_used": outcome.backend_used,
            "output_url": outcome.output_url,
            "playback_warning": outcome.playback_warning,
            "class_colors": dict(outcome.class_colors),
            "detected_summary": list(outcome.detected_summary),
            "low_conf_summary": list(outcome.low_conf_summary),
            "people_summary": outcome.people_summary,
            "danger_summary": outcome.danger_summary,
            "object_color_summary": outcome.object_color_summary,
            "only_open_fingers": outcome.only_open_fingers,
            "show_folded_labels": outcome.show_folded_labels,
            "danger_priority_only": outcome.danger_priority_only,
            "smooth_danger_alerts": outcome.smooth_danger_alerts,
            "person_weapon_associations": list(outcome.person_weapon_associations),
            "person_source": outcome.person_source,
            "hybrid_tracking": outcome.hybrid_tracking,
            "stage_timings_ms": dict(outcome.stage_timings_ms),
            "tracker_config": dict(outcome.tracker_config),
            "diagnostics": outcome.diagnostics,
            "completed_at": now,
        }
        if outcome.target_status is not None:
            completion_updates["target_status"] = outcome.target_status
        self._update_job(job_id, **completion_updates)

    def _mark_cancelled(self, job_id: str) -> None:
        now = datetime.now(UTC).isoformat()
        self._update_job(job_id, status="cancelled", paused=False, progress_pct=0.0, completed_at=now)

    def _update_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                return
            updates["updated_at"] = datetime.now(UTC).isoformat()
            self._jobs[job_id] = current.model_copy(update=updates)

    def get_job(self, job_id: str) -> VideoJobResponse:
        """Return an immutable snapshot of a job or raise 404."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError("Video job not found.", details={"job_id": job_id})
            return job.model_copy(deep=True)

    def list_jobs(self, *, limit: int = 20, offset: int = 0) -> VideoJobListResponse:
        """Return paginated job snapshots ordered newest first."""
        with self._lock:
            snapshots = [job.model_copy(deep=True) for job in reversed(self._jobs.values())]

        total = len(snapshots)
        paged = snapshots[offset : offset + limit]
        return VideoJobListResponse(items=paged, total=total, limit=limit, offset=offset)

    def pause_job(self, job_id: str) -> VideoJobResponse:
        """Pause a queued or running job cooperatively."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError("Video job not found.", details={"job_id": job_id})
            if job.status in {"completed", "cancelled", "failed"}:
                raise ConflictError(
                    f"Cannot pause job in terminal status '{job.status}'.",
                    details={"job_id": job_id, "status": job.status},
                )

            pause_event = self._pause_events.get(job_id)
            if pause_event is not None:
                pause_event.clear()

            now = datetime.now(UTC).isoformat()
            updated = job.model_copy(update={"status": "paused", "paused": True, "updated_at": now})
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    def resume_job(self, job_id: str) -> VideoJobResponse:
        """Resume a paused job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError("Video job not found.", details={"job_id": job_id})
            if job.status != "paused":
                raise ConflictError(
                    f"Cannot resume job that is not paused (status '{job.status}').",
                    details={"job_id": job_id, "status": job.status},
                )

            pause_event = self._pause_events.get(job_id)
            if pause_event is not None:
                pause_event.set()

            restored_status = "running" if job_id in self._started_jobs else "queued"
            now = datetime.now(UTC).isoformat()
            updated = job.model_copy(
                update={"status": restored_status, "paused": False, "updated_at": now}
            )
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    def cancel_job(self, job_id: str) -> VideoJobResponse:
        """Request cooperative cancellation for a queued, running, or paused job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise NotFoundError("Video job not found.", details={"job_id": job_id})

            cancel_event = self._cancel_events.get(job_id)
            if cancel_event is not None:
                cancel_event.set()
            pause_event = self._pause_events.get(job_id)
            if pause_event is not None:
                pause_event.set()

            if job.status in {"completed", "cancelled", "failed"}:
                return job.model_copy(deep=True)

            now = datetime.now(UTC).isoformat()
            updates: dict[str, Any] = {"cancel_requested": True, "paused": False, "updated_at": now}
            if job_id not in self._started_jobs:
                updates["status"] = "cancelled"
                updates["completed_at"] = now

            updated = job.model_copy(update=updates)
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    def shutdown(self) -> None:
        """Cancel pending/active jobs and shut down the single-worker executor cleanly."""
        with self._lock:
            self._shutdown_called = True
            for job_id, job in list(self._jobs.items()):
                if job.status in {"queued", "running", "paused"}:
                    cancel_event = self._cancel_events.get(job_id)
                    if cancel_event is not None:
                        cancel_event.set()
                    pause_event = self._pause_events.get(job_id)
                    if pause_event is not None:
                        pause_event.set()
                    if job_id not in self._started_jobs:
                        now = datetime.now(UTC).isoformat()
                        self._jobs[job_id] = job.model_copy(
                            update={
                                "cancel_requested": True,
                                "paused": False,
                                "status": "cancelled",
                                "updated_at": now,
                                "completed_at": now,
                            }
                        )
        self._executor.shutdown(wait=True, cancel_futures=True)


def get_job_service(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> JobService:
    """Return the app-scoped JobService, creating it safely on first access."""
    service: JobService | None = getattr(request.app.state, "job_service", None)
    if service is None:
        with _JOB_STATE_INIT_LOCK:
            service = getattr(request.app.state, "job_service", None)
            if service is None:
                service = JobService(settings=settings, model_manager=model_manager)
                request.app.state.job_service = service
    return service
