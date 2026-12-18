"""Pydantic v2 schemas for frame-by-frame video analysis and background job progress."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.detection import (
    DetectionItem,
    DetectorModel,
    normalize_custom_classes,
    validate_detector_selection,
)

JobStatus = Literal["queued", "running", "paused", "completed", "cancelled", "failed"]
JobType = Literal["video_detection", "video_tracking", "target_tracking"]
TargetStatus = Literal["searching", "active", "lost", "reacquired"]


class VideoAnalysisRequest(BaseModel):
    """Request payload to queue CPU video detection on an uploaded video."""

    media_id: str = Field(min_length=1, description="Uploaded video media_id.")
    conf_threshold: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional confidence threshold override in (0.0, 1.0].",
    )
    imgsz: int | None = Field(
        default=None,
        ge=32,
        le=2048,
        description="Optional inference input size override (>= 32).",
    )
    use_nms: bool = Field(
        default=False,
        description="Whether to use NMS post-processing instead of YOLO26n's native NMS-free head.",
    )
    frame_stride: int = Field(
        default=1,
        ge=1,
        le=30,
        description="Run YOLO inference every Nth frame and propagate boxes on intermediate frames.",
    )
    max_frames: int | None = Field(
        default=None,
        ge=1,
        description="Optional maximum number of frames to process from the video.",
    )
    preferred_codec: str | None = Field(
        default=None,
        description="Optional preferred output codec (avc1, H264, VP80, or mp4v).",
    )
    detector_model: DetectorModel = Field(default="yolo26n")
    custom_classes: list[str] | None = Field(default=None)

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> VideoAnalysisRequest:
        validate_detector_selection(self.detector_model, self.custom_classes)
        return self


class FrameDetectionSummary(BaseModel):
    """Per-sampled-frame detection results recorded in the video analysis report."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0.0)
    detection_count: int = Field(ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    detections: list[DetectionItem] = Field(default_factory=list)


class VideoJobResponse(BaseModel):
    """Live status and outcome metadata for a background video analysis job."""

    job_id: str
    media_id: str
    job_type: JobType = "video_detection"
    status: JobStatus
    report_id: str | None = None
    processed_frames: int = Field(default=0, ge=0)
    sampled_frames: int = Field(default=0, ge=0)
    total_frames: int | None = Field(default=None, ge=0)
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    fps_effective: float | None = Field(default=None, ge=0.0)
    elapsed_seconds: float = Field(default=0.0, ge=0.0)
    cancel_requested: bool = False
    paused: bool = False
    target_status: TargetStatus | None = None
    codec_used: str | None = None
    backend_used: str | None = None
    output_url: str | None = None
    playback_warning: str | None = None
    error: str | None = None
    created_at: str
    updated_at: str
    completed_at: str | None = None


class VideoJobListResponse(BaseModel):
    """Paginated list of video analysis jobs."""

    items: list[VideoJobResponse] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
