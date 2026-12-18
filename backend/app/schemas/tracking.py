"""Pydantic v2 schemas for multi-object ByteTrack video tracking requests and reports."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.detection import (
    BoundingBox,
    DetectorModel,
    normalize_custom_classes,
    validate_detector_selection,
)


class VideoTrackingRequest(BaseModel):
    """Request payload to queue CPU ByteTrack multi-object tracking on an uploaded video."""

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
        le=10,
        description="Run ByteTrack every Nth frame (1..10).",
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
    draw_trajectories: bool = Field(
        default=True,
        description="Whether to render per-track polyline trajectories on output frames.",
    )
    trajectory_length: int = Field(
        default=30,
        ge=2,
        le=200,
        description="Maximum recent points rendered in live video trajectory overlays.",
    )
    class_filter: list[str] | None = Field(
        default=None,
        description="Optional list of class names to include (case-insensitive).",
    )
    max_stored_points_per_track: int = Field(
        default=300,
        ge=10,
        le=2000,
        description="Maximum trajectory points persisted per track in the JSON report.",
    )
    detector_model: DetectorModel = Field(default="yolo26n")
    custom_classes: list[str] | None = Field(default=None)

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> VideoTrackingRequest:
        validate_detector_selection(self.detector_model, self.custom_classes)
        return self


class TrackedObjectItem(BaseModel):
    """Single tracked object instance with persistent ByteTrack ID."""

    track_id: int
    class_id: int = Field(ge=0)
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    center_x: float
    center_y: float


class TrajectoryPoint(BaseModel):
    """Single center-point sample along an object's trajectory."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    x: float
    y: float


class TrackSummary(BaseModel):
    """Aggregated lifecycle and bounded trajectory for a unique ByteTrack track_id."""

    track_id: int
    class_name: str
    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    first_timestamp_seconds: float = Field(ge=0.0)
    last_timestamp_seconds: float = Field(ge=0.0)
    observation_count: int = Field(ge=1)
    avg_confidence: float = Field(ge=0.0, le=1.0)
    max_confidence: float = Field(ge=0.0, le=1.0)
    last_bbox: BoundingBox
    trajectory: list[TrajectoryPoint] = Field(default_factory=list)


class FrameTrackingSummary(BaseModel):
    """Per-sampled-frame ByteTrack results recorded in the tracking report."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    track_count: int = Field(ge=0)
    tracks: list[TrackedObjectItem] = Field(default_factory=list)
