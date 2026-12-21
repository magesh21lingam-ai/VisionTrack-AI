"""Pydantic v2 schemas for selected-target tracking requests, events, and per-frame states."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.detection import (
    BoundingBox,
    DetectorModel,
    normalize_custom_classes,
    validate_detector_selection,
)

TargetState = Literal["searching", "active", "lost", "reacquired"]


class TargetTrackingRequest(BaseModel):
    """Request payload to queue selected-target tracking on an uploaded video."""

    media_id: str = Field(min_length=1, description="Uploaded video media_id.")
    track_id: int | None = Field(
        default=None,
        ge=0,
        description="Optional existing ByteTrack track ID to lock onto.",
    )
    roi_bbox: BoundingBox | None = Field(
        default=None,
        description="Optional operator-drawn ROI bounding box (x2 > x1, y2 > y1).",
    )
    selection_frame: int = Field(
        default=0,
        ge=0,
        description="Frame index from which target acquisition begins.",
    )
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
        description="Run tracking every Nth frame (1..10).",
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
    draw_trajectory: bool = Field(
        default=True,
        description="Whether to render the selected target trajectory polyline.",
    )
    trajectory_length: int = Field(
        default=60,
        ge=2,
        le=300,
        description="Maximum recent points rendered in the live target trajectory overlay.",
    )
    max_stored_points: int = Field(
        default=500,
        ge=10,
        le=2000,
        description="Maximum target trajectory points persisted in the JSON report.",
    )
    min_selection_iou: float = Field(
        default=0.2,
        gt=0.0,
        le=1.0,
        description="Minimum IoU required to lock onto a detection matching `roi_bbox`.",
    )
    color_similarity_threshold: float = Field(
        default=0.65,
        gt=0.0,
        le=1.0,
        description="Minimum H-S histogram correlation required for reacquisition.",
    )
    reacquisition_max_frames: int = Field(
        default=90,
        ge=1,
        le=1000,
        description="Maximum frame gap allowed while attempting appearance reacquisition.",
    )
    reacquisition_max_distance_ratio: float = Field(
        default=0.35,
        gt=0.0,
        le=1.5,
        description="Maximum center displacement ratio relative to frame diagonal for reacquisition.",
    )
    show_other_tracks: bool = Field(
        default=True,
        description="Whether to draw non-target tracks in dimmed muted gray.",
    )
    track_buffer: int = Field(
        default=45,
        ge=5,
        le=300,
        description="Analyzed frames ByteTrack keeps lost tracks alive.",
    )
    detector_model: DetectorModel = Field(default="yolo26n")
    custom_classes: list[str] | None = Field(default=None)

    @field_validator("roi_bbox")
    @classmethod
    def _validate_roi_bbox(cls, value: BoundingBox | None) -> BoundingBox | None:
        if value is not None and (value.x2 <= value.x1 or value.y2 <= value.y1):
            raise ValueError("roi_bbox must satisfy x2 > x1 and y2 > y1.")  # noqa: TRY004
        return value

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> TargetTrackingRequest:
        validate_detector_selection(self.detector_model, self.custom_classes)
        has_track_id = self.track_id is not None
        has_roi = self.roi_bbox is not None
        if has_track_id == has_roi:
            raise ValueError("Exactly one of 'track_id' or 'roi_bbox' must be provided.")
        return self


class TargetEvent(BaseModel):
    """Logged target state transition or reacquisition event."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    state: TargetState
    track_id: int | None = None
    previous_track_id: int | None = None
    similarity: float | None = None
    detail: str


class TargetFrameSummary(BaseModel):
    """Per-frame selected-target tracking status and geometry."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float = Field(ge=0.0)
    state: TargetState
    active_track_id: int | None = None
    confidence: float | None = None
    bbox: BoundingBox | None = None
    center_x: float | None = None
    center_y: float | None = None
    similarity: float | None = None
