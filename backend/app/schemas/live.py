"""Pydantic v2 schemas for single-flight browser-webcam Live Monitoring endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.analysis import ThreatAlertRecord

LiveMode = Literal["objects", "fingers", "weapons"]
FingerBinaryState = Literal["OPEN", "FOLDED"]


class LiveModeInfo(BaseModel):
    """Metadata describing an available live monitoring mode and its CPU cost."""

    mode: LiveMode
    label: str
    model_key: str
    performance_note: str
    requires_custom_classes: bool = False


class LiveStatusResponse(BaseModel):
    """Current status of the single-model Live Monitoring engine."""

    max_active_models: int = Field(ge=1)
    active_mode: LiveMode | None = None
    active_model: str | None = None
    loaded_models: list[str] = Field(default_factory=list)
    busy: bool = False
    available_modes: list[LiveModeInfo] = Field(default_factory=list)


class LiveDetectionItem(BaseModel):
    """Single object/weapon detection normalized and pixel-aligned for canvas overlay."""

    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4)
    bbox_norm: list[float] = Field(min_length=4, max_length=4)
    is_potential_danger: bool = False


class LivePoint2D(BaseModel):
    """Normalized `[0.0, 1.0]` 2D hand landmark point."""

    x: float
    y: float


class LiveHandItem(BaseModel):
    """MediaPipe hand detection with 21 landmarks and OPEN/FOLDED finger states."""

    hand_index: int = Field(ge=0)
    handedness: str | None = None
    handedness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox: list[float] = Field(min_length=4, max_length=4)
    bbox_px: list[float] = Field(min_length=4, max_length=4)
    landmarks: list[LivePoint2D] = Field(default_factory=list)
    finger_states: dict[str, FingerBinaryState] = Field(default_factory=dict)
    open_count: int = Field(default=0, ge=0, le=5)
    folded_count: int = Field(default=0, ge=0, le=5)


class LiveFrameResponse(BaseModel):
    """Compact live inference payload returned per webcam frame."""

    frame_width: int = Field(default=0, ge=0)
    frame_height: int = Field(default=0, ge=0)
    mode: LiveMode
    active_model: str | None = None
    inference_ms: float = Field(default=0.0, ge=0.0)
    dropped: bool = False
    reason: str | None = None
    detections: list[LiveDetectionItem] = Field(default_factory=list)
    hands: list[LiveHandItem] = Field(default_factory=list)
    potential_danger_detected: bool = False
    warning: str | None = None


class LiveStopResponse(BaseModel):
    """Result of stopping live monitoring and releasing active model memory."""

    stopped: bool = True
    active_mode: LiveMode | None = None
    unloaded_models: list[str] = Field(default_factory=list)


class LiveSnapshotAlertResponse(BaseModel):
    """Result of persisting a manual/cooldown webcam danger snapshot into the review queue."""

    report_id: str
    media_id: str
    alert: ThreatAlertRecord
    snapshot_url: str
    crop_url: str
