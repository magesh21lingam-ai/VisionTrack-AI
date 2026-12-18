"""Pydantic v2 schemas for MediaPipe Tasks face detection/privacy and hand/finger analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.detection import BoundingBox

FingerName = Literal["thumb", "index", "middle", "ring", "pinky"]
FingerStatus = Literal["extended", "curled", "uncertain"]


class FaceAnalyzeRequest(BaseModel):
    """Request payload for MediaPipe FaceDetector and optional privacy blur."""

    media_id: str = Field(min_length=1)
    min_detection_confidence: float = Field(default=0.5, gt=0.0, le=1.0)
    min_suppression_threshold: float = Field(default=0.3, gt=0.0, le=1.0)
    blur_faces: bool = False
    blur_style: Literal["gaussian", "pixelate"] = "gaussian"
    blur_strength: int = Field(default=31, ge=3, le=151)
    save_annotated: bool = True

    @field_validator("blur_strength")
    @classmethod
    def _validate_odd_blur_strength(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError("blur_strength must be an odd integer between 3 and 151.")  # noqa: TRY004
        return value


class FaceDetectionItem(BaseModel):
    """Single detected face bounding box and optional detection confidence."""

    score: float | None = Field(default=None, ge=0.0, le=1.0)
    bbox: BoundingBox


class FaceAnalyzeResponse(BaseModel):
    """Structured MediaPipe FaceDetector result with optional privacy blur output."""

    report_id: str
    media_id: str
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    face_count: int = Field(ge=0)
    faces: list[FaceDetectionItem] = Field(default_factory=list)
    blurred: bool
    blur_style: str | None = None
    inference_ms: float = Field(gt=0.0)
    annotated_url: str | None = None
    caveat: str
    created_at: str


class HandAnalyzeRequest(BaseModel):
    """Request payload for MediaPipe HandLandmarker and per-finger state estimation."""

    media_id: str = Field(min_length=1)
    num_hands: int = Field(default=2, ge=1, le=4)
    min_hand_detection_confidence: float = Field(default=0.5, gt=0.0, le=1.0)
    min_hand_presence_confidence: float = Field(default=0.5, gt=0.0, le=1.0)
    min_tracking_confidence: float = Field(default=0.5, gt=0.0, le=1.0)
    save_annotated: bool = True
    include_yoloe_hand_fallback: bool = False
    fallback_conf: float = Field(default=0.08, ge=0.05, le=0.90)


class LandmarkPoint(BaseModel):
    """Normalized and pixel-space hand landmark coordinate."""

    index: int = Field(ge=0, le=20)
    name: str
    x: float
    y: float
    z: float
    px_x: int
    px_y: int


class FingerState(BaseModel):
    """Estimated extension state for a single finger."""

    finger: FingerName
    status: FingerStatus


class HandDetectionItem(BaseModel):
    """Single detected hand with 21 landmarks, handedness, and per-finger states."""

    hand_index: int = Field(ge=0)
    handedness: str | None = None
    handedness_score: float | None = Field(default=None, ge=0.0, le=1.0)
    landmarks: list[LandmarkPoint] = Field(default_factory=list)
    fingers: list[FingerState] = Field(default_factory=list)
    extended_count: int = Field(ge=0, le=5)


class FallbackHandBox(BaseModel):
    """Bounding-box-only blurred or distant hand recovered via YOLOE-26s without landmarks."""

    class_name: str = "hand"
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    source: str = "yoloe26s_hand"


class HandAnalyzeResponse(BaseModel):
    """Structured MediaPipe HandLandmarker analysis output."""

    report_id: str
    media_id: str
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    hand_count: int = Field(ge=0)
    hands: list[HandDetectionItem] = Field(default_factory=list)
    fallback_hand_count: int = Field(default=0, ge=0)
    fallback_hand_boxes: list[FallbackHandBox] = Field(default_factory=list)
    yoloe_fallback_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    inference_ms: float = Field(gt=0.0)
    annotated_url: str | None = None
    caveat: str
    created_at: str
