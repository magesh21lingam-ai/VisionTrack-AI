"""Pydantic v2 schemas for multi-object ByteTrack video tracking requests and reports."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.detection import (
    BoundingBox,
    DetectionItem,
    DetectorModel,
    SupportedColor,
    normalize_custom_classes,
    validate_detector_selection,
)
from app.schemas.mediapipe_tasks import FingerName
from app.schemas.video import (
    DEFAULT_DANGER_WATCHLIST,
    SelectedHand,
    merge_and_order_fingers,
    normalize_color_filter,
    normalize_custom_color_labels,
    normalize_custom_hex_colors,
    normalize_danger_watchlist,
    normalize_seed_bbox,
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
    include_low_conf: bool = Field(
        default=True,
        description="Collect and render dashed `?` low-conf candidates without feeding them to ByteTrack.",
    )
    low_conf_threshold: float = Field(
        default=0.08,
        ge=0.05,
        lt=1.0,
        description="Minimum confidence floor for dashed low-confidence background detections.",
    )
    low_conf_cap_per_frame: int = Field(
        default=25,
        ge=1,
        le=100,
        description="Maximum number of low-confidence background boxes kept per sampled frame.",
    )
    include_faces: bool = Field(
        default=False,
        description="Whether to run a sequential MediaPipe FaceDetector pass on sampled frames.",
    )
    include_hands: bool = Field(
        default=False,
        description="Whether to run a sequential MediaPipe HandLandmarker pass on sampled frames.",
    )
    face_conf_threshold: float = Field(
        default=0.35,
        ge=0.1,
        le=0.95,
        description="Minimum confidence threshold for MediaPipe FaceDetector.",
    )
    hand_conf_threshold: float = Field(
        default=0.25,
        ge=0.1,
        le=0.95,
        description="Minimum detection/presence confidence for MediaPipe HandLandmarker.",
    )
    max_hands: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum number of hands MediaPipe HandLandmarker searches for per frame.",
    )
    track_buffer: int = Field(
        default=45,
        ge=5,
        le=300,
        description=(
            "Analyzed frames ByteTrack keeps lost tracks alive. Higher tolerates brief occlusions "
            "but increases ID-switch risk in crowds."
        ),
    )
    selected_fingers: list[FingerName] = Field(
        default_factory=list,
        description=(
            "Optional list of 1–5 fingers to highlight and track (`thumb`..`pinky`). "
            "Empty list = normal full-hand drawing. Auto-enables `include_hands=True` when omitted."
        ),
    )
    selected_finger: FingerName | None = Field(
        default=None,
        description="Backwards-compatible single-finger alias merged into `selected_fingers`.",
    )
    selected_hand: SelectedHand = Field(
        default="any",
        description="Optional handedness filter ('any', 'left', or 'right'). Mirrored video can swap Left/Right labels.",
    )
    draw_finger_trail: bool = Field(
        default=True,
        description="Whether to draw independent sliding fingertip trails for selected fingers.",
    )
    only_open_fingers: bool = Field(
        default=False,
        description="When True, only track/highlight selected fingers that evaluate as open (skip folded).",
    )
    show_folded_labels: bool = Field(
        default=False,
        description="When True, label open fingers `<finger> · OPEN` and folded fingers `<finger> · FOLDED`.",
    )
    danger_highlight_enabled: bool = Field(
        default=False,
        description="When True, highlight matching primary detections in red as POTENTIAL DANGER for verification.",
    )
    danger_watchlist: list[str] = Field(
        default_factory=list,
        description="Lowercase class names to highlight; empty falls back to default COCO watchlist when enabled.",
    )
    danger_min_conf: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="Optional minimum confidence for danger watchlist highlighting (defaults to conf_threshold).",
    )
    danger_priority_only: bool = Field(
        default=False,
        description=(
            "When True with danger_highlight_enabled, suppress non-weapon overlays on frames "
            "containing a watchlist hit so red danger detections take visual priority."
        ),
    )
    smooth_danger_alerts: bool = Field(
        default=False,
        description=(
            "When True, apply class-agnostic box deduplication, tracked danger hysteresis, "
            "and a short hold on the POTENTIAL DANGER banner."
        ),
    )
    danger_banner_hold_steps: int = Field(
        default=4,
        ge=0,
        le=15,
        description="Analyzed steps to keep showing the POTENTIAL DANGER banner after the last hit.",
    )
    danger_keep_conf: float | None = Field(
        default=None,
        gt=0.0,
        le=0.95,
        description="Lower hysteresis confidence threshold for active danger track IDs when smooth_danger_alerts is True.",
    )
    object_color_enabled: bool = Field(
        default=False,
        description="When True, estimate dominant HSV colour on primary tracked objects.",
    )
    color_filter: list[SupportedColor] = Field(
        default_factory=list,
        description="Optional list of colours to keep; non-empty auto-enables object_color_enabled.",
    )
    custom_hex_colors: list[str] = Field(
        default_factory=list,
        description="Optional list of up to 10 `#rrggbb` target colours; non-empty auto-enables object_color_enabled.",
    )
    custom_color_labels: dict[str, str] = Field(
        default_factory=dict,
        description="Optional map of lowercase `#rrggbb` hex colour to friendly label (max 24 chars).",
    )
    custom_color_min_share: float = Field(
        default=0.15,
        ge=0.05,
        le=0.90,
        description="Minimum inner-crop pixel fraction required to match a custom hex colour.",
    )
    associate_person_weapon: bool = Field(
        default=False,
        description="When True, associate flagged weapon/danger detections to likely owning person tracks.",
    )
    association_min_score: float = Field(
        default=0.25,
        ge=0.05,
        le=0.95,
        description="Minimum score in [0.05, 0.95] required to link a weapon to a person track.",
    )
    hybrid_contrast_mode: bool = Field(
        default=False,
        description="When True, run opt-in bidirectional YOLOE + OpenCV local-contrast dark-object tracker.",
    )
    hybrid_reacq_conf: float = Field(default=0.12, ge=0.05, le=0.95)
    hybrid_yoloe_every: int = Field(default=3, ge=1, le=30)
    hybrid_local_delta: float = Field(default=20.0, ge=1.0, le=100.0)
    hybrid_min_contrast: float = Field(default=28.0, ge=1.0, le=150.0)
    hybrid_reacq_contrast: float = Field(default=38.0, ge=1.0, le=150.0)
    hybrid_min_area: int = Field(default=10, ge=1, le=10000)
    hybrid_reacq_min_area: int = Field(default=28, ge=1, le=10000)
    hybrid_global_after_missed: int = Field(default=2, ge=1, le=60)
    hybrid_ignore_top_frac: float = Field(default=0.15, ge=0.0, le=0.50)
    hybrid_exclude_sky_horizon: bool = Field(default=True)
    hybrid_sky_margin_frac: float = Field(default=0.08, ge=0.0, le=0.35)
    hybrid_skip_top_start_s: float = Field(default=0.0, ge=0.0, le=60.0)
    hybrid_anchor_skip_start_s: float | None = Field(default=None, ge=0.0, le=120.0)
    seed_sec: float | None = Field(default=None, ge=0.0)
    seed_bbox: BoundingBox | None = None

    @field_validator("seed_bbox", mode="before")
    @classmethod
    def _normalize_seed_bbox(cls, value: Any) -> BoundingBox | None:
        return normalize_seed_bbox(value)

    @field_validator("custom_hex_colors", mode="before")
    @classmethod
    def _normalize_custom_hex(cls, value: Any) -> list[str]:
        return normalize_custom_hex_colors(value)

    @field_validator("custom_color_labels", mode="before")
    @classmethod
    def _normalize_custom_labels(cls, value: Any) -> dict[str, str]:
        return normalize_custom_color_labels(value)

    @field_validator("color_filter", mode="before")
    @classmethod
    def _normalize_color_filter(cls, value: Any) -> list[SupportedColor]:
        return normalize_color_filter(value)

    @field_validator("danger_watchlist", mode="before")
    @classmethod
    def _normalize_watchlist(cls, value: Any) -> list[str]:
        return normalize_danger_watchlist(value)

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> VideoTrackingRequest:
        if self.hybrid_contrast_mode:
            if not self.custom_classes:
                self.custom_classes = ["wheel"]
            self.detector_model = "yoloe26s"
            self.include_low_conf = False
            if self.seed_sec is not None and self.seed_bbox is None:
                raise ValueError("seed_bbox is required when seed_sec is specified.")
        validate_detector_selection(self.detector_model, self.custom_classes)
        effective_conf = self.conf_threshold if self.conf_threshold is not None else 0.25
        if self.include_low_conf and self.low_conf_threshold >= effective_conf:
            raise ValueError(
                "low_conf_threshold must be strictly less than conf_threshold when include_low_conf is True."
            )
        self.selected_fingers = merge_and_order_fingers(
            self.selected_fingers, self.selected_finger
        )
        if self.selected_fingers and not self.include_hands:
            if "include_hands" in self.model_fields_set:
                raise ValueError("include_hands must be True when selected fingers are specified.")
            self.include_hands = True
        if self.danger_highlight_enabled and not self.danger_watchlist:
            self.danger_watchlist = list(DEFAULT_DANGER_WATCHLIST)
        if (self.color_filter or self.custom_hex_colors) and not self.object_color_enabled:
            self.object_color_enabled = True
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
    color: SupportedColor | None = None
    color_share: float | None = Field(default=None, ge=0.0, le=1.0)
    custom_color_hex: str | None = None
    custom_color_label: str | None = None
    custom_color_share: float | None = Field(default=None, ge=0.0, le=1.0)
    associated_person_track_id: int | None = None
    associated_person_bbox: list[float] | None = None
    association_status: Literal["linked", "ambiguous", "unassigned"] | None = None
    association_method: Literal[
        "hand_proximity", "spatial_overlap", "torso_proximity", "temporal_hold", "none"
    ] | None = None
    association_score: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_person_track_ids: list[int] = Field(default_factory=list)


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
    low_conf_count: int = Field(default=0, ge=0)
    tracks: list[TrackedObjectItem] = Field(default_factory=list)
    low_conf_detections: list[DetectionItem] = Field(default_factory=list)
