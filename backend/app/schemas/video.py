"""Pydantic v2 schemas for frame-by-frame video analysis and background job progress."""

from __future__ import annotations

import re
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

JobStatus = Literal["queued", "running", "paused", "completed", "cancelled", "failed"]
JobType = Literal["video_detection", "video_tracking", "target_tracking"]
TargetStatus = Literal["searching", "active", "lost", "reacquired"]
SelectedHand = Literal["any", "left", "right"]
CANONICAL_FINGER_ORDER: tuple[FingerName, ...] = (
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
)
DEFAULT_DANGER_WATCHLIST: tuple[str, ...] = ("knife", "scissors", "baseball bat")
SUPPORTED_OBJECT_COLORS: tuple[SupportedColor, ...] = (
    "black",
    "white",
    "gray",
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
)
_SUPPORTED_COLOR_SET: frozenset[str] = frozenset(SUPPORTED_OBJECT_COLORS)
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def normalize_seed_bbox(value: Any) -> BoundingBox | None:
    """Normalize dict, `[x1,y1,x2,y2]` list, or `'x1,y1,x2,y2'` string into validated BoundingBox."""
    if value is None or value == "":
        return None
    if isinstance(value, BoundingBox):
        box = value
    elif isinstance(value, str):
        parts = [float(p.strip()) for p in value.split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError("seed_bbox string must contain 4 numbers: x1,y1,x2,y2.")  # noqa: TRY004
        box = BoundingBox(x1=parts[0], y1=parts[1], x2=parts[2], y2=parts[3])
    elif isinstance(value, (list, tuple)):
        if len(value) != 4:
            raise ValueError("seed_bbox list must contain 4 numbers: [x1, y1, x2, y2].")  # noqa: TRY004
        box = BoundingBox(
            x1=float(value[0]),
            y1=float(value[1]),
            x2=float(value[2]),
            y2=float(value[3]),
        )
    elif isinstance(value, dict):
        box = BoundingBox.model_validate(value)
    else:
        raise ValueError("seed_bbox must be a BoundingBox object, 4-element list, or CSV string.")  # noqa: TRY004

    if box.x2 <= box.x1 or box.y2 <= box.y1:
        raise ValueError("seed_bbox must satisfy x2 > x1 and y2 > y1.")
    return box


def normalize_custom_hex_colors(value: Any) -> list[str]:
    """Validate, lowercase, and deduplicate up to 10 `#rrggbb` custom colour strings."""
    if value is None:
        return []
    if isinstance(value, str):
        raw_items: Any = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raise ValueError("custom_hex_colors must be a list of #rrggbb hex strings.")  # noqa: TRY004

    deduped: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        cleaned = str(raw).strip().lower()
        if not cleaned:
            continue
        if not _HEX_COLOR_RE.match(cleaned):
            raise ValueError(
                f"Invalid hex color '{cleaned}' in custom_hex_colors; expected #rrggbb."
            )  # noqa: TRY004
        if cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
            if len(deduped) > 10:
                raise ValueError("custom_hex_colors accepts at most 10 colours.")  # noqa: TRY004
    return deduped


def normalize_custom_color_labels(value: Any) -> dict[str, str]:
    """Normalize optional `#rrggbb -> label` mapping (max 24 chars, sanitized)."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("custom_color_labels must be an object mapping #rrggbb to a label.")  # noqa: TRY004

    cleaned_map: dict[str, str] = {}
    for raw_key, raw_val in value.items():
        hex_key = str(raw_key).strip().lower()
        if not _HEX_COLOR_RE.match(hex_key):
            raise ValueError(
                f"Invalid hex key '{hex_key}' in custom_color_labels; expected #rrggbb."
            )  # noqa: TRY004
        label = " ".join(str(raw_val or "").strip().split())
        if label:
            cleaned_map[hex_key] = label[:24].strip()
    return cleaned_map


def normalize_color_filter(value: Any) -> list[SupportedColor]:
    """Normalize, validate, and deduplicate optional object color filter entries."""
    if value is None:
        return []
    if isinstance(value, str):
        raw_items: Any = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raise ValueError("color_filter must be a list of supported color names.")  # noqa: TRY004

    deduped: list[SupportedColor] = []
    seen: set[str] = set()
    for raw in raw_items:
        cleaned = str(raw).strip().lower()
        if not cleaned:
            continue
        if cleaned not in _SUPPORTED_COLOR_SET:
            raise ValueError(
                f"Unsupported color '{cleaned}' in color_filter. Allowed: {', '.join(SUPPORTED_OBJECT_COLORS)}."
            )  # noqa: TRY004
        if cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)  # type: ignore[arg-type]
    return deduped


def normalize_danger_watchlist(value: Any) -> list[str]:
    """Normalize comma-separated string or sequence into deduplicated lowercase labels."""
    if value is None:
        return []
    if isinstance(value, str):
        raw_items: Any = value.split(",")
    elif isinstance(value, (list, tuple)):
        raw_items = value
    else:
        raise ValueError("danger_watchlist must be a list of class strings.")  # noqa: TRY004
    deduped: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        cleaned = str(raw).strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


def merge_and_order_fingers(
    selected_fingers: list[FingerName] | None,
    selected_finger: FingerName | None,
) -> list[FingerName]:
    """Deduplicate requested fingers preserving canonical order (`thumb`..`pinky`)."""
    chosen: set[FingerName] = set(selected_fingers or ())
    if selected_finger is not None:
        chosen.add(selected_finger)
    return [finger for finger in CANONICAL_FINGER_ORDER if finger in chosen]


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
    include_low_conf: bool = Field(
        default=True,
        description="Whether to run two-tier low-confidence background detection (`dashed ?` boxes).",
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
        description="When True, estimate dominant HSV colour on primary detected objects.",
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
    def _check_detector(self) -> VideoAnalysisRequest:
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


class VideoClassSummaryItem(BaseModel):
    """Per-class video summary aggregated across sampled frames (never summing frame counts)."""

    class_name: str
    source: str = "COCO"
    peak_per_frame: int = Field(ge=0)
    frames_present: int = Field(ge=0)
    max_confidence: float = Field(ge=0.0, le=1.0)
    unique_track_ids: int | None = Field(default=None, ge=0)


class FingerTrackStats(BaseModel):
    """Per-finger tracking metrics aggregated across sampled frames."""

    frames_present: int = Field(default=0, ge=0)
    open_frames: int = Field(default=0, ge=0)
    folded_skipped_frames: int = Field(default=0, ge=0)
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    trail_points: int = Field(default=0, ge=0)


class VideoObjectColorSummary(BaseModel):
    """Per-video summary of detected primary object colours."""

    enabled: bool = False
    filter_colors: list[SupportedColor] = Field(default_factory=list)
    custom_hex_colors: list[str] = Field(default_factory=list)
    custom_color_counts: dict[str, int] = Field(default_factory=dict)
    color_counts: dict[str, int] = Field(default_factory=dict)
    by_class_color: dict[str, dict[str, int]] = Field(default_factory=dict)


class VideoFingerSummary(BaseModel):
    """Per-video summary when 1–5 finger tracking is enabled."""

    hand_filter: SelectedHand = "any"
    only_open_fingers: bool = False
    show_folded_labels: bool = False
    fingers: dict[FingerName, FingerTrackStats] = Field(default_factory=dict)


class VideoPeopleSummary(BaseModel):
    """Per-video MediaPipe face and hand summary across sampled frames."""

    faces_enabled: bool = False
    face_peak_per_frame: int = Field(default=0, ge=0)
    face_frames_present: int = Field(default=0, ge=0)
    face_max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    hands_enabled: bool = False
    hand_peak_per_frame: int = Field(default=0, ge=0)
    hand_frames_present: int = Field(default=0, ge=0)
    hand_max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    hand_zero_frames: int = Field(default=0, ge=0)
    finger_summary: VideoFingerSummary | None = None


class VideoDangerSummary(BaseModel):
    """Per-video potential danger watchlist summary requiring human verification."""

    enabled: bool = False
    watchlist: list[str] = Field(default_factory=list)
    frames_with_hits: int = Field(default=0, ge=0)
    hit_classes: list[str] = Field(default_factory=list)
    peak_per_frame: int = Field(default=0, ge=0)
    max_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    priority_only: bool = False
    priority_suppressed_frames: int = Field(default=0, ge=0)
    deduped_overlap_count: int = Field(default=0, ge=0)
    hysteresis_kept_hits: int = Field(default=0, ge=0)


class FrameDetectionSummary(BaseModel):
    """Per-sampled-frame detection results recorded in the video analysis report."""

    frame_index: int = Field(ge=0)
    timestamp_seconds: float | None = Field(default=None, ge=0.0)
    detection_count: int = Field(ge=0)
    low_conf_count: int = Field(default=0, ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    detections: list[DetectionItem] = Field(default_factory=list)
    low_conf_detections: list[DetectionItem] = Field(default_factory=list)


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
    class_colors: dict[str, str] = Field(default_factory=dict)
    detected_summary: list[VideoClassSummaryItem] = Field(default_factory=list)
    low_conf_summary: list[VideoClassSummaryItem] = Field(default_factory=list)
    people_summary: VideoPeopleSummary = Field(default_factory=VideoPeopleSummary)
    danger_summary: VideoDangerSummary = Field(default_factory=VideoDangerSummary)
    object_color_summary: VideoObjectColorSummary = Field(default_factory=VideoObjectColorSummary)
    only_open_fingers: bool = False
    show_folded_labels: bool = False
    danger_priority_only: bool = False
    smooth_danger_alerts: bool = False
    person_weapon_associations: list[dict[str, Any]] = Field(default_factory=list)
    person_source: Literal["primary_detector", "yolo26n_sequential_pass", "none"] = "none"
    hybrid_tracking: dict[str, Any] | None = None
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    tracker_config: dict[str, Any] = Field(default_factory=dict)
    diagnostics: str | None = None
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
