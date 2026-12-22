"""Pydantic v2 schemas for image object detection requests and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DetectorModel = Literal["yolo26n", "yoloe26s", "yoloe26s_pf"]
ImageDetectorModel = Literal["yolo26n", "yoloe26s", "yoloe26s_pf", "hybrid"]
SupportedColor = Literal[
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
]
_MAX_CUSTOM_CLASSES = 30
_MAX_CUSTOM_CLASS_LEN = 40


def normalize_custom_classes(value: Any) -> list[str] | None:
    """Trim, drop blanks, and deduplicate custom prompts preserving order and case."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise ValueError("custom_classes must be a list of prompt strings.")  # noqa: TRY004

    deduped: list[str] = []
    seen: set[str] = set()
    for raw in value:
        prompt = str(raw).strip()
        if not prompt:
            continue
        if len(prompt) > _MAX_CUSTOM_CLASS_LEN:
            raise ValueError(
                f"Each custom class prompt must be <= {_MAX_CUSTOM_CLASS_LEN} characters."
            )  # noqa: TRY004
        if prompt not in seen:
            seen.add(prompt)
            deduped.append(prompt)

    if len(deduped) > _MAX_CUSTOM_CLASSES:
        raise ValueError(
            f"custom_classes may contain at most {_MAX_CUSTOM_CLASSES} prompts."
        )  # noqa: TRY004
    return deduped


def validate_detector_selection(
    detector_model: str,
    custom_classes: list[str] | None,
) -> None:
    """Require at least one non-empty prompt when open-vocabulary `yoloe26s` is selected."""
    if detector_model == "yoloe26s" and not custom_classes:
        raise ValueError(
            "custom_classes must contain at least 1 non-empty prompt when detector_model is 'yoloe26s'."
        )


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box in `(x1, y1, x2, y2)` format."""

    x1: float = Field(description="Left pixel coordinate.")
    y1: float = Field(description="Top pixel coordinate.")
    x2: float = Field(description="Right pixel coordinate.")
    y2: float = Field(description="Bottom pixel coordinate.")


class DetectionItem(BaseModel):
    """Single detected object produced by detector inference."""

    class_id: int = Field(ge=0, description="Numeric class index from the model.")
    class_name: str = Field(description="Human-readable class label.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence score.")
    bbox: BoundingBox
    source: str | None = Field(
        default=None,
        description="Optional originating model identifier (e.g. 'yolo26n' or 'yoloe26s_pf').",
    )
    tier: Literal["primary", "low_conf"] | None = Field(
        default=None,
        description="Confidence tier when two-tier scanning is enabled.",
    )
    color: SupportedColor | None = Field(
        default=None,
        description="Optional estimated dominant object colour when object colour detection is enabled.",
    )
    color_share: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of inner-crop pixels matching `color` in [0.0, 1.0].",
    )
    custom_color_hex: str | None = Field(
        default=None,
        description="Optional matched custom `#rrggbb` shade when custom hex matching is enabled.",
    )
    custom_color_label: str | None = Field(
        default=None,
        description="Optional friendly label for `custom_color_hex`.",
    )
    custom_color_share: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Fraction of inner-crop pixels matching `custom_color_hex` in [0.0, 1.0].",
    )
    associated_person_track_id: int | None = Field(
        default=None,
        description="Linked person track ID (`P#id`) when person-weapon association is enabled.",
    )
    associated_person_bbox: list[float] | None = Field(
        default=None,
        description="Linked person bounding box `[x1, y1, x2, y2]` when linked.",
    )
    association_status: Literal["linked", "ambiguous", "unassigned"] | None = Field(
        default=None,
        description="Association link status (`linked`, `ambiguous`, or `unassigned`).",
    )
    association_method: Literal[
        "hand_proximity", "spatial_overlap", "torso_proximity", "temporal_hold", "none"
    ] | None = Field(
        default=None,
        description="Geometry or temporal method used for person-weapon association.",
    )
    association_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalized association score in [0.0, 1.0].",
    )
    candidate_person_track_ids: list[int] = Field(
        default_factory=list,
        description="Candidate person track IDs considered on this frame.",
    )


class ImageAnalysisRequest(BaseModel):
    """Request parameters for running detection on an uploaded image."""

    media_id: str = Field(min_length=1, description="Uploaded image media_id.")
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
    detector_model: ImageDetectorModel = Field(
        default="yolo26n",
        description=(
            "Detector backend: `yolo26n`, `yoloe26s`, `yoloe26s_pf` (4,585 classes), "
            "or `hybrid` (sequential YOLO26n + YOLOE-26s Prompt-Free smart merge)."
        ),
    )
    custom_classes: list[str] | None = Field(
        default=None,
        description="Custom text prompts required when `detector_model` is `yoloe26s` (ignored otherwise).",
    )
    iou_threshold: float = Field(
        default=0.50,
        ge=0.1,
        le=0.95,
        description="IoU threshold for NMS / Hybrid cross-model duplicate suppression.",
    )
    pf_min_conf: float = Field(
        default=0.35,
        gt=0.0,
        le=1.0,
        description="Minimum confidence threshold for YOLOE-26s Prompt-Free detections in Hybrid mode.",
    )
    include_low_conf: bool = Field(
        default=False,
        description="Whether to run a two-tier scan surfacing low-confidence background detections.",
    )
    low_conf_threshold: float = Field(
        default=0.08,
        ge=0.05,
        lt=1.0,
        description="Minimum confidence floor for the low-confidence tier when include_low_conf=True.",
    )
    hybrid_coco_primary_only: bool = Field(
        default=True,
        description="When True in Hybrid mode, skip secondary open-vocab boxes whose class is in YOLO26n's 80 COCO classes.",
    )
    hybrid_max_open_vocab_area_ratio: float = Field(
        default=0.70,
        ge=0.30,
        le=1.0,
        description="Drop secondary open-vocab boxes covering >= this fraction of the image (1.0 disables).",
    )

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> ImageAnalysisRequest:
        validate_detector_selection(self.detector_model, self.custom_classes)
        if self.include_low_conf:
            primary_conf = self.conf_threshold if self.conf_threshold is not None else 0.25
            if self.low_conf_threshold >= primary_conf:
                raise ValueError(
                    "low_conf_threshold must be strictly less than conf_threshold when include_low_conf is True."
                )
        return self


class ImageAnalysisResponse(BaseModel):
    """Structured real-model output returned for image object detection."""

    report_id: str = Field(description="Persisted analysis report identifier.")
    media_id: str = Field(description="Analyzed uploaded image identifier.")
    detector_model: ImageDetectorModel = Field(default="yolo26n")
    custom_classes: list[str] | None = Field(default=None)
    model_name: str = Field(description="YOLO model weight filename used for inference.")
    device: str = Field(description="Compute device used for inference.")
    used_nms: bool = Field(description="Whether NMS post-processing was enabled.")
    image_width: int = Field(ge=1, description="Original image width in pixels.")
    image_height: int = Field(ge=1, description="Original image height in pixels.")
    inference_ms: float = Field(gt=0.0, description="Elapsed model inference duration in milliseconds.")
    detection_count: int = Field(ge=0, description="Total number of detections returned.")
    class_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Per-class detection counts.",
    )
    source_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Per-source detection counts (populated in Hybrid mode or when tagged).",
    )
    hybrid_filtered_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Counts of filtered secondary open-vocab detections in Hybrid mode.",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal runtime warnings (such as Hybrid Prompt-Free fallback notices).",
    )
    include_low_conf: bool = Field(
        default=False,
        description="Whether two-tier low-confidence background scanning was enabled.",
    )
    low_conf_count: int = Field(
        default=0,
        ge=0,
        description="Number of lower-certainty background detections returned.",
    )
    detections: list[DetectionItem] = Field(
        default_factory=list,
        description="Primary detected bounding boxes, classes, and confidences.",
    )
    low_conf_detections: list[DetectionItem] = Field(
        default_factory=list,
        description="Capped list of lower-certainty detections in [low_conf_threshold, conf_threshold).",
    )
    class_colors: dict[str, str] = Field(
        default_factory=dict,
        description="Deterministic collision-free per-frame #RRGGBB colors mapped by normalized lowercase class name.",
    )
    annotated_url: str = Field(description="API URL for viewing or downloading the annotated image.")
    created_at: str = Field(description="UTC creation timestamp in ISO-8601 format.")


class CompositeDetectionItem(BaseModel):
    """Unified detection item produced by the composite Analyze All pipeline."""

    class_id: int | None = Field(default=None, ge=0)
    class_name: str
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Detection probability (None for MediaPipe hand landmarks which lack a detection probability).",
    )
    bbox: BoundingBox
    source: str
    tier: Literal["primary", "low_conf"] = "primary"
    display_label: str | None = None
    handedness: str | None = None
    handedness_score: float | None = Field(default=None, ge=0.0, le=1.0)


class AnalyzeAllRequest(BaseModel):
    """Request parameters for unified sequential CPU image analysis (objects + faint + faces + hands)."""

    media_id: str = Field(min_length=1, description="Uploaded image media_id.")
    confidence: float = Field(default=0.25, ge=0.05, le=0.95)
    include_low_conf: bool = True
    low_conf_threshold: float = Field(default=0.08, ge=0.05, lt=1.0)
    imgsz: int = Field(default=640, ge=32, le=2048)
    use_nms: bool = True
    iou_threshold: float = Field(default=0.50, ge=0.20, le=0.80)
    include_open_vocab: bool = True
    open_vocab_min_conf: float = Field(default=0.35, gt=0.0, le=1.0)
    hybrid_coco_primary_only: bool = True
    hybrid_max_open_vocab_area_ratio: float = Field(default=0.55, ge=0.30, le=1.0)
    include_faces: bool = True
    face_conf: float = Field(default=0.35, ge=0.10, le=0.95)
    include_hands: bool = True
    hand_conf: float = Field(default=0.25, ge=0.10, le=0.95)
    max_hands: int = Field(default=4, ge=1, le=8)
    draw_hand_skeleton: bool = False
    include_hand_text_fallback: bool = True
    hand_text_conf: float = Field(default=0.08, ge=0.05, le=0.90)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> AnalyzeAllRequest:
        if self.include_low_conf and self.low_conf_threshold >= self.confidence:
            raise ValueError(
                "low_conf_threshold must be strictly less than confidence when include_low_conf is True."
            )
        return self


class AnalyzeAllResponse(BaseModel):
    """Composite output marking clear objects, faint background guesses, faces, and hands."""

    report_id: str
    media_id: str
    device: str
    imgsz: int = Field(ge=32)
    used_nms: bool
    confidence: float
    include_low_conf: bool
    low_conf_threshold: float | None = None
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    inference_ms: float = Field(gt=0.0)
    detection_count: int = Field(ge=0)
    object_count: int = Field(ge=0)
    low_conf_count: int = Field(ge=0)
    face_count: int = Field(ge=0)
    hand_count: int = Field(ge=0)
    mediapipe_hand_count: int = Field(default=0, ge=0)
    fallback_hand_count: int = Field(default=0, ge=0)
    class_counts: dict[str, int] = Field(default_factory=dict)
    source_counts: dict[str, int] = Field(default_factory=dict)
    filtered_stats: dict[str, int] = Field(default_factory=dict)
    class_colors: dict[str, str] = Field(default_factory=dict)
    detections: list[CompositeDetectionItem] = Field(default_factory=list)
    low_conf_detections: list[CompositeDetectionItem] = Field(default_factory=list)
    visibility: Any = None
    color: Any = None
    warnings: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    annotated_url: str
    created_at: str
