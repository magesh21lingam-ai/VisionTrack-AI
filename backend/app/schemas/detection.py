"""Pydantic v2 schemas for image object detection requests and responses."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

DetectorModel = Literal["yolo26n", "yoloe26s"]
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
    detector_model: DetectorModel,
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
    """Single detected object produced by YOLO26n inference."""

    class_id: int = Field(ge=0, description="Numeric class index from the model.")
    class_name: str = Field(description="Human-readable class label.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model confidence score.")
    bbox: BoundingBox


class ImageAnalysisRequest(BaseModel):
    """Request parameters for running YOLO26n detection on an uploaded image."""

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
    detector_model: DetectorModel = Field(
        default="yolo26n",
        description="Detector backend: default `yolo26n` or open-vocabulary `yoloe26s`.",
    )
    custom_classes: list[str] | None = Field(
        default=None,
        description="Custom text prompts required when `detector_model` is `yoloe26s`.",
    )

    @field_validator("custom_classes", mode="before")
    @classmethod
    def _normalize_classes(cls, value: Any) -> list[str] | None:
        return normalize_custom_classes(value)

    @model_validator(mode="after")
    def _check_detector(self) -> ImageAnalysisRequest:
        validate_detector_selection(self.detector_model, self.custom_classes)
        return self


class ImageAnalysisResponse(BaseModel):
    """Structured real-model output returned for image object detection."""

    report_id: str = Field(description="Persisted analysis report identifier.")
    media_id: str = Field(description="Analyzed uploaded image identifier.")
    detector_model: DetectorModel = Field(default="yolo26n")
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
    detections: list[DetectionItem] = Field(
        default_factory=list,
        description="Detected bounding boxes, classes, and confidences.",
    )
    annotated_url: str = Field(description="API URL for viewing or downloading the annotated image.")
    created_at: str = Field(description="UTC creation timestamp in ISO-8601 format.")
