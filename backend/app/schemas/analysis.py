"""Pydantic v2 schemas for visibility assessment, colour analysis, threat alerts, and enhancement status."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.detection import BoundingBox, SupportedColor

AlertStatus = Literal["pending", "confirmed", "dismissed"]


def _validate_optional_bbox(value: BoundingBox | None) -> BoundingBox | None:
    if value is not None and (value.x2 <= value.x1 or value.y2 <= value.y1):
        raise ValueError("roi_bbox must satisfy x2 > x1 and y2 > y1.")  # noqa: TRY004
    return value


class VisibilityAnalyzeRequest(BaseModel):
    """Request parameters for blur, resolution, lighting, and heuristic obstruction assessment."""

    media_id: str = Field(min_length=1)
    roi_bbox: BoundingBox | None = None
    report_id: str | None = None
    blur_laplacian_threshold: float = Field(default=100.0, gt=0.0)
    min_width_px: int = Field(default=64, ge=1)
    min_height_px: int = Field(default=64, ge=1)
    dark_brightness_threshold: float = Field(default=45.0, ge=0.0, le=255.0)
    bright_brightness_threshold: float = Field(default=215.0, ge=0.0, le=255.0)
    low_contrast_std_threshold: float = Field(default=20.0, ge=0.0)
    obstruction_uniform_ratio_threshold: float = Field(default=0.72, gt=0.0, le=1.0)

    @field_validator("roi_bbox")
    @classmethod
    def _check_roi(cls, value: BoundingBox | None) -> BoundingBox | None:
        return _validate_optional_bbox(value)


class RegionVisibilityResult(BaseModel):
    """Deterministic visibility measurements for a single image or detected object crop."""

    label: str
    bbox: BoundingBox
    width_px: int = Field(ge=1)
    height_px: int = Field(ge=1)
    laplacian_variance: float = Field(ge=0.0)
    mean_brightness: float = Field(ge=0.0, le=255.0)
    contrast_std: float = Field(ge=0.0)
    edge_density: float = Field(ge=0.0, le=1.0)
    uniform_patch_ratio: float = Field(ge=0.0, le=1.0)
    is_blurry: bool
    is_low_resolution: bool
    is_dark: bool
    is_overexposed: bool
    is_low_contrast: bool
    obstruction_suspected: bool
    issues: list[str] = Field(default_factory=list)
    overall_status: Literal["clear", "degraded", "insufficient"]


class VisibilityAnalyzeResponse(BaseModel):
    """Aggregated visibility assessment response saved as a JSON report."""

    report_id: str
    media_id: str
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    source_report_id: str | None = None
    results: list[RegionVisibilityResult] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    created_at: str


class ColorShare(BaseModel):
    """Fractional pixel share belonging to a named colour category."""

    color: SupportedColor
    fraction: float = Field(ge=0.0, le=1.0)


class ColorAnalyzeRequest(BaseModel):
    """Request to estimate dominant colours for an image or ROI crop."""

    media_id: str = Field(min_length=1)
    roi_bbox: BoundingBox | None = None
    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("roi_bbox")
    @classmethod
    def _check_roi(cls, value: BoundingBox | None) -> BoundingBox | None:
        return _validate_optional_bbox(value)


class ColorAnalyzeResponse(BaseModel):
    """Dominant colour estimation result with lighting sensitivity disclaimer."""

    media_id: str
    bbox: BoundingBox
    dominant_color: SupportedColor
    color_shares: list[ColorShare] = Field(default_factory=list)
    approximate_note: str


class ColorFilterRequest(BaseModel):
    """Request to filter detections from an existing image report by dominant crop colour."""

    report_id: str = Field(min_length=1)
    target_color: SupportedColor
    class_filter: list[str] | None = None
    min_color_fraction: float = Field(default=0.2, gt=0.0, le=1.0)
    save_annotated: bool = True


class ColorFilteredItem(BaseModel):
    """Detected object matching the requested colour filter criteria."""

    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    dominant_color: SupportedColor
    target_color_fraction: float = Field(ge=0.0, le=1.0)
    color_shares: list[ColorShare] = Field(default_factory=list)


class ColorFilterResponse(BaseModel):
    """Result of filtering an image detection report by object colour."""

    report_id: str
    source_report_id: str
    media_id: str
    target_color: SupportedColor
    total_inspected: int = Field(ge=0)
    match_count: int = Field(ge=0)
    matches: list[ColorFilteredItem] = Field(default_factory=list)
    annotated_url: str | None = None
    approximate_note: str
    created_at: str


class ThreatAlertRecord(BaseModel):
    """Persisted potential-threat alert awaiting or recording human operator verification."""

    alert_id: str
    source_report_id: str
    media_id: str
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    frame_index: int | None = None
    timestamp_seconds: float | None = None
    associated_person_track_id: int | None = None
    associated_person_bbox: list[float] | None = None
    association_status: Literal["linked", "ambiguous", "unassigned"] | None = None
    association_method: Literal[
        "hand_proximity", "spatial_overlap", "torso_proximity", "temporal_hold", "none"
    ] | None = None
    association_score: float | None = Field(default=None, ge=0.0, le=1.0)
    candidate_person_track_ids: list[int] = Field(default_factory=list)
    status: AlertStatus = "pending"
    reviewer_name: str | None = None
    review_note: str | None = None
    reviewed_at: str | None = None
    created_at: str
    caveat: str


class ThreatAlertEvidenceResponse(BaseModel):
    """Visual evidence metadata and URLs for a persisted potential-threat alert."""

    alert_id: str
    report_id: str
    report_type: str
    frame_index: int | None = None
    timestamp_seconds: float | None = None
    bbox: BoundingBox
    frame_width: int | None = Field(default=None, ge=1)
    frame_height: int | None = Field(default=None, ge=1)
    snapshot_url: str
    crop_url: str
    annotated_media_url: str | None = None
    original_media_url: str | None = None
    source_kind: Literal["original", "annotated", "missing"] = "original"


class ThreatScanRequest(BaseModel):
    """Request parameters to scan an existing detection report against a watchlist."""

    watchlist_classes: list[str] | None = None
    min_confidence: float = Field(default=0.4, gt=0.0, le=1.0)


class ThreatScanResponse(BaseModel):
    """Summary of potential-threat alerts generated and deduplicated from a report."""

    source_report_id: str
    watchlist_classes: list[str]
    min_confidence: float
    created_count: int = Field(ge=0)
    skipped_existing_count: int = Field(ge=0)
    alerts: list[ThreatAlertRecord] = Field(default_factory=list)
    caveat: str


class ThreatAlertReviewRequest(BaseModel):
    """Human operator verification decision for a pending threat alert."""

    decision: Literal["confirmed", "dismissed"]
    reviewer_name: str = Field(min_length=1)
    review_note: str | None = None


class ThreatAlertListResponse(BaseModel):
    """Paginated list of potential-threat alerts."""

    items: list[ThreatAlertRecord] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ThreatConfigResponse(BaseModel):
    """Default COCO-limited watchlist configuration and safety caveat."""

    default_watchlist_classes: list[str]
    caveat: str


class EnhancementStatusResponse(BaseModel):
    """Availability status of optional heavy segmentation/restoration integrations."""

    sam2_enabled: bool
    realesrgan_enabled: bool
    gfpgan_enabled: bool
    available_locally: bool
    notes: list[str] = Field(default_factory=list)


class EnhancementRequest(BaseModel):
    """Request payload for optional image enhancement (disabled by default)."""

    media_id: str = Field(min_length=1)
    mode: Literal["super_resolution", "face_restoration"]
