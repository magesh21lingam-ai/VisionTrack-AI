"""Deterministic image visibility assessment for blur, resolution, lighting, and heuristic obstruction."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError
from app.schemas.analysis import (
    RegionVisibilityResult,
    VisibilityAnalyzeRequest,
    VisibilityAnalyzeResponse,
)
from app.schemas.detection import BoundingBox
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import crop_bgr_region, load_uploaded_bgr_image

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

_VISIBILITY_NOTES: list[str] = [
    "Obstruction detection is a heuristic estimate based on 4x4 uniform-patch ratio and Canny edge density, not semantic occlusion segmentation.",
    "Visibility assessment preserves original media unchanged and never claims obscured or missing details can be recovered.",
]


def assess_region_visibility(
    crop_bgr: np.ndarray,
    *,
    label: str,
    bbox: BoundingBox,
    blur_laplacian_threshold: float = 100.0,
    min_width_px: int = 64,
    min_height_px: int = 64,
    dark_brightness_threshold: float = 45.0,
    bright_brightness_threshold: float = 215.0,
    low_contrast_std_threshold: float = 20.0,
    obstruction_uniform_ratio_threshold: float = 0.72,
) -> RegionVisibilityResult:
    """Compute blur, resolution, lighting, contrast, and heuristic obstruction metrics on a crop."""
    import cv2
    import numpy as np

    height_px, width_px = int(crop_bgr.shape[0]), int(crop_bgr.shape[1])
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    laplacian_variance = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 3)
    mean_brightness = round(float(np.mean(gray)), 3)
    contrast_std = round(float(np.std(gray)), 3)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = round(float(np.count_nonzero(edges)) / float(max(1, gray.size)), 4)

    if width_px >= 32 and height_px >= 32:
        uniform_count = 0
        total_patches = 0
        for row_block in np.array_split(gray, 4, axis=0):
            for patch in np.array_split(row_block, 4, axis=1):
                total_patches += 1
                if float(np.std(patch)) < 6.0:
                    uniform_count += 1
        uniform_patch_ratio = round(uniform_count / float(max(1, total_patches)), 4)
    else:
        uniform_patch_ratio = 0.0

    is_blurry = laplacian_variance < blur_laplacian_threshold
    is_low_resolution = width_px < min_width_px or height_px < min_height_px
    is_dark = mean_brightness < dark_brightness_threshold
    is_overexposed = mean_brightness > bright_brightness_threshold
    is_low_contrast = contrast_std < low_contrast_std_threshold
    obstruction_suspected = (
        not is_low_resolution
        and width_px >= 32
        and height_px >= 32
        and uniform_patch_ratio >= obstruction_uniform_ratio_threshold
        and edge_density < 0.08
    )

    issues: list[str] = []
    if is_blurry:
        issues.append("blur")
    if is_low_resolution:
        issues.append("low_resolution")
    if is_dark:
        issues.append("dark")
    if is_overexposed:
        issues.append("overexposed")
    if is_low_contrast:
        issues.append("low_contrast")
    if obstruction_suspected:
        issues.append("possible_obstruction")

    overall_status: Literal["clear", "degraded", "insufficient"]
    if not issues:
        overall_status = "clear"
    elif is_low_resolution or (is_blurry and obstruction_suspected):
        overall_status = "insufficient"
    else:
        overall_status = "degraded"

    return RegionVisibilityResult(
        label=label,
        bbox=bbox,
        width_px=width_px,
        height_px=height_px,
        laplacian_variance=laplacian_variance,
        mean_brightness=mean_brightness,
        contrast_std=contrast_std,
        edge_density=edge_density,
        uniform_patch_ratio=uniform_patch_ratio,
        is_blurry=is_blurry,
        is_low_resolution=is_low_resolution,
        is_dark=is_dark,
        is_overexposed=is_overexposed,
        is_low_contrast=is_low_contrast,
        obstruction_suspected=obstruction_suspected,
        issues=issues,
        overall_status=overall_status,
    )


class VisibilityService:
    """Assesses image, ROI, or detected-crop visibility without altering source uploads."""

    def __init__(
        self,
        settings: Settings,
        storage_service: StorageService,
        report_service: ReportService,
    ) -> None:
        self._settings = settings
        self._storage = storage_service
        self._reports = report_service

    def analyze_visibility(self, request: VisibilityAnalyzeRequest) -> VisibilityAnalyzeResponse:
        """Analyze visibility metrics across requested image regions and save a JSON report."""
        self._settings.ensure_directories()
        image, img_w, img_h = load_uploaded_bgr_image(self._storage, request.media_id)

        regions: list[tuple[str, BoundingBox | None]] = []
        if request.report_id is not None:
            source_report = self._reports.get_report(request.report_id)
            if source_report.get("media_id") != request.media_id:
                raise BadRequestError(
                    "Source report does not belong to the requested media_id.",
                    details={"report_id": request.report_id, "media_id": request.media_id},
                )
            if source_report.get("report_type") != "image_detection":
                raise BadRequestError(
                    "Visibility report assessment supports 'image_detection' reports only.",
                    details={"report_type": source_report.get("report_type")},
                )
            for idx, det in enumerate(source_report.get("detections", [])):
                bbox = BoundingBox.model_validate(det["bbox"])
                cls_name = str(det.get("class_name", "object"))
                regions.append((f"{cls_name} #{idx + 1}", bbox))

        if request.roi_bbox is not None:
            regions.append(("roi", request.roi_bbox))
        elif request.report_id is None:
            regions.append(("full_image", None))

        results: list[RegionVisibilityResult] = []
        for label, bbox in regions:
            crop, clamped_bbox, _w, _h = crop_bgr_region(image, bbox)
            results.append(
                assess_region_visibility(
                    crop,
                    label=label,
                    bbox=clamped_bbox,
                    blur_laplacian_threshold=request.blur_laplacian_threshold,
                    min_width_px=request.min_width_px,
                    min_height_px=request.min_height_px,
                    dark_brightness_threshold=request.dark_brightness_threshold,
                    bright_brightness_threshold=request.bright_brightness_threshold,
                    low_contrast_std_threshold=request.low_contrast_std_threshold,
                    obstruction_uniform_ratio_threshold=request.obstruction_uniform_ratio_threshold,
                )
            )

        report_id = uuid4().hex
        created_at = datetime.now(UTC).isoformat()
        response = VisibilityAnalyzeResponse(
            report_id=report_id,
            media_id=request.media_id,
            image_width=img_w,
            image_height=img_h,
            source_report_id=request.report_id,
            results=results,
            notes=list(_VISIBILITY_NOTES),
            created_at=created_at,
        )

        self._reports.save_report(
            report_id,
            {
                "report_type": "visibility_assessment",
                **response.model_dump(),
            },
        )
        logger.info(
            "Completed visibility assessment",
            extra={"report_id": report_id, "media_id": request.media_id, "regions": len(results)},
        )
        return response
