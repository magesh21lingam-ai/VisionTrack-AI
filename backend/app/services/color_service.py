"""Approximate HSV colour classification and detection-report colour filtering service."""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.schemas.analysis import (
    ColorAnalyzeRequest,
    ColorAnalyzeResponse,
    ColorFilteredItem,
    ColorFilterRequest,
    ColorFilterResponse,
    ColorShare,
    SupportedColor,
)
from app.schemas.detection import BoundingBox
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import crop_bgr_region, load_uploaded_bgr_image

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

_APPROXIMATE_COLOR_NOTE = (
    "Colour estimation uses HSV thresholding and is approximate; results are affected by "
    "lighting, shadows, white balance, and reflections."
)


def classify_hsv_pixels(crop_bgr: np.ndarray, top_k: int = 3) -> tuple[SupportedColor, list[ColorShare]]:
    """Classify pixels of a BGR crop into approximate HSV colour bins and return top-k shares."""
    import cv2
    import numpy as np

    if crop_bgr is None or crop_bgr.size == 0:
        raise BadRequestError("Cannot classify colour of an empty image region.")

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    total_pixels = int(h.size)
    black_mask = v < 45
    achromatic = (~black_mask) & (s < 45)
    white_mask = achromatic & (v > 185)
    gray_mask = achromatic & (v <= 185)

    chromatic = (~black_mask) & (s >= 45)
    brown_mask = chromatic & (h >= 8) & (h <= 30) & (v < 130)
    rem = chromatic & (~brown_mask)

    counts: dict[SupportedColor, int] = {
        "black": int(np.count_nonzero(black_mask)),
        "white": int(np.count_nonzero(white_mask)),
        "gray": int(np.count_nonzero(gray_mask)),
        "brown": int(np.count_nonzero(brown_mask)),
        "red": int(np.count_nonzero(rem & ((h < 10) | (h >= 170)))),
        "orange": int(np.count_nonzero(rem & (h >= 10) & (h <= 21))),
        "yellow": int(np.count_nonzero(rem & (h >= 22) & (h <= 34))),
        "green": int(np.count_nonzero(rem & (h >= 35) & (h <= 84))),
        "blue": int(np.count_nonzero(rem & (h >= 85) & (h <= 130))),
        "purple": int(np.count_nonzero(rem & (h >= 131) & (h <= 155))),
        "pink": int(np.count_nonzero(rem & (h >= 156) & (h <= 169))),
    }

    non_zero = [
        (color, count)
        for color, count in counts.items()
        if count > 0
    ]
    non_zero.sort(key=lambda pair: (-pair[1], pair[0]))

    if not non_zero:
        return "gray", [ColorShare(color="gray", fraction=1.0)]

    shares = [
        ColorShare(
            color=cast(SupportedColor, color),
            fraction=round(count / float(total_pixels), 4),
        )
        for color, count in non_zero[:top_k]
    ]
    return shares[0].color, shares


class ColorService:
    """Provides approximate dominant colour analysis and object colour filtering."""

    def __init__(
        self,
        settings: Settings,
        storage_service: StorageService,
        report_service: ReportService,
    ) -> None:
        self._settings = settings
        self._storage = storage_service
        self._reports = report_service

    def analyze_image_color(self, request: ColorAnalyzeRequest) -> ColorAnalyzeResponse:
        """Estimate dominant colours on an uploaded image or ROI crop without mutating uploads."""
        image, _img_w, _img_h = load_uploaded_bgr_image(self._storage, request.media_id)
        crop, clamped_bbox, _w, _h = crop_bgr_region(image, request.roi_bbox)
        dominant_color, color_shares = classify_hsv_pixels(crop, top_k=request.top_k)

        return ColorAnalyzeResponse(
            media_id=request.media_id,
            bbox=clamped_bbox,
            dominant_color=dominant_color,
            color_shares=color_shares,
            approximate_note=_APPROXIMATE_COLOR_NOTE,
        )

    def filter_report_by_color(self, request: ColorFilterRequest) -> ColorFilterResponse:
        """Filter detections in an existing `image_detection` report by target colour fraction."""
        import cv2

        self._settings.ensure_directories()
        source_report = self._reports.get_report(request.report_id)
        if source_report.get("report_type") != "image_detection":
            raise BadRequestError(
                "Colour filtering currently supports 'image_detection' reports only.",
                details={"report_type": source_report.get("report_type")},
            )

        media_id = str(source_report.get("media_id", ""))
        image, _img_w, _img_h = load_uploaded_bgr_image(self._storage, media_id)

        class_filter_set: set[str] | None = None
        if request.class_filter:
            cleaned = {item.strip().lower() for item in request.class_filter if item.strip()}
            if cleaned:
                class_filter_set = cleaned

        matches: list[ColorFilteredItem] = []
        non_matches: list[tuple[BoundingBox, str]] = []
        total_inspected = 0

        for det in source_report.get("detections", []):
            cls_name = str(det.get("class_name", "object"))
            if class_filter_set is not None and cls_name.lower() not in class_filter_set:
                continue

            total_inspected += 1
            bbox = BoundingBox.model_validate(det["bbox"])
            crop, clamped_bbox, _w, _h = crop_bgr_region(image, bbox)
            dominant_color, all_shares = classify_hsv_pixels(crop, top_k=11)

            target_fraction = next(
                (share.fraction for share in all_shares if share.color == request.target_color),
                0.0,
            )
            if target_fraction >= request.min_color_fraction:
                matches.append(
                    ColorFilteredItem(
                        class_name=cls_name,
                        confidence=float(det.get("confidence", 0.0)),
                        bbox=clamped_bbox,
                        dominant_color=dominant_color,
                        target_color_fraction=target_fraction,
                        color_shares=all_shares[:5],
                    )
                )
            else:
                non_matches.append((clamped_bbox, cls_name))

        report_id = uuid4().hex
        annotated_url: str | None = None

        if request.save_annotated:
            annotated = image.copy()
            muted = (140, 140, 140)
            for box, cls_name in non_matches:
                cv2.rectangle(
                    annotated,
                    (int(box.x1), int(box.y1)),
                    (int(box.x2), int(box.y2)),
                    muted,
                    1,
                )
                cv2.putText(
                    annotated,
                    cls_name,
                    (int(box.x1), max(14, int(box.y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    muted,
                    1,
                    cv2.LINE_AA,
                )

            highlight = (40, 220, 80)
            for item in matches:
                cv2.rectangle(
                    annotated,
                    (int(item.bbox.x1), int(item.bbox.y1)),
                    (int(item.bbox.x2), int(item.bbox.y2)),
                    highlight,
                    2,
                )
                label = f"{item.class_name} ({request.target_color} {item.target_color_fraction:.0%})"
                cv2.putText(
                    annotated,
                    label,
                    (int(item.bbox.x1), max(18, int(item.bbox.y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    highlight,
                    2,
                    cv2.LINE_AA,
                )

            output_filename = f"{media_id}_{report_id}_color_{request.target_color}.jpg"
            output_path = (self._settings.outputs_dir / output_filename).resolve()
            temp_path = (self._settings.temp_dir / f"{report_id}_color.jpg").resolve()
            try:
                if not cv2.imwrite(str(temp_path), annotated):
                    raise VisionTrackError("Failed to write colour-filtered annotated image.")
                os.replace(temp_path, output_path)
            finally:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
            annotated_url = f"/api/v1/files/outputs/{output_filename}"

        created_at = datetime.now(UTC).isoformat()
        response = ColorFilterResponse(
            report_id=report_id,
            source_report_id=request.report_id,
            media_id=media_id,
            target_color=request.target_color,
            total_inspected=total_inspected,
            match_count=len(matches),
            matches=matches,
            annotated_url=annotated_url,
            approximate_note=_APPROXIMATE_COLOR_NOTE,
            created_at=created_at,
        )

        self._reports.save_report(
            report_id,
            {
                "report_type": "color_filter",
                **response.model_dump(),
            },
        )
        logger.info(
            "Completed colour filter report",
            extra={
                "report_id": report_id,
                "source_report_id": request.report_id,
                "target_color": request.target_color,
                "match_count": len(matches),
            },
        )
        return response
