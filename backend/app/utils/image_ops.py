"""Shared image loading and safe ROI cropping helpers for analysis services."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from app.core.exceptions import BadRequestError
from app.schemas.detection import BoundingBox
from app.services.storage_service import StorageService

if TYPE_CHECKING:
    import numpy as np


def load_uploaded_bgr_image(storage: StorageService, media_id: str) -> tuple[np.ndarray, int, int]:
    """Load an immutable uploaded image as a BGR NumPy array and return `(bgr, width, height)`."""
    import cv2

    record = storage.get_record(media_id)
    if record.media_type != "image":
        raise BadRequestError(
            "This analysis requires an uploaded image.",
            details={"media_id": media_id, "media_type": record.media_type},
        )

    image_path = storage.resolve_file_path("uploads", record.stored_filename)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise BadRequestError("Unable to decode uploaded image file.")

    height, width = int(image.shape[0]), int(image.shape[1])
    return image, width, height


def crop_bgr_region(
    image: np.ndarray,
    roi_bbox: BoundingBox | None,
) -> tuple[np.ndarray, BoundingBox, int, int]:
    """Clamp `roi_bbox` (or full image if None) and return `(crop, clamped_bbox, width_px, height_px)`."""
    img_h, img_w = int(image.shape[0]), int(image.shape[1])
    if roi_bbox is None:
        clamped = BoundingBox(x1=0.0, y1=0.0, x2=float(img_w), y2=float(img_h))
        return image, clamped, img_w, img_h

    if roi_bbox.x2 <= roi_bbox.x1 or roi_bbox.y2 <= roi_bbox.y1:
        raise BadRequestError("ROI bounding box must satisfy x2 > x1 and y2 > y1.")

    ix1 = max(0, min(img_w, int(math.floor(roi_bbox.x1))))
    iy1 = max(0, min(img_h, int(math.floor(roi_bbox.y1))))
    ix2 = max(0, min(img_w, int(math.ceil(roi_bbox.x2))))
    iy2 = max(0, min(img_h, int(math.ceil(roi_bbox.y2))))

    width_px = ix2 - ix1
    height_px = iy2 - iy1
    if width_px < 1 or height_px < 1:
        raise BadRequestError("ROI bounding box falls outside image bounds or is smaller than 1 px.")

    crop = image[iy1:iy2, ix1:ix2]
    clamped = BoundingBox(x1=float(ix1), y1=float(iy1), x2=float(ix2), y2=float(iy2))
    return crop, clamped, width_px, height_px
