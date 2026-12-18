"""Shared image loading and safe ROI cropping helpers for analysis services."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from app.core.exceptions import BadRequestError
from app.schemas.detection import BoundingBox, DetectionItem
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


# Deterministic 16-color high-contrast BGR palette (matched 1:1 with frontend `DETECTION_CLASS_PALETTE`).
_DETECTION_PALETTE_BGR: tuple[tuple[int, int, int], ...] = (
    (92, 59, 255),    # #ff3b5c crimson red
    (255, 212, 0),    # #00d4ff electric cyan
    (0, 212, 255),    # #ffd400 bright gold
    (94, 197, 34),    # #22c55e emerald green
    (247, 85, 168),   # #a855f7 vivid purple
    (26, 122, 255),   # #ff7a1a tangerine orange
    (246, 130, 59),   # #3b82f6 cobalt blue
    (153, 72, 236),   # #ec4899 hot pink
    (166, 184, 20),   # #14b8a6 deep teal
    (72, 29, 225),    # #e11d48 ruby rose
    (22, 204, 132),   # #84cc16 lime
    (241, 102, 99),   # #6366f1 indigo
    (11, 158, 245),   # #f59e0b amber
    (212, 182, 6),    # #06b6d4 turquoise
    (239, 70, 217),   # #d946ef fuchsia
    (248, 189, 56),   # #38bdf8 sky blue
)


def _bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return _DETECTION_PALETTE_BGR[0]
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def class_color_index(class_name: str) -> int:
    """Map a class name deterministically (32-bit FNV-1a over UTF-8 bytes) to a palette index."""
    h = 0x811C9DC5
    for byte in class_name.strip().lower().encode("utf-8"):
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % len(_DETECTION_PALETTE_BGR)


def assign_frame_class_colors(class_names: Iterable[str]) -> dict[str, str]:
    """Assign collision-free `#RRGGBB` palette colors for unique classes present in a frame.

    Sorted normalized class names hash via FNV-1a mod 16 and linear-probe unused slots so
    up to 16 distinct classes in the same frame always receive distinct colors.
    """
    unique_names = sorted(
        {str(name).strip().lower() for name in class_names if str(name).strip()}
    )
    palette_size = len(_DETECTION_PALETTE_BGR)
    used_indices: set[int] = set()
    assigned: dict[str, str] = {}

    for norm_name in unique_names:
        start_idx = class_color_index(norm_name)
        chosen_idx = start_idx
        if len(used_indices) < palette_size:
            for offset in range(palette_size):
                cand_idx = (start_idx + offset) % palette_size
                if cand_idx not in used_indices:
                    chosen_idx = cand_idx
                    used_indices.add(cand_idx)
                    break
        assigned[norm_name] = _bgr_to_hex(_DETECTION_PALETTE_BGR[chosen_idx])

    return assigned


def get_class_color_bgr(class_name: str) -> tuple[int, int, int]:
    """Map a class name deterministically (FNV-1a) to a bright BGR color."""
    return _DETECTION_PALETTE_BGR[class_color_index(class_name)]


def _contrast_text_color(bg_bgr: tuple[int, int, int]) -> tuple[int, int, int]:
    """Pick crisp dark or white text based on Rec. 601 background luminance."""
    b, g, r = bg_bgr
    luminance = (0.114 * b + 0.587 * g + 0.299 * r) / 255.0
    return (15, 15, 15) if luminance >= 0.58 else (255, 255, 255)


def rect_intersection_area(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
) -> int:
    """Compute pixel intersection area between two `(x1, y1, x2, y2)` rectangles."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return rect_intersection_area(a, b) > 0


def resolve_pill_rect(
    box_x1: int,
    box_y1: int,
    box_x2: int,
    box_y2: int,
    pill_w: int,
    pill_h: int,
    img_w: int,
    img_h: int,
    placed_pills: Sequence[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    """Place a label pill inside frame bounds, avoiding overlap with already placed pills."""
    max_x = max(0, img_w - pill_w)
    max_y = max(0, img_h - pill_h)
    base_px1 = max(0, min(max_x, box_x1))

    def _clamped_rect(cand_x: int, cand_y: int) -> tuple[int, int, int, int]:
        cx = max(0, min(max_x, cand_x))
        cy = max(0, min(max_y, cand_y))
        return (cx, cy, cx + pill_w, cy + pill_h)

    candidates: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()

    def _add(cand_x: int, cand_y: int) -> None:
        rect = _clamped_rect(cand_x, cand_y)
        if rect not in seen:
            seen.add(rect)
            candidates.append(rect)

    # 1) flush above box top-left, 2) inside box top-left
    if box_y1 - pill_h >= 0:
        _add(base_px1, box_y1 - pill_h)
    _add(base_px1, box_y1)
    # 3) flush below box bottom-left, 4) inside box bottom-left
    if box_y2 + pill_h <= img_h:
        _add(base_px1, box_y2)
    _add(base_px1, box_y2 - pill_h)

    # 5) stepped vertical shifts (upward/downward) + modest horizontal shifts
    step_y = max(4, pill_h + 2)
    step_x = max(8, pill_w // 2)
    horiz_offsets = (0, step_x, -step_x, 2 * step_x, -2 * step_x)
    anchor_ys = [
        y
        for y in (
            box_y1 - pill_h if box_y1 - pill_h >= 0 else box_y1,
            box_y2 if box_y2 + pill_h <= img_h else box_y2 - pill_h,
        )
    ]

    max_k = max(4, min(14, (img_h // step_y) + 1))
    for k in range(1, max_k + 1):
        dy = k * step_y
        for dx in horiz_offsets:
            for anchor_y in anchor_ys:
                _add(base_px1 + dx, anchor_y - dy)
                _add(base_px1 + dx, anchor_y + dy)

    # Also test horizontal shifts on primary anchors if vertical band is tight
    for dx in horiz_offsets[1:]:
        if box_y1 - pill_h >= 0:
            _add(base_px1 + dx, box_y1 - pill_h)
        _add(base_px1 + dx, box_y1)
        if box_y2 + pill_h <= img_h:
            _add(base_px1 + dx, box_y2)
        _add(base_px1 + dx, box_y2 - pill_h)

    best_rect = candidates[0]
    best_overlap: int | None = None
    for cand in candidates:
        overlap_area = sum(rect_intersection_area(cand, prev) for prev in placed_pills)
        if overlap_area == 0:
            return cand
        if best_overlap is None or overlap_area < best_overlap:
            best_overlap = overlap_area
            best_rect = cand

    return best_rect


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    import cv2

    x1, y1 = pt1
    x2, y2 = pt2
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    step = dash_len + gap_len
    pos = 0.0
    while pos < dist:
        start_t = pos / dist
        end_t = min(1.0, (pos + dash_len) / dist)
        sx = int(round(x1 + dx * start_t))
        sy = int(round(y1 + dy * start_t))
        ex = int(round(x1 + dx * end_t))
        ey = int(round(y1 + dy * end_t))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_rectangle(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int,
    dash_len: int = 8,
    gap_len: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    _draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_len, gap_len)
    _draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_len, gap_len)


def _clamp_box_coords(bbox: BoundingBox, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(img_w - 1, int(round(bbox.x1))))
    y1 = max(0, min(img_h - 1, int(round(bbox.y1))))
    x2 = max(0, min(img_w - 1, int(round(bbox.x2))))
    y2 = max(0, min(img_h - 1, int(round(bbox.y2))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _format_detection_label(det: Any, *, is_low_conf: bool = False) -> str:
    custom = getattr(det, "display_label", None)
    if custom:
        return f"{custom} ?" if is_low_conf else str(custom)
    conf = getattr(det, "confidence", None)
    if conf is None:
        return f"{det.class_name} ?" if is_low_conf else str(det.class_name)
    suffix = " ?" if is_low_conf else ""
    return f"{det.class_name} {float(conf) * 100:.1f}%{suffix}"


def draw_detections_overlay(
    frame_bgr: np.ndarray,
    detections: Sequence[Any],
    *,
    low_conf_detections: Sequence[Any] | None = None,
    include_low_conf: bool = False,
    class_colors: dict[str, str] | None = None,
) -> np.ndarray:
    """Render color-coded primary boxes and optional dashed low-conf boxes without mutating input."""
    import cv2

    annotated = frame_bgr.copy()
    low_items = list(low_conf_detections) if (include_low_conf and low_conf_detections) else []
    primary_items = list(detections)
    if not primary_items and not low_items:
        return annotated

    img_h, img_w = int(annotated.shape[0]), int(annotated.shape[1])
    if img_h < 1 or img_w < 1:
        return annotated

    resolved_hex_map = (
        {str(k).strip().lower(): v for k, v in class_colors.items()}
        if class_colors is not None
        else assign_frame_class_colors(
            d.class_name for d in (*primary_items, *low_items)
        )
    )

    def _color_for(class_name: str) -> tuple[int, int, int]:
        hex_val = resolved_hex_map.get(str(class_name).strip().lower())
        if hex_val:
            return _hex_to_bgr(hex_val)
        return get_class_color_bgr(class_name)

    long_side = max(img_h, img_w)
    box_thickness = max(2, min(5, round(long_side / 360)))
    low_thickness = max(1, box_thickness - 1)
    font_scale = max(0.45, min(1.0, long_side / 1350.0))
    low_font_scale = max(0.40, font_scale * 0.88)
    text_thickness = max(1, min(2, round(long_side / 950)))
    pad_x = max(5, round(font_scale * 10))
    pad_y = max(4, round(font_scale * 7))
    low_pad_x = max(4, round(low_font_scale * 8))
    low_pad_y = max(3, round(low_font_scale * 6))
    dash_len = max(6, round(long_side / 90))
    gap_len = max(4, round(long_side / 130))

    sorted_primary = sorted(
        primary_items,
        key=lambda d: float(getattr(d, "confidence", None))
        if getattr(d, "confidence", None) is not None
        else 0.5,
        reverse=True,
    )
    sorted_low = sorted(
        low_items,
        key=lambda d: float(getattr(d, "confidence", None))
        if getattr(d, "confidence", None) is not None
        else 0.0,
        reverse=True,
    )

    primary_draw: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
    for det in sorted_primary:
        x1, y1, x2, y2 = _clamp_box_coords(det.bbox, img_w, img_h)
        color_bgr = _color_for(det.class_name)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, box_thickness)
        label = _format_detection_label(det, is_low_conf=False)
        primary_draw.append((x1, y1, x2, y2, label, color_bgr))

    low_draw: list[tuple[int, int, int, int, str, tuple[int, int, int]]] = []
    for det in sorted_low:
        x1, y1, x2, y2 = _clamp_box_coords(det.bbox, img_w, img_h)
        color_bgr = _color_for(det.class_name)
        _draw_dashed_rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            color_bgr,
            low_thickness,
            dash_len=dash_len,
            gap_len=gap_len,
        )
        label = _format_detection_label(det, is_low_conf=True)
        low_draw.append((x1, y1, x2, y2, label, color_bgr))

    placed_pill_rects: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2, label, color_bgr in primary_draw:
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness
        )
        pill_w = min(img_w, text_w + 2 * pad_x)
        pill_h = min(img_h, text_h + baseline + 2 * pad_y)
        px1, py1, px2, py2 = resolve_pill_rect(
            x1, y1, x2, y2, pill_w, pill_h, img_w, img_h, placed_pill_rects
        )
        placed_pill_rects.append((px1, py1, px2, py2))

        cv2.rectangle(annotated, (px1, py1), (px2, py2), color_bgr, thickness=-1)
        text_color = _contrast_text_color(color_bgr)
        text_x = min(max(0, px1 + pad_x), max(0, img_w - 1))
        text_y = min(max(text_h, py1 + pad_y + text_h), max(0, py2 - 1))
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_color,
            text_thickness,
            cv2.LINE_AA,
        )

    for x1, y1, x2, y2, label, color_bgr in low_draw:
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, low_font_scale, 1
        )
        pill_w = min(img_w, text_w + 2 * low_pad_x)
        pill_h = min(img_h, text_h + baseline + 2 * low_pad_y)
        px1, py1, px2, py2 = resolve_pill_rect(
            x1, y1, x2, y2, pill_w, pill_h, img_w, img_h, placed_pill_rects
        )
        placed_pill_rects.append((px1, py1, px2, py2))

        cv2.rectangle(annotated, (px1, py1), (px2, py2), (24, 30, 38), thickness=-1)
        cv2.rectangle(annotated, (px1, py1), (px2, py2), color_bgr, thickness=1)
        text_x = min(max(0, px1 + low_pad_x), max(0, img_w - 1))
        text_y = min(max(text_h, py1 + low_pad_y + text_h), max(0, py2 - 1))
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            low_font_scale,
            (236, 240, 246),
            1,
            cv2.LINE_AA,
        )

    return annotated
