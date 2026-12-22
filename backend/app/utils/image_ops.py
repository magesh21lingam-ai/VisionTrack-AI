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


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert a `#RRGGBB` hex string to an OpenCV `(B, G, R)` tuple."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        return _DETECTION_PALETTE_BGR[0]
    r = int(cleaned[0:2], 16)
    g = int(cleaned[2:4], 16)
    b = int(cleaned[4:6], 16)
    return (b, g, r)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    return hex_to_bgr(hex_color)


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


def extract_xyxy(bbox: Any) -> tuple[float, float, float, float]:
    """Normalize a BoundingBox, mapping, or 4-element sequence into ordered `(x1, y1, x2, y2)` floats."""
    if hasattr(bbox, "x1"):
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
    elif isinstance(bbox, dict):
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
    else:
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox[0], bbox[1], bbox[2], bbox[3]
    x1, x2 = float(raw_x1), float(raw_x2)
    y1, y2 = float(raw_y1), float(raw_y2)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def box_intersection_area_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute continuous intersection area between two `(x1, y1, x2, y2)` float boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def point_to_box_distance_xyxy(
    px: float,
    py: float,
    box: tuple[float, float, float, float],
) -> float:
    """Compute Euclidean distance from `(px, py)` to the closest point inside/on `box`."""
    dx = max(box[0] - px, 0.0, px - box[2])
    dy = max(box[1] - py, 0.0, py - box[3])
    return math.hypot(dx, dy)


def box_to_box_distance_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute minimum Euclidean distance between two axis-aligned `(x1, y1, x2, y2)` boxes."""
    dx = max(0.0, box_a[0] - box_b[2], box_b[0] - box_a[2])
    dy = max(0.0, box_a[1] - box_b[3], box_b[1] - box_a[3])
    return math.hypot(dx, dy)


def draw_person_weapon_links_overlay(
    frame_bgr: np.ndarray,
    links: Sequence[Any],
) -> np.ndarray:
    """Draw subtle dashed linked-person highlights and weapon-to-holder connector lines."""
    import cv2

    if not links:
        return frame_bgr

    img_h, img_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if img_h < 2 or img_w < 2:
        return frame_bgr

    annotated = frame_bgr.copy()
    long_side = max(img_h, img_w)
    person_thickness = max(1, min(2, round(long_side / 540)))
    line_thickness = max(1, min(2, round(long_side / 600)))
    font_scale = max(0.38, min(0.65, long_side / 1650.0))
    dash_len = max(6, round(long_side / 100))
    gap_len = max(5, round(long_side / 130))
    highlight_bgr = (36, 190, 245)  # Warm amber for unconfirmed holder indicator
    connector_bgr = (0, 212, 255)   # Crisp gold connector line

    drawn_persons: set[int | tuple[int, int, int, int]] = set()

    for link in links:
        if isinstance(link, dict):
            w_bbox_raw = link.get("weapon_bbox")
            p_bbox_raw = link.get("person_bbox")
            person_tid = link.get("person_track_id")
            hand_anchor = link.get("hand_anchor")
        else:
            w_bbox_raw = getattr(link, "weapon_bbox", None)
            p_bbox_raw = getattr(link, "person_bbox", None)
            person_tid = getattr(link, "person_track_id", None)
            hand_anchor = getattr(link, "hand_anchor", None)

        if w_bbox_raw is None or p_bbox_raw is None:
            continue

        wx1, wy1, wx2, wy2 = extract_xyxy(w_bbox_raw)
        px1, py1, px2, py2 = extract_xyxy(p_bbox_raw)
        c_px1 = max(0, min(img_w - 1, int(round(px1))))
        c_py1 = max(0, min(img_h - 1, int(round(py1))))
        c_px2 = max(0, min(img_w - 1, int(round(px2))))
        c_py2 = max(0, min(img_h - 1, int(round(py2))))

        person_key: int | tuple[int, int, int, int] = (
            int(person_tid) if person_tid is not None else (c_px1, c_py1, c_px2, c_py2)
        )
        if person_key not in drawn_persons:
            drawn_persons.add(person_key)
            _draw_dashed_rectangle(
                annotated,
                (c_px1, c_py1),
                (c_px2, c_py2),
                highlight_bgr,
                person_thickness,
                dash_len=dash_len,
                gap_len=gap_len,
            )
            tag_label = f"Possible holder P#{person_tid}" if person_tid is not None else "Possible holder"
            (tw, th), base = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            pad_px = 4
            pad_py = 3
            pill_w = min(img_w, tw + 2 * pad_px)
            pill_h = min(img_h, th + base + 2 * pad_py)
            tx1 = max(0, min(img_w - pill_w, c_px1))
            ty1 = max(0, min(img_h - pill_h, c_py1 - pill_h if c_py1 >= pill_h else c_py1))
            cv2.rectangle(annotated, (tx1, ty1), (tx1 + pill_w, ty1 + pill_h), (28, 36, 48), thickness=-1)
            cv2.rectangle(annotated, (tx1, ty1), (tx1 + pill_w, ty1 + pill_h), highlight_bgr, thickness=1)
            cv2.putText(
                annotated,
                tag_label,
                (min(img_w - 1, tx1 + pad_px), min(img_h - 1, ty1 + pad_py + th)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (245, 224, 150),
                1,
                cv2.LINE_AA,
            )

        wcx = max(0, min(img_w - 1, int(round((wx1 + wx2) * 0.5))))
        wcy = max(0, min(img_h - 1, int(round((wy1 + wy2) * 0.5))))
        if hand_anchor is not None:
            ax = max(0, min(img_w - 1, int(round(float(hand_anchor[0])))))
            ay = max(0, min(img_h - 1, int(round(float(hand_anchor[1])))))
        else:
            ax = max(0, min(img_w - 1, int(round((px1 + px2) * 0.5))))
            ay = max(0, min(img_h - 1, int(round(py1 + 0.35 * max(0.0, py2 - py1)))))

        cv2.line(annotated, (wcx, wcy), (ax, ay), connector_bgr, line_thickness, cv2.LINE_AA)
        cv2.circle(annotated, (wcx, wcy), max(2, line_thickness + 1), (0, 0, 230), -1, cv2.LINE_AA)
        cv2.circle(annotated, (ax, ay), max(2, line_thickness + 1), connector_bgr, -1, cv2.LINE_AA)

    return annotated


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
    danger_banner: str | None = None,
) -> np.ndarray:
    """Render color-coded primary boxes, optional danger overrides/banner, and dashed low-conf boxes."""
    import cv2

    annotated = frame_bgr.copy()
    low_items = list(low_conf_detections) if (include_low_conf and low_conf_detections) else []
    primary_items = list(detections)
    if not primary_items and not low_items and not danger_banner:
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
        key=lambda d: (
            1 if getattr(d, "is_danger_hit", False) or getattr(d, "color_override", None) == (0, 0, 230) else 0,
            float(getattr(d, "confidence", None))
            if getattr(d, "confidence", None) is not None
            else 0.5,
        ),
    )
    # Draw non-danger boxes first and danger hits last so red boxes render highest in z-order;
    # collect pills with danger hits prioritized first for label placement.
    non_danger_items = [
        d for d in sorted_primary
        if not (getattr(d, "is_danger_hit", False) or getattr(d, "color_override", None) == (0, 0, 230))
    ]
    danger_items = [
        d for d in sorted_primary
        if (getattr(d, "is_danger_hit", False) or getattr(d, "color_override", None) == (0, 0, 230))
    ]
    # Keep high-confidence ordering within each group.
    non_danger_items.sort(
        key=lambda d: (
            1 if getattr(d, "is_muted_overlay", False) else 0,
            -(float(getattr(d, "confidence", None)) if getattr(d, "confidence", None) is not None else 0.5),
        )
    )
    danger_items.sort(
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

    non_danger_draw: list[tuple[int, int, int, int, str, tuple[int, int, int], bool]] = []
    danger_draw: list[tuple[int, int, int, int, str, tuple[int, int, int], bool]] = []
    for det in non_danger_items:
        x1, y1, x2, y2 = _clamp_box_coords(det.bbox, img_w, img_h)
        is_muted = bool(getattr(det, "is_muted_overlay", False))
        color_bgr = (
            getattr(det, "color_override", None)
            or ((128, 118, 108) if is_muted else _color_for(det.class_name))
        )
        thickness = int(getattr(det, "thickness_override", 0) or (1 if is_muted else box_thickness))
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, thickness)
        label = _format_detection_label(det, is_low_conf=False)
        non_danger_draw.append((x1, y1, x2, y2, label, color_bgr, is_muted))

    for det in danger_items:
        x1, y1, x2, y2 = _clamp_box_coords(det.bbox, img_w, img_h)
        color_bgr = getattr(det, "color_override", None) or (0, 0, 230)
        thickness = int(getattr(det, "thickness_override", 0) or box_thickness)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, thickness)
        label = _format_detection_label(det, is_low_conf=False)
        danger_draw.append((x1, y1, x2, y2, label, color_bgr, False))

    primary_draw = [*danger_draw, *non_danger_draw]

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
    if danger_banner:
        banner_scale = max(0.50, min(0.95, font_scale * 1.05))
        banner_thick = max(1, min(2, text_thickness + 1))
        (b_w, b_h), b_base = cv2.getTextSize(
            danger_banner, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, banner_thick
        )
        b_pad_x = max(8, pad_x + 2)
        b_pad_y = max(5, pad_y + 1)
        bx1 = min(10, max(0, img_w - 1))
        by1 = min(10, max(0, img_h - 1))
        bx2 = min(img_w, bx1 + b_w + 2 * b_pad_x)
        by2 = min(img_h, by1 + b_h + b_base + 2 * b_pad_y)
        if bx2 > bx1 and by2 > by1:
            placed_pill_rects.append((bx1, by1, bx2, by2))
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 0, 190), thickness=-1)
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 0, 255), thickness=1)
            cv2.putText(
                annotated,
                danger_banner,
                (bx1 + b_pad_x, min(img_h - 1, by1 + b_pad_y + b_h)),
                cv2.FONT_HERSHEY_SIMPLEX,
                banner_scale,
                (255, 255, 255),
                banner_thick,
                cv2.LINE_AA,
            )
    for x1, y1, x2, y2, label, color_bgr, is_muted in primary_draw:
        pill_scale = low_font_scale if is_muted else font_scale
        pill_thick = 1 if is_muted else text_thickness
        pill_px = low_pad_x if is_muted else pad_x
        pill_py = low_pad_y if is_muted else pad_y
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, pill_scale, pill_thick
        )
        pill_w = min(img_w, text_w + 2 * pill_px)
        pill_h = min(img_h, text_h + baseline + 2 * pill_py)
        px1, py1, px2, py2 = resolve_pill_rect(
            x1, y1, x2, y2, pill_w, pill_h, img_w, img_h, placed_pill_rects
        )
        placed_pill_rects.append((px1, py1, px2, py2))

        if is_muted:
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (40, 48, 58), thickness=-1)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), color_bgr, thickness=1)
            text_color = (203, 213, 225)
        else:
            cv2.rectangle(annotated, (px1, py1), (px2, py2), color_bgr, thickness=-1)
            text_color = _contrast_text_color(color_bgr)
        text_x = min(max(0, px1 + pill_px), max(0, img_w - 1))
        text_y = min(max(text_h, py1 + pill_py + text_h), max(0, py2 - 1))
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            pill_scale,
            text_color,
            pill_thick,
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


FINGER_LANDMARKS: dict[str, tuple[int, int, int, int]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

FINGER_LANDMARK_INDICES = FINGER_LANDMARKS

FINGER_TIP_INDEX: dict[str, int] = {
    finger: joints[-1] for finger, joints in FINGER_LANDMARKS.items()
}

FINGER_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "thumb": (26, 122, 255),   # #ff7a1a amber/orange
    "index": (255, 212, 0),    # #00d4ff electric cyan
    "middle": (94, 197, 34),   # #22c55e emerald green
    "ring": (247, 85, 168),    # #a855f7 vivid purple/magenta
    "pinky": (92, 59, 255),    # #ff3b5c coral red
}

FINGER_COLORS_HEX: dict[str, str] = {
    finger: _bgr_to_hex(bgr) for finger, bgr in FINGER_COLORS_BGR.items()
}


def landmarks_to_pixel_coords(
    landmarks: Sequence[Any],
    *,
    frame_w: int,
    frame_h: int,
) -> list[tuple[float, float]]:
    """Convert normalized `[0, 1]` hand landmarks into continuous pixel `(x, y)` coordinates."""
    if frame_w < 1 or frame_h < 1:
        return []
    return [(float(lm.x) * frame_w, float(lm.y) * frame_h) for lm in landmarks]


def _dist_2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle_deg_3pt(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float | None:
    """Compute interior angle ABC at vertex `b` in degrees `[0, 180]`, or None if degenerate."""
    bax = a[0] - b[0]
    bay = a[1] - b[1]
    bcx = c[0] - b[0]
    bcy = c[1] - b[1]
    mag_ba = math.hypot(bax, bay)
    mag_bc = math.hypot(bcx, bcy)
    if mag_ba <= 1e-6 or mag_bc <= 1e-6:
        return None
    cos_theta = (bax * bcx + bay * bcy) / (mag_ba * mag_bc)
    cos_clamped = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_clamped))


def evaluate_finger_open(
    landmarks_px: Sequence[tuple[float, float]],
    finger_name: str,
    was_open: bool = False,
) -> bool:
    """Orientation-invariant hysteresis check determining whether `finger_name` is open in pixel space."""
    if len(landmarks_px) < 21:
        return False

    wrist = landmarks_px[0]
    if finger_name in {"index", "middle", "ring", "pinky"}:
        mcp_idx, pip_idx, _dip_idx, tip_idx = FINGER_LANDMARKS[finger_name]
        mcp = landmarks_px[mcp_idx]
        pip = landmarks_px[pip_idx]
        tip = landmarks_px[tip_idx]

        pip_wrist_dist = _dist_2d(pip, wrist)
        if pip_wrist_dist <= 1e-6:
            return False
        wrist_ratio = _dist_2d(tip, wrist) / pip_wrist_dist
        bend_angle = _angle_deg_3pt(mcp, pip, tip)
        if bend_angle is None:
            return False

        if not was_open:
            return wrist_ratio >= 1.12 and bend_angle >= 140.0
        return wrist_ratio >= 1.04 and bend_angle >= 125.0

    if finger_name == "thumb":
        _cmc_idx, mcp_idx, ip_idx, tip_idx = FINGER_LANDMARKS["thumb"]
        pinky_mcp = landmarks_px[17]
        mcp = landmarks_px[mcp_idx]
        ip = landmarks_px[ip_idx]
        tip = landmarks_px[tip_idx]

        ip_pinky_dist = _dist_2d(ip, pinky_mcp)
        ip_wrist_dist = _dist_2d(ip, wrist)
        if ip_pinky_dist <= 1e-6 or ip_wrist_dist <= 1e-6:
            return False
        pinky_ratio = _dist_2d(tip, pinky_mcp) / ip_pinky_dist
        wrist_ratio = _dist_2d(tip, wrist) / ip_wrist_dist
        ip_angle = _angle_deg_3pt(mcp, ip, tip)
        if ip_angle is None:
            return False

        if not was_open:
            return pinky_ratio >= 1.05 and wrist_ratio >= 1.05 and ip_angle >= 142.0
        return pinky_ratio >= 0.98 and wrist_ratio >= 1.00 and ip_angle >= 128.0

    return False


def extract_finger_joint_points(
    landmarks: Sequence[Any],
    finger_name: str,
    *,
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int]]:
    """Convert the 4 normalized joints of `finger_name` to clamped pixel coordinates."""
    indices = FINGER_LANDMARKS.get(finger_name)
    if indices is None or len(landmarks) < 21 or frame_w < 1 or frame_h < 1:
        return []
    points: list[tuple[int, int]] = []
    for idx in indices:
        lm = landmarks[idx]
        px_x = max(0, min(frame_w - 1, int(round(float(lm.x) * frame_w))))
        px_y = max(0, min(frame_h - 1, int(round(float(lm.y) * frame_h))))
        points.append((px_x, px_y))
    return points


def compute_finger_bbox(
    joint_points: Sequence[tuple[int, int]],
    *,
    frame_w: int,
    frame_h: int,
) -> BoundingBox | None:
    """Compute a tight padded bounding box around a finger's 4 joint pixel points."""
    if not joint_points or frame_w < 1 or frame_h < 1:
        return None
    pad = max(6, round(max(frame_w, frame_h) * 0.012))
    xs = [pt[0] for pt in joint_points]
    ys = [pt[1] for pt in joint_points]
    x1 = max(0, min(xs) - pad)
    y1 = max(0, min(ys) - pad)
    x2 = min(frame_w - 1, max(xs) + pad)
    y2 = min(frame_h - 1, max(ys) + pad)
    if x2 <= x1:
        x2 = min(frame_w - 1, x1 + 1)
    if y2 <= y1:
        y2 = min(frame_h - 1, y1 + 1)
    return BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))


_VEHICLE_COLOR_CROP_CLASSES: frozenset[str] = frozenset(
    {"car", "truck", "bus", "van", "suv"}
)


def _extract_inner_hsv_crop(
    frame_bgr: Any,
    bbox: BoundingBox | tuple[float, float, float, float] | list[float],
    class_name: str | None = None,
) -> Any | None:
    """Safely clamp `bbox`, extract inner center crop (tighter for vehicles), and convert to HSV."""
    import cv2

    if frame_bgr is None or frame_bgr.ndim < 3 or frame_bgr.size == 0:
        return None

    img_h, img_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if img_h < 4 or img_w < 4:
        return None

    if hasattr(bbox, "x1"):
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
    else:
        raw_x1, raw_y1, raw_x2, raw_y2 = bbox[0], bbox[1], bbox[2], bbox[3]

    bx1 = max(0, min(img_w, int(math.floor(float(raw_x1)))))
    by1 = max(0, min(img_h, int(math.floor(float(raw_y1)))))
    bx2 = max(0, min(img_w, int(math.ceil(float(raw_x2)))))
    by2 = max(0, min(img_h, int(math.ceil(float(raw_y2)))))
    bw = bx2 - bx1
    bh = by2 - by1
    if bw < 4 or bh < 4:
        return None

    cls_norm = str(class_name or "").strip().lower()
    if cls_norm in _VEHICLE_COLOR_CROP_CLASSES:
        ix1 = bx1 + int(math.floor(bw * 0.20))
        ix2 = bx1 + int(math.ceil(bw * 0.80))
        iy1 = by1 + int(math.floor(bh * 0.28))
        iy2 = by1 + int(math.ceil(bh * 0.76))
    else:
        ix1 = bx1 + int(math.floor(bw * 0.20))
        ix2 = bx1 + int(math.ceil(bw * 0.80))
        iy1 = by1 + int(math.floor(bh * 0.20))
        iy2 = by1 + int(math.ceil(bh * 0.80))

    ix1 = max(bx1, min(bx2 - 1, ix1))
    ix2 = max(ix1 + 1, min(bx2, ix2))
    iy1 = max(by1, min(by2 - 1, iy1))
    iy2 = max(iy1 + 1, min(by2, iy2))

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return None

    return cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)


def estimate_box_color(
    frame_bgr: Any,
    bbox: BoundingBox | tuple[float, float, float, float] | list[float],
    class_name: str | None = None,
) -> tuple[str | None, float]:
    """Estimate dominant colour name and pixel share from an inner center crop of `bbox`."""
    import numpy as np

    hsv = _extract_inner_hsv_crop(frame_bgr, bbox, class_name)
    if hsv is None:
        return None, 0.0

    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    total = int(h.size)
    if total < 1:
        return None, 0.0

    m_black = v < 50
    rem = ~m_black
    m_white = rem & (s < 40) & (v > 190)
    rem = rem & (~m_white)
    m_gray = rem & (s < 45)
    rem = rem & (~m_gray)
    m_brown = rem & (h >= 11) & (h <= 28) & (v < 130)
    rem = rem & (~m_brown)

    counts: dict[str, int] = {
        "black": int(np.count_nonzero(m_black)),
        "white": int(np.count_nonzero(m_white)),
        "gray": int(np.count_nonzero(m_gray)),
        "brown": int(np.count_nonzero(m_brown)),
        "red": int(np.count_nonzero(rem & ((h <= 10) | (h >= 170)))),
        "orange": int(np.count_nonzero(rem & (h >= 11) & (h <= 22))),
        "yellow": int(np.count_nonzero(rem & (h >= 23) & (h <= 34))),
        "green": int(np.count_nonzero(rem & (h >= 35) & (h <= 85))),
        "blue": int(np.count_nonzero(rem & (h >= 86) & (h <= 130))),
        "purple": int(np.count_nonzero(rem & (h >= 131) & (h <= 155))),
        "pink": int(np.count_nonzero(rem & (h >= 156) & (h <= 169))),
    }
    best_color, best_count = max(counts.items(), key=lambda pair: (pair[1], pair[0]))
    if best_count <= 0:
        return None, 0.0
    return best_color, round(best_count / float(total), 4)


def match_custom_hex_colors(
    frame_bgr: Any,
    bbox: BoundingBox | tuple[float, float, float, float] | list[float],
    hex_colors: Sequence[str],
    class_name: str | None = None,
    hue_tol: int = 12,
    sv_tol: int = 75,
) -> tuple[str | None, float]:
    """Match an object's inner center crop against user-supplied `#rrggbb` target colours in HSV."""
    import cv2
    import numpy as np

    if not hex_colors:
        return None, 0.0

    hsv = _extract_inner_hsv_crop(frame_bgr, bbox, class_name)
    if hsv is None:
        return None, 0.0

    h_i = hsv[:, :, 0].astype(np.int16)
    s_i = hsv[:, :, 1].astype(np.int16)
    v_i = hsv[:, :, 2].astype(np.int16)
    total = int(h_i.size)
    if total < 1:
        return None, 0.0

    best_hex: str | None = None
    best_count = 0

    for raw_hex in hex_colors:
        hx = str(raw_hex).strip().lower()
        if len(hx) != 7 or not hx.startswith("#"):
            continue
        try:
            r = int(hx[1:3], 16)
            g = int(hx[3:5], 16)
            b = int(hx[5:7], 16)
        except ValueError:
            continue

        pixel_hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0]
        th = int(pixel_hsv[0])
        ts = int(pixel_hsv[1])
        tv = int(pixel_hsv[2])

        if ts < 45:
            # Neutral target (silver, white, gray, black): hue is unstable, match S & V distance.
            mask = (np.abs(s_i - ts) <= 45) & (np.abs(v_i - tv) <= 45)
        else:
            dh_raw = np.abs(h_i - th)
            dh = np.minimum(dh_raw, 180 - dh_raw)
            mask = (dh <= hue_tol) & (np.abs(s_i - ts) <= sv_tol) & (np.abs(v_i - tv) <= sv_tol)

        matched_count = int(np.count_nonzero(mask))
        if matched_count > best_count:
            best_count = matched_count
            best_hex = hx

    if best_hex is None or best_count <= 0:
        return None, 0.0
    return best_hex, round(best_count / float(total), 4)
