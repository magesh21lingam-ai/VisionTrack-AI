"""Opt-in bidirectional single dark-object hybrid tracker (YOLOE-26s + OpenCV local contrast)."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox
from app.schemas.tracking import TrackSummary, TrajectoryPoint
from app.schemas.video import VideoClassSummaryItem
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.video_service import (
    VideoProcessOutcome,
    _ordered_codec_candidates,
    extract_video_metadata,
    select_video_writer,
)

logger = logging.getLogger(__name__)

HYBRID_TRACKING_LEGEND: dict[str, str] = {
    "YOLOE": "green",
    "CV_FALLBACK": "orange",
    "CV_REACQ": "magenta",
    "INTERP": "cyan/yellow",
    "LOST": "red",
}


@dataclass(frozen=True)
class HybridTrackingConfig:
    """Tuning parameters for single dark-object bidirectional hybrid tracking."""

    prompt: str = "wheel"
    conf: float = 0.10
    reacq_conf: float = 0.12
    imgsz: int = 640
    stride: int = 3
    yoloe_every: int = 3
    local_delta: float = 20.0
    min_contrast: float = 28.0
    reacq_contrast: float = 38.0
    min_area: int = 10
    reacq_min_area: int = 28
    global_after_missed: int = 2
    ignore_top_frac: float = 0.15
    exclude_sky_horizon: bool = True
    sky_margin_frac: float = 0.08
    skip_top_start_s: float = 0.0
    anchor_skip_start_s: float | None = None
    seed_sec: float | None = None
    seed_bbox: tuple[float, float, float, float] | None = None
    max_frames: int | None = None
    preferred_codec: str | None = None
    device: str = "cpu"


def clamp(val: float, lo: float, hi: float) -> float:
    """Clamp `val` into inclusive `[lo, hi]` bounds."""
    return max(lo, min(hi, val))


def box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    """Return `(cx, cy)` center of integer pixel bounding box."""
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def box_area(box: tuple[int, int, int, int]) -> float:
    """Return non-negative area of integer pixel bounding box."""
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def clamp_box(box: Any, w: int, h: int) -> tuple[int, int, int, int]:
    """Clamp raw coordinates into valid image bounds `(w, h)`."""
    x1 = int(clamp(float(box[0]), 0, max(0, w - 1)))
    y1 = int(clamp(float(box[1]), 0, max(0, h - 1)))
    x2 = int(clamp(float(box[2]), min(w, x1 + 1), w))
    y2 = int(clamp(float(box[3]), min(h, y1 + 1), h))
    return x1, y1, x2, y2


def snap_stride(sec: float, fps: float, stride: int, total_frames: int) -> int:
    """Snap timestamp seconds to nearest sampled stride index within frame range."""
    idx = (int(round(sec * fps)) // max(1, stride)) * max(1, stride)
    return int(clamp(idx, 0, max(0, total_frames - 1)))


def _tensor_to_list(val: Any) -> list[Any]:
    if hasattr(val, "cpu"):
        return val.cpu().tolist()
    if hasattr(val, "tolist"):
        return val.tolist()
    return list(val)


def _box_iou_xyxy(
    box_a: tuple[int, int, int, int] | tuple[float, float, float, float],
    box_b: tuple[int, int, int, int] | tuple[float, float, float, float],
) -> float:
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _is_excluded_by_person(
    cand_box: tuple[int, int, int, int],
    person_boxes: Sequence[tuple[int, int, int, int]] | None,
) -> bool:
    """Return True if candidate center sits inside a person box or overlaps it with IoU > 0.25."""
    if not person_boxes:
        return False
    cx, cy = box_center(cand_box)
    for pbox in person_boxes:
        px1, py1, px2, py2 = pbox
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            return True
        if _box_iou_xyxy(cand_box, pbox) > 0.25:
            return True
    return False


def compute_horizon_y(
    frame_bgr: np.ndarray,
    sky_margin_frac: float = 0.08,
) -> np.ndarray:
    """Estimate per-column lowest sky row + safety margin to exclude tilted drone mountain horizons."""
    h, w = frame_bgr.shape[:2]
    if h < 8 or w < 8:
        return np.zeros((max(1, w),), dtype=np.int32)

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv_s = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    b_ch = frame_bgr[:, :, 0].astype(np.int16)
    r_ch = frame_bgr[:, :, 2].astype(np.int16)

    cool_sky = (b_ch >= (r_ch + 6)) & (gray >= 110)
    blown_sky = (gray >= 225) & (hsv_s <= 45)
    sky_cand = (cool_sky | blown_sky).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sky_cand, connectivity=8)
    min_width = max(1, int(math.ceil(0.20 * w)))
    keep_labels = [
        lbl
        for lbl in range(1, num_labels)
        if stats[lbl, cv2.CC_STAT_TOP] == 0 and stats[lbl, cv2.CC_STAT_WIDTH] >= min_width
    ]
    if not keep_labels:
        return np.zeros((w,), dtype=np.int32)

    kept_mask = np.isin(labels, keep_labels)
    if np.count_nonzero(kept_mask) > 0.70 * float(h * w):
        return np.zeros((w,), dtype=np.int32)

    has_sky = np.any(kept_mask, axis=0)
    rev_idx = np.argmax(kept_mask[::-1, :], axis=0)
    lowest_row = np.where(has_sky, (h - 1) - rev_idx, 0).astype(np.float32)

    ksize = max(5, min(31, (w // 24) | 1))
    smoothed = cv2.blur(lowest_row.reshape(1, -1), (ksize, 1)).reshape(-1)
    margin_px = int(round(max(0.0, sky_margin_frac) * h))

    horizon_y = np.zeros((w,), dtype=np.int32)
    active_cols = has_sky | (smoothed > 0.5)
    horizon_y[active_cols] = np.clip(
        np.rint(smoothed[active_cols]).astype(np.int32) + margin_px,
        0,
        h,
    )
    return horizon_y


def find_dark_tire_blob(
    frame_bgr: np.ndarray,
    pred_cx: float | None,
    pred_cy: float | None,
    roi_box: tuple[int, int, int, int] | None,
    top_cut_px: int,
    min_area: int,
    max_area: int,
    local_delta: float,
    min_contrast: float,
    last_bh: float | None = None,
    *,
    mode: str | None = None,
    last_area: float | None = None,
    missed: int = 0,
    horizon_y: np.ndarray | None = None,
    person_boxes: Sequence[tuple[int, int, int, int]] | None = None,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Detect a dark hollow ring, thin vertical edge-on bar, or flat oval on a light background."""
    h, w = frame_bgr.shape[:2]
    is_global = roi_box is None
    is_reacq = (mode == "CV_REACQ") or (mode is None and is_global)
    if is_global:
        x1, y1, x2, y2 = 0, top_cut_px, w, h
    else:
        x1 = max(0, roi_box[0])
        y1 = max(top_cut_px, roi_box[1])
        x2 = min(w, roi_box[2])
        y2 = min(h, roi_box[3])
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return None, 0.0

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_s = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 1]
    ground_s_median = float(np.median(roi_s))
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
    diff = bg.astype(np.float32) - gray.astype(np.float32)

    dark_mask = (diff >= local_delta).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0

    effective_contour_min = min(min_area, 6) if not is_reacq else min_area
    valid = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 1 or bh < 4 or bw > 0.35 * w or bh > 0.55 * h:
            continue
        aspect = bw / float(bh)
        is_thin_upright_cand = 0.08 <= aspect <= 1.20
        if bw < 2 and (is_reacq or not is_thin_upright_cand):
            continue
        fg_box_px = 0
        if area < effective_contour_min:
            if not is_thin_upright_cand:
                continue
            fg_box_px = int(cv2.countNonZero(dark_mask[by : by + bh, bx : bx + bw]))
            if fg_box_px < (12 if is_reacq else 4):
                continue
        sort_sz = max(area, float(fg_box_px))
        valid.append((sort_sz, area, c, bx, by, bw, bh))
    if not valid:
        return None, 0.0
    valid.sort(key=lambda item: item[0], reverse=True)
    valid = valid[:40]

    pad = 10
    rh, rw = gray.shape[:2]
    pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    has_horizon = horizon_y is not None and len(horizon_y) == w

    best_box = None
    best_contrast = 0.0
    best_score = float("inf")

    for _sort_sz, area, c, bx, by, bw, bh in valid:
        aspect = bw / float(max(bh, 1))
        if is_reacq:
            if not (0.08 <= aspect <= 2.0):
                continue
            if last_area is not None and last_area > 0 and area > max(3.5 * last_area, 160.0):
                continue
        else:
            if aspect < 0.08:
                continue
            if aspect > 2.2:
                near_target_size = (
                    last_area is not None
                    and last_area > 0
                    and (0.35 * last_area <= area <= 2.2 * last_area)
                    and aspect <= 3.0
                )
                if not near_target_size:
                    continue
            if last_area is not None and last_area > 0 and area > 3.5 * last_area:
                continue
        if is_global and top_cut_px > 0 and (y1 + by) <= top_cut_px + 2:
            continue
        cand_box = clamp_box((x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh), w, h)
        if has_horizon:
            cx_col = max(0, min(w - 1, int(round((cand_box[0] + cand_box[2]) * 0.5))))
            col_horizon = int(horizon_y[cx_col])
            if col_horizon > 0 and cand_box[1] < col_horizon:
                continue
        if _is_excluded_by_person(cand_box, person_boxes):
            continue

        sy1, sy2 = max(0, by - pad), min(rh, by + bh + pad)
        sx1, sx2 = max(0, bx - pad), min(rw, bx + bw + pad)
        sub_gray = gray[sy1:sy2, sx1:sx2]
        sub_dark = dark_mask[sy1:sy2, sx1:sx2]
        sub_s = roi_s[sy1:sy2, sx1:sx2]

        c_shift = c - np.array([[[sx1, sy1]]], dtype=c.dtype)
        c_mask = np.zeros(sub_gray.shape, dtype=np.uint8)
        cv2.drawContours(c_mask, [c_shift], -1, 255, thickness=-1)

        inside_mask = (c_mask > 0) & (sub_dark > 0)
        foreground_pixel_count = int(cv2.countNonZero(inside_mask))
        inside_pixels = sub_gray[inside_mask]
        if inside_pixels.size == 0:
            inside_pixels = sub_gray[c_mask > 0]

        halo_mask = cv2.subtract(cv2.dilate(c_mask, pad_k), cv2.dilate(c_mask, inner_k))
        halo_pixels = sub_gray[(halo_mask > 0) & (sub_dark == 0)]
        halo_s_pixels = sub_s[(halo_mask > 0) & (sub_dark == 0)]
        if halo_pixels.size == 0:
            halo_pixels = sub_gray[halo_mask > 0]
            halo_s_pixels = sub_s[halo_mask > 0]
        if inside_pixels.size == 0 or halo_pixels.size == 0:
            continue

        blob_dark = float(np.percentile(inside_pixels, 25))
        blob_median = float(np.median(inside_pixels))
        halo_median = float(np.median(halo_pixels))
        if halo_median <= blob_median:
            continue
        contrast = halo_median - blob_dark

        if contrast < min_contrast:
            continue

        halo_std = float(np.std(halo_pixels))
        if is_reacq:
            if halo_std > 42.0:
                continue
            halo_s_mean = float(np.mean(halo_s_pixels)) if halo_s_pixels.size > 0 else 0.0
            if halo_s_mean >= 110.0 and (halo_s_mean - ground_s_median) >= 45.0:
                continue

        effective_area = max(area, float(foreground_pixel_count))
        if area < min_area:
            if is_reacq:
                smooth_thin_reacq = (
                    0.10 <= aspect <= 1.20
                    and halo_std <= 12.0
                    and contrast >= max(min_contrast, 36.0)
                    and effective_area >= 12.0
                )
                if not smooth_thin_reacq:
                    continue
            else:
                legacy_small = 0.1 <= aspect <= 1.1 and area >= min(min_area, 6)
                thin_sliver_fallback = (
                    0.08 <= aspect <= 1.0
                    and effective_area >= 4.0
                    and halo_std <= 20.0
                )
                if not (legacy_small or thin_sliver_fallback):
                    continue

        height_penalty = 0.0
        if last_bh is not None and last_bh > 0:
            ratio = bh / last_bh
            if ratio > 4.0:
                height_penalty = 60.0
            elif ratio < 0.25:
                clean_sliver_reacq = (
                    is_reacq
                    and 0.10 <= aspect <= 1.20
                    and halo_std <= 12.0
                    and contrast >= 40.0
                )
                if clean_sliver_reacq and ratio >= 0.12:
                    height_penalty = abs(math.log(ratio)) * 8.0
                else:
                    height_penalty = 60.0
            else:
                height_penalty = abs(math.log(ratio)) * 18.0

        cx = x1 + bx + bw / 2.0
        cy = y1 + by + bh / 2.0
        if is_reacq:
            dist_term = 0.0
            if pred_cx is not None and pred_cy is not None:
                raw_dist = math.hypot(cx - pred_cx, cy - pred_cy)
                dist_cap = min(360.0, 200.0 + max(0, missed) * 20.0) if missed >= 6 else 500.0
                dist_term = 0.08 * min(raw_dist, dist_cap)
            score = -contrast + dist_term + height_penalty + 0.35 * max(0.0, halo_std - 25.0)
        elif pred_cx is None or pred_cy is None:
            score = -contrast - min(area, 600.0) * 0.015
        else:
            dist = math.hypot(cx - pred_cx, cy - pred_cy)
            score = dist + height_penalty - contrast * 0.35 + 0.25 * max(0.0, halo_std - 28.0)

        if score < best_score:
            best_score = score
            best_contrast = contrast
            best_box = cand_box

    return best_box, best_contrast


def find_best_anchor(
    cap: cv2.VideoCapture,
    model: Any,
    fps: float,
    total_frames: int,
    w: int,
    h: int,
    config: HybridTrackingConfig,
    *,
    cancel_event: threading.Event | None = None,
) -> tuple[int, tuple[int, int, int, int], float]:
    """Scan sampled keyframes periodically to locate the strongest automatic YOLOE anchor."""
    duration_s = total_frames / fps if fps > 0 and total_frames > 0 else 0.0
    anchor_skip_s = (
        config.anchor_skip_start_s
        if config.anchor_skip_start_s is not None
        else (5.0 if duration_s > 15.0 else 0.0)
    )
    step = max(1, min(total_frames, int(round(fps * 5)))) if total_frames > 15 else 1
    start = min(max(0, total_frames - 1), max(0, int(round(fps * anchor_skip_s))))

    anchor_conf = max(0.15, config.conf)
    for try_conf in (anchor_conf, max(0.05, anchor_conf * 0.6)):
        best: tuple[int, tuple[int, int, int, int], float] | None = None
        for idx in range(start, total_frames, step):
            if cancel_event is not None and cancel_event.is_set():
                raise BadRequestError("Hybrid tracking cancelled during anchor search.")
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            results = model.predict(
                frame,
                imgsz=config.imgsz,
                conf=try_conf,
                iou=0.5,
                device=config.device,
                verbose=False,
            )
            if not results:
                continue
            res = results[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy_list = _tensor_to_list(res.boxes.xyxy)
            conf_list = _tensor_to_list(res.boxes.conf)
            cls_list = (
                _tensor_to_list(res.boxes.cls)
                if getattr(res.boxes, "cls", None) is not None
                else [0] * len(xyxy_list)
            )
            for b, cf, cls_val in zip(xyxy_list, conf_list, cls_list, strict=True):
                if int(cls_val) != 0:
                    continue
                box = clamp_box(b, w, h)
                if box_area(box) > 0.25 * w * h:
                    continue
                if best is None or float(cf) > best[2]:
                    best = (idx, box, float(cf))
        if best is not None:
            return best

    raise BadRequestError(
        f"No automatic YOLOE anchor found for prompt '{config.prompt}'. "
        "Try lowering confidence or specifying a clearer single-object prompt."
    )


def make_state(anchor_box: tuple[int, int, int, int]) -> dict[str, Any]:
    """Initialize mutable tracker state anchored at `anchor_box`."""
    return {
        "last_center": box_center(anchor_box),
        "last_bh": float(anchor_box[3] - anchor_box[1]),
        "last_area": box_area(anchor_box),
        "vx": 0.0,
        "vy": 0.0,
        "missed": 0,
        "cv_streak": 0,
        "pending": None,
        "last_person_boxes": [],
        "last_person_step": -999,
    }


def _split_yoloe_target_and_person(
    res: Any,
    w: int,
    h: int,
    *,
    enable_person_exclusion: bool,
) -> tuple[list[tuple[tuple[int, int, int, int], float]], list[tuple[int, int, int, int]]]:
    """Split YOLOE `res.boxes` into class-0 target candidates and class-1 person exclusion boxes."""
    if res is None or res.boxes is None or len(res.boxes) == 0:
        return [], []
    xyxy_list = _tensor_to_list(res.boxes.xyxy)
    conf_list = _tensor_to_list(res.boxes.conf)
    cls_list = (
        _tensor_to_list(res.boxes.cls)
        if getattr(res.boxes, "cls", None) is not None
        else [0] * len(xyxy_list)
    )
    targets: list[tuple[tuple[int, int, int, int], float]] = []
    persons: list[tuple[int, int, int, int]] = []
    for b, cf, cls_val in zip(xyxy_list, conf_list, cls_list, strict=True):
        cid = int(cls_val)
        box = clamp_box(b, w, h)
        if cid == 0:
            if box_area(box) <= 0.25 * w * h:
                targets.append((box, float(cf)))
        elif cid == 1 and enable_person_exclusion:
            # Ignore tiny (<24px tall / <240px^2) or sub-0.25 low-conf person guesses so
            # distant upright rolling tires are never misclassified as human occluders.
            person_h = box[3] - box[1]
            if float(cf) >= 0.25 and person_h >= 24 and box_area(box) >= 240.0:
                persons.append(box)
    return targets, persons


def step_tracker(
    frame: np.ndarray,
    fidx: int,
    step_num: int,
    state: dict[str, Any],
    model: Any,
    config: HybridTrackingConfig,
    fps: float,
    w: int,
    h: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Advance one sampled step using YOLOE + local OpenCV contrast + 2-frame global CV re-acq."""
    t_sec = fidx / fps
    horizon_cut = int(config.ignore_top_frac * h) if fidx > 0 else 0
    if config.skip_top_start_s > 0.0:
        start_top_cut = int(0.40 * h) if t_sec < config.skip_top_start_s else int(0.12 * h)
    else:
        start_top_cut = 0
    top_cut = max(horizon_cut, start_top_cut)

    enable_person_excl = config.prompt.strip().lower() != "person"
    max_v = 28.0 * config.stride
    pcx = state["last_center"][0] + state["vx"] if state["last_center"] else w / 2.0
    pcy = state["last_center"][1] + state["vy"] if state["last_center"] else h / 2.0

    if state["missed"] == 0:
        use_yoloe = (step_num % config.yoloe_every == 0) or (state["last_center"] is None)
    else:
        use_yoloe = (state["missed"] in (1, 2)) or (state["missed"] % 4 == 0)

    picked = None
    ran_yoloe_this_step = False
    if use_yoloe:
        ran_yoloe_this_step = True
        results = model.predict(
            frame,
            imgsz=config.imgsz,
            conf=config.conf,
            iou=0.5,
            device=config.device,
            verbose=False,
        )
        res = results[0] if results else None
        targets, person_boxes_now = _split_yoloe_target_and_person(
            res, w, h, enable_person_exclusion=enable_person_excl
        )
        state["last_person_boxes"] = person_boxes_now
        state["last_person_step"] = step_num
        if targets:
            max_dist = min(420.0, 210.0 + state["missed"] * 35.0)
            near, far_high = [], []
            for box, cf in targets:
                if config.skip_top_start_s > 0.0 and t_sec < config.skip_top_start_s and box[3] < 0.40 * h:
                    continue
                cx, cy = box_center(box)
                d = math.hypot(cx - pcx, cy - pcy)
                if (
                    state["last_center"] is not None
                    and state["missed"] < config.global_after_missed
                    and d <= max_dist
                ):
                    near.append((d, box, cf))
                elif state["missed"] >= config.global_after_missed and cf >= config.reacq_conf:
                    far_high.append((cf, box))
            if near:
                _, box, cf = min(near, key=lambda x: x[0])
                picked = (box, cf)
            elif far_high:
                cf, box = max(far_high, key=lambda x: x[0])
                picked = (box, cf)

    if picked is not None:
        box, cf = picked
        cx, cy = box_center(box)
        if state["last_center"] is not None and state["missed"] <= 3:
            state["vx"] = clamp(cx - state["last_center"][0], -max_v, max_v)
            state["vy"] = clamp(cy - state["last_center"][1], -max_v, max_v)
        else:
            state["vx"] = state["vy"] = 0.0
        state["last_center"] = (cx, cy)
        state["last_bh"] = float(box[3] - box[1])
        state["last_area"] = box_area(box)
        state["missed"] = 0
        state["cv_streak"] = 0
        state["pending"] = None
        return (
            {
                "frame_idx": fidx,
                "t_sec": round(t_sec, 3),
                "box": list(box),
                "src": "YOLOE",
                "score": round(cf, 3),
            },
            None,
        )

    active_person_boxes: list[tuple[int, int, int, int]] = (
        list(state.get("last_person_boxes", []))
        if enable_person_excl
        and (step_num - int(state.get("last_person_step", -999))) <= max(4, config.yoloe_every + 1)
        else []
    )
    horizon_y = (
        compute_horizon_y(frame, sky_margin_frac=config.sky_margin_frac)
        if config.exclude_sky_horizon
        else None
    )

    # Local OpenCV tracking while target was seen recently
    if state["last_center"] is not None and state["missed"] < config.global_after_missed:
        sr = min(240, int(95 + state["missed"] * 28))
        roi_box = (int(pcx - sr), int(pcy - sr), int(pcx + sr), int(pcy + sr))
        box, contrast = find_dark_tire_blob(
            frame,
            pcx,
            pcy,
            roi_box=roi_box,
            top_cut_px=top_cut,
            min_area=config.min_area,
            max_area=int(0.06 * w * h),
            local_delta=config.local_delta,
            min_contrast=config.min_contrast,
            last_bh=state["last_bh"],
            mode="CV_FALLBACK",
            last_area=state.get("last_area"),
            horizon_y=horizon_y,
            person_boxes=active_person_boxes,
        )
        if box is not None:
            cx, cy = box_center(box)
            state["vx"] = clamp(cx - state["last_center"][0], -max_v, max_v)
            state["vy"] = clamp(cy - state["last_center"][1], -max_v, max_v)
            state["last_center"] = (cx, cy)
            new_bh = float(box[3] - box[1])
            prev_bh = state["last_bh"] or new_bh
            clamped_bh = clamp(new_bh, 0.75 * prev_bh, 1.25 * prev_bh)
            state["last_bh"] = 0.70 * prev_bh + 0.30 * clamped_bh
            new_area = box_area(box)
            prev_area = state.get("last_area") or new_area
            clamped_area = clamp(new_area, 0.65 * prev_area, 1.35 * prev_area)
            state["last_area"] = 0.70 * prev_area + 0.30 * clamped_area
            state["missed"] = 0
            state["cv_streak"] += 1
            state["pending"] = None
            return (
                {
                    "frame_idx": fidx,
                    "t_sec": round(t_sec, 3),
                    "box": list(box),
                    "src": "CV_FALLBACK",
                    "score": round(contrast, 1),
                },
                None,
            )

    # Full-frame high-contrast OpenCV re-acquisition with 2-frame confirmation
    if state["missed"] >= config.global_after_missed:
        gbox, gcontrast = find_dark_tire_blob(
            frame,
            pcx if state["last_center"] is not None else None,
            pcy if state["last_center"] is not None else None,
            roi_box=None,
            top_cut_px=top_cut,
            min_area=config.reacq_min_area,
            max_area=int(0.05 * w * h),
            local_delta=config.local_delta,
            min_contrast=config.reacq_contrast,
            last_bh=state["last_bh"],
            mode="CV_REACQ",
            last_area=state.get("last_area"),
            missed=state["missed"],
            horizon_y=horizon_y,
            person_boxes=active_person_boxes,
        )
        # Verify on current frame with YOLOE if a candidate appears and YOLOE didn't run this step
        if gbox is not None and enable_person_excl and not ran_yoloe_this_step:
            verify_res = model.predict(
                frame,
                imgsz=config.imgsz,
                conf=config.conf,
                iou=0.5,
                device=config.device,
                verbose=False,
            )
            vres = verify_res[0] if verify_res else None
            _vtargets, vpersons = _split_yoloe_target_and_person(
                vres, w, h, enable_person_exclusion=True
            )
            state["last_person_boxes"] = vpersons
            state["last_person_step"] = step_num
            if _is_excluded_by_person(gbox, vpersons):
                gbox = None

        if gbox is not None:
            pending = state["pending"]
            if pending is not None:
                c1, c2 = box_center(pending["box"]), box_center(gbox)
                if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) <= 200.0:
                    state["vx"] = clamp(c2[0] - c1[0], -max_v, max_v)
                    state["vy"] = clamp(c2[1] - c1[1], -max_v, max_v)
                    state["last_center"] = c2
                    state["last_bh"] = float(gbox[3] - gbox[1])
                    state["last_area"] = box_area(gbox)
                    state["missed"] = 0
                    state["cv_streak"] = 2
                    state["pending"] = None
                    backfill = {
                        "frame_idx": pending["fidx"],
                        "t_sec": pending["t_sec"],
                        "box": list(pending["box"]),
                        "src": "CV_REACQ",
                        "score": round(pending["contrast"], 1),
                    }
                    cur = {
                        "frame_idx": fidx,
                        "t_sec": round(t_sec, 3),
                        "box": list(gbox),
                        "src": "CV_REACQ",
                        "score": round(gcontrast, 1),
                    }
                    return cur, backfill
            state["pending"] = {
                "fidx": fidx,
                "t_sec": round(t_sec, 3),
                "box": gbox,
                "contrast": gcontrast,
            }
        else:
            state["pending"] = None

    state["missed"] += 1
    state["vx"] *= 0.7
    state["vy"] *= 0.7
    return (
        {
            "frame_idx": fidx,
            "t_sec": round(t_sec, 3),
            "box": None,
            "src": "LOST",
            "score": 0.0,
        },
        None,
    )


def interpolate_records(
    records: dict[int, dict[str, Any]],
    fps: float,
    max_gap_s: float = 0.6,
    max_jump_px: float = 220.0,
) -> dict[int, dict[str, Any]]:
    """Fill short inter-sample gaps cleanly without bridging across LOST or large jumps."""
    filled = dict(records)
    keys = sorted(records.keys())
    max_gap = int(max_gap_s * fps)
    for i1, i2 in zip(keys, keys[1:]):
        r1, r2 = records[i1], records[i2]
        if r1["box"] is None or r2["box"] is None:
            continue
        gap = i2 - i1
        if gap <= 1 or gap > max_gap:
            continue
        c1, c2 = box_center(tuple(r1["box"])), box_center(tuple(r2["box"]))
        if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max_jump_px:
            continue
        for f in range(i1 + 1, i2):
            a = (f - i1) / float(gap)
            interp_box = [
                int(round(r1["box"][k] * (1.0 - a) + r2["box"][k] * a)) for k in range(4)
            ]
            filled[f] = {
                "frame_idx": f,
                "t_sec": round(f / fps, 3),
                "box": interp_box,
                "src": "INTERP",
                "score": 0.0,
            }
    return filled


def _wait_if_paused(
    pause_event: threading.Event | None,
    cancel_event: threading.Event | None,
) -> bool:
    """Block cooperatively while paused; return True if cancelled."""
    while pause_event is not None and not pause_event.is_set():
        if cancel_event is not None and cancel_event.is_set():
            return True
        pause_event.wait(timeout=0.05)
    return bool(cancel_event is not None and cancel_event.is_set())


class HybridSingleObjectService:
    """Service executing bidirectional YOLOE + OpenCV local-contrast tracking under MAX_ACTIVE_MODELS=1."""

    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        storage_service: StorageService,
        report_service: ReportService,
    ) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._storage = storage_service
        self._reports = report_service

    def process_hybrid_job(
        self,
        request: Any,
        *,
        job_type: str = "video_tracking",
        cancel_event: threading.Event,
        pause_event: threading.Event | None = None,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Execute 3-pass bidirectional single-object hybrid tracking on an uploaded video."""
        self._settings.ensure_directories()

        if (
            getattr(request, "include_faces", False)
            or getattr(request, "include_hands", False)
            or getattr(request, "object_color_enabled", False)
            or getattr(request, "color_filter", None)
            or getattr(request, "custom_hex_colors", None)
        ):
            raise BadRequestError(
                "Hybrid Dark-Object Tracking (Beta) cannot be combined with MediaPipe or Colour Filter overlays."
            )

        resolve_detector_weights_path(self._settings, "yoloe26s")
        _ordered_codec_candidates(getattr(request, "preferred_codec", None))

        record = self._storage.get_record(request.media_id)
        if record.media_type != "video":
            raise BadRequestError(
                "Hybrid tracking requires an uploaded video.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )

        input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
        metadata = extract_video_metadata(input_path)
        self._storage.update_media_metadata(record.media_id, metadata)

        def _norm_classes(val):
            if isinstance(val, str):
                return [c.strip() for c in val.split(",") if c.strip()]
            if isinstance(val, (list, tuple)):
                return [str(c).strip() for c in val if str(c).strip()]
            return []

        custom_classes = _norm_classes(getattr(request, "custom_classes", None))
        class_filter = _norm_classes(getattr(request, "class_filter", None))
        prompt = class_filter[0] if class_filter else (custom_classes[0] if custom_classes else "wheel")

        raw_seed_bbox = getattr(request, "seed_bbox", None)
        seed_bbox_tuple: tuple[float, float, float, float] | None = None
        if raw_seed_bbox is not None:
            seed_bbox_tuple = (
                float(raw_seed_bbox.x1),
                float(raw_seed_bbox.y1),
                float(raw_seed_bbox.x2),
                float(raw_seed_bbox.y2),
            )

        config = HybridTrackingConfig(
            prompt=prompt,
            conf=float(request.conf_threshold) if request.conf_threshold is not None else 0.10,
            reacq_conf=float(getattr(request, "hybrid_reacq_conf", 0.12)),
            imgsz=int(request.imgsz) if request.imgsz is not None else 640,
            stride=max(1, int(getattr(request, "frame_stride", 3))),
            yoloe_every=max(1, int(getattr(request, "hybrid_yoloe_every", 3))),
            local_delta=float(getattr(request, "hybrid_local_delta", 20.0)),
            min_contrast=float(getattr(request, "hybrid_min_contrast", 28.0)),
            reacq_contrast=float(getattr(request, "hybrid_reacq_contrast", 38.0)),
            min_area=int(getattr(request, "hybrid_min_area", 10)),
            reacq_min_area=int(getattr(request, "hybrid_reacq_min_area", 28)),
            global_after_missed=int(getattr(request, "hybrid_global_after_missed", 2)),
            ignore_top_frac=float(getattr(request, "hybrid_ignore_top_frac", 0.15)),
            exclude_sky_horizon=bool(getattr(request, "hybrid_exclude_sky_horizon", True)),
            sky_margin_frac=float(getattr(request, "hybrid_sky_margin_frac", 0.08)),
            skip_top_start_s=float(getattr(request, "hybrid_skip_top_start_s", 0.0)),
            anchor_skip_start_s=getattr(request, "hybrid_anchor_skip_start_s", None),
            seed_sec=getattr(request, "seed_sec", None),
            seed_bbox=seed_bbox_tuple,
            max_frames=getattr(request, "max_frames", None),
            preferred_codec=getattr(request, "preferred_codec", None),
            device=self._settings.inference_device,
        )

        active_report_id = report_id or uuid4().hex
        start_time = time.perf_counter()
        cap: cv2.VideoCapture | None = None
        writer: Any = None
        output_path: Path | None = None
        codec_used: str | None = None
        backend_used: str | None = None
        playback_warning: str | None = None
        processed_frames = 0
        sampled_keys: list[int] = []
        cancelled = False

        # Strictly enforce MAX_ACTIVE_MODELS=1 before loading YOLOE-26s.
        self._model_manager.unload_all()
        inference_lock = self._model_manager.get_inference_lock("yoloe26s")

        try:
            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise BadRequestError("Unable to open video stream; file may be corrupted.")

            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0) else 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if config.max_frames is not None and raw_total > 0:
                total_frames = min(raw_total, config.max_frames)
            elif config.max_frames is not None:
                total_frames = config.max_frames
            else:
                total_frames = raw_total
            if w <= 0 or h <= 0 or total_frames <= 0:
                raise BadRequestError("Video metadata is empty or video contains no readable frames.")

            prompt_classes = [prompt] if prompt.lower() == "person" else [prompt, "person"]
            with inference_lock:
                model, _key, weights_filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    "yoloe26s",
                    prompt_classes,
                )
                try:
                    if config.seed_bbox is not None:
                        seed_s = float(config.seed_sec or 0.0)
                        anchor_idx = int(
                            clamp(int(round(seed_s * fps)), 0, max(0, total_frames - 1))
                        )
                        anchor_box = clamp_box(config.seed_bbox, w, h)
                        anchor_conf = 1.0
                    else:
                        anchor_idx, anchor_box, anchor_conf = find_best_anchor(
                            cap,
                            model,
                            fps,
                            total_frames,
                            w,
                            h,
                            config,
                            cancel_event=cancel_event,
                        )

                    records: dict[int, dict[str, Any]] = {
                        anchor_idx: {
                            "frame_idx": anchor_idx,
                            "t_sec": round(anchor_idx / fps, 3),
                            "box": list(anchor_box),
                            "src": "YOLOE",
                            "score": round(anchor_conf, 3),
                        }
                    }

                    # Pass 1/3: Forward tracking from anchor (or frame 0 when seed_sec=0)
                    if progress_callback is not None:
                        progress_callback(
                            total_frames=total_frames,
                            progress_pct=5.0,
                            diagnostics="Pass 1/3: Tracking forward from anchor",
                        )

                    fwd_state = make_state(anchor_box)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_idx + 1)
                    fidx, step_num = anchor_idx + 1, 1
                    fwd_span = max(1, total_frames - anchor_idx - 1)
                    while fidx < total_frames:
                        if _wait_if_paused(pause_event, cancel_event):
                            cancelled = True
                            break
                        ok, frame = cap.read()
                        if not ok or frame is None:
                            break
                        if fidx % config.stride == 0:
                            rec, backfill = step_tracker(
                                frame, fidx, step_num, fwd_state, model, config, fps, w, h
                            )
                            records[fidx] = rec
                            if backfill is not None:
                                records[backfill["frame_idx"]] = backfill
                            step_num += 1
                            if progress_callback is not None and step_num % 10 == 0:
                                pct = round(5.0 + min(30.0, ((fidx - anchor_idx) / fwd_span) * 30.0), 2)
                                progress_callback(progress_pct=pct, sampled_frames=len(records))
                        fidx += 1

                    # Pass 2/3: Backward tracking in bounded chunks toward 0.00s when anchor_idx > 0
                    if not cancelled and anchor_idx > 0:
                        if progress_callback is not None:
                            progress_callback(
                                progress_pct=35.0,
                                sampled_frames=len(records),
                                diagnostics="Pass 2/3: Tracking backward toward start",
                            )
                        frame_bytes = max(1, w * h * 3)
                        chunk_frames = max(30, min(120, int((180 * 1024 * 1024) / frame_bytes)))
                        bwd_state = make_state(anchor_box)
                        chunk_end, step_num = anchor_idx, 1
                        bwd_span = max(1, anchor_idx)
                        while chunk_end > 0:
                            if _wait_if_paused(pause_event, cancel_event):
                                cancelled = True
                                break
                            chunk_start = max(0, chunk_end - chunk_frames)
                            cap.set(cv2.CAP_PROP_POS_FRAMES, chunk_start)
                            buf, pos = [], chunk_start
                            while pos < chunk_end:
                                ok, frame = cap.read()
                                if not ok or frame is None:
                                    break
                                buf.append((pos, frame))
                                pos += 1
                            if not buf:
                                break
                            for idx_b, frame in reversed(buf):
                                if _wait_if_paused(pause_event, cancel_event):
                                    cancelled = True
                                    break
                                if idx_b % config.stride == 0:
                                    rec, backfill = step_tracker(
                                        frame, idx_b, step_num, bwd_state, model, config, fps, w, h
                                    )
                                    records[idx_b] = rec
                                    if backfill is not None:
                                        records[backfill["frame_idx"]] = backfill
                                    step_num += 1
                            if progress_callback is not None and not cancelled:
                                pct = round(
                                    35.0 + min(35.0, ((anchor_idx - chunk_start) / bwd_span) * 35.0),
                                    2,
                                )
                                progress_callback(progress_pct=pct, sampled_frames=len(records))
                            chunk_end = chunk_start
                finally:
                    self._model_manager.unload_all()

            if cancelled:
                elapsed_cancel = round(max(time.perf_counter() - start_time, 0.001), 3)
                return VideoProcessOutcome(
                    status="cancelled",
                    report_id=None,
                    processed_frames=0,
                    sampled_frames=len(records),
                    total_frames=total_frames,
                    progress_pct=0.0,
                    fps_effective=None,
                    elapsed_seconds=elapsed_cancel,
                    codec_used=None,
                    backend_used=None,
                    output_url=None,
                    playback_warning=None,
                )

            sampled_keys = sorted(records.keys())
            yoloe_hits = sum(1 for k in sampled_keys if records[k]["src"] == "YOLOE")
            cv_hits = sum(1 for k in sampled_keys if records[k]["src"] == "CV_FALLBACK")
            reacq_hits = sum(1 for k in sampled_keys if records[k]["src"] == "CV_REACQ")
            lost_hits = sum(1 for k in sampled_keys if records[k]["src"] == "LOST")
            coverage_pct = round(
                100.0 * (yoloe_hits + cv_hits + reacq_hits) / max(1, len(sampled_keys)),
                1,
            )

            lost_segments: list[dict[str, float]] = []
            lost_ranges: list[tuple[int, int]] = []
            seg_start_s = seg_end_s = None
            seg_start_f = seg_end_f = None
            for k in sampled_keys:
                if records[k]["src"] == "LOST":
                    if seg_start_s is None:
                        seg_start_s, seg_start_f = records[k]["t_sec"], k
                    seg_end_s, seg_end_f = records[k]["t_sec"], k
                elif seg_start_s is not None and seg_start_f is not None and seg_end_f is not None:
                    lost_segments.append({"start_s": float(seg_start_s), "end_s": float(seg_end_s)})
                    lost_ranges.append((seg_start_f, seg_end_f))
                    seg_start_s = seg_start_f = None
            if seg_start_s is not None and seg_start_f is not None and seg_end_f is not None:
                lost_segments.append({"start_s": float(seg_start_s), "end_s": float(seg_end_s)})
                lost_ranges.append((seg_start_f, seg_end_f))

            filled = interpolate_records(records, fps, max_gap_s=0.6, max_jump_px=220.0)
            interp_count = sum(1 for r in filled.values() if r["src"] == "INTERP")

            # Pass 3/3: Render annotated browser-playable output via existing codec selector
            if progress_callback is not None:
                progress_callback(
                    progress_pct=70.0,
                    sampled_frames=len(sampled_keys),
                    diagnostics="Pass 3/3: Rendering tracked video",
                )

            output_base = (
                self._settings.outputs_dir / f"{record.media_id}_{active_report_id}_hybrid"
            ).resolve()
            (
                writer,
                output_path,
                codec_used,
                backend_used,
                playback_warning,
                writer_frame_size,
            ) = select_video_writer(
                output_base,
                fps,
                (w, h),
                preferred_codec=config.preferred_codec,
            )

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            trail: deque[tuple[int, int]] = deque(maxlen=25)
            colors = {
                "YOLOE": (0, 220, 0),
                "CV_FALLBACK": (0, 165, 255),
                "CV_REACQ": (255, 0, 220),
                "INTERP": (255, 220, 0),
                "LOST": (0, 0, 255),
            }

            rng_i = 0
            while processed_frames < total_frames:
                if _wait_if_paused(pause_event, cancel_event):
                    cancelled = True
                    break
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                while rng_i < len(lost_ranges) and processed_frames > lost_ranges[rng_i][1]:
                    rng_i += 1
                in_lost_gap = (
                    rng_i < len(lost_ranges)
                    and lost_ranges[rng_i][0] <= processed_frames <= lost_ranges[rng_i][1]
                )

                rec = filled.get(processed_frames)
                vis = frame.copy()
                if rec is not None and rec["box"] is not None:
                    bx1, by1, bx2, by2 = rec["box"]
                    src = rec["src"]
                    color = colors[src]
                    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                    trail.append((cx, cy))
                    cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 1, cv2.LINE_AA)
                    label = f"{prompt} {float(rec['score']):.2f}" if src == "YOLOE" else prompt
                    (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                    tx = max(4, min(bx1, vis.shape[1] - tw - 6))
                    cv2.putText(
                        vis,
                        label,
                        (tx, max(20, by1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1, cv2.LINE_AA,
                    )
                elif in_lost_gap or (rec is not None and rec["src"] == "LOST"):
                    trail.clear()
                    cv2.putText(
                        vis,
                        "OFF_FRAME / LOST",
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        colors["LOST"],
                        2,
                    )


                if (vis.shape[1], vis.shape[0]) != writer_frame_size:
                    vis = cv2.resize(vis, writer_frame_size, interpolation=cv2.INTER_AREA)

                writer.write(vis)
                processed_frames += 1

                if progress_callback is not None and processed_frames % 15 == 0:
                    elapsed = max(time.perf_counter() - start_time, 0.001)
                    pct = round(70.0 + min(29.5, (processed_frames / max(1, total_frames)) * 29.5), 2)
                    progress_callback(
                        processed_frames=processed_frames,
                        sampled_frames=len(sampled_keys),
                        total_frames=total_frames,
                        progress_pct=pct,
                        fps_effective=round(processed_frames / elapsed, 3),
                        elapsed_seconds=round(elapsed, 3),
                        codec_used=codec_used,
                        backend_used=backend_used,
                        playback_warning=playback_warning,
                    )
        except Exception:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()
            self._model_manager.unload_all()

        elapsed_total = round(max(time.perf_counter() - start_time, 0.001), 3)
        fps_final = round(processed_frames / elapsed_total, 3) if processed_frames > 0 else None

        if cancelled:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            return VideoProcessOutcome(
                status="cancelled",
                report_id=None,
                processed_frames=processed_frames,
                sampled_frames=len(sampled_keys),
                total_frames=total_frames,
                progress_pct=0.0,
                fps_effective=fps_final,
                elapsed_seconds=elapsed_total,
                codec_used=codec_used,
                backend_used=backend_used,
                output_url=None,
                playback_warning=playback_warning,
            )

        if output_path is None or not output_path.is_file() or output_path.stat().st_size == 0:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            raise VisionTrackError("Encoded hybrid tracking video file is missing or empty.")

        output_url = f"/api/v1/files/outputs/{output_path.name}"
        completed_at = datetime.now(UTC).isoformat()

        tracked_pts = [
            TrajectoryPoint(
                frame_index=idx,
                timestamp_seconds=float(filled[idx]["t_sec"]),
                x=round((filled[idx]["box"][0] + filled[idx]["box"][2]) * 0.5, 2),
                y=round((filled[idx]["box"][1] + filled[idx]["box"][3]) * 0.5, 2),
            )
            for idx in sorted(filled.keys())
            if filled[idx]["box"] is not None
        ]
        last_valid_box = next(
            (filled[idx]["box"] for idx in sorted(filled.keys(), reverse=True) if filled[idx]["box"] is not None),
            list(anchor_box),
        )
        valid_records = [filled[k] for k in sorted(filled.keys()) if filled[k]["box"] is not None]
        first_valid_frame = valid_records[0]["frame_idx"] if valid_records else anchor_idx
        last_valid_frame = valid_records[-1]["frame_idx"] if valid_records else anchor_idx
        first_valid_t = float(valid_records[0]["t_sec"]) if valid_records else round(anchor_idx / fps, 3)
        last_valid_t = float(valid_records[-1]["t_sec"]) if valid_records else round(anchor_idx / fps, 3)

        single_track_summary = TrackSummary(
            track_id=1,
            class_name=prompt,
            first_frame=first_valid_frame,
            last_frame=last_valid_frame,
            first_timestamp_seconds=first_valid_t,
            last_timestamp_seconds=last_valid_t,
            observation_count=max(1, yoloe_hits + cv_hits + reacq_hits),
            avg_confidence=round(anchor_conf, 4),
            max_confidence=round(anchor_conf, 4),
            last_bbox=BoundingBox(
                x1=float(last_valid_box[0]),
                y1=float(last_valid_box[1]),
                x2=float(last_valid_box[2]),
                y2=float(last_valid_box[3]),
            ),
            trajectory=tracked_pts[-300:],
        )

        hybrid_summary = {
            "prompt": prompt,
            "anchor": {
                "frame_idx": anchor_idx,
                "t_sec": round(anchor_idx / fps, 2),
                "box": list(anchor_box),
                "conf": round(anchor_conf, 3),
            },
            "sampled_frames": len(sampled_keys),
            "yoloe_hits": yoloe_hits,
            "cv_fallback_hits": cv_hits,
            "cv_reacq_hits": reacq_hits,
            "lost_sampled": lost_hits,
            "interpolated_frames": interp_count,
            "tracked_pct_sampled": coverage_pct,
            "lost_segments": lost_segments,
            "wall_time_s": round(elapsed_total, 1),
            "legend": dict(HYBRID_TRACKING_LEGEND),
        }

        detected_summary = [
            VideoClassSummaryItem(
                class_name=prompt,
                source="Hybrid CV",
                peak_per_frame=1,
                frames_present=yoloe_hits + cv_hits + reacq_hits,
                max_confidence=round(anchor_conf, 4),
                unique_track_ids=1 if job_type == "video_tracking" else None,
            )
        ]

        self._storage.update_media_metadata(
            record.media_id,
            metadata,
            output_entry={
                "report_id": active_report_id,
                "report_type": job_type,
                "output_url": output_url,
                "codec_used": codec_used,
                "backend_used": backend_used,
                "created_at": completed_at,
            },
        )

        report_payload: dict[str, Any] = {
            "report_id": active_report_id,
            "report_type": job_type,
            "tracker_name": "hybrid_dark_object",
            "media_id": record.media_id,
            "detector_model": "yoloe26s",
            "custom_classes": [prompt],
            "model_name": weights_filename,
            "device": self._settings.inference_device,
            "conf_threshold": config.conf,
            "imgsz": config.imgsz,
            "frame_stride": config.stride,
            "max_frames": config.max_frames,
            "preferred_codec": config.preferred_codec,
            "hybrid_contrast_mode": True,
            "hybrid_tracking": hybrid_summary,
            "frames_processed": processed_frames,
            "frames_analyzed": len(sampled_keys),
            "unique_track_count": 1,
            "total_detections": yoloe_hits + cv_hits + reacq_hits,
            "max_detections_per_frame": 1,
            "class_counts_total": {prompt: yoloe_hits + cv_hits + reacq_hits},
            "class_colors": {},
            "detected_summary": [item.model_dump() for item in detected_summary],
            "low_conf_summary": [],
            "tracks": [single_track_summary.model_dump()] if job_type == "video_tracking" else [],
            "per_frame": [],
            "codec_used": codec_used,
            "backend_used": backend_used,
            "playback_warning": playback_warning,
            "output_url": output_url,
            "video_metadata": metadata.model_dump(),
            "notes": [
                YOLOE_CAVEAT,
                "Hybrid Dark-Object Tracking (Beta) uses YOLOE-26s + OpenCV local contrast fallback/re-acquisition (red OFF_FRAME/LOST when occluded).",
            ],
            "created_at": completed_at,
        }
        self._reports.save_report(active_report_id, report_payload)

        logger.info(
            "Completed hybrid single-object video tracking",
            extra={
                "report_id": active_report_id,
                "media_id": record.media_id,
                "prompt": prompt,
                "tracked_pct_sampled": coverage_pct,
                "elapsed_seconds": elapsed_total,
            },
        )

        return VideoProcessOutcome(
            status="completed",
            report_id=active_report_id,
            processed_frames=processed_frames,
            sampled_frames=len(sampled_keys),
            total_frames=total_frames,
            progress_pct=100.0,
            fps_effective=fps_final,
            elapsed_seconds=elapsed_total,
            codec_used=codec_used,
            backend_used=backend_used,
            output_url=output_url,
            playback_warning=playback_warning,
            detected_summary=detected_summary,
            hybrid_tracking=hybrid_summary,
            diagnostics=None,
        )
