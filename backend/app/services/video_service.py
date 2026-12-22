"""Frame-by-frame CPU video analysis, metadata extraction, and codec selection service."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import DetectionItem, SupportedColor
from app.schemas.media import MediaMetadata
from app.schemas.mediapipe_tasks import FaceDetectionItem, HandDetectionItem
from app.schemas.video import (
    DEFAULT_DANGER_WATCHLIST,
    FrameDetectionSummary,
    VideoAnalysisRequest,
    VideoClassSummaryItem,
    VideoDangerSummary,
    VideoObjectColorSummary,
    VideoPeopleSummary,
)
from app.services.detection_service import split_detection_tiers
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    YOLOE_PF_CAVEAT,
    compute_bbox_iou,
    detector_model_key_and_filename,
    extract_detections_from_result,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.association_service import PersonWeaponAssociator
from app.services.mediapipe_service import (
    MediaPipeService,
    MultiFingerVideoTracker,
    build_people_overlay_items,
    build_video_people_summary,
    draw_hand_skeletons_on_frame,
    draw_multi_finger_overlay,
    run_video_face_pass,
    run_video_hand_pass,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import (
    FINGER_COLORS_HEX,
    assign_frame_class_colors,
    draw_detections_overlay,
    draw_person_weapon_links_overlay,
    estimate_box_color,
    match_custom_hex_colors,
)

logger = logging.getLogger(__name__)

_CODEC_CANDIDATES: list[tuple[str, str, bool]] = [
    ("avc1", ".mp4", True),
    ("H264", ".mp4", True),
    ("VP80", ".webm", True),
    ("mp4v", ".mp4", False),
]


@dataclass(frozen=True)
class VideoProcessOutcome:
    """Internal result returned by background video processing services."""

    status: str
    report_id: str | None
    processed_frames: int
    sampled_frames: int
    total_frames: int | None
    progress_pct: float
    fps_effective: float | None
    elapsed_seconds: float
    codec_used: str | None
    backend_used: str | None
    output_url: str | None
    playback_warning: str | None
    target_status: str | None = None
    class_colors: dict[str, str] = field(default_factory=dict)
    detected_summary: list[VideoClassSummaryItem] = field(default_factory=list)
    low_conf_summary: list[VideoClassSummaryItem] = field(default_factory=list)
    people_summary: VideoPeopleSummary = field(default_factory=VideoPeopleSummary)
    danger_summary: VideoDangerSummary = field(default_factory=VideoDangerSummary)
    object_color_summary: VideoObjectColorSummary = field(default_factory=VideoObjectColorSummary)
    only_open_fingers: bool = False
    show_folded_labels: bool = False
    danger_priority_only: bool = False
    smooth_danger_alerts: bool = False
    person_weapon_associations: list[dict[str, Any]] = field(default_factory=list)
    person_source: str = "none"
    hybrid_tracking: dict[str, Any] | None = None
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    tracker_config: dict[str, Any] = field(default_factory=dict)
    diagnostics: str | None = None


def _positive_finite_int(value: float) -> int | None:
    if not math.isfinite(value) or value <= 0:
        return None
    return int(round(value))


def _positive_finite_float(value: float) -> float | None:
    if not math.isfinite(value) or value <= 0:
        return None
    return round(float(value), 4)


def extract_video_metadata(video_path: Path) -> MediaMetadata:
    """Extract real container metadata from a video file without fabricating unknown properties."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise BadRequestError("Unable to open video file; container may be corrupted or unsupported.")

    try:
        width = _positive_finite_int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = _positive_finite_int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _positive_finite_float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = _positive_finite_int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration_seconds: float | None = None
        if frame_count is not None and frame_count > 0 and fps is not None and fps > 0:
            duration_seconds = round(frame_count / fps, 3)

        return MediaMetadata(
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration_seconds,
        )
    finally:
        cap.release()


def extract_video_frame_jpeg(
    video_path: Path,
    frame_index: int = 0,
) -> tuple[bytes, int, int, int | None, int]:
    """Decode a single video frame as JPEG bytes without buffering other frames in RAM."""
    import cv2

    if frame_index < 0:
        raise BadRequestError("frame_index must be >= 0.", details={"frame_index": frame_index})

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise BadRequestError("Unable to open video file; container may be corrupted or unsupported.")

    try:
        frame_count = _positive_finite_int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count is not None and frame_index >= frame_count:
            raise BadRequestError(
                f"Requested frame_index={frame_index} exceeds video frame_count={frame_count}.",
                details={"frame_index": frame_index, "frame_count": frame_count},
            )

        if frame_index > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        ok, frame = cap.read()
        if (not ok or frame is None) and 0 < frame_index <= 120:
            # Fallback to sequential stepping when container seek is imprecise on intermediate frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for _ in range(frame_index + 1):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

        if not ok or frame is None:
            raise BadRequestError(
                f"Requested frame_index={frame_index} could not be read from video.",
                details={"frame_index": frame_index, "frame_count": frame_count},
            )

        actual_h, actual_w = int(frame.shape[0]), int(frame.shape[1])
        encode_ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not encode_ok:
            raise VisionTrackError("Failed to encode video preview frame to JPEG.")

        return encoded.tobytes(), actual_w, actual_h, frame_count, frame_index
    finally:
        cap.release()


def _ordered_codec_candidates(preferred_codec: str | None) -> list[tuple[str, str, bool]]:
    if preferred_codec is None or not preferred_codec.strip():
        return list(_CODEC_CANDIDATES)

    normalized = preferred_codec.strip().lower()
    matched = [item for item in _CODEC_CANDIDATES if item[0].lower() == normalized]
    if not matched:
        supported = [item[0] for item in _CODEC_CANDIDATES]
        raise BadRequestError(
            f"Unsupported preferred_codec '{preferred_codec}'.",
            details={"supported_codecs": supported},
        )
    remaining = [item for item in _CODEC_CANDIDATES if item[0].lower() != normalized]
    return matched + remaining


def _even_dimensions(width: int, height: int) -> tuple[int, int]:
    even_w = width if width % 2 == 0 else max(2, width - 1)
    even_h = height if height % 2 == 0 else max(2, height - 1)
    return even_w, even_h


def select_video_writer(
    output_base_path: Path,
    fps: float,
    frame_size: tuple[int, int],
    preferred_codec: str | None = None,
) -> tuple[Any, Path, str, str, str | None, tuple[int, int]]:
    """Open the highest-priority working OpenCV VideoWriter for the target frame size."""
    import cv2

    safe_fps = fps if (math.isfinite(fps) and fps > 0) else 25.0
    candidates = _ordered_codec_candidates(preferred_codec)
    orig_w, orig_h = frame_size

    for codec, ext, browser_native in candidates:
        candidate_size = _even_dimensions(orig_w, orig_h) if codec in {"avc1", "H264"} else (orig_w, orig_h)
        target_path = output_base_path.with_suffix(ext)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(target_path), fourcc, safe_fps, candidate_size)
        if writer.isOpened():
            backend_used = writer.getBackendName()
            playback_warning = (
                None
                if browser_native
                else (
                    "Output uses mp4v codec; valid MP4 for download and desktop players, "
                    "but may not play inline in all browsers."
                )
            )
            return writer, target_path, codec, backend_used, playback_warning, candidate_size

        writer.release()
        if target_path.exists():
            target_path.unlink(missing_ok=True)

    raise VisionTrackError("Unable to initialize any supported video encoder.")


def primary_detector_outputs_person(
    detector_model: str,
    custom_classes: Sequence[str] | None,
) -> bool:
    """Return True when the active primary detector already emits COCO `person` detections."""
    if detector_model in {"yolo26n", "yoloe26s_pf"}:
        return True
    if detector_model == "yoloe26s" and custom_classes:
        return any(str(cls_name).strip().lower() == "person" for cls_name in custom_classes)
    return False


def _create_default_person_bytetracker(person_conf: float, track_buffer: int) -> Any:
    """Create a fresh CPU ByteTrack instance for sequential person-only tracking."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    params = {
        "tracker_type": "bytetrack",
        "track_high_thresh": round(min(0.25, float(person_conf)), 4),
        "track_low_thresh": round(min(0.10, float(person_conf)), 4),
        "new_track_thresh": round(min(0.25, float(person_conf)), 4),
        "track_buffer": int(track_buffer),
        "match_thresh": 0.8,
        "fuse_score": True,
    }
    return BYTETracker(IterableSimpleNamespace(**params))


class _PersonTrackerInput:
    """Lightweight detection container for feeding person detections into BYTETracker."""

    def __init__(self, xyxy: Any, xywh: Any, conf: Any, cls: Any) -> None:
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    @classmethod
    def from_detections(cls, detections: Sequence[DetectionItem]) -> _PersonTrackerInput:
        import numpy as np

        if not detections:
            return cls(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                xywh=np.zeros((0, 4), dtype=np.float32),
                conf=np.zeros((0,), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.float32),
            )
        xyxy = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections],
            dtype=np.float32,
        )
        cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
        cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
        w = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0])
        h = np.maximum(0.0, xyxy[:, 3] - xyxy[:, 1])
        xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        conf_arr = np.asarray([d.confidence for d in detections], dtype=np.float32)
        cls_arr = np.asarray([d.class_id for d in detections], dtype=np.float32)
        return cls(xyxy=xyxy, xywh=xywh, conf=conf_arr, cls=cls_arr)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])

    def __getitem__(self, mask: Any) -> _PersonTrackerInput:
        return _PersonTrackerInput(
            xyxy=self.xyxy[mask],
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


def _extract_person_tracks_array(tracks_array: Any) -> list[dict[str, Any]]:
    if tracks_array is None or len(tracks_array) == 0:
        return []
    persons: list[dict[str, Any]] = []
    for row in tracks_array:
        persons.append(
            {
                "track_id": int(row[4]),
                "confidence": round(min(1.0, max(0.0, float(row[5]))), 4),
                "bbox": [
                    round(float(row[0]), 2),
                    round(float(row[1]), 2),
                    round(float(row[2]), 2),
                    round(float(row[3]), 2),
                ],
            }
        )
    return persons


def run_video_person_track_pass(
    *,
    settings: Settings,
    model_manager: ModelManager,
    input_path: Path,
    sampled_frame_indices: set[int],
    target_size: tuple[int, int],
    max_frames: int | None,
    person_conf: float,
    imgsz: int,
    use_nms: bool,
    track_buffer: int = 45,
    tracker_factory: Callable[[float], Any] | None = None,
    cancel_event: threading.Event,
    pause_event: threading.Event | None = None,
    progress_callback: Callable[..., None] | None = None,
    progress_range: tuple[float, float] = (33.3, 66.6),
    total_frames_target: int | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], float, bool]:
    """Sequential `YOLO26n` COCO person-only (`classes=[0]`) + ByteTrack pass under MAX_ACTIVE_MODELS=1."""
    import cv2

    if not sampled_frame_indices:
        return {}, 0.0, False

    pass_start = time.perf_counter()
    persons_by_frame: dict[int, list[dict[str, Any]]] = {}
    cancelled = False
    max_sampled_idx = max(sampled_frame_indices)
    cap: Any = None
    nms_arg = None if use_nms else False

    # Enforce strict MAX_ACTIVE_MODELS=1 eviction BEFORE loading YOLO26n.
    model_manager.unload_all()
    model_key, _weights = detector_model_key_and_filename(settings, "yolo26n")

    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise BadRequestError("Unable to re-open video stream for sequential person pass.")

        inference_lock = model_manager.get_inference_lock(model_key)
        with inference_lock:
            model, _key, _filename = load_detector_for_request(
                settings,
                model_manager,
                "yolo26n",
                None,
            )
            tracker = (
                tracker_factory(person_conf)
                if tracker_factory is not None
                else _create_default_person_bytetracker(person_conf, track_buffer)
            )
            frame_index = 0
            frames_read = 0
            while True:
                while pause_event is not None and not pause_event.is_set():
                    if cancel_event.is_set():
                        cancelled = True
                        break
                    pause_event.wait(timeout=0.05)

                if cancel_event.is_set() or cancelled:
                    cancelled = True
                    break
                if frame_index > max_sampled_idx:
                    break
                if max_frames is not None and frames_read >= max_frames:
                    break

                ok, current_frame = cap.read()
                if not ok or current_frame is None:
                    break

                if frame_index in sampled_frame_indices:
                    cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                    if (cur_w, cur_h) != target_size:
                        working_frame = cv2.resize(
                            current_frame, target_size, interpolation=cv2.INTER_AREA
                        )
                    else:
                        working_frame = current_frame

                    results = model.predict(
                        source=working_frame,
                        conf=person_conf,
                        imgsz=imgsz,
                        classes=[0],
                        device=settings.inference_device,
                        nms=nms_arg,
                        verbose=False,
                    )
                    if not results:
                        raise VisionTrackError("YOLO26n person pass produced no inference result.")

                    raw_dets, _counts = extract_detections_from_result(
                        results[0], source="yolo26n"
                    )
                    person_dets = [
                        d
                        for d in raw_dets
                        if d.class_id == 0 or d.class_name.strip().lower() == "person"
                    ]
                    tracks_arr = tracker.update(
                        _PersonTrackerInput.from_detections(person_dets),
                        working_frame,
                    )
                    persons_by_frame[frame_index] = _extract_person_tracks_array(tracks_arr)

                frames_read += 1
                if progress_callback is not None and total_frames_target and total_frames_target > 0:
                    start_pct, end_pct = progress_range
                    pct = min(
                        end_pct,
                        round(start_pct + (frames_read / total_frames_target) * (end_pct - start_pct), 2),
                    )
                    progress_callback(progress_pct=pct)

                frame_index += 1
    finally:
        if cap is not None:
            cap.release()
        model_manager.unload_all()

    pass_ms = round((time.perf_counter() - pass_start) * 1000.0, 2)
    return persons_by_frame, pass_ms, cancelled


def detector_source_label(detector_model: str) -> str:
    """Return a clean human-readable source tag for summary cards."""
    if detector_model == "yoloe26s_pf":
        return "Open-Vocab"
    if detector_model == "yoloe26s":
        return "Prompted"
    return "COCO"


def dedupe_overlapping_boxes(
    items: Sequence[Any],
    iou_threshold: float = 0.55,
    *,
    reference_items: Sequence[Any] = (),
) -> tuple[list[Any], int]:
    """Keep highest-confidence boxes across classes when IoU >= `iou_threshold`."""
    if not items:
        return [], 0

    refs = list(reference_items)
    kept: list[Any] = []
    removed = 0

    sorted_items = sorted(
        items,
        key=lambda d: float(getattr(d, "confidence", 0.0) or 0.0),
        reverse=True,
    )
    for cand in sorted_items:
        cand_bbox = getattr(cand, "bbox", None)
        if cand_bbox is None:
            continue
        if any(compute_bbox_iou(cand_bbox, ref.bbox) >= iou_threshold for ref in refs):
            removed += 1
            continue
        if any(compute_bbox_iou(cand_bbox, prev.bbox) >= iou_threshold for prev in kept):
            removed += 1
            continue
        kept.append(cand)
    return kept, removed


def is_danger_watchlist_item(
    item: Any,
    *,
    watchlist_set: frozenset[str],
    min_conf: float,
    forced_danger_track_ids: frozenset[int] = frozenset(),
) -> bool:
    """Return True if an item qualifies as a watchlist hit directly or via hysteresis track ID."""
    if not watchlist_set:
        return False
    cls_lower = str(getattr(item, "class_name", "")).strip().lower()
    if cls_lower not in watchlist_set:
        return False
    conf_val = float(getattr(item, "confidence", 0.0) or 0.0)
    if conf_val >= min_conf:
        return True
    track_id = getattr(item, "track_id", None)
    return track_id is not None and int(track_id) in forced_danger_track_ids


def evaluate_banner_hold_step(
    hit_count: int,
    *,
    hold_remaining: int,
    hold_steps: int,
    enabled: bool,
    smooth_enabled: bool,
) -> tuple[bool, int]:
    """Update analyzed-step banner hold state; return `(show_banner, next_hold_remaining)`."""
    if not enabled:
        return False, 0
    if hit_count > 0:
        next_hold = max(0, hold_steps) if smooth_enabled else 0
        return True, next_hold
    if smooth_enabled and hold_remaining > 0:
        return True, hold_remaining - 1
    return False, 0


def enrich_and_filter_items_by_color(
    items: Sequence[Any],
    frame_bgr: Any,
    *,
    color_enabled: bool,
    color_filter_set: frozenset[str],
    custom_hex_colors: Sequence[str] = (),
    custom_color_labels: Mapping[str, str] | None = None,
    custom_color_min_share: float = 0.15,
    danger_enabled: bool,
    danger_watchlist_set: frozenset[str],
    danger_min_conf: float,
    forced_danger_track_ids: frozenset[int] = frozenset(),
) -> list[Any]:
    """Attach dominant/custom HSV colours to primary items and apply colour filters preserving danger hits."""
    if not color_enabled or not items:
        return list(items)

    has_named_filter = bool(color_filter_set)
    has_custom_filter = bool(custom_hex_colors)
    filtering_active = has_named_filter or has_custom_filter
    labels_map = custom_color_labels or {}

    kept: list[Any] = []
    for item in items:
        cls_name = getattr(item, "class_name", None)
        dom_color, share = estimate_box_color(frame_bgr, item.bbox, cls_name)

        matched_hex: str | None = None
        matched_label: str | None = None
        matched_share: float | None = None
        if has_custom_filter:
            cand_hex, cand_share = match_custom_hex_colors(
                frame_bgr,
                item.bbox,
                custom_hex_colors,
                class_name=cls_name,
            )
            if cand_hex is not None and cand_share >= custom_color_min_share:
                matched_hex = cand_hex
                matched_label = labels_map.get(cand_hex) or cand_hex
                matched_share = cand_share

        updated = item.model_copy(
            update={
                "color": dom_color,
                "color_share": share,
                "custom_color_hex": matched_hex,
                "custom_color_label": matched_label,
                "custom_color_share": matched_share,
            }
        )
        if filtering_active:
            is_danger_hit = danger_enabled and is_danger_watchlist_item(
                updated,
                watchlist_set=danger_watchlist_set,
                min_conf=danger_min_conf,
                forced_danger_track_ids=forced_danger_track_ids,
            )
            named_ok = has_named_filter and (dom_color in color_filter_set)
            custom_ok = has_custom_filter and (matched_hex is not None)
            if not is_danger_hit and not (named_ok or custom_ok):
                continue
        kept.append(updated)
    return kept


def summarize_object_colors(
    per_frame_items: Sequence[Sequence[Any]],
    *,
    enabled: bool,
    filter_colors: Sequence[SupportedColor],
    custom_hex_colors: Sequence[str] = (),
) -> VideoObjectColorSummary:
    """Aggregate per-color, custom shade, and per-(class, color) counts across analyzed detections."""
    if not enabled:
        return VideoObjectColorSummary(
            enabled=False,
            filter_colors=[],
            custom_hex_colors=[],
            custom_color_counts={},
            color_counts={},
            by_class_color={},
        )

    color_counts: dict[str, int] = {}
    custom_color_counts: dict[str, int] = {}
    by_class_color: dict[str, dict[str, int]] = {}
    for frame_items in per_frame_items:
        for item in frame_items:
            col = getattr(item, "color", None)
            custom_hex = getattr(item, "custom_color_hex", None)
            custom_label = getattr(item, "custom_color_label", None)
            cls_name = str(getattr(item, "class_name", "object"))
            if col:
                color_counts[col] = color_counts.get(col, 0) + 1
            if custom_hex:
                custom_key = str(custom_label or custom_hex)
                custom_color_counts[custom_key] = custom_color_counts.get(custom_key, 0) + 1
                cls_map = by_class_color.setdefault(cls_name, {})
                cls_map[custom_key] = cls_map.get(custom_key, 0) + 1
            elif col:
                cls_map = by_class_color.setdefault(cls_name, {})
                cls_map[col] = cls_map.get(col, 0) + 1

    sorted_counts = dict(sorted(color_counts.items(), key=lambda pair: (-pair[1], pair[0])))
    sorted_custom = dict(sorted(custom_color_counts.items(), key=lambda pair: (-pair[1], pair[0])))
    sorted_by_class = {
        cls_name: dict(sorted(cmap.items(), key=lambda pair: (-pair[1], pair[0])))
        for cls_name, cmap in sorted(by_class_color.items())
    }
    return VideoObjectColorSummary(
        enabled=True,
        filter_colors=list(filter_colors),
        custom_hex_colors=list(custom_hex_colors),
        custom_color_counts=sorted_custom,
        color_counts=sorted_counts,
        by_class_color=sorted_by_class,
    )


def resolve_priority_frame_items(
    items: Sequence[Any],
    *,
    priority_enabled: bool,
    watchlist_set: frozenset[str],
    min_conf: float,
    forced_danger_track_ids: frozenset[int] = frozenset(),
) -> tuple[list[Any], bool]:
    """Return `(danger_only_items, True)` on weapon-hit frames when Weapon-Priority Mode is active."""
    if not items or not priority_enabled or not watchlist_set:
        return list(items), False

    danger_hits = [
        item
        for item in items
        if is_danger_watchlist_item(
            item,
            watchlist_set=watchlist_set,
            min_conf=min_conf,
            forced_danger_track_ids=forced_danger_track_ids,
        )
    ]
    if not danger_hits:
        return list(items), False
    return danger_hits, True


def apply_danger_watchlist_to_items(
    items: Sequence[Any],
    *,
    enabled: bool,
    watchlist_set: frozenset[str],
    min_conf: float,
    img_w: int,
    img_h: int,
    include_track_id: bool = False,
    forced_danger_track_ids: frozenset[int] = frozenset(),
    force_banner: bool = False,
) -> tuple[list[Any], str | None]:
    """Format primary items with danger watchlist overrides and/or object colour tags."""
    active_danger = bool(enabled and watchlist_set)
    if not items:
        return [], ("POTENTIAL DANGER - VERIFY" if (active_danger and force_banner) else None)

    danger_bgr = (0, 0, 230)
    danger_thickness = max(3, min(7, round(max(1, img_h, img_w) / 260)))
    hit_count = 0
    prepared: list[Any] = []

    for item in items:
        cls_name = str(getattr(item, "class_name", ""))
        conf_val = float(getattr(item, "confidence", 0.0) or 0.0)
        track_id = getattr(item, "track_id", None)
        det_custom = getattr(item, "custom_color_label", None) or getattr(
            item, "custom_color_hex", None
        )
        det_color = det_custom or getattr(item, "color", None)
        color_tag = f" · {det_color}" if det_color else ""
        assoc_status = getattr(item, "association_status", None)
        assoc_pid = getattr(item, "associated_person_track_id", None)
        if assoc_status == "linked" and assoc_pid is not None:
            assoc_tag = f" · P#{assoc_pid}"
        elif assoc_status in {"ambiguous", "unassigned"}:
            assoc_tag = " · ?"
        else:
            assoc_tag = ""

        if active_danger and is_danger_watchlist_item(
            item,
            watchlist_set=watchlist_set,
            min_conf=min_conf,
            forced_danger_track_ids=forced_danger_track_ids,
        ):
            hit_count += 1
            if include_track_id and track_id is not None:
                label = f"POTENTIAL DANGER: #{track_id} {cls_name}{color_tag} {conf_val * 100:.1f}%{assoc_tag}"
            else:
                label = f"POTENTIAL DANGER: {cls_name}{color_tag} {conf_val * 100:.1f}%{assoc_tag}"
            prepared.append(
                SimpleNamespace(
                    class_name=cls_name,
                    confidence=conf_val,
                    bbox=item.bbox,
                    display_label=label,
                    color_override=danger_bgr,
                    thickness_override=danger_thickness,
                    is_danger_hit=True,
                )
            )
        elif det_color or assoc_tag:
            if include_track_id and track_id is not None:
                label = f"#{track_id} {cls_name}{color_tag} {conf_val * 100:.1f}%{assoc_tag}"
            else:
                label = f"{cls_name}{color_tag} {conf_val * 100:.1f}%{assoc_tag}"
            prepared.append(
                SimpleNamespace(
                    class_name=cls_name,
                    confidence=conf_val,
                    bbox=item.bbox,
                    display_label=label,
                )
            )
        else:
            prepared.append(item)

    banner = "POTENTIAL DANGER - VERIFY" if (hit_count > 0 or (active_danger and force_banner)) else None
    return prepared, banner


def summarize_video_danger(
    per_frame_items: Sequence[Sequence[Any]],
    *,
    enabled: bool,
    watchlist: Sequence[str],
    min_conf: float,
    priority_only: bool = False,
    deduped_overlap_count: int = 0,
    hysteresis_kept_hits: int = 0,
    forced_hits_per_frame: Sequence[frozenset[int]] | None = None,
) -> VideoDangerSummary:
    """Aggregate potential danger watchlist hits across analyzed frames."""
    if not enabled:
        return VideoDangerSummary(
            enabled=False,
            watchlist=[],
            frames_with_hits=0,
            hit_classes=[],
            peak_per_frame=0,
            max_confidence=None,
            priority_only=False,
            priority_suppressed_frames=0,
            deduped_overlap_count=deduped_overlap_count,
            hysteresis_kept_hits=0,
        )

    normalized_watchlist = list(watchlist)
    watchlist_set = frozenset(item.strip().lower() for item in normalized_watchlist if item.strip())
    frames_with_hits = 0
    priority_suppressed_frames = 0
    peak_per_frame = 0
    max_conf: float | None = None
    hit_classes: set[str] = set()

    for idx, frame_items in enumerate(per_frame_items):
        forced_ids = (
            forced_hits_per_frame[idx]
            if forced_hits_per_frame is not None and idx < len(forced_hits_per_frame)
            else frozenset()
        )
        hits_here = 0
        for item in frame_items:
            if is_danger_watchlist_item(
                item,
                watchlist_set=watchlist_set,
                min_conf=min_conf,
                forced_danger_track_ids=forced_ids,
            ):
                cls_name = str(getattr(item, "class_name", ""))
                conf_val = float(getattr(item, "confidence", 0.0) or 0.0)
                hits_here += 1
                hit_classes.add(cls_name)
                rounded = round(conf_val, 4)
                max_conf = rounded if max_conf is None else max(max_conf, rounded)
        if hits_here > 0:
            frames_with_hits += 1
            peak_per_frame = max(peak_per_frame, hits_here)
            if priority_only:
                priority_suppressed_frames += 1

    return VideoDangerSummary(
        enabled=True,
        watchlist=normalized_watchlist,
        frames_with_hits=frames_with_hits,
        hit_classes=sorted(hit_classes),
        peak_per_frame=peak_per_frame,
        max_confidence=max_conf,
        priority_only=priority_only,
        priority_suppressed_frames=priority_suppressed_frames,
        deduped_overlap_count=deduped_overlap_count,
        hysteresis_kept_hits=hysteresis_kept_hits,
    )


def summarize_video_classes(
    per_frame_items: Sequence[Sequence[Any]],
    *,
    source_label: str,
    include_track_ids: bool = False,
) -> list[VideoClassSummaryItem]:
    """Aggregate per-class peak-per-frame, frame presence, max conf, and optional unique tracks."""
    frames_present: dict[str, int] = {}
    peak_per_frame: dict[str, int] = {}
    max_confidence: dict[str, float] = {}
    track_ids_by_class: dict[str, set[int]] = defaultdict(set)

    for frame_items in per_frame_items:
        frame_counts: dict[str, int] = {}
        for item in frame_items:
            cls_name = str(item.class_name)
            conf_val = float(item.confidence)
            frame_counts[cls_name] = frame_counts.get(cls_name, 0) + 1
            if conf_val > max_confidence.get(cls_name, 0.0):
                max_confidence[cls_name] = conf_val
            if include_track_ids:
                tid = getattr(item, "track_id", None)
                if tid is not None:
                    track_ids_by_class[cls_name].add(int(tid))

        for cls_name, count in frame_counts.items():
            frames_present[cls_name] = frames_present.get(cls_name, 0) + 1
            if count > peak_per_frame.get(cls_name, 0):
                peak_per_frame[cls_name] = count

    summaries = [
        VideoClassSummaryItem(
            class_name=cls_name,
            source=source_label,
            peak_per_frame=peak_per_frame[cls_name],
            frames_present=frames_present[cls_name],
            max_confidence=round(max_confidence[cls_name], 4),
            unique_track_ids=len(track_ids_by_class[cls_name]) if include_track_ids else None,
        )
        for cls_name in peak_per_frame
    ]
    summaries.sort(
        key=lambda item: (
            -item.peak_per_frame,
            -item.frames_present,
            -item.max_confidence,
            item.class_name,
        )
    )
    return summaries


def _draw_detections_overlay(frame: Any, detections: list[DetectionItem]) -> Any:
    """Render color-coded detection boxes and label pills via shared OpenCV helper."""
    return draw_detections_overlay(frame, detections)


class VideoService:
    """Processes uploaded videos frame-by-frame with YOLO26n and cooperative cancellation."""

    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        storage_service: StorageService,
        report_service: ReportService,
        mediapipe_service: MediaPipeService | None = None,
    ) -> None:
        self._settings = settings
        self._model_manager = model_manager
        self._storage = storage_service
        self._reports = report_service
        self._mediapipe = mediapipe_service or MediaPipeService(
            settings=settings,
            model_manager=model_manager,
            storage_service=storage_service,
            report_service=report_service,
        )

    def process_video_job(
        self,
        request: VideoAnalysisRequest,
        *,
        cancel_event: threading.Event,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Run sequential multi-pass detection, optional MediaPipe overlays, and video rendering."""
        import cv2

        self._settings.ensure_directories()
        resolve_detector_weights_path(self._settings, request.detector_model)
        primary_supports_person = primary_detector_outputs_person(
            request.detector_model, request.custom_classes
        )
        needs_person_pass = bool(request.associate_person_weapon and not primary_supports_person)
        if needs_person_pass:
            resolve_detector_weights_path(self._settings, "yolo26n")
        if request.include_faces:
            self._mediapipe._resolve_model_path(self._settings.mediapipe_face_model)
        if request.include_hands:
            self._mediapipe._resolve_model_path(self._settings.mediapipe_hand_model)
        _ordered_codec_candidates(request.preferred_codec)

        record = self._storage.get_record(request.media_id)
        if record.media_type != "video":
            raise BadRequestError(
                "Video analysis requires an uploaded video.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )

        input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
        metadata = extract_video_metadata(input_path)
        self._storage.update_media_metadata(record.media_id, metadata)

        active_report_id = report_id or uuid4().hex
        conf = (
            request.conf_threshold
            if request.conf_threshold is not None
            else self._settings.yolo_confidence_threshold
        )
        if request.include_low_conf and request.low_conf_threshold >= conf:
            raise BadRequestError(
                "low_conf_threshold must be strictly less than conf_threshold when include_low_conf is True."
            )

        effective_conf = request.low_conf_threshold if request.include_low_conf else conf
        imgsz = request.imgsz if request.imgsz is not None else self._settings.yolo_image_size
        nms_arg = None if request.use_nms else False
        model_key, weights_filename = detector_model_key_and_filename(
            self._settings, request.detector_model
        )

        danger_min_conf = (
            request.danger_min_conf if request.danger_min_conf is not None else conf
        )
        danger_watchlist_set = frozenset(
            item.strip().lower() for item in request.danger_watchlist if item.strip()
        )
        color_filter_set = frozenset(c.strip().lower() for c in request.color_filter if c.strip())

        if cancel_event.is_set():
            return VideoProcessOutcome(
                status="cancelled",
                report_id=None,
                processed_frames=0,
                sampled_frames=0,
                total_frames=metadata.frame_count,
                progress_pct=0.0,
                fps_effective=None,
                elapsed_seconds=0.0,
                codec_used=None,
                backend_used=None,
                output_url=None,
                playback_warning=None,
            )

        total_frames_target: int | None
        if request.max_frames is not None and metadata.frame_count is not None:
            total_frames_target = min(metadata.frame_count, request.max_frames)
        else:
            total_frames_target = request.max_frames if request.max_frames is not None else metadata.frame_count

        sampled_frames = 0
        total_detections = 0
        total_low_conf = 0
        max_detections_per_frame = 0
        class_counts_total: dict[str, int] = {}
        per_frame_summaries: list[FrameDetectionSummary] = []
        sampled_results: dict[int, tuple[list[DetectionItem], list[DetectionItem]]] = {}
        person_tracks_by_frame: dict[int, list[dict[str, Any]]] = {}
        sampled_frame_order: list[int] = []
        per_frame_primary_lists: list[list[DetectionItem]] = []
        per_frame_low_conf_lists: list[list[DetectionItem]] = []
        seen_classes: set[str] = set()
        cancelled = False
        pass1_frames = 0
        deduped_overlap_count = 0
        total_passes = (
            2
            + (1 if needs_person_pass else 0)
            + (1 if request.include_faces else 0)
            + (1 if request.include_hands else 0)
        )
        pass_slice = 100.0 / total_passes
        stage_timings_ms: dict[str, float] = {}
        start_time = time.perf_counter()

        # Pass 1: Load detector once, stream frames for detections, store lightweight dicts only.
        cap_pass1: Any = None
        target_size: tuple[int, int] = (640, 480)
        try:
            cap_pass1 = cv2.VideoCapture(str(input_path))
            if not cap_pass1.isOpened():
                raise BadRequestError("Unable to open video stream; file may be corrupted.")

            ok, first_frame = cap_pass1.read()
            if not ok or first_frame is None:
                raise BadRequestError("Video contains no readable frames.")

            src_h, src_w = int(first_frame.shape[0]), int(first_frame.shape[1])
            max_w = self._settings.video_process_max_width
            if src_w > max_w:
                scale = max_w / src_w
                target_size = (max_w, max(2, int(round(src_h * scale))))
            else:
                target_size = (src_w, src_h)

            inference_lock = self._model_manager.get_inference_lock(model_key)
            with inference_lock:
                model, _key, weights_filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    request.detector_model,
                    request.custom_classes,
                )

            frame_index = 0
            current_frame: Any = first_frame
            danger_min_conf = (
                request.danger_min_conf if request.danger_min_conf is not None else conf
            )
            danger_watchlist_set = frozenset(
                item.strip().lower() for item in request.danger_watchlist if item.strip()
            )
            color_filter_set = frozenset(c.strip().lower() for c in request.color_filter if c.strip())
            primary_person_tracker = (
                _create_default_person_bytetracker(conf, 45)
                if (request.associate_person_weapon and primary_supports_person)
                else None
            )

            while current_frame is not None:
                if cancel_event.is_set():
                    cancelled = True
                    break

                cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                if (cur_w, cur_h) != target_size:
                    working_frame = cv2.resize(current_frame, target_size, interpolation=cv2.INTER_AREA)
                else:
                    working_frame = current_frame

                if frame_index % request.frame_stride == 0:
                    predict_kwargs: dict[str, Any] = {
                        "source": working_frame,
                        "conf": effective_conf,
                        "imgsz": imgsz,
                        "device": self._settings.inference_device,
                        "nms": nms_arg,
                        "verbose": False,
                    }
                    if (
                        request.smooth_danger_alerts
                        and request.use_nms
                        and request.detector_model == "yoloe26s"
                    ):
                        predict_kwargs["agnostic_nms"] = True

                    with inference_lock:
                        results = model.predict(**predict_kwargs)
                    if not results:
                        raise VisionTrackError("YOLO model produced no inference result during video processing.")

                    raw_detections, _raw_counts = extract_detections_from_result(
                        results[0], source=request.detector_model
                    )
                    if request.include_low_conf:
                        primary_dets, low_conf_dets = split_detection_tiers(
                            raw_detections,
                            primary_conf=conf,
                            low_conf_threshold=request.low_conf_threshold,
                            iou_threshold=0.50,
                            max_low_conf=request.low_conf_cap_per_frame,
                        )
                    else:
                        primary_dets = [
                            item.model_copy(update={"tier": "primary"})
                            for item in sorted(raw_detections, key=lambda d: d.confidence, reverse=True)
                        ]
                        low_conf_dets = []

                    if request.smooth_danger_alerts:
                        primary_dets, pri_dedup = dedupe_overlapping_boxes(
                            primary_dets, iou_threshold=0.55
                        )
                        low_conf_dets, low_dedup = dedupe_overlapping_boxes(
                            low_conf_dets, iou_threshold=0.55, reference_items=primary_dets
                        )
                        deduped_overlap_count += pri_dedup + low_dedup

                    if primary_person_tracker is not None:
                        person_dets = [
                            d for d in primary_dets if d.class_name.strip().lower() == "person"
                        ]
                        p_arr = primary_person_tracker.update(
                            _PersonTrackerInput.from_detections(person_dets),
                            working_frame,
                        )
                        person_tracks_by_frame[frame_index] = _extract_person_tracks_array(p_arr)

                    primary_dets = enrich_and_filter_items_by_color(
                        primary_dets,
                        working_frame,
                        color_enabled=request.object_color_enabled,
                        color_filter_set=color_filter_set,
                        custom_hex_colors=request.custom_hex_colors,
                        custom_color_labels=request.custom_color_labels,
                        custom_color_min_share=request.custom_color_min_share,
                        danger_enabled=request.danger_highlight_enabled,
                        danger_watchlist_set=danger_watchlist_set,
                        danger_min_conf=danger_min_conf,
                    )

                    frame_counts: dict[str, int] = {}
                    for item in primary_dets:
                        frame_counts[item.class_name] = frame_counts.get(item.class_name, 0) + 1
                        seen_classes.add(item.class_name)
                    for item in low_conf_dets:
                        seen_classes.add(item.class_name)

                    sampled_results[frame_index] = (primary_dets, low_conf_dets)
                    sampled_frame_order.append(frame_index)
                    per_frame_primary_lists.append(primary_dets)
                    per_frame_low_conf_lists.append(low_conf_dets)

                    timestamp_seconds = (
                        round(frame_index / metadata.fps, 3)
                        if (metadata.fps is not None and metadata.fps > 0)
                        else None
                    )
                    per_frame_summaries.append(
                        FrameDetectionSummary(
                            frame_index=frame_index,
                            timestamp_seconds=timestamp_seconds,
                            detection_count=len(primary_dets),
                            low_conf_count=len(low_conf_dets),
                            class_counts=frame_counts,
                            detections=primary_dets,
                            low_conf_detections=low_conf_dets,
                        )
                    )
                    sampled_frames += 1
                    total_detections += len(primary_dets)
                    total_low_conf += len(low_conf_dets)
                    max_detections_per_frame = max(max_detections_per_frame, len(primary_dets))
                    for cls_name, count in frame_counts.items():
                        class_counts_total[cls_name] = class_counts_total.get(cls_name, 0) + count

                pass1_frames += 1
                elapsed = max(time.perf_counter() - start_time, 0.001)
                if progress_callback is not None:
                    pass1_pct = (
                        min(pass_slice, round((pass1_frames / total_frames_target) * pass_slice, 2))
                        if total_frames_target and total_frames_target > 0
                        else 0.0
                    )
                    progress_callback(
                        processed_frames=pass1_frames,
                        sampled_frames=sampled_frames,
                        total_frames=total_frames_target,
                        progress_pct=pass1_pct,
                        fps_effective=round(pass1_frames / elapsed, 3),
                        elapsed_seconds=round(elapsed, 3),
                    )

                if request.max_frames is not None and pass1_frames >= request.max_frames:
                    break

                frame_index += 1
                ok, current_frame = cap_pass1.read()
                if not ok:
                    current_frame = None
        finally:
            if cap_pass1 is not None:
                cap_pass1.release()

        stage_timings_ms["detection_ms"] = round((time.perf_counter() - start_time) * 1000.0, 2)

        if cancelled:
            elapsed_cancel = round(max(time.perf_counter() - start_time, 0.001), 3)
            logger.info(
                "Cancelled video analysis job during Pass 1",
                extra={"media_id": record.media_id, "processed_frames": pass1_frames},
            )
            return VideoProcessOutcome(
                status="cancelled",
                report_id=None,
                processed_frames=pass1_frames,
                sampled_frames=sampled_frames,
                total_frames=total_frames_target,
                progress_pct=0.0,
                fps_effective=round(pass1_frames / elapsed_cancel, 3) if pass1_frames > 0 else None,
                elapsed_seconds=elapsed_cancel,
                codec_used=None,
                backend_used=None,
                output_url=None,
                playback_warning=None,
            )

        faces_by_frame: dict[int, list[FaceDetectionItem]] = {}
        face_peak_per_frame = 0
        face_frames_present = 0
        face_max_confidence: float | None = None
        hands_by_frame: dict[int, list[HandDetectionItem]] = {}
        hand_peak_per_frame = 0
        hand_frames_present = 0
        hand_zero_frames = 0
        next_pass_idx = 1
        sampled_indices = set(sampled_results.keys())

        if needs_person_pass:
            self._model_manager.unload_all()
            person_conf = max(0.05, min(0.95, self._settings.yolo_confidence_threshold))
            (
                person_tracks_by_frame,
                person_pass_ms,
                cancelled,
            ) = run_video_person_track_pass(
                settings=self._settings,
                model_manager=self._model_manager,
                input_path=input_path,
                sampled_frame_indices=sampled_indices,
                target_size=target_size,
                max_frames=request.max_frames,
                person_conf=person_conf,
                imgsz=imgsz,
                use_nms=request.use_nms,
                track_buffer=45,
                cancel_event=cancel_event,
                progress_callback=progress_callback,
                progress_range=(pass_slice * next_pass_idx, pass_slice * (next_pass_idx + 1)),
                total_frames_target=total_frames_target,
            )
            stage_timings_ms["person_pass_ms"] = person_pass_ms
            next_pass_idx += 1
            if cancelled:
                elapsed_cancel = round(max(time.perf_counter() - start_time, 0.001), 3)
                return VideoProcessOutcome(
                    status="cancelled",
                    report_id=None,
                    processed_frames=pass1_frames,
                    sampled_frames=sampled_frames,
                    total_frames=total_frames_target,
                    progress_pct=0.0,
                    fps_effective=round(pass1_frames / elapsed_cancel, 3) if pass1_frames > 0 else None,
                    elapsed_seconds=elapsed_cancel,
                    codec_used=None,
                    backend_used=None,
                    output_url=None,
                    playback_warning=None,
                )

        if request.include_faces or request.include_hands:
            # Evict primary/person detector (MAX_ACTIVE_MODELS=1) before loading MediaPipe tasks.
            self._model_manager.unload_all()

            if request.include_faces:
                (
                    faces_by_frame,
                    face_peak_per_frame,
                    face_frames_present,
                    face_max_confidence,
                    faces_ms,
                    cancelled,
                ) = run_video_face_pass(
                    mediapipe_service=self._mediapipe,
                    model_manager=self._model_manager,
                    input_path=input_path,
                    sampled_frame_indices=sampled_indices,
                    target_size=target_size,
                    max_frames=request.max_frames,
                    face_conf_threshold=request.face_conf_threshold,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    progress_range=(pass_slice * next_pass_idx, pass_slice * (next_pass_idx + 1)),
                    total_frames_target=total_frames_target,
                )
                stage_timings_ms["faces_ms"] = faces_ms
                next_pass_idx += 1
                if face_frames_present > 0:
                    seen_classes.add("face")
                if cancelled:
                    elapsed_cancel = round(max(time.perf_counter() - start_time, 0.001), 3)
                    return VideoProcessOutcome(
                        status="cancelled",
                        report_id=None,
                        processed_frames=pass1_frames,
                        sampled_frames=sampled_frames,
                        total_frames=total_frames_target,
                        progress_pct=0.0,
                        fps_effective=round(pass1_frames / elapsed_cancel, 3) if pass1_frames > 0 else None,
                        elapsed_seconds=elapsed_cancel,
                        codec_used=None,
                        backend_used=None,
                        output_url=None,
                        playback_warning=None,
                    )

            if request.include_hands:
                (
                    hands_by_frame,
                    hand_peak_per_frame,
                    hand_frames_present,
                    hand_zero_frames,
                    hands_ms,
                    cancelled,
                ) = run_video_hand_pass(
                    mediapipe_service=self._mediapipe,
                    model_manager=self._model_manager,
                    input_path=input_path,
                    sampled_frame_indices=sampled_indices,
                    target_size=target_size,
                    max_frames=request.max_frames,
                    hand_conf_threshold=request.hand_conf_threshold,
                    max_hands=request.max_hands,
                    cancel_event=cancel_event,
                    progress_callback=progress_callback,
                    progress_range=(pass_slice * next_pass_idx, pass_slice * (next_pass_idx + 1)),
                    total_frames_target=total_frames_target,
                )
                stage_timings_ms["hands_ms"] = hands_ms
                next_pass_idx += 1
                if hand_frames_present > 0:
                    if request.selected_fingers:
                        for finger_name in request.selected_fingers:
                            seen_classes.add(finger_name)
                    else:
                        seen_classes.add("hand")
                if cancelled:
                    elapsed_cancel = round(max(time.perf_counter() - start_time, 0.001), 3)
                    return VideoProcessOutcome(
                        status="cancelled",
                        report_id=None,
                        processed_frames=pass1_frames,
                        sampled_frames=sampled_frames,
                        total_frames=total_frames_target,
                        progress_pct=0.0,
                        fps_effective=round(pass1_frames / elapsed_cancel, 3) if pass1_frames > 0 else None,
                        elapsed_seconds=elapsed_cancel,
                        codec_used=None,
                        backend_used=None,
                        output_url=None,
                        playback_warning=None,
                    )

        # Optional pure geometry/temporal Person-to-Weapon association across sampled frames
        person_weapon_associations: list[dict[str, Any]] = []
        person_source = "none"
        links_by_frame: dict[int, list[dict[str, Any]]] = {}
        if request.associate_person_weapon:
            person_source = (
                "primary_detector" if primary_supports_person else "yolo26n_sequential_pass"
            )
            assoc_watchlist = (
                danger_watchlist_set
                if danger_watchlist_set
                else frozenset(DEFAULT_DANGER_WATCHLIST)
            )
            associator = PersonWeaponAssociator(
                min_association_score=request.association_min_score,
            )
            for step_idx, f_idx in enumerate(sampled_frame_order):
                pri_items, low_items = sampled_results[f_idx]
                weapon_pairs: list[tuple[int, DetectionItem]] = [
                    (det_idx, item)
                    for det_idx, item in enumerate(pri_items)
                    if is_danger_watchlist_item(
                        item,
                        watchlist_set=assoc_watchlist,
                        min_conf=danger_min_conf,
                    )
                ]
                decisions = associator.update_frame(
                    frame_index=f_idx,
                    weapons=[item for _, item in weapon_pairs],
                    persons=person_tracks_by_frame.get(f_idx, []),
                    hands=hands_by_frame.get(f_idx, []),
                    frame_w=target_size[0],
                    frame_h=target_size[1],
                )
                updated_pri = list(pri_items)
                frame_links: list[dict[str, Any]] = []
                for (det_idx, det_item), dec in zip(weapon_pairs, decisions, strict=True):
                    updated_pri[det_idx] = det_item.model_copy(update=dec.to_metadata_dict())
                    if (
                        dec.association_status == "linked"
                        and dec.associated_person_bbox is not None
                    ):
                        frame_links.append(
                            {
                                "weapon_bbox": dec.weapon_bbox,
                                "person_bbox": dec.associated_person_bbox,
                                "person_track_id": dec.associated_person_track_id,
                                "hand_anchor": dec.hand_anchor,
                                "association_method": dec.association_method,
                            }
                        )
                sampled_results[f_idx] = (updated_pri, low_items)
                per_frame_primary_lists[step_idx] = updated_pri
                per_frame_summaries[step_idx] = per_frame_summaries[step_idx].model_copy(
                    update={"detections": updated_pri}
                )
                links_by_frame[f_idx] = frame_links

            person_weapon_associations = associator.build_summary()

        # Compute deterministic video-wide FNV-1a colors across all unique classes in the clip.
        class_colors = assign_frame_class_colors(seen_classes)
        for finger_name in request.selected_fingers:
            if finger_name in FINGER_COLORS_HEX:
                class_colors[finger_name] = FINGER_COLORS_HEX[finger_name]

        # Composite Render Pass: Draw primary + dashed low-conf + optional MediaPipe faces/hands.
        render_start = time.perf_counter()
        render_start_pct = pass_slice * (total_passes - 1)
        cap_pass2: Any = None
        writer: Any = None
        output_path: Path | None = None
        codec_used: str | None = None
        backend_used: str | None = None
        playback_warning: str | None = None
        processed_frames = 0

        try:
            cap_pass2 = cv2.VideoCapture(str(input_path))
            if not cap_pass2.isOpened():
                raise BadRequestError("Unable to re-open video stream for Pass 2 rendering.")

            ok, first_frame = cap_pass2.read()
            if not ok or first_frame is None:
                raise BadRequestError("Video contains no readable frames during Pass 2 rendering.")

            writer_fps = metadata.fps if (metadata.fps is not None and metadata.fps > 0) else 25.0
            output_base = (self._settings.outputs_dir / f"{record.media_id}_{active_report_id}_annotated").resolve()
            (
                writer,
                output_path,
                codec_used,
                backend_used,
                playback_warning,
                writer_frame_size,
            ) = select_video_writer(
                output_base,
                writer_fps,
                target_size,
                preferred_codec=request.preferred_codec,
            )

            danger_min_conf = (
                request.danger_min_conf if request.danger_min_conf is not None else conf
            )
            danger_watchlist_set = frozenset(
                item.strip().lower() for item in request.danger_watchlist if item.strip()
            )
            last_primary: list[DetectionItem] = []
            last_low_conf: list[DetectionItem] = []
            last_faces: list[FaceDetectionItem] = []
            last_hands: list[HandDetectionItem] = []
            last_links: list[dict[str, Any]] = []
            finger_tracker = (
                MultiFingerVideoTracker(
                    selected_fingers=request.selected_fingers,
                    selected_hand=request.selected_hand,
                    draw_finger_trail=request.draw_finger_trail,
                    only_open_fingers=request.only_open_fingers,
                    show_folded_labels=request.show_folded_labels,
                    trail_maxlen=30,
                    max_missing_steps=3,
                )
                if request.selected_fingers
                else None
            )
            priority_mode = bool(
                request.danger_highlight_enabled and request.danger_priority_only
            )
            banner_hold_remaining = 0
            hold_banner_this_step = False
            frame_index = 0
            current_frame = first_frame

            while current_frame is not None:
                if cancel_event.is_set():
                    cancelled = True
                    break

                cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                if (cur_w, cur_h) != writer_frame_size:
                    working_frame = cv2.resize(current_frame, writer_frame_size, interpolation=cv2.INTER_AREA)
                else:
                    working_frame = current_frame

                if frame_index in sampled_results:
                    last_primary, last_low_conf = sampled_results[frame_index]
                    last_faces = faces_by_frame.get(frame_index, [])
                    last_hands = hands_by_frame.get(frame_index, [])
                    last_links = links_by_frame.get(frame_index, [])
                    if finger_tracker is not None:
                        finger_tracker.update_analyzed_frame(
                            last_hands,
                            frame_w=writer_frame_size[0],
                            frame_h=writer_frame_size[1],
                        )
                    hits_now = sum(
                        1
                        for item in last_primary
                        if is_danger_watchlist_item(
                            item,
                            watchlist_set=danger_watchlist_set,
                            min_conf=danger_min_conf,
                        )
                    )
                    hold_banner_this_step, banner_hold_remaining = evaluate_banner_hold_step(
                        hits_now,
                        hold_remaining=banner_hold_remaining,
                        hold_steps=request.danger_banner_hold_steps,
                        enabled=request.danger_highlight_enabled,
                        smooth_enabled=request.smooth_danger_alerts,
                    )

                render_primary, priority_active = resolve_priority_frame_items(
                    last_primary,
                    priority_enabled=priority_mode,
                    watchlist_set=danger_watchlist_set,
                    min_conf=danger_min_conf,
                )

                if priority_active:
                    frame_with_skeleton = working_frame
                    people_overlays = []
                else:
                    frame_with_skeleton = (
                        draw_hand_skeletons_on_frame(
                            working_frame,
                            last_hands,
                            dimmed=(finger_tracker is not None),
                        )
                        if last_hands
                        else working_frame
                    )
                    people_overlays = (
                        build_people_overlay_items(
                            last_faces,
                            [] if finger_tracker is not None else last_hands,
                            frame_w=writer_frame_size[0],
                            frame_h=writer_frame_size[1],
                        )
                        if (last_faces or (last_hands and finger_tracker is None))
                        else []
                    )
                    if finger_tracker is not None:
                        people_overlays.extend(finger_tracker.overlay_items())

                primary_overlays, danger_banner = apply_danger_watchlist_to_items(
                    render_primary,
                    enabled=request.danger_highlight_enabled,
                    watchlist_set=danger_watchlist_set,
                    min_conf=danger_min_conf,
                    img_w=writer_frame_size[0],
                    img_h=writer_frame_size[1],
                    include_track_id=False,
                    force_banner=hold_banner_this_step,
                )

                frame_with_links = (
                    draw_person_weapon_links_overlay(frame_with_skeleton, last_links)
                    if last_links
                    else frame_with_skeleton
                )

                draw_kwargs = {"danger_banner": danger_banner} if danger_banner else {}
                annotated_frame = draw_detections_overlay(
                    frame_with_links,
                    [*primary_overlays, *people_overlays],
                    low_conf_detections=([] if priority_active else last_low_conf),
                    include_low_conf=(False if priority_active else request.include_low_conf),
                    class_colors=class_colors,
                    **draw_kwargs,
                )
                if finger_tracker is not None and not priority_active:
                    annotated_frame = draw_multi_finger_overlay(
                        annotated_frame,
                        finger_tracker,
                        class_colors=class_colors,
                    )
                writer.write(annotated_frame)
                processed_frames += 1

                elapsed = max(time.perf_counter() - start_time, 0.001)
                fps_effective = round(processed_frames / elapsed, 3)
                progress_pct = (
                    min(
                        100.0,
                        round(render_start_pct + (processed_frames / total_frames_target) * pass_slice, 2),
                    )
                    if total_frames_target and total_frames_target > 0
                    else render_start_pct
                )

                if progress_callback is not None:
                    progress_callback(
                        processed_frames=processed_frames,
                        sampled_frames=sampled_frames,
                        total_frames=total_frames_target,
                        progress_pct=progress_pct,
                        fps_effective=fps_effective,
                        elapsed_seconds=round(elapsed, 3),
                        codec_used=codec_used,
                        backend_used=backend_used,
                        playback_warning=playback_warning,
                    )

                if request.max_frames is not None and processed_frames >= request.max_frames:
                    break

                frame_index += 1
                ok, current_frame = cap_pass2.read()
                if not ok:
                    current_frame = None
        except Exception:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()
            if cap_pass2 is not None:
                cap_pass2.release()

        elapsed_total = round(max(time.perf_counter() - start_time, 0.001), 3)
        fps_final = round(processed_frames / elapsed_total, 3) if processed_frames > 0 else None

        if cancelled:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            logger.info(
                "Cancelled video analysis job during Pass 2",
                extra={"media_id": record.media_id, "processed_frames": processed_frames},
            )
            return VideoProcessOutcome(
                status="cancelled",
                report_id=None,
                processed_frames=processed_frames,
                sampled_frames=sampled_frames,
                total_frames=total_frames_target,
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
            raise VisionTrackError("Encoded annotated video file is missing or empty.")

        stage_timings_ms["render_ms"] = round((time.perf_counter() - render_start) * 1000.0, 2)

        source_label = detector_source_label(request.detector_model)
        detected_summary = summarize_video_classes(
            per_frame_primary_lists,
            source_label=source_label,
            include_track_ids=False,
        )
        low_conf_summary = summarize_video_classes(
            per_frame_low_conf_lists,
            source_label=source_label,
            include_track_ids=False,
        )
        finger_summary = (
            finger_tracker.to_summary()
            if finger_tracker is not None
            else None
        )
        people_summary = build_video_people_summary(
            faces_enabled=request.include_faces,
            face_peak_per_frame=face_peak_per_frame,
            face_frames_present=face_frames_present,
            face_max_confidence=face_max_confidence,
            hands_enabled=request.include_hands,
            hand_peak_per_frame=hand_peak_per_frame,
            hand_frames_present=hand_frames_present,
            hand_zero_frames=hand_zero_frames,
            finger_summary=finger_summary,
        )
        danger_summary = summarize_video_danger(
            per_frame_primary_lists,
            enabled=request.danger_highlight_enabled,
            watchlist=request.danger_watchlist,
            min_conf=danger_min_conf,
            priority_only=priority_mode,
            deduped_overlap_count=deduped_overlap_count,
            hysteresis_kept_hits=0,
        )
        object_color_summary = summarize_object_colors(
            per_frame_primary_lists,
            enabled=request.object_color_enabled,
            filter_colors=request.color_filter,
            custom_hex_colors=request.custom_hex_colors,
        )

        output_url = f"/api/v1/files/outputs/{output_path.name}"
        completed_at = datetime.now(UTC).isoformat()

        self._storage.update_media_metadata(
            record.media_id,
            metadata,
            output_entry={
                "report_id": active_report_id,
                "output_url": output_url,
                "codec_used": codec_used,
                "backend_used": backend_used,
                "created_at": completed_at,
            },
        )

        report_payload = {
            "report_id": active_report_id,
            "report_type": "video_detection",
            "media_id": record.media_id,
            "detector_model": request.detector_model,
            "custom_classes": request.custom_classes,
            "model_name": weights_filename,
            "device": self._settings.inference_device,
            "used_nms": request.use_nms,
            "conf_threshold": conf,
            "include_low_conf": request.include_low_conf,
            "low_conf_threshold": request.low_conf_threshold if request.include_low_conf else None,
            "low_conf_cap_per_frame": request.low_conf_cap_per_frame,
            "imgsz": imgsz,
            "frame_stride": request.frame_stride,
            "max_frames": request.max_frames,
            "preferred_codec": request.preferred_codec,
            "include_faces": request.include_faces,
            "include_hands": request.include_hands,
            "face_conf_threshold": request.face_conf_threshold if request.include_faces else None,
            "hand_conf_threshold": request.hand_conf_threshold if request.include_hands else None,
            "max_hands": request.max_hands if request.include_hands else None,
            "selected_fingers": list(request.selected_fingers),
            "selected_finger": request.selected_finger,
            "selected_hand": request.selected_hand,
            "draw_finger_trail": request.draw_finger_trail,
            "only_open_fingers": request.only_open_fingers,
            "show_folded_labels": request.show_folded_labels,
            "danger_highlight_enabled": request.danger_highlight_enabled,
            "danger_watchlist": list(request.danger_watchlist) if request.danger_highlight_enabled else [],
            "danger_min_conf": danger_min_conf if request.danger_highlight_enabled else None,
            "danger_priority_only": priority_mode,
            "smooth_danger_alerts": request.smooth_danger_alerts,
            "danger_banner_hold_steps": request.danger_banner_hold_steps,
            "object_color_enabled": request.object_color_enabled,
            "color_filter": list(request.color_filter),
            "custom_hex_colors": list(request.custom_hex_colors),
            "custom_color_labels": dict(request.custom_color_labels),
            "custom_color_min_share": request.custom_color_min_share,
            "frames_processed": processed_frames,
            "frames_analyzed": sampled_frames,
            "total_detections": total_detections,
            "low_conf_total": total_low_conf,
            "class_counts_total": class_counts_total,
            "max_detections_per_frame": max_detections_per_frame,
            "class_colors": class_colors,
            "detected_summary": [item.model_dump() for item in detected_summary],
            "low_conf_summary": [item.model_dump() for item in low_conf_summary],
            "people_summary": people_summary.model_dump(),
            "danger_summary": danger_summary.model_dump(),
            "object_color_summary": object_color_summary.model_dump(),
            "associate_person_weapon": request.associate_person_weapon,
            "association_min_score": (
                request.association_min_score if request.associate_person_weapon else None
            ),
            "person_source": person_source,
            "person_weapon_associations": person_weapon_associations,
            "stage_timings_ms": stage_timings_ms,
            "codec_used": codec_used,
            "backend_used": backend_used,
            "playback_warning": playback_warning,
            "output_url": output_url,
            "video_metadata": metadata.model_dump(),
            "per_frame": [item.model_dump() for item in per_frame_summaries],
            "created_at": completed_at,
        }
        if request.detector_model == "yoloe26s":
            report_payload["notes"] = [YOLOE_CAVEAT]
        elif request.detector_model == "yoloe26s_pf":
            report_payload["notes"] = [YOLOE_PF_CAVEAT]
        self._reports.save_report(active_report_id, report_payload)

        logger.info(
            "Completed video object detection",
            extra={
                "report_id": active_report_id,
                "media_id": record.media_id,
                "processed_frames": processed_frames,
                "sampled_frames": sampled_frames,
                "codec_used": codec_used,
                "elapsed_seconds": elapsed_total,
            },
        )

        return VideoProcessOutcome(
            status="completed",
            report_id=active_report_id,
            processed_frames=processed_frames,
            sampled_frames=sampled_frames,
            total_frames=(
                processed_frames
                if request.max_frames is None and metadata.frame_count is None
                else (total_frames_target or processed_frames)
            ),
            progress_pct=100.0,
            fps_effective=fps_final,
            elapsed_seconds=elapsed_total,
            codec_used=codec_used,
            backend_used=backend_used,
            output_url=output_url,
            playback_warning=playback_warning,
            class_colors=class_colors,
            detected_summary=detected_summary,
            low_conf_summary=low_conf_summary,
            people_summary=people_summary,
            danger_summary=danger_summary,
            object_color_summary=object_color_summary,
            only_open_fingers=request.only_open_fingers,
            show_folded_labels=request.show_folded_labels,
            danger_priority_only=priority_mode,
            smooth_danger_alerts=request.smooth_danger_alerts,
            person_weapon_associations=person_weapon_associations,
            person_source=person_source,
            stage_timings_ms=stage_timings_ms,
        )
