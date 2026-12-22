"""Multi-object ByteTrack video tracking service with strict tracker state isolation."""

from __future__ import annotations

import inspect
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox, DetectionItem
from app.schemas.mediapipe_tasks import FaceDetectionItem, HandDetectionItem
from app.schemas.tracking import (
    FrameTrackingSummary,
    TrackedObjectItem,
    TrackSummary,
    TrajectoryPoint,
    VideoTrackingRequest,
)
from app.schemas.video import DEFAULT_DANGER_WATCHLIST
from app.services.association_service import PersonWeaponAssociator
from app.services.detection_service import split_detection_tiers
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    YOLOE_PF_CAVEAT,
    detector_model_key_and_filename,
    extract_detections_from_result,
    load_detector_for_request,
    resolve_detector_weights_path,
)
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
from app.services.video_service import (
    VideoProcessOutcome,
    _ordered_codec_candidates,
    apply_danger_watchlist_to_items,
    dedupe_overlapping_boxes,
    detector_source_label,
    enrich_and_filter_items_by_color,
    evaluate_banner_hold_step,
    extract_video_metadata,
    is_danger_watchlist_item,
    primary_detector_outputs_person,
    resolve_priority_frame_items,
    run_video_person_track_pass,
    select_video_writer,
    summarize_object_colors,
    summarize_video_classes,
    summarize_video_danger,
)
from app.utils.image_ops import (
    FINGER_COLORS_HEX,
    assign_frame_class_colors,
    draw_detections_overlay,
    draw_person_weapon_links_overlay,
    hex_to_bgr,
)

logger = logging.getLogger(__name__)

_BYTETRACK_CAVEAT = (
    "ByteTrack uses motion/IoU association (Kalman filter) and does not guarantee persistent "
    "identity through severe occlusion, camera cuts, or across cameras."
)


class _TrackerInputBoxes:
    """Minimal NumPy detection container compatible with Ultralytics `BYTETracker.update`."""

    def __init__(
        self,
        xyxy: Any,
        xywh: Any,
        conf: Any,
        cls: Any,
    ) -> None:
        self.xyxy = xyxy
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    @classmethod
    def from_detections(cls, detections: Sequence[DetectionItem]) -> _TrackerInputBoxes:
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

    def __getitem__(self, mask: Any) -> _TrackerInputBoxes:
        return _TrackerInputBoxes(
            xyxy=self.xyxy[mask],
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


_LOCAL_BYTETRACK_TEMPLATE = Path(__file__).resolve().parents[1] / "config" / "bytetrack.yaml"

_BYTETRACK_FALLBACK_DEFAULTS: dict[str, Any] = {
    "tracker_type": "bytetrack",
    "track_high_thresh": 0.25,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.25,
    "track_buffer": 45,
    "match_thresh": 0.8,
    "fuse_score": True,
}


def load_local_bytetrack_defaults() -> dict[str, Any]:
    """Load local ByteTrack template parameters without touching site-packages."""
    defaults = dict(_BYTETRACK_FALLBACK_DEFAULTS)
    if _LOCAL_BYTETRACK_TEMPLATE.is_file():
        from ultralytics.utils import YAML

        loaded = YAML.load(str(_LOCAL_BYTETRACK_TEMPLATE))
        if isinstance(loaded, dict):
            defaults.update(loaded)
    return defaults


def build_bytetrack_params(
    conf_threshold: float,
    *,
    low_conf_threshold: float | None = None,
    track_buffer: int | None = None,
) -> dict[str, Any]:
    """Compute per-job ByteTrack thresholds aligned with request confidence & low-conf floor."""
    defaults = load_local_bytetrack_defaults()
    base_high = float(defaults.get("track_high_thresh", 0.25))
    base_low = float(defaults.get("track_low_thresh", 0.1))
    base_new = float(defaults.get("new_track_thresh", 0.25))
    base_buffer = int(defaults.get("track_buffer", 45))
    base_match = float(defaults.get("match_thresh", 0.8))
    base_fuse = bool(defaults.get("fuse_score", True))

    effective_high = round(min(base_high, float(conf_threshold)), 4)
    effective_new = round(min(base_new, float(conf_threshold)), 4)
    low_floor = float(low_conf_threshold) if low_conf_threshold is not None else base_low
    effective_low = round(min(base_low, low_floor, effective_high), 4)
    effective_buffer = int(track_buffer if track_buffer is not None else base_buffer)

    return {
        "tracker_type": str(defaults.get("tracker_type", "bytetrack")),
        "track_high_thresh": effective_high,
        "track_low_thresh": effective_low,
        "new_track_thresh": effective_new,
        "track_buffer": effective_buffer,
        "match_thresh": round(base_match, 4),
        "fuse_score": base_fuse,
    }


@contextmanager
def temporary_bytetrack_yaml(temp_dir: Path, params: dict[str, Any]) -> Iterator[Path]:
    """Write a per-job ByteTrack YAML into `temp_dir` for Ultralytics `model.track()` and clean up."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = (temp_dir / f"bytetrack_{uuid4().hex}.yaml").resolve()
    lines = [
        f"{key}: {('True' if val else 'False') if isinstance(val, bool) else val}"
        for key, val in params.items()
    ]
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        yield yaml_path
    finally:
        yaml_path.unlink(missing_ok=True)


def create_bytetrack_tracker(
    conf_threshold: float,
    *,
    tracker_params: dict[str, Any] | None = None,
) -> Any:
    """Create a fresh per-job Ultralytics `BYTETracker` initialized from local `bytetrack.yaml`."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace

    resolved = tracker_params or build_bytetrack_params(conf_threshold)
    return BYTETracker(IterableSimpleNamespace(**resolved))


@dataclass
class _TrackAccumulator:
    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    first_timestamp_seconds: float
    last_timestamp_seconds: float
    last_bbox: BoundingBox
    trajectory: deque[TrajectoryPoint]
    observation_count: int = 0
    confidence_sum: float = 0.0
    max_confidence: float = 0.0
    class_votes: dict[str, int] = field(default_factory=dict)

    def record(
        self,
        *,
        frame_index: int,
        timestamp_seconds: float,
        item: TrackedObjectItem,
    ) -> None:
        self.last_frame = frame_index
        self.last_timestamp_seconds = timestamp_seconds
        self.last_bbox = item.bbox
        self.observation_count += 1
        self.confidence_sum += item.confidence
        self.max_confidence = max(self.max_confidence, item.confidence)
        self.class_votes[item.class_name] = self.class_votes.get(item.class_name, 0) + 1
        self.class_name = max(self.class_votes.items(), key=lambda pair: pair[1])[0]
        self.trajectory.append(
            TrajectoryPoint(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                x=item.center_x,
                y=item.center_y,
            )
        )

    def to_summary(self) -> TrackSummary:
        avg_conf = round(self.confidence_sum / max(self.observation_count, 1), 4)
        return TrackSummary(
            track_id=self.track_id,
            class_name=self.class_name,
            first_frame=self.first_frame,
            last_frame=self.last_frame,
            first_timestamp_seconds=self.first_timestamp_seconds,
            last_timestamp_seconds=self.last_timestamp_seconds,
            observation_count=self.observation_count,
            avg_confidence=avg_conf,
            max_confidence=round(self.max_confidence, 4),
            last_bbox=self.last_bbox,
            trajectory=list(self.trajectory),
        )


def reset_model_tracker(model: Any) -> None:
    """Reset any attached Ultralytics trackers and clear `model.predictor` to isolate videos."""
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return

    trackers = getattr(predictor, "trackers", None) or ()
    for tracker in trackers:
        if hasattr(tracker, "reset"):
            tracker.reset()
    model.predictor = None


def update_danger_hysteresis_step(
    tracked_items: Sequence[Any],
    *,
    active_danger_tracks: dict[int, int],
    step_index: int,
    track_buffer: int,
    danger_enabled: bool,
    smooth_enabled: bool,
    watchlist_set: frozenset[str],
    danger_min_conf: float,
    danger_keep_conf: float,
) -> tuple[frozenset[int], int]:
    """Maintain track-ID danger hysteresis across analyzed steps (live detections only; zero ghosts)."""
    stale_ids = [
        tid for tid, last_step in active_danger_tracks.items() if (step_index - last_step) > track_buffer
    ]
    for tid in stale_ids:
        del active_danger_tracks[tid]

    if not (danger_enabled and smooth_enabled and watchlist_set):
        return frozenset(), 0

    forced_here: set[int] = set()
    kept_hits = 0
    for item in tracked_items:
        track_id = int(item.track_id)
        cls_lower = str(getattr(item, "class_name", "")).strip().lower()
        conf_val = float(getattr(item, "confidence", 0.0) or 0.0)
        if cls_lower not in watchlist_set:
            continue
        if conf_val >= danger_min_conf:
            active_danger_tracks[track_id] = step_index
        elif track_id in active_danger_tracks:
            if conf_val >= danger_keep_conf:
                active_danger_tracks[track_id] = step_index
                forced_here.add(track_id)
                kept_hits += 1
            else:
                del active_danger_tracks[track_id]

    return frozenset(forced_here), kept_hits


def draw_tracking_overlay(
    frame: Any,
    tracked_objects: list[TrackedObjectItem],
    trails: dict[int, deque[tuple[int, int]]],
    *,
    draw_trajectories: bool = True,
    low_conf_detections: Sequence[DetectionItem] | None = None,
    include_low_conf: bool = False,
    class_colors: dict[str, str] | None = None,
    extra_primary_overlays: Sequence[Any] | None = None,
    extra_hands: Sequence[HandDetectionItem] | None = None,
    finger_tracker: MultiFingerVideoTracker | None = None,
    danger_enabled: bool = False,
    danger_watchlist_set: frozenset[str] | None = None,
    danger_min_conf: float = 0.25,
    danger_priority_only: bool = False,
    forced_danger_track_ids: frozenset[int] = frozenset(),
    force_banner: bool = False,
    person_weapon_links: Sequence[Any] | None = None,
) -> Any:
    """Draw trajectories, tracked boxes/pills, danger highlights, low-conf, and people overlays."""
    import cv2
    import numpy as np

    watchlist = danger_watchlist_set or frozenset()
    render_tracks, priority_active = resolve_priority_frame_items(
        tracked_objects,
        priority_enabled=bool(danger_enabled and danger_priority_only),
        watchlist_set=watchlist,
        min_conf=danger_min_conf,
        forced_danger_track_ids=forced_danger_track_ids,
    )

    low_items = (
        []
        if priority_active
        else (list(low_conf_detections) if (include_low_conf and low_conf_detections) else [])
    )
    extra_items = [] if priority_active else (list(extra_primary_overlays) if extra_primary_overlays else [])
    hand_items = [] if priority_active else (list(extra_hands) if extra_hands else [])
    active_finger_tracker = None if priority_active else finger_tracker

    if (
        not render_tracks
        and not low_items
        and not extra_items
        and not hand_items
        and active_finger_tracker is None
        and not person_weapon_links
        and not (danger_enabled and watchlist and force_banner)
    ):
        return frame.copy()

    resolved_colors = (
        class_colors
        if class_colors is not None
        else assign_frame_class_colors(
            [
                *(t.class_name for t in render_tracks),
                *(d.class_name for d in low_items),
                *(str(getattr(e, "class_name", "")) for e in extra_items),
            ]
        )
    )

    annotated = frame.copy()
    if draw_trajectories:
        for item in render_tracks:
            pts = trails.get(item.track_id)
            if pts and len(pts) >= 2:
                is_danger_trail = danger_enabled and is_danger_watchlist_item(
                    item,
                    watchlist_set=watchlist,
                    min_conf=danger_min_conf,
                    forced_danger_track_ids=forced_danger_track_ids,
                )
                if is_danger_trail:
                    bgr = (0, 0, 230)
                else:
                    hex_col = resolved_colors.get(item.class_name.strip().lower(), "#22d3ee")
                    bgr = hex_to_bgr(hex_col)
                poly = np.array(list(pts), dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [poly], isClosed=False, color=bgr, thickness=2)

    if hand_items:
        annotated = draw_hand_skeletons_on_frame(
            annotated,
            hand_items,
            dimmed=(active_finger_tracker is not None),
        )

    overlay_primary = [
        SimpleNamespace(
            track_id=item.track_id,
            class_name=item.class_name,
            confidence=item.confidence,
            color=getattr(item, "color", None),
            custom_color_hex=getattr(item, "custom_color_hex", None),
            custom_color_label=getattr(item, "custom_color_label", None),
            associated_person_track_id=getattr(item, "associated_person_track_id", None),
            association_status=getattr(item, "association_status", None),
            bbox=item.bbox,
            display_label=f"#{item.track_id} {item.class_name} {item.confidence * 100:.1f}%",
        )
        for item in render_tracks
    ]
    img_h, img_w = int(annotated.shape[0]), int(annotated.shape[1])
    overlay_primary, danger_banner = apply_danger_watchlist_to_items(
        overlay_primary,
        enabled=danger_enabled,
        watchlist_set=watchlist,
        min_conf=danger_min_conf,
        img_w=img_w,
        img_h=img_h,
        include_track_id=True,
        forced_danger_track_ids=forced_danger_track_ids,
        force_banner=force_banner,
    )
    if person_weapon_links:
        annotated = draw_person_weapon_links_overlay(annotated, person_weapon_links)
    draw_kwargs = {"danger_banner": danger_banner} if danger_banner else {}
    annotated = draw_detections_overlay(
        annotated,
        [*overlay_primary, *extra_items],
        low_conf_detections=low_items,
        include_low_conf=(False if priority_active else include_low_conf),
        class_colors=resolved_colors,
        **draw_kwargs,
    )
    if active_finger_tracker is not None:
        annotated = draw_multi_finger_overlay(
            annotated,
            active_finger_tracker,
            class_colors=resolved_colors,
        )
    return annotated


class TrackingService:
    """Executes sequential multi-pass ByteTrack tracking + optional MediaPipe overlays on videos."""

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

    @staticmethod
    def _extract_tracked_items(
        result: Any,
        *,
        class_filter: set[str] | None = None,
    ) -> list[TrackedObjectItem]:
        """Extract Ultralytics `model.track()` boxes with assigned IDs (used by TargetTrackingService)."""
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0 or getattr(boxes, "id", None) is None:
            return []

        names: dict[int, str] = getattr(result, "names", None) or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        ids_list = boxes.id.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        items: list[TrackedObjectItem] = []
        for coords, raw_id, raw_cls, raw_conf in zip(
            xyxy_list, ids_list, cls_list, conf_list, strict=True
        ):
            class_id = int(raw_cls)
            class_name = str(names.get(class_id, f"class_{class_id}"))
            if class_filter is not None and class_name.lower() not in class_filter:
                continue

            x1 = round(float(coords[0]), 2)
            y1 = round(float(coords[1]), 2)
            x2 = round(float(coords[2]), 2)
            y2 = round(float(coords[3]), 2)
            items.append(
                TrackedObjectItem(
                    track_id=int(raw_id),
                    class_id=class_id,
                    class_name=class_name,
                    confidence=round(float(raw_conf), 4),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    center_x=round((x1 + x2) / 2.0, 2),
                    center_y=round((y1 + y2) / 2.0, 2),
                )
            )
        return items

    @staticmethod
    def _extract_tracker_output(
        tracks_array: Any,
        *,
        names: dict[int, str],
        class_filter: set[str] | None,
    ) -> list[TrackedObjectItem]:
        if tracks_array is None or len(tracks_array) == 0:
            return []

        items: list[TrackedObjectItem] = []
        for row in tracks_array:
            x1 = round(float(row[0]), 2)
            y1 = round(float(row[1]), 2)
            x2 = round(float(row[2]), 2)
            y2 = round(float(row[3]), 2)
            track_id = int(row[4])
            conf_val = round(float(row[5]), 4)
            class_id = int(row[6])
            class_name = str(names.get(class_id, f"class_{class_id}"))
            if class_filter is not None and class_name.lower() not in class_filter:
                continue

            items.append(
                TrackedObjectItem(
                    track_id=track_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=min(1.0, max(0.0, conf_val)),
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                    center_x=round((x1 + x2) / 2.0, 2),
                    center_y=round((y1 + y2) / 2.0, 2),
                )
            )
        return items

    def process_video_tracking_job(
        self,
        request: VideoTrackingRequest,
        *,
        cancel_event: threading.Event,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Run 2-pass ByteTrack (primary only) + separate low-conf + video-wide color rendering."""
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
                "Video tracking requires an uploaded video.",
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

        class_filter_set: set[str] | None = None
        if request.class_filter:
            cleaned_filter = {c.strip().lower() for c in request.class_filter if c.strip()}
            if cleaned_filter:
                class_filter_set = cleaned_filter

        danger_min_conf = (
            request.danger_min_conf if request.danger_min_conf is not None else conf
        )
        danger_watchlist_set = frozenset(
            item.strip().lower() for item in request.danger_watchlist if item.strip()
        )
        priority_mode = bool(
            request.danger_highlight_enabled and request.danger_priority_only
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

        if request.max_frames is not None and metadata.frame_count is not None:
            total_frames_target: int | None = min(metadata.frame_count, request.max_frames)
        else:
            total_frames_target = request.max_frames if request.max_frames is not None else metadata.frame_count

        sampled_frames = 0
        track_accumulators: dict[int, _TrackAccumulator] = {}
        per_frame_summaries: list[FrameTrackingSummary] = []
        sampled_results: dict[int, tuple[list[TrackedObjectItem], list[DetectionItem]]] = {}
        person_tracks_by_frame: dict[int, list[Any]] = {}
        sampled_frame_order: list[int] = []
        per_frame_tracked_lists: list[list[TrackedObjectItem]] = []
        per_frame_low_conf_lists: list[list[DetectionItem]] = []
        forced_hits_by_frame: dict[int, frozenset[int]] = {}
        forced_hits_per_step: list[frozenset[int]] = []
        active_danger_tracks: dict[int, int] = {}
        deduped_overlap_count = 0
        hysteresis_kept_hits = 0
        seen_classes: set[str] = set()
        cancelled = False
        pass1_frames = 0
        total_low_conf = 0
        total_passes = (
            2
            + (1 if needs_person_pass else 0)
            + (1 if request.include_faces else 0)
            + (1 if request.include_hands else 0)
        )
        pass_slice = 100.0 / total_passes
        stage_timings_ms: dict[str, float] = {}
        start_time = time.perf_counter()

        writer_fps = metadata.fps if (metadata.fps is not None and metadata.fps > 0) else 25.0

        # Pass 1: Load detector once, run single predict() per sampled frame, feed primary >= conf to ByteTrack.
        cap_pass1: Any = None
        target_size: tuple[int, int] = (640, 480)
        inference_lock = self._model_manager.get_inference_lock(model_key)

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

            tracker_params = build_bytetrack_params(
                conf,
                low_conf_threshold=(
                    request.low_conf_threshold if request.include_low_conf else None
                ),
                track_buffer=request.track_buffer,
            )

            danger_min_conf = (
                request.danger_min_conf if request.danger_min_conf is not None else conf
            )
            effective_keep_conf = min(
                danger_min_conf,
                request.danger_keep_conf
                if request.danger_keep_conf is not None
                else round(max(0.08, danger_min_conf - 0.12), 3),
            )
            danger_watchlist_set = frozenset(
                item.strip().lower() for item in request.danger_watchlist if item.strip()
            )
            color_filter_set = frozenset(c.strip().lower() for c in request.color_filter if c.strip())

            with inference_lock:
                model, _key, weights_filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    request.detector_model,
                    request.custom_classes,
                )
                reset_model_tracker(model)
                if "tracker_params" in inspect.signature(create_bytetrack_tracker).parameters:
                    tracker = create_bytetrack_tracker(conf, tracker_params=tracker_params)
                else:
                    tracker = create_bytetrack_tracker(conf)

                try:
                    frame_index = 0
                    current_frame: Any = first_frame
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

                            results = model.predict(**predict_kwargs)
                            if not results:
                                raise VisionTrackError("YOLO detector produced no result during tracking.")

                            result = results[0]
                            raw_dets, _counts = extract_detections_from_result(
                                result, source=request.detector_model
                            )
                            if request.include_low_conf:
                                primary_dets, low_conf_dets = split_detection_tiers(
                                    raw_dets,
                                    primary_conf=conf,
                                    low_conf_threshold=request.low_conf_threshold,
                                    iou_threshold=0.50,
                                    max_low_conf=request.low_conf_cap_per_frame,
                                )
                            else:
                                primary_dets = [
                                    d.model_copy(update={"tier": "primary"})
                                    for d in sorted(raw_dets, key=lambda item: item.confidence, reverse=True)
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

                            # Only primary (>= conf) detections enter ByteTrack so low-conf noise cannot spawn/break IDs.
                            tracker_input = _TrackerInputBoxes.from_detections(primary_dets)
                            tracks_array = tracker.update(tracker_input, working_frame)
                            names = getattr(result, "names", None) or {
                                d.class_id: d.class_name for d in primary_dets
                            }
                            if request.associate_person_weapon and primary_supports_person:
                                all_tracked_items = self._extract_tracker_output(
                                    tracks_array,
                                    names=names,
                                    class_filter=None,
                                )
                                person_tracks_by_frame[frame_index] = [
                                    t for t in all_tracked_items if t.class_name.strip().lower() == "person"
                                ]
                                tracked_items = (
                                    [
                                        t
                                        for t in all_tracked_items
                                        if t.class_name.lower() in class_filter_set
                                    ]
                                    if class_filter_set is not None
                                    else all_tracked_items
                                )
                            else:
                                tracked_items = self._extract_tracker_output(
                                    tracks_array,
                                    names=names,
                                    class_filter=class_filter_set,
                                )
                            forced_ids_here, kept_here = update_danger_hysteresis_step(
                                tracked_items,
                                active_danger_tracks=active_danger_tracks,
                                step_index=sampled_frames,
                                track_buffer=request.track_buffer,
                                danger_enabled=request.danger_highlight_enabled,
                                smooth_enabled=request.smooth_danger_alerts,
                                watchlist_set=danger_watchlist_set,
                                danger_min_conf=danger_min_conf,
                                danger_keep_conf=effective_keep_conf,
                            )
                            hysteresis_kept_hits += kept_here
                            forced_hits_by_frame[frame_index] = forced_ids_here
                            forced_hits_per_step.append(forced_ids_here)

                            tracked_items = enrich_and_filter_items_by_color(
                                tracked_items,
                                working_frame,
                                color_enabled=request.object_color_enabled,
                                color_filter_set=color_filter_set,
                                custom_hex_colors=request.custom_hex_colors,
                                custom_color_labels=request.custom_color_labels,
                                custom_color_min_share=request.custom_color_min_share,
                                danger_enabled=request.danger_highlight_enabled,
                                danger_watchlist_set=danger_watchlist_set,
                                danger_min_conf=danger_min_conf,
                                forced_danger_track_ids=forced_ids_here,
                            )

                            if class_filter_set is not None:
                                low_conf_dets = [
                                    d for d in low_conf_dets if d.class_name.lower() in class_filter_set
                                ]

                            timestamp_seconds = round(frame_index / writer_fps, 3)
                            for item in tracked_items:
                                seen_classes.add(item.class_name)
                                accumulator = track_accumulators.get(item.track_id)
                                if accumulator is None:
                                    accumulator = _TrackAccumulator(
                                        track_id=item.track_id,
                                        class_name=item.class_name,
                                        first_frame=frame_index,
                                        last_frame=frame_index,
                                        first_timestamp_seconds=timestamp_seconds,
                                        last_timestamp_seconds=timestamp_seconds,
                                        last_bbox=item.bbox,
                                        trajectory=deque(maxlen=request.max_stored_points_per_track),
                                    )
                                    track_accumulators[item.track_id] = accumulator
                                accumulator.record(
                                    frame_index=frame_index,
                                    timestamp_seconds=timestamp_seconds,
                                    item=item,
                                )
                            for item in low_conf_dets:
                                seen_classes.add(item.class_name)

                            sampled_results[frame_index] = (tracked_items, low_conf_dets)
                            sampled_frame_order.append(frame_index)
                            per_frame_tracked_lists.append(tracked_items)
                            per_frame_low_conf_lists.append(low_conf_dets)
                            total_low_conf += len(low_conf_dets)

                            per_frame_summaries.append(
                                FrameTrackingSummary(
                                    frame_index=frame_index,
                                    timestamp_seconds=timestamp_seconds,
                                    track_count=len(tracked_items),
                                    low_conf_count=len(low_conf_dets),
                                    tracks=tracked_items,
                                    low_conf_detections=low_conf_dets,
                                )
                            )
                            sampled_frames += 1

                        pass1_frames += 1
                        elapsed = max(time.perf_counter() - start_time, 0.001)
                        if progress_callback is not None:
                            pass1_pct = (
                                min(
                                    pass_slice,
                                    round((pass1_frames / total_frames_target) * pass_slice, 2),
                                )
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
                    reset_model_tracker(model)
        finally:
            if cap_pass1 is not None:
                cap_pass1.release()

        stage_timings_ms["tracking_ms"] = round((time.perf_counter() - start_time) * 1000.0, 2)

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
            person_tracker_params = build_bytetrack_params(
                person_conf,
                track_buffer=request.track_buffer,
            )

            def _make_person_tracker(p_conf: float) -> Any:
                if "tracker_params" in inspect.signature(create_bytetrack_tracker).parameters:
                    return create_bytetrack_tracker(p_conf, tracker_params=person_tracker_params)
                return create_bytetrack_tracker(p_conf)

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
                track_buffer=request.track_buffer,
                tracker_factory=_make_person_tracker,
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
                tracked_items, low_items = sampled_results[f_idx]
                forced_ids_here = forced_hits_by_frame.get(f_idx, frozenset())
                weapon_pairs: list[tuple[int, TrackedObjectItem]] = [
                    (tr_idx, item)
                    for tr_idx, item in enumerate(tracked_items)
                    if is_danger_watchlist_item(
                        item,
                        watchlist_set=assoc_watchlist,
                        min_conf=danger_min_conf,
                        forced_danger_track_ids=forced_ids_here,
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
                updated_tracks = list(tracked_items)
                frame_links: list[dict[str, Any]] = []
                for (tr_idx, tr_item), dec in zip(weapon_pairs, decisions, strict=True):
                    updated_tracks[tr_idx] = tr_item.model_copy(update=dec.to_metadata_dict())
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
                sampled_results[f_idx] = (updated_tracks, low_items)
                per_frame_tracked_lists[step_idx] = updated_tracks
                per_frame_summaries[step_idx] = per_frame_summaries[step_idx].model_copy(
                    update={"tracks": updated_tracks}
                )
                links_by_frame[f_idx] = frame_links

            person_weapon_associations = associator.build_summary()

        # Compute deterministic video-wide FNV-1a colors across all unique classes in the clip.
        class_colors = assign_frame_class_colors(seen_classes)
        for finger_name in request.selected_fingers:
            if finger_name in FINGER_COLORS_HEX:
                class_colors[finger_name] = FINGER_COLORS_HEX[finger_name]

        # Composite Render Pass: Draw trajectories + tracked boxes + low-conf + optional faces/hands.
        render_start = time.perf_counter()
        render_start_pct = pass_slice * (total_passes - 1)
        cap_pass2: Any = None
        writer: Any = None
        output_path: Path | None = None
        codec_used: str | None = None
        backend_used: str | None = None
        playback_warning: str | None = None
        processed_frames = 0
        live_trails: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=request.trajectory_length)
        )

        try:
            cap_pass2 = cv2.VideoCapture(str(input_path))
            if not cap_pass2.isOpened():
                raise BadRequestError("Unable to re-open video stream for Pass 2 tracking render.")

            ok, first_frame = cap_pass2.read()
            if not ok or first_frame is None:
                raise BadRequestError("Video contains no readable frames during Pass 2 rendering.")

            output_base = (self._settings.outputs_dir / f"{record.media_id}_{active_report_id}_tracked").resolve()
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
            last_tracked: list[TrackedObjectItem] = []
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
                    trail_maxlen=request.trajectory_length,
                    max_missing_steps=3,
                )
                if request.selected_fingers
                else None
            )
            frame_index = 0
            current_frame = first_frame
            danger_min_conf = (
                request.danger_min_conf if request.danger_min_conf is not None else conf
            )
            danger_watchlist_set = frozenset(
                item.strip().lower() for item in request.danger_watchlist if item.strip()
            )
            banner_hold_remaining = 0
            hold_banner_this_step = False
            last_forced_ids: frozenset[int] = frozenset()

            while current_frame is not None:
                if cancel_event.is_set():
                    cancelled = True
                    break

                cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                if (cur_w, cur_h) != writer_frame_size:
                    working_frame = cv2.resize(
                        current_frame, writer_frame_size, interpolation=cv2.INTER_AREA
                    )
                else:
                    working_frame = current_frame

                if frame_index in sampled_results:
                    last_tracked, last_low_conf = sampled_results[frame_index]
                    last_forced_ids = forced_hits_by_frame.get(frame_index, frozenset())
                    last_faces = faces_by_frame.get(frame_index, [])
                    last_hands = hands_by_frame.get(frame_index, [])
                    last_links = links_by_frame.get(frame_index, [])
                    if finger_tracker is not None:
                        finger_tracker.update_analyzed_frame(
                            last_hands,
                            frame_w=writer_frame_size[0],
                            frame_h=writer_frame_size[1],
                        )
                    for item in last_tracked:
                        live_trails[item.track_id].append(
                            (int(round(item.center_x)), int(round(item.center_y)))
                        )
                    hits_now = sum(
                        1
                        for item in last_tracked
                        if is_danger_watchlist_item(
                            item,
                            watchlist_set=danger_watchlist_set,
                            min_conf=danger_min_conf,
                            forced_danger_track_ids=last_forced_ids,
                        )
                    )
                    hold_banner_this_step, banner_hold_remaining = evaluate_banner_hold_step(
                        hits_now,
                        hold_remaining=banner_hold_remaining,
                        hold_steps=request.danger_banner_hold_steps,
                        enabled=request.danger_highlight_enabled,
                        smooth_enabled=request.smooth_danger_alerts,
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

                annotated_frame = draw_tracking_overlay(
                    working_frame,
                    last_tracked,
                    live_trails,
                    draw_trajectories=request.draw_trajectories,
                    low_conf_detections=last_low_conf,
                    include_low_conf=request.include_low_conf,
                    class_colors=class_colors,
                    extra_primary_overlays=people_overlays,
                    extra_hands=last_hands,
                    finger_tracker=finger_tracker,
                    danger_enabled=request.danger_highlight_enabled,
                    danger_watchlist_set=danger_watchlist_set,
                    danger_min_conf=danger_min_conf,
                    danger_priority_only=priority_mode,
                    forced_danger_track_ids=last_forced_ids,
                    force_banner=hold_banner_this_step,
                    person_weapon_links=last_links,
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
            raise VisionTrackError("Encoded tracked video file is missing or empty.")

        stage_timings_ms["render_ms"] = round((time.perf_counter() - render_start) * 1000.0, 2)

        track_summaries = [
            acc.to_summary()
            for acc in sorted(track_accumulators.values(), key=lambda item: item.track_id)
        ]
        class_counts_by_track: dict[str, int] = {}
        for summary in track_summaries:
            class_counts_by_track[summary.class_name] = (
                class_counts_by_track.get(summary.class_name, 0) + 1
            )

        source_label = detector_source_label(request.detector_model)
        detected_summary = summarize_video_classes(
            per_frame_tracked_lists,
            source_label=source_label,
            include_track_ids=True,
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
            per_frame_tracked_lists,
            enabled=request.danger_highlight_enabled,
            watchlist=request.danger_watchlist,
            min_conf=danger_min_conf,
            priority_only=priority_mode,
            deduped_overlap_count=deduped_overlap_count,
            hysteresis_kept_hits=hysteresis_kept_hits,
            forced_hits_per_frame=forced_hits_per_step,
        )
        object_color_summary = summarize_object_colors(
            per_frame_tracked_lists,
            enabled=request.object_color_enabled,
            filter_colors=request.color_filter,
            custom_hex_colors=request.custom_hex_colors,
        )

        notes: list[str] = [_BYTETRACK_CAVEAT]
        if request.detector_model == "yoloe26s":
            notes.append(YOLOE_CAVEAT)
        elif request.detector_model == "yoloe26s_pf":
            notes.append(YOLOE_PF_CAVEAT)
        if request.frame_stride > 1:
            notes.append(
                f"frame_stride={request.frame_stride} was used; track_buffer={tracker_params['track_buffer']} "
                f"applies per analyzed step (~{request.frame_stride * tracker_params['track_buffer']} raw frames), "
                "while skipping intermediate frames increases object displacement between steps and can raise ID-switch risk."
            )

        output_url = f"/api/v1/files/outputs/{output_path.name}"
        completed_at = datetime.now(UTC).isoformat()

        self._storage.update_media_metadata(
            record.media_id,
            metadata,
            output_entry={
                "report_id": active_report_id,
                "report_type": "video_tracking",
                "output_url": output_url,
                "codec_used": codec_used,
                "backend_used": backend_used,
                "created_at": completed_at,
            },
        )

        report_payload = {
            "report_id": active_report_id,
            "report_type": "video_tracking",
            "tracker_name": "bytetrack",
            "tracker_config": tracker_params,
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
            "track_buffer": tracker_params["track_buffer"],
            "include_faces": request.include_faces,
            "include_hands": request.include_hands,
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
            "danger_keep_conf": effective_keep_conf if request.smooth_danger_alerts else None,
            "object_color_enabled": request.object_color_enabled,
            "color_filter": list(request.color_filter),
            "custom_hex_colors": list(request.custom_hex_colors),
            "custom_color_labels": dict(request.custom_color_labels),
            "custom_color_min_share": request.custom_color_min_share,
            "face_conf_threshold": request.face_conf_threshold if request.include_faces else None,
            "hand_conf_threshold": request.hand_conf_threshold if request.include_hands else None,
            "max_hands": request.max_hands if request.include_hands else None,
            "draw_trajectories": request.draw_trajectories,
            "trajectory_length": request.trajectory_length,
            "class_filter": request.class_filter,
            "frames_processed": processed_frames,
            "frames_analyzed": sampled_frames,
            "unique_track_count": len(track_summaries),
            "low_conf_total": total_low_conf,
            "class_counts_by_track": class_counts_by_track,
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
            "notes": notes,
            "video_metadata": metadata.model_dump(),
            "tracks": [item.model_dump() for item in track_summaries],
            "per_frame": [item.model_dump() for item in per_frame_summaries],
            "created_at": completed_at,
        }
        self._reports.save_report(active_report_id, report_payload)

        logger.info(
            "Completed ByteTrack video tracking",
            extra={
                "report_id": active_report_id,
                "media_id": record.media_id,
                "processed_frames": processed_frames,
                "sampled_frames": sampled_frames,
                "unique_track_count": len(track_summaries),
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
            tracker_config=tracker_params,
        )
