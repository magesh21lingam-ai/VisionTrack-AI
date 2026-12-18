"""Selected-target tracking service with appearance-based reacquisition and pause/resume/stop."""

from __future__ import annotations

import logging
import math
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox
from app.schemas.target_tracking import (
    TargetEvent,
    TargetFrameSummary,
    TargetState,
    TargetTrackingRequest,
)
from app.schemas.tracking import TrackedObjectItem, TrajectoryPoint
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    YOLOE_PF_CAVEAT,
    detector_model_key_and_filename,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.tracking_service import TrackingService, reset_model_tracker
from app.services.video_service import (
    VideoProcessOutcome,
    _ordered_codec_candidates,
    extract_video_metadata,
    select_video_writer,
)

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

_TARGET_TRACKING_CAVEAT = (
    "Selected-target tracking combines ByteTrack motion/IoU tracking with approximate HSV H-S "
    "histogram reacquisition. It does not guarantee identity preservation through severe occlusion, "
    "lighting shifts, or across cameras. SAM 2 mask-based tracking is reserved for a later phase."
)


class BaseTargetSegmenter(ABC):
    """Interface reserved for optional SAM 2 mask initialization and video propagation."""

    @abstractmethod
    def initialize_target(self, frame: np.ndarray, roi_bbox: BoundingBox) -> Any:
        """Initialize target mask state on the selection frame."""

    @abstractmethod
    def propagate_frame(self, frame: np.ndarray, state: Any) -> tuple[BoundingBox | None, Any]:
        """Propagate target segmentation to the next video frame."""


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two `(x1, y1, x2, y2)` bounding boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, box_a.x2 - box_a.x1) * max(0.0, box_a.y2 - box_a.y1)
    area_b = max(0.0, box_b.x2 - box_b.x1) * max(0.0, box_b.y2 - box_b.y1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def extract_hs_histogram(frame: np.ndarray, bbox: BoundingBox) -> np.ndarray | None:
    """Extract a normalized 2D Hue-Saturation histogram for the clamped crop, or None if < 4 px."""
    import cv2

    if frame is None or frame.ndim < 3:
        return None

    frame_h, frame_w = int(frame.shape[0]), int(frame.shape[1])
    ix1 = max(0, min(frame_w, int(math.floor(bbox.x1))))
    iy1 = max(0, min(frame_h, int(math.floor(bbox.y1))))
    ix2 = max(0, min(frame_w, int(math.ceil(bbox.x2))))
    iy2 = max(0, min(frame_h, int(math.ceil(bbox.y2))))

    if (ix2 - ix1) < 4 or (iy2 - iy1) < 4:
        return None

    crop = frame[iy1:iy2, ix1:ix2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def compare_hs_histograms(hist_a: np.ndarray | None, hist_b: np.ndarray | None) -> float:
    """Compare two H-S histograms via correlation clamped to `[-1.0, 1.0]`."""
    import cv2
    import numpy as np

    if hist_a is None or hist_b is None:
        return 0.0

    score = float(cv2.compareHist(hist_a.astype(np.float32), hist_b.astype(np.float32), cv2.HISTCMP_CORREL))
    if not math.isfinite(score):
        return 0.0
    return max(-1.0, min(1.0, score))


class TargetTrackerStateMachine:
    """Tracks a single selected object across ByteTrack frames with HSV reacquisition."""

    def __init__(
        self,
        *,
        selection_track_id: int | None = None,
        roi_bbox: BoundingBox | None = None,
        selection_frame: int = 0,
        frame_width: int = 640,
        frame_height: int = 480,
        min_selection_iou: float = 0.2,
        color_similarity_threshold: float = 0.65,
        reacquisition_max_frames: int = 90,
        reacquisition_max_distance_ratio: float = 0.35,
        trajectory_length: int = 60,
        max_stored_points: int = 500,
    ) -> None:
        if (selection_track_id is not None) == (roi_bbox is not None):
            raise ValueError("Exactly one of selection_track_id or roi_bbox must be provided.")

        self.selection_track_id = selection_track_id
        self.roi_bbox = roi_bbox
        self.selection_mode = "track_id" if selection_track_id is not None else "roi_bbox"
        self.selection_frame = selection_frame
        self.frame_diagonal = max(1.0, math.hypot(frame_width, frame_height))
        self.min_selection_iou = min_selection_iou
        self.color_similarity_threshold = color_similarity_threshold
        self.reacquisition_max_frames = reacquisition_max_frames
        self.reacquisition_max_distance_ratio = reacquisition_max_distance_ratio

        self.state: TargetState = "searching"
        self.active_track_id: int | None = None
        self.initial_track_id: int | None = None
        self.locked_class_name: str | None = None
        self.anchor_hist: np.ndarray | None = None
        self.smoothed_hist: np.ndarray | None = None
        self.last_bbox: BoundingBox | None = None
        self.last_center: tuple[float, float] | None = None
        self.last_seen_frame: int | None = None
        self.last_confidence: float | None = None

        self.active_frames = 0
        self.reacquired_events = 0
        self.lost_events = 0
        self.events: list[TargetEvent] = []
        self.trajectory: deque[TrajectoryPoint] = deque(maxlen=max_stored_points)
        self.live_trail: deque[tuple[int, int]] = deque(maxlen=trajectory_length)

    def _select_initial_candidate(self, tracked_objects: list[TrackedObjectItem]) -> TrackedObjectItem | None:
        if self.selection_track_id is not None:
            for item in tracked_objects:
                if item.track_id == self.selection_track_id:
                    return item
            return None

        assert self.roi_bbox is not None
        best_item: TrackedObjectItem | None = None
        best_iou = 0.0
        for item in tracked_objects:
            iou = compute_iou(item.bbox, self.roi_bbox)
            if iou >= self.min_selection_iou and iou > best_iou:
                best_iou = iou
                best_item = item
        return best_item

    def _record_observation(
        self,
        *,
        frame_index: int,
        timestamp_seconds: float,
        frame: np.ndarray,
        item: TrackedObjectItem,
        update_hist: bool = True,
    ) -> None:
        self.last_bbox = item.bbox
        self.last_center = (item.center_x, item.center_y)
        self.last_seen_frame = frame_index
        self.last_confidence = item.confidence
        self.live_trail.append((int(round(item.center_x)), int(round(item.center_y))))
        self.trajectory.append(
            TrajectoryPoint(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                x=item.center_x,
                y=item.center_y,
            )
        )
        if update_hist:
            self._update_smoothed_hist(frame, item.bbox)

    def _update_smoothed_hist(self, frame: np.ndarray, bbox: BoundingBox) -> None:
        import cv2

        cur_hist = extract_hs_histogram(frame, bbox)
        if cur_hist is None:
            return
        if self.smoothed_hist is None:
            self.smoothed_hist = cur_hist.copy()
            return
        blended = (0.8 * self.smoothed_hist) + (0.2 * cur_hist)
        cv2.normalize(blended, blended, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
        self.smoothed_hist = blended

    def step(
        self,
        *,
        frame_index: int,
        timestamp_seconds: float,
        frame: np.ndarray,
        tracked_objects: list[TrackedObjectItem],
    ) -> TargetFrameSummary:
        """Advance target state machine for the current frame and return per-frame summary."""
        if frame.ndim >= 2:
            self.frame_diagonal = max(1.0, math.hypot(int(frame.shape[1]), int(frame.shape[0])))

        if frame_index < self.selection_frame:
            self.state = "searching"
            return TargetFrameSummary(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                state=self.state,
            )

        # Initial target lock
        if self.locked_class_name is None:
            candidate = self._select_initial_candidate(tracked_objects)
            if candidate is None:
                self.state = "searching"
                return TargetFrameSummary(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    state=self.state,
                )

            self.active_track_id = candidate.track_id
            self.initial_track_id = candidate.track_id
            self.locked_class_name = candidate.class_name
            self.anchor_hist = extract_hs_histogram(frame, candidate.bbox)
            self.smoothed_hist = self.anchor_hist.copy() if self.anchor_hist is not None else None
            self.state = "active"
            self.active_frames += 1
            self._record_observation(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                frame=frame,
                item=candidate,
                update_hist=False,
            )
            self.events.append(
                TargetEvent(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    state="active",
                    track_id=candidate.track_id,
                    previous_track_id=None,
                    similarity=None,
                    detail=f"Initial target lock acquired via {self.selection_mode} on track #{candidate.track_id} ({candidate.class_name}).",
                )
            )
            return TargetFrameSummary(
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                state="active",
                active_track_id=candidate.track_id,
                confidence=candidate.confidence,
                bbox=candidate.bbox,
                center_x=candidate.center_x,
                center_y=candidate.center_y,
                similarity=None,
            )

        # Locked target present by active_track_id
        for item in tracked_objects:
            if item.track_id == self.active_track_id:
                self.state = "active"
                self.active_frames += 1
                self._record_observation(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    frame=frame,
                    item=item,
                    update_hist=True,
                )
                return TargetFrameSummary(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    state="active",
                    active_track_id=item.track_id,
                    confidence=item.confidence,
                    bbox=item.bbox,
                    center_x=item.center_x,
                    center_y=item.center_y,
                    similarity=None,
                )

        # Active track absent: evaluate appearance + spatial reacquisition
        if (
            self.last_seen_frame is not None
            and self.last_center is not None
            and (frame_index - self.last_seen_frame) <= self.reacquisition_max_frames
            and self.anchor_hist is not None
        ):
            max_distance = self.reacquisition_max_distance_ratio * self.frame_diagonal
            scored: list[tuple[float, TrackedObjectItem]] = []
            for item in tracked_objects:
                if item.class_name != self.locked_class_name:
                    continue
                dist = math.hypot(item.center_x - self.last_center[0], item.center_y - self.last_center[1])
                if dist > max_distance:
                    continue
                cur_hist = extract_hs_histogram(frame, item.bbox)
                sim = max(
                    compare_hs_histograms(self.anchor_hist, cur_hist),
                    compare_hs_histograms(self.smoothed_hist, cur_hist),
                )
                scored.append((sim, item))

            scored.sort(key=lambda pair: pair[0], reverse=True)
            if scored:
                best_sim, best_item = scored[0]
                clear_margin = len(scored) == 1 or (best_sim - scored[1][0]) >= 0.03
                if best_sim >= self.color_similarity_threshold and clear_margin:
                    previous_id = self.active_track_id
                    self.active_track_id = best_item.track_id
                    self.state = "reacquired"
                    self.reacquired_events += 1
                    self.active_frames += 1
                    self._record_observation(
                        frame_index=frame_index,
                        timestamp_seconds=timestamp_seconds,
                        frame=frame,
                        item=best_item,
                        update_hist=True,
                    )
                    rounded_sim = round(best_sim, 4)
                    self.events.append(
                        TargetEvent(
                            frame_index=frame_index,
                            timestamp_seconds=timestamp_seconds,
                            state="reacquired",
                            track_id=best_item.track_id,
                            previous_track_id=previous_id,
                            similarity=rounded_sim,
                            detail=(
                                f"Reacquired target on track #{best_item.track_id} "
                                f"(previous #{previous_id}, H-S similarity {rounded_sim:.3f})."
                            ),
                        )
                    )
                    return TargetFrameSummary(
                        frame_index=frame_index,
                        timestamp_seconds=timestamp_seconds,
                        state="reacquired",
                        active_track_id=best_item.track_id,
                        confidence=best_item.confidence,
                        bbox=best_item.bbox,
                        center_x=best_item.center_x,
                        center_y=best_item.center_y,
                        similarity=rounded_sim,
                    )

        # Target lost
        previous_state = self.state
        self.state = "lost"
        self.last_confidence = None
        if previous_state != "lost":
            self.lost_events += 1
            self.events.append(
                TargetEvent(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    state="lost",
                    track_id=None,
                    previous_track_id=self.active_track_id,
                    similarity=None,
                    detail=f"Target track #{self.active_track_id} lost at frame {frame_index}.",
                )
            )

        return TargetFrameSummary(
            frame_index=frame_index,
            timestamp_seconds=timestamp_seconds,
            state="lost",
        )


def _draw_dashed_rectangle(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_length: int = 8,
) -> None:
    import cv2

    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    for (sx, sy), (ex, ey) in edges:
        dist = math.hypot(ex - sx, ey - sy)
        if dist <= 0:
            continue
        steps = max(1, int(dist // dash_length))
        for idx in range(0, steps, 2):
            t0 = idx / steps
            t1 = min(1.0, (idx + 1) / steps)
            p0 = (int(round(sx + (ex - sx) * t0)), int(round(sy + (ey - sy) * t0)))
            p1 = (int(round(sx + (ex - sx) * t1)), int(round(sy + (ey - sy) * t1)))
            cv2.line(frame, p0, p1, color, thickness)


def draw_target_overlay(
    frame: np.ndarray,
    tracked_objects: list[TrackedObjectItem],
    state: TargetState,
    active_track_id: int | None,
    last_bbox: BoundingBox | None,
    trail: deque[tuple[int, int]] | list[tuple[int, int]],
    *,
    show_other_tracks: bool = True,
    draw_trajectory: bool = True,
    roi_bbox: BoundingBox | None = None,
    confidence: float | None = None,
) -> np.ndarray:
    """Render selected-target highlight, dimmed non-target tracks, trail, and state banner."""
    import cv2
    import numpy as np

    annotated = frame.copy()

    if show_other_tracks:
        muted = (140, 140, 140)
        for item in tracked_objects:
            if state in {"active", "reacquired"} and item.track_id == active_track_id:
                continue
            ox1, oy1 = int(round(item.bbox.x1)), int(round(item.bbox.y1))
            ox2, oy2 = int(round(item.bbox.x2)), int(round(item.bbox.y2))
            cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), muted, 1)
            cv2.putText(
                annotated,
                f"#{item.track_id} {item.class_name}",
                (ox1, max(14, oy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                muted,
                1,
                cv2.LINE_AA,
            )

    if state in {"active", "reacquired"}:
        highlight = (40, 220, 80) if state == "active" else (0, 215, 255)
        if draw_trajectory and len(trail) >= 2:
            poly = np.array(list(trail), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [poly], isClosed=False, color=highlight, thickness=2)

        target_item = next((obj for obj in tracked_objects if obj.track_id == active_track_id), None)
        box = target_item.bbox if target_item is not None else last_bbox
        if box is not None:
            tx1, ty1 = int(round(box.x1)), int(round(box.y1))
            tx2, ty2 = int(round(box.x2)), int(round(box.y2))
            cls_label = target_item.class_name if target_item is not None else "object"
            conf_val = (
                target_item.confidence
                if target_item is not None
                else (confidence if confidence is not None else 0.0)
            )
            prefix = "TARGET" if state == "active" else "REACQUIRED"
            label = f"{prefix} #{active_track_id} {cls_label} {conf_val:.2f}"
            cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), highlight, 2)
            cv2.putText(
                annotated,
                label,
                (tx1, max(18, ty1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                highlight,
                2,
                cv2.LINE_AA,
            )
    elif state == "lost":
        lost_color = (0, 165, 255)
        if last_bbox is not None:
            lx1, ly1 = int(round(last_bbox.x1)), int(round(last_bbox.y1))
            lx2, ly2 = int(round(last_bbox.x2)), int(round(last_bbox.y2))
            _draw_dashed_rectangle(annotated, lx1, ly1, lx2, ly2, lost_color, thickness=2)
        cv2.putText(
            annotated,
            "TARGET LOST",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            lost_color,
            2,
            cv2.LINE_AA,
        )
    else:
        search_color = (220, 200, 40)
        if roi_bbox is not None:
            rx1, ry1 = int(round(roi_bbox.x1)), int(round(roi_bbox.y1))
            rx2, ry2 = int(round(roi_bbox.x2)), int(round(roi_bbox.y2))
            _draw_dashed_rectangle(annotated, rx1, ry1, rx2, ry2, search_color, thickness=1)
        cv2.putText(
            annotated,
            "SEARCHING FOR TARGET",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            search_color,
            2,
            cv2.LINE_AA,
        )

    return annotated


def _scale_roi_bbox(
    roi_bbox: BoundingBox | None,
    *,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> BoundingBox | None:
    if roi_bbox is None or src_size == dst_size:
        return roi_bbox
    sx = dst_size[0] / max(1, src_size[0])
    sy = dst_size[1] / max(1, src_size[1])
    return BoundingBox(
        x1=round(roi_bbox.x1 * sx, 2),
        y1=round(roi_bbox.y1 * sy, 2),
        x2=round(roi_bbox.x2 * sx, 2),
        y2=round(roi_bbox.y2 * sy, 2),
    )


class TargetTrackingService:
    """Executes frame-by-frame selected-target tracking with pause, resume, and stop."""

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

    def process_target_tracking_job(
        self,
        request: TargetTrackingRequest,
        *,
        cancel_event: threading.Event,
        pause_event: threading.Event | None = None,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Track a single selected target frame-by-frame with appearance reacquisition."""
        import cv2

        self._settings.ensure_directories()
        resolve_detector_weights_path(self._settings, request.detector_model)
        _ordered_codec_candidates(request.preferred_codec)

        record = self._storage.get_record(request.media_id)
        if record.media_type != "video":
            raise BadRequestError(
                "Target tracking requires an uploaded video.",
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
        imgsz = request.imgsz if request.imgsz is not None else self._settings.yolo_image_size
        nms_arg = None if request.use_nms else False
        model_key, weights_filename = detector_model_key_and_filename(
            self._settings, request.detector_model
        )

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

        cap: Any = None
        writer: Any = None
        output_path: Path | None = None
        cancelled = False

        processed_frames = 0
        sampled_frames = 0
        per_frame_summaries: list[TargetFrameSummary] = []

        if request.max_frames is not None and metadata.frame_count is not None:
            total_frames_target: int | None = min(metadata.frame_count, request.max_frames)
        else:
            total_frames_target = request.max_frames if request.max_frames is not None else metadata.frame_count

        codec_used: str | None = None
        backend_used: str | None = None
        playback_warning: str | None = None
        start_time = time.perf_counter()

        state_machine: TargetTrackerStateMachine | None = None

        try:
            cap = cv2.VideoCapture(str(input_path))
            if not cap.isOpened():
                raise BadRequestError("Unable to open video stream; file may be corrupted.")

            ok, first_frame = cap.read()
            if not ok or first_frame is None:
                raise BadRequestError("Video contains no readable frames.")

            src_h, src_w = int(first_frame.shape[0]), int(first_frame.shape[1])
            max_w = self._settings.video_process_max_width
            if src_w > max_w:
                scale = max_w / src_w
                target_size = (max_w, max(2, int(round(src_h * scale))))
            else:
                target_size = (src_w, src_h)

            writer_fps = metadata.fps if (metadata.fps is not None and metadata.fps > 0) else 25.0
            output_base = (self._settings.outputs_dir / f"{record.media_id}_{active_report_id}_target").resolve()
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

            scaled_roi = _scale_roi_bbox(
                request.roi_bbox,
                src_size=(src_w, src_h),
                dst_size=writer_frame_size,
            )
            state_machine = TargetTrackerStateMachine(
                selection_track_id=request.track_id,
                roi_bbox=scaled_roi,
                selection_frame=request.selection_frame,
                frame_width=writer_frame_size[0],
                frame_height=writer_frame_size[1],
                min_selection_iou=request.min_selection_iou,
                color_similarity_threshold=request.color_similarity_threshold,
                reacquisition_max_frames=request.reacquisition_max_frames,
                reacquisition_max_distance_ratio=request.reacquisition_max_distance_ratio,
                trajectory_length=request.trajectory_length,
                max_stored_points=request.max_stored_points,
            )

            inference_lock = self._model_manager.get_inference_lock(model_key)
            with inference_lock:
                model, _key, weights_filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    request.detector_model,
                    request.custom_classes,
                )
                reset_model_tracker(model)
                try:
                    last_tracked: list[TrackedObjectItem] = []
                    frame_index = 0
                    current_frame: Any = first_frame

                    while current_frame is not None:
                        if pause_event is not None:
                            while not pause_event.is_set():
                                if cancel_event.is_set():
                                    cancelled = True
                                    break
                                pause_event.wait(timeout=0.1)

                        if cancelled or cancel_event.is_set():
                            cancelled = True
                            break

                        cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                        if (cur_w, cur_h) != writer_frame_size:
                            working_frame = cv2.resize(
                                current_frame, writer_frame_size, interpolation=cv2.INTER_AREA
                            )
                        else:
                            working_frame = current_frame

                        if frame_index % request.frame_stride == 0:
                            results = model.track(
                                source=working_frame,
                                tracker="bytetrack.yaml",
                                persist=True,
                                conf=conf,
                                imgsz=imgsz,
                                device=self._settings.inference_device,
                                nms=nms_arg,
                                verbose=False,
                            )
                            if not results:
                                raise VisionTrackError("YOLO tracker produced no result.")

                            tracked_items = TrackingService._extract_tracked_items(
                                results[0], class_filter=None
                            )
                            timestamp_seconds = round(frame_index / writer_fps, 3)
                            frame_summary = state_machine.step(
                                frame_index=frame_index,
                                timestamp_seconds=timestamp_seconds,
                                frame=working_frame,
                                tracked_objects=tracked_items,
                            )
                            per_frame_summaries.append(frame_summary)
                            last_tracked = tracked_items
                            sampled_frames += 1

                        annotated_frame = draw_target_overlay(
                            working_frame,
                            last_tracked,
                            state_machine.state,
                            state_machine.active_track_id,
                            state_machine.last_bbox,
                            state_machine.live_trail,
                            show_other_tracks=request.show_other_tracks,
                            draw_trajectory=request.draw_trajectory,
                            roi_bbox=scaled_roi,
                            confidence=state_machine.last_confidence,
                        )
                        writer.write(annotated_frame)
                        processed_frames += 1

                        elapsed = max(time.perf_counter() - start_time, 0.001)
                        fps_effective = round(processed_frames / elapsed, 3)
                        progress_pct = (
                            min(100.0, round((processed_frames / total_frames_target) * 100.0, 2))
                            if total_frames_target and total_frames_target > 0
                            else 0.0
                        )

                        if progress_callback is not None:
                            progress_callback(
                                processed_frames=processed_frames,
                                sampled_frames=sampled_frames,
                                total_frames=total_frames_target,
                                progress_pct=progress_pct,
                                fps_effective=fps_effective,
                                elapsed_seconds=round(elapsed, 3),
                                target_status=state_machine.state,
                                codec_used=codec_used,
                                backend_used=backend_used,
                                playback_warning=playback_warning,
                            )

                        if request.max_frames is not None and processed_frames >= request.max_frames:
                            break

                        frame_index += 1
                        ok, current_frame = cap.read()
                        if not ok:
                            current_frame = None
                finally:
                    reset_model_tracker(model)
        except Exception:
            if output_path is not None and output_path.exists():
                output_path.unlink(missing_ok=True)
            raise
        finally:
            if writer is not None:
                writer.release()
            if cap is not None:
                cap.release()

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
            raise VisionTrackError("Encoded target tracking video file is missing or empty.")

        assert state_machine is not None
        output_url = f"/api/v1/files/outputs/{output_path.name}"
        completed_at = datetime.now(UTC).isoformat()

        notes = [_TARGET_TRACKING_CAVEAT]
        if request.detector_model == "yoloe26s":
            notes.append(YOLOE_CAVEAT)
        elif request.detector_model == "yoloe26s_pf":
            notes.append(YOLOE_PF_CAVEAT)
        if request.frame_stride > 1:
            notes.append(
                f"frame_stride={request.frame_stride} was used; skipping frames reduces effective "
                "ByteTrack track_buffer duration and can increase target reacquisition triggers."
            )

        self._storage.update_media_metadata(
            record.media_id,
            metadata,
            output_entry={
                "report_id": active_report_id,
                "report_type": "target_tracking",
                "output_url": output_url,
                "codec_used": codec_used,
                "backend_used": backend_used,
                "created_at": completed_at,
            },
        )

        report_payload = {
            "report_id": active_report_id,
            "report_type": "target_tracking",
            "tracker_name": "bytetrack",
            "selection_mode": state_machine.selection_mode,
            "media_id": record.media_id,
            "detector_model": request.detector_model,
            "custom_classes": request.custom_classes,
            "model_name": weights_filename,
            "device": self._settings.inference_device,
            "used_nms": request.use_nms,
            "conf_threshold": conf,
            "imgsz": imgsz,
            "frame_stride": request.frame_stride,
            "max_frames": request.max_frames,
            "frames_processed": processed_frames,
            "frames_analyzed": sampled_frames,
            "active_frames": state_machine.active_frames,
            "reacquired_events": state_machine.reacquired_events,
            "lost_events": state_machine.lost_events,
            "initial_track_id": state_machine.initial_track_id,
            "final_track_id": state_machine.active_track_id,
            "locked_class_name": state_machine.locked_class_name,
            "final_state": state_machine.state,
            "codec_used": codec_used,
            "backend_used": backend_used,
            "playback_warning": playback_warning,
            "output_url": output_url,
            "notes": notes,
            "video_metadata": metadata.model_dump(),
            "events": [event.model_dump() for event in state_machine.events],
            "trajectory": [pt.model_dump() for pt in state_machine.trajectory],
            "per_frame": [item.model_dump() for item in per_frame_summaries],
            "created_at": completed_at,
        }
        self._reports.save_report(active_report_id, report_payload)

        logger.info(
            "Completed selected-target tracking",
            extra={
                "report_id": active_report_id,
                "media_id": record.media_id,
                "selection_mode": state_machine.selection_mode,
                "final_state": state_machine.state,
                "active_frames": state_machine.active_frames,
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
            target_status=state_machine.state,
        )
