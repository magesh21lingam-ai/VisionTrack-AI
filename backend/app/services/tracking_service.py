"""Multi-object ByteTrack video tracking service with strict tracker state isolation."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox
from app.schemas.tracking import (
    FrameTrackingSummary,
    TrackedObjectItem,
    TrackSummary,
    TrajectoryPoint,
    VideoTrackingRequest,
)
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    YOLOE_PF_CAVEAT,
    detector_model_key_and_filename,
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

_BYTETRACK_CAVEAT = (
    "ByteTrack uses motion/IoU association (Kalman filter) and does not guarantee persistent "
    "identity through severe occlusion, camera cuts, or across cameras."
)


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


def _color_for_track_id(track_id: int) -> tuple[int, int, int]:
    b = (track_id * 97 + 64) % 196 + 50
    g = (track_id * 53 + 120) % 196 + 50
    r = (track_id * 151 + 32) % 196 + 50
    return int(b), int(g), int(r)


def draw_tracking_overlay(
    frame: Any,
    tracked_objects: list[TrackedObjectItem],
    trails: dict[int, deque[tuple[int, int]]],
    *,
    draw_trajectories: bool = True,
) -> Any:
    """Draw deterministic per-ID boxes, labels, and optional polyline trails on a frame copy."""
    import cv2
    import numpy as np

    annotated = frame.copy()
    for item in tracked_objects:
        color = _color_for_track_id(item.track_id)
        if draw_trajectories:
            pts = trails.get(item.track_id)
            if pts and len(pts) >= 2:
                poly = np.array(list(pts), dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(annotated, [poly], isClosed=False, color=color, thickness=2)

        x1 = int(round(item.bbox.x1))
        y1 = int(round(item.bbox.y1))
        x2 = int(round(item.bbox.x2))
        y2 = int(round(item.bbox.y2))
        label = f"#{item.track_id} {item.class_name} {item.confidence:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


class TrackingService:
    """Executes frame-by-frame ByteTrack multi-object tracking on uploaded videos."""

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

    @staticmethod
    def _extract_tracked_items(
        result: Any,
        *,
        class_filter: set[str] | None,
    ) -> list[TrackedObjectItem]:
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

    def process_video_tracking_job(
        self,
        request: VideoTrackingRequest,
        *,
        cancel_event: threading.Event,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Run frame-by-frame ByteTrack tracking over YOLO26n or YOLOE-26s detections."""
        import cv2

        self._settings.ensure_directories()
        resolve_detector_weights_path(self._settings, request.detector_model)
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
        track_accumulators: dict[int, _TrackAccumulator] = {}
        live_trails: dict[int, deque[tuple[int, int]]] = defaultdict(
            lambda: deque(maxlen=request.trajectory_length)
        )
        per_frame_summaries: list[FrameTrackingSummary] = []

        if request.max_frames is not None and metadata.frame_count is not None:
            total_frames_target: int | None = min(metadata.frame_count, request.max_frames)
        else:
            total_frames_target = request.max_frames if request.max_frames is not None else metadata.frame_count

        codec_used: str | None = None
        backend_used: str | None = None
        playback_warning: str | None = None
        start_time = time.perf_counter()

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

                            tracked_items = self._extract_tracked_items(
                                results[0], class_filter=class_filter_set
                            )
                            timestamp_seconds = round(frame_index / writer_fps, 3)

                            for item in tracked_items:
                                live_trails[item.track_id].append(
                                    (int(round(item.center_x)), int(round(item.center_y)))
                                )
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

                            per_frame_summaries.append(
                                FrameTrackingSummary(
                                    frame_index=frame_index,
                                    timestamp_seconds=timestamp_seconds,
                                    track_count=len(tracked_items),
                                    tracks=tracked_items,
                                )
                            )
                            last_tracked = tracked_items
                            sampled_frames += 1
                            annotated_frame = draw_tracking_overlay(
                                working_frame,
                                tracked_items,
                                live_trails,
                                draw_trajectories=request.draw_trajectories,
                            )
                        else:
                            annotated_frame = draw_tracking_overlay(
                                working_frame,
                                last_tracked,
                                live_trails,
                                draw_trajectories=request.draw_trajectories,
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
            raise VisionTrackError("Encoded tracked video file is missing or empty.")

        track_summaries = [
            acc.to_summary()
            for acc in sorted(track_accumulators.values(), key=lambda item: item.track_id)
        ]
        class_counts_by_track: dict[str, int] = {}
        for summary in track_summaries:
            class_counts_by_track[summary.class_name] = (
                class_counts_by_track.get(summary.class_name, 0) + 1
            )

        notes: list[str] = [_BYTETRACK_CAVEAT]
        if request.detector_model == "yoloe26s":
            notes.append(YOLOE_CAVEAT)
        elif request.detector_model == "yoloe26s_pf":
            notes.append(YOLOE_PF_CAVEAT)
        if request.frame_stride > 1:
            notes.append(
                f"frame_stride={request.frame_stride} was used; skipping frames reduces effective "
                "ByteTrack track_buffer duration and can increase ID switches."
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
            "draw_trajectories": request.draw_trajectories,
            "trajectory_length": request.trajectory_length,
            "class_filter": request.class_filter,
            "frames_processed": processed_frames,
            "frames_analyzed": sampled_frames,
            "unique_track_count": len(track_summaries),
            "class_counts_by_track": class_counts_by_track,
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
        )
