"""Frame-by-frame CPU video analysis, metadata extraction, and codec selection service."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import DetectionItem
from app.schemas.media import MediaMetadata
from app.schemas.video import FrameDetectionSummary, VideoAnalysisRequest
from app.services.detection_service import DetectionService
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    detector_model_key_and_filename,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

logger = logging.getLogger(__name__)

_CODEC_CANDIDATES: list[tuple[str, str, bool]] = [
    ("avc1", ".mp4", True),
    ("H264", ".mp4", True),
    ("VP80", ".webm", True),
    ("mp4v", ".mp4", False),
]


@dataclass(frozen=True)
class VideoProcessOutcome:
    """Internal result returned by `VideoService.process_video_job`."""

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


def _draw_detections_overlay(frame: Any, detections: list[DetectionItem]) -> Any:
    """Render cached detection boxes onto a skipped frame without mutating the caller's array."""
    import cv2

    annotated = frame.copy()
    for det in detections:
        x1 = int(round(det.bbox.x1))
        y1 = int(round(det.bbox.y1))
        x2 = int(round(det.bbox.x2))
        y2 = int(round(det.bbox.y2))
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 120), 2)
        cv2.putText(
            annotated,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 120),
            1,
            cv2.LINE_AA,
        )
    return annotated


class VideoService:
    """Processes uploaded videos frame-by-frame with YOLO26n and cooperative cancellation."""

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

    def process_video_job(
        self,
        request: VideoAnalysisRequest,
        *,
        cancel_event: threading.Event,
        progress_callback: Callable[..., None] | None = None,
        report_id: str | None = None,
    ) -> VideoProcessOutcome:
        """Stream and analyze a video frame-by-frame without buffering frames in RAM."""
        import cv2

        self._settings.ensure_directories()
        resolve_detector_weights_path(self._settings, request.detector_model)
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
        total_detections = 0
        max_detections_per_frame = 0
        class_counts_total: dict[str, int] = {}
        per_frame_summaries: list[FrameDetectionSummary] = []

        total_frames_target: int | None
        if request.max_frames is not None and metadata.frame_count is not None:
            total_frames_target = min(metadata.frame_count, request.max_frames)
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

            inference_lock = self._model_manager.get_inference_lock(model_key)
            with inference_lock:
                _model, _key, weights_filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    request.detector_model,
                    request.custom_classes,
                )

            last_detections: list[DetectionItem] = []
            frame_index = 0
            current_frame: Any = first_frame

            while current_frame is not None:
                if cancel_event.is_set():
                    cancelled = True
                    break

                cur_h, cur_w = int(current_frame.shape[0]), int(current_frame.shape[1])
                if (cur_w, cur_h) != writer_frame_size:
                    working_frame = cv2.resize(current_frame, writer_frame_size, interpolation=cv2.INTER_AREA)
                else:
                    working_frame = current_frame

                if frame_index % request.frame_stride == 0:
                    with inference_lock:
                        model, _key, weights_filename = load_detector_for_request(
                            self._settings,
                            self._model_manager,
                            request.detector_model,
                            request.custom_classes,
                        )
                        results = model.predict(
                            source=working_frame,
                            conf=conf,
                            imgsz=imgsz,
                            device=self._settings.inference_device,
                            nms=nms_arg,
                            verbose=False,
                        )
                    if not results:
                        raise VisionTrackError("YOLO model produced no inference result during video processing.")

                    result = results[0]
                    detections, frame_counts = DetectionService.extract_detections(result)
                    annotated_frame = result.plot()
                    if (annotated_frame.shape[1], annotated_frame.shape[0]) != writer_frame_size:
                        annotated_frame = cv2.resize(annotated_frame, writer_frame_size)

                    timestamp_seconds = (
                        round(frame_index / metadata.fps, 3)
                        if (metadata.fps is not None and metadata.fps > 0)
                        else None
                    )
                    per_frame_summaries.append(
                        FrameDetectionSummary(
                            frame_index=frame_index,
                            timestamp_seconds=timestamp_seconds,
                            detection_count=len(detections),
                            class_counts=frame_counts,
                            detections=detections,
                        )
                    )
                    last_detections = detections
                    sampled_frames += 1
                    total_detections += len(detections)
                    max_detections_per_frame = max(max_detections_per_frame, len(detections))
                    for cls_name, count in frame_counts.items():
                        class_counts_total[cls_name] = class_counts_total.get(cls_name, 0) + count
                else:
                    annotated_frame = _draw_detections_overlay(working_frame, last_detections)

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
            logger.info(
                "Cancelled video analysis job",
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
            "imgsz": imgsz,
            "frame_stride": request.frame_stride,
            "max_frames": request.max_frames,
            "frames_processed": processed_frames,
            "frames_analyzed": sampled_frames,
            "total_detections": total_detections,
            "class_counts_total": class_counts_total,
            "max_detections_per_frame": max_detections_per_frame,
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
            total_frames=processed_frames if request.max_frames is None and metadata.frame_count is None else (total_frames_target or processed_frames),
            progress_pct=100.0,
            fps_effective=fps_final,
            elapsed_seconds=elapsed_total,
            codec_used=codec_used,
            backend_used=backend_used,
            output_url=output_url,
            playback_warning=playback_warning,
        )
