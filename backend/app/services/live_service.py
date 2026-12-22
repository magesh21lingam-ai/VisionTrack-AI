"""CPU-safe single-flight browser-webcam live inference service enforcing MAX_ACTIVE_MODELS=1."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import BadRequestError, PayloadTooLargeError
from app.core.model_manager import ModelManager
from app.schemas.analysis import ThreatScanRequest
from app.schemas.detection import BoundingBox
from app.schemas.live import (
    FingerBinaryState,
    LiveDetectionItem,
    LiveFrameResponse,
    LiveHandItem,
    LiveMode,
    LiveModeInfo,
    LivePoint2D,
    LiveSnapshotAlertResponse,
    LiveStatusResponse,
    LiveStopResponse,
)
from app.schemas.video import DEFAULT_DANGER_WATCHLIST
from app.services.detector_loader import (
    derive_hand_bbox_from_landmarks,
    detector_model_key_and_filename,
    extract_detections_from_result,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.mediapipe_service import MediaPipeService
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.threat_service import ThreatService
from app.utils.image_ops import evaluate_finger_open, landmarks_to_pixel_coords

logger = logging.getLogger(__name__)

MAX_LIVE_FRAME_BYTES = 2 * 1024 * 1024
_FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")

_AVAILABLE_LIVE_MODES: tuple[LiveModeInfo, ...] = (
    LiveModeInfo(
        mode="objects",
        label="Objects · YOLO26n",
        model_key="yolo26n",
        performance_note="Fastest",
        requires_custom_classes=False,
    ),
    LiveModeInfo(
        mode="fingers",
        label="Fingers · Open/Folded",
        model_key="mediapipe_hand",
        performance_note="Responsive",
        requires_custom_classes=False,
    ),
    LiveModeInfo(
        mode="weapons",
        label="Custom / Weapons · YOLOE-26s",
        model_key="yoloe26s",
        performance_note="Slow on CPU (few FPS)",
        requires_custom_classes=True,
    ),
)

_MODE_TO_MODEL_KEY: dict[LiveMode, str] = {
    "objects": "yolo26n",
    "fingers": "mediapipe_hand",
    "weapons": "yoloe26s",
}


def parse_csv_tokens(raw_text: str | None) -> list[str]:
    """Split a comma-separated string into deduplicated trimmed non-empty tokens."""
    if not raw_text:
        return []
    deduped: list[str] = []
    seen: set[str] = set()
    for part in str(raw_text).split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return deduped


def _clamp_imgsz(value: int) -> int:
    return max(320, min(960, int(value)))


def _decode_frame_in_memory(frame_bytes: bytes) -> tuple[Any, int, int]:
    """Decode JPEG/PNG frame bytes purely in memory with zero temp disk writes."""
    import cv2
    import numpy as np

    if not frame_bytes:
        raise BadRequestError("Uploaded live frame is empty.")
    if len(frame_bytes) > MAX_LIVE_FRAME_BYTES:
        raise PayloadTooLargeError(
            "Live frame exceeds maximum allowed size of 2 MB.",
            details={"max_bytes": MAX_LIVE_FRAME_BYTES, "actual_bytes": len(frame_bytes)},
        )

    np_buf = np.frombuffer(frame_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame_bgr is None or frame_bgr.size == 0:
        raise BadRequestError("Invalid or corrupted image bytes in live frame upload.")

    img_h, img_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if img_w < 1 or img_h < 1:
        raise BadRequestError("Decoded live frame has invalid dimensions.")
    return frame_bgr, img_w, img_h


class LiveService:
    """Manages single-flight browser webcam inference with strict MAX_ACTIVE_MODELS=1 eviction."""

    def __init__(
        self,
        settings: Settings,
        model_manager: ModelManager,
        storage_service: StorageService,
        report_service: ReportService,
        mediapipe_service: MediaPipeService | None = None,
        threat_service: ThreatService | None = None,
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
        self._threat_service = threat_service or ThreatService(
            settings=settings,
            report_service=report_service,
            storage_service=storage_service,
        )
        self._live_lock = threading.Lock()
        self._active_mode: LiveMode | None = None

    def is_busy(self) -> bool:
        """Return True if a live frame inference is currently executing."""
        return self._live_lock.locked()

    def get_status(self) -> LiveStatusResponse:
        """Return active mode, active model, busy status, and supported live modes."""
        loaded = self._model_manager.loaded_models()
        active_model = loaded[0] if loaded else None
        active_mode = self._active_mode if active_model is not None else None
        return LiveStatusResponse(
            max_active_models=self._settings.max_active_models,
            active_mode=active_mode,
            active_model=active_model,
            loaded_models=loaded,
            busy=self.is_busy(),
            available_modes=list(_AVAILABLE_LIVE_MODES),
        )

    def _switch_model_if_needed(self, target_key: str) -> None:
        """Unload any loaded model from a different mode before loading `target_key`."""
        loaded = self._model_manager.loaded_models()
        if any(key != target_key for key in loaded):
            self._model_manager.unload_all()

    def process_live_frame(
        self,
        *,
        frame_bytes: bytes,
        mode: LiveMode = "objects",
        conf: float = 0.25,
        imgsz: int = 640,
        custom_classes: str = "",
        watchlist: str = "",
        min_hand_conf: float = 0.25,
        max_hands: int = 2,
    ) -> LiveFrameResponse:
        """Run single-flight inference on one uploaded webcam frame in memory."""
        if not frame_bytes:
            raise BadRequestError("Uploaded live frame is empty.")
        if len(frame_bytes) > MAX_LIVE_FRAME_BYTES:
            raise PayloadTooLargeError(
                "Live frame exceeds maximum allowed size of 2 MB.",
                details={"max_bytes": MAX_LIVE_FRAME_BYTES, "actual_bytes": len(frame_bytes)},
            )

        parsed_classes = parse_csv_tokens(custom_classes)
        if mode == "weapons" and not parsed_classes:
            raise BadRequestError(
                "custom_classes must contain at least one prompt word when mode is 'weapons'."
            )

        frame_bgr, img_w, img_h = _decode_frame_in_memory(frame_bytes)
        clamped_imgsz = _clamp_imgsz(imgsz)
        clamped_conf = max(0.05, min(0.95, float(conf)))
        clamped_hand_conf = max(0.10, min(0.95, float(min_hand_conf)))
        clamped_max_hands = max(1, min(4, int(max_hands)))

        parsed_watchlist = [tok.lower() for tok in parse_csv_tokens(watchlist)]
        watchlist_set = (
            frozenset(parsed_watchlist)
            if parsed_watchlist
            else frozenset(DEFAULT_DANGER_WATCHLIST)
        )

        # Single-flight non-blocking gate: never queue stale webcam frames in RAM.
        if not self._live_lock.acquire(blocking=False):
            return LiveFrameResponse(
                frame_width=img_w,
                frame_height=img_h,
                mode=mode,
                active_model=(self._model_manager.loaded_models() or [None])[0],
                inference_ms=0.0,
                dropped=True,
                reason="busy",
            )

        try:
            if mode == "fingers":
                target_key = _MODE_TO_MODEL_KEY["fingers"]
                self._mediapipe._resolve_model_path(self._settings.mediapipe_hand_model)
                self._switch_model_if_needed(target_key)
                self._active_mode = mode

                inference_lock = self._model_manager.get_inference_lock(target_key)
                with inference_lock:
                    landmarker = self._mediapipe.get_or_load_hand_landmarker(
                        num_hands=clamped_max_hands,
                        min_hand_detection_confidence=clamped_hand_conf,
                        min_hand_presence_confidence=clamped_hand_conf,
                        min_tracking_confidence=clamped_hand_conf,
                    )
                    raw_hands, inf_ms = self._mediapipe.extract_hands_from_frame(
                        landmarker, frame_bgr
                    )

                live_hands: list[LiveHandItem] = []
                for hand in raw_hands:
                    landmarks_px = landmarks_to_pixel_coords(
                        hand.landmarks, frame_w=img_w, frame_h=img_h
                    )
                    finger_states: dict[str, FingerBinaryState] = {}
                    for fname in _FINGER_ORDER:
                        is_open = evaluate_finger_open(landmarks_px, fname, was_open=False)
                        finger_states[fname] = "OPEN" if is_open else "FOLDED"

                    open_count = sum(1 for st in finger_states.values() if st == "OPEN")
                    folded_count = len(_FINGER_ORDER) - open_count

                    px_box = derive_hand_bbox_from_landmarks(hand.landmarks, img_w, img_h)
                    if px_box is None:
                        px_box = BoundingBox(x1=0.0, y1=0.0, x2=float(img_w), y2=float(img_h))

                    norm_box = [
                        round(px_box.x1 / float(img_w), 4),
                        round(px_box.y1 / float(img_h), 4),
                        round(px_box.x2 / float(img_w), 4),
                        round(px_box.y2 / float(img_h), 4),
                    ]
                    norm_lms = [
                        LivePoint2D(x=round(float(lm.x), 4), y=round(float(lm.y), 4))
                        for lm in hand.landmarks
                    ]
                    live_hands.append(
                        LiveHandItem(
                            hand_index=hand.hand_index,
                            handedness=hand.handedness,
                            handedness_score=hand.handedness_score,
                            bbox=norm_box,
                            bbox_px=[px_box.x1, px_box.y1, px_box.x2, px_box.y2],
                            landmarks=norm_lms,
                            finger_states=finger_states,
                            open_count=open_count,
                            folded_count=folded_count,
                        )
                    )

                return LiveFrameResponse(
                    frame_width=img_w,
                    frame_height=img_h,
                    mode=mode,
                    active_model=target_key,
                    inference_ms=inf_ms,
                    dropped=False,
                    hands=live_hands,
                )

            detector_model = "yolo26n" if mode == "objects" else "yoloe26s"
            target_key, _weights = detector_model_key_and_filename(
                self._settings, detector_model
            )
            resolve_detector_weights_path(self._settings, detector_model)
            self._switch_model_if_needed(target_key)
            self._active_mode = mode

            predict_kwargs: dict[str, Any] = {
                "source": frame_bgr,
                "conf": clamped_conf,
                "imgsz": clamped_imgsz,
                "device": self._settings.inference_device,
                "nms": None if mode == "weapons" else False,
                "verbose": False,
            }
            if mode == "weapons":
                predict_kwargs["agnostic_nms"] = True

            inference_lock = self._model_manager.get_inference_lock(target_key)
            with inference_lock:
                model, _key, _filename = load_detector_for_request(
                    self._settings,
                    self._model_manager,
                    detector_model,
                    parsed_classes if mode == "weapons" else None,
                )
                start = time.perf_counter()
                results = model.predict(**predict_kwargs)
                inf_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

            raw_dets = (
                extract_detections_from_result(results[0], source=detector_model)[0]
                if results
                else []
            )
            live_dets: list[LiveDetectionItem] = []
            danger_found = False
            for det in raw_dets:
                cls_lower = det.class_name.strip().lower()
                is_danger = cls_lower in watchlist_set and det.confidence >= clamped_conf
                if is_danger:
                    danger_found = True
                px_list = [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2]
                norm_list = [
                    round(max(0.0, min(1.0, det.bbox.x1 / float(img_w))), 4),
                    round(max(0.0, min(1.0, det.bbox.y1 / float(img_h))), 4),
                    round(max(0.0, min(1.0, det.bbox.x2 / float(img_w))), 4),
                    round(max(0.0, min(1.0, det.bbox.y2 / float(img_h))), 4),
                ]
                live_dets.append(
                    LiveDetectionItem(
                        class_name=det.class_name,
                        confidence=det.confidence,
                        bbox=px_list,
                        bbox_norm=norm_list,
                        is_potential_danger=is_danger,
                    )
                )

            return LiveFrameResponse(
                frame_width=img_w,
                frame_height=img_h,
                mode=mode,
                active_model=target_key,
                inference_ms=inf_ms,
                dropped=False,
                detections=live_dets,
                potential_danger_detected=danger_found,
                warning="POTENTIAL DANGER - VERIFY" if danger_found else None,
            )
        finally:
            self._live_lock.release()

    def stop(self) -> LiveStopResponse:
        """Wait for any in-flight live request to finish, then unload the active model cleanly."""
        with self._live_lock:
            unloaded = self._model_manager.unload_all()
            self._active_mode = None
            return LiveStopResponse(
                stopped=True,
                active_mode=None,
                unloaded_models=unloaded,
            )

    async def save_snapshot_alert(
        self,
        *,
        upload_file: UploadFile,
        mode: LiveMode,
        class_name: str,
        confidence: float,
        bbox: Sequence[float],
    ) -> LiveSnapshotAlertResponse:
        """Save a live webcam JPEG snapshot + image_detection report + pending alert cleanly."""
        clean_class = " ".join(str(class_name or "").strip().split())
        if not clean_class:
            raise BadRequestError("class_name is required for snapshot alerts.")
        if len(bbox) != 4:
            raise BadRequestError("bbox must contain exactly 4 coordinates [x1, y1, x2, y2].")

        # Force sanitized JPEG/PNG extension while preserving uploaded stream validation.
        if not upload_file.filename:
            upload_file.filename = f"live_{mode}_{uuid4().hex[:8]}.jpg"

        record = await self._storage.save_upload(upload_file)
        if record.media_type != "image":
            raise BadRequestError("Live snapshot alerts require an image upload (.jpg or .png).")

        img_w = record.metadata.width or 640
        img_h = record.metadata.height or 480
        raw_x1, raw_y1, raw_x2, raw_y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        x1 = round(max(0.0, min(float(img_w - 1), min(raw_x1, raw_x2))), 2)
        y1 = round(max(0.0, min(float(img_h - 1), min(raw_y1, raw_y2))), 2)
        x2 = round(max(x1 + 1.0, min(float(img_w), max(raw_x1, raw_x2))), 2)
        y2 = round(max(y1 + 1.0, min(float(img_h), max(raw_y1, raw_y2))), 2)
        clamped_conf = round(max(0.01, min(1.0, float(confidence))), 4)

        report_id = uuid4().hex
        created_at = datetime.now(UTC).isoformat()
        report_payload = {
            "report_id": report_id,
            "report_type": "image_detection",
            "source": "live_monitoring",
            "live_mode": mode,
            "media_id": record.media_id,
            "model_name": _MODE_TO_MODEL_KEY.get(mode, "yolo26n"),
            "device": self._settings.inference_device,
            "image_width": img_w,
            "image_height": img_h,
            "detection_count": 1,
            "class_counts": {clean_class: 1},
            "detections": [
                {
                    "class_id": 0,
                    "class_name": clean_class,
                    "confidence": clamped_conf,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                    "source": f"live_{mode}",
                }
            ],
            "created_at": created_at,
        }
        self._reports.save_report(report_id, report_payload)

        scan_res = self._threat_service.scan_report(
            report_id,
            ThreatScanRequest(
                watchlist_classes=[clean_class],
                min_confidence=max(0.01, round(clamped_conf * 0.95, 4)),
            ),
        )
        if not scan_res.alerts:
            raise BadRequestError("Unable to create threat alert from snapshot detection.")
        alert = scan_res.alerts[0]
        return LiveSnapshotAlertResponse(
            report_id=report_id,
            media_id=record.media_id,
            alert=alert,
            snapshot_url=f"/api/v1/threats/alerts/{alert.alert_id}/frame?mode=full",
            crop_url=f"/api/v1/threats/alerts/{alert.alert_id}/frame?mode=crop",
        )
