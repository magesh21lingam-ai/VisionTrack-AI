"""MediaPipe Tasks API service for face detection/privacy blur and hand/finger landmark analysis."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import ServiceUnavailableError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox, DetectionItem
from app.schemas.mediapipe_tasks import (
    FaceAnalyzeRequest,
    FaceAnalyzeResponse,
    FaceDetectionItem,
    FallbackHandBox,
    FingerState,
    FingerStatus,
    HandAnalyzeRequest,
    HandAnalyzeResponse,
    HandDetectionItem,
    LandmarkPoint,
)
from app.services.detector_loader import derive_hand_bbox_from_landmarks, run_yoloe_hand_fallback
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import draw_detections_overlay, load_uploaded_bgr_image

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

HAND_LANDMARK_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_FINGER_MCP",
    "INDEX_FINGER_PIP",
    "INDEX_FINGER_DIP",
    "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP",
    "MIDDLE_FINGER_PIP",
    "MIDDLE_FINGER_DIP",
    "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP",
    "RING_FINGER_PIP",
    "RING_FINGER_DIP",
    "RING_FINGER_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
)

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

_FACE_CAVEAT = (
    "Face detection locates face regions for privacy blur or review only. "
    "It does not perform face recognition or identity verification. Processing runs locally on device."
)

_HAND_CAVEAT = (
    "Handedness reflects the subject's own hand and flips on mirrored images. "
    "Per-finger extended/curled states use an approximate 2D geometric heuristic and are sensitive "
    "to camera angle, rotation, and occlusion. Processing runs locally on device."
)


def apply_face_blur(
    frame_bgr: np.ndarray,
    bbox: BoundingBox,
    *,
    blur_style: Literal["gaussian", "pixelate"] = "gaussian",
    blur_strength: int = 31,
) -> np.ndarray:
    """Blur a clamped face bounding box on a copy of `frame_bgr` using Gaussian or pixelation."""
    import cv2

    result = frame_bgr.copy()
    if frame_bgr.ndim < 2:
        return result

    frame_h, frame_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    ix1 = max(0, min(frame_w, int(math.floor(bbox.x1))))
    iy1 = max(0, min(frame_h, int(math.floor(bbox.y1))))
    ix2 = max(0, min(frame_w, int(math.ceil(bbox.x2))))
    iy2 = max(0, min(frame_h, int(math.ceil(bbox.y2))))

    roi_w = ix2 - ix1
    roi_h = iy2 - iy1
    if roi_w < 1 or roi_h < 1:
        return result

    roi = result[iy1:iy2, ix1:ix2]
    if blur_style == "gaussian":
        k = blur_strength if blur_strength % 2 == 1 else blur_strength + 1
        k = max(3, k)
        blurred_roi = cv2.GaussianBlur(roi, (k, k), 0)
    else:
        factor = max(2, blur_strength // 4)
        small_w = max(1, roi_w // factor)
        small_h = max(1, roi_h // factor)
        downsampled = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        blurred_roi = cv2.resize(downsampled, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)

    result[iy1:iy2, ix1:ix2] = blurred_roi
    return result


def classify_finger_states(landmarks_px: Sequence[tuple[float, float]]) -> list[FingerState]:
    """Classify each finger as extended, curled, or uncertain from 21 pixel-space landmarks."""
    if len(landmarks_px) < 21:
        raise ValueError("Expected 21 hand landmarks for finger state classification.")

    wrist = landmarks_px[0]
    pinky_mcp = landmarks_px[17]

    def _classify_ratio(tip_pt: tuple[float, float], ref_pt: tuple[float, float], anchor: tuple[float, float], *, curled_ratio: float) -> FingerStatus:
        tip_dist = math.hypot(tip_pt[0] - anchor[0], tip_pt[1] - anchor[1])
        ref_dist = math.hypot(ref_pt[0] - anchor[0], ref_pt[1] - anchor[1])
        if ref_dist <= 1e-6:
            return "uncertain"
        if tip_dist > 1.12 * ref_dist:
            return "extended"
        if tip_dist < curled_ratio * ref_dist:
            return "curled"
        return "uncertain"

    thumb_status = _classify_ratio(landmarks_px[4], landmarks_px[3], pinky_mcp, curled_ratio=0.98)
    index_status = _classify_ratio(landmarks_px[8], landmarks_px[6], wrist, curled_ratio=0.96)
    middle_status = _classify_ratio(landmarks_px[12], landmarks_px[10], wrist, curled_ratio=0.96)
    ring_status = _classify_ratio(landmarks_px[16], landmarks_px[14], wrist, curled_ratio=0.96)
    pinky_status = _classify_ratio(landmarks_px[20], landmarks_px[18], wrist, curled_ratio=0.96)

    return [
        FingerState(finger="thumb", status=thumb_status),
        FingerState(finger="index", status=index_status),
        FingerState(finger="middle", status=middle_status),
        FingerState(finger="ring", status=ring_status),
        FingerState(finger="pinky", status=pinky_status),
    ]


def draw_hand_skeleton(
    frame_bgr: np.ndarray,
    landmarks: Sequence[LandmarkPoint],
    handedness_label: str | None = None,
) -> np.ndarray:
    """Draw 21 hand landmarks and skeleton connections on a copy of `frame_bgr`."""
    import cv2

    annotated = frame_bgr.copy()
    if len(landmarks) < 21:
        return annotated

    pts = [(lm.px_x, lm.px_y) for lm in landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(annotated, pts[start_idx], pts[end_idx], (0, 210, 255), 2, cv2.LINE_AA)

    for idx, (px_x, px_y) in enumerate(pts):
        color = (40, 220, 80) if idx in {4, 8, 12, 16, 20} else (255, 180, 40)
        cv2.circle(annotated, (px_x, px_y), 4, color, -1, cv2.LINE_AA)

    if handedness_label:
        label_x = max(8, min(pt[0] for pt in pts))
        label_y = max(20, min(pt[1] for pt in pts) - 8)
        cv2.putText(
            annotated,
            handedness_label,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 230, 120),
            2,
            cv2.LINE_AA,
        )

    return annotated


class MediaPipeService:
    """Lazy MediaPipe Tasks API face detection and hand landmark service."""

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

    def _resolve_model_path(self, filename: str) -> Path:
        model_path = (self._settings.models_dir / filename).resolve()
        if not model_path.is_file():
            raise ServiceUnavailableError(
                f"Required MediaPipe model '{filename}' is missing.",
                details={"model_name": filename},
            )
        return model_path

    @staticmethod
    def _to_mp_image(frame_bgr: np.ndarray) -> Any:
        import cv2
        import mediapipe as mp
        import numpy as np

        rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    @staticmethod
    def _close_task_instance(instance: Any) -> None:
        if hasattr(instance, "close"):
            instance.close()

    def _save_output_image(self, image_bgr: np.ndarray, *, filename: str, report_id: str) -> str:
        import cv2

        self._settings.ensure_directories()
        output_path = (self._settings.outputs_dir / filename).resolve()
        temp_path = (self._settings.temp_dir / f"{report_id}_{filename}").resolve()
        try:
            if not cv2.imwrite(str(temp_path), image_bgr):
                raise VisionTrackError("Failed to encode MediaPipe annotated image output.")
            os.replace(temp_path, output_path)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
        return f"/api/v1/files/outputs/{filename}"

    def analyze_faces(self, request: FaceAnalyzeRequest) -> FaceAnalyzeResponse:
        """Detect faces using MediaPipe FaceDetector with optional privacy blur."""
        import cv2

        self._settings.ensure_directories()
        image_bgr, img_w, img_h = load_uploaded_bgr_image(self._storage, request.media_id)
        model_path = self._resolve_model_path(self._settings.mediapipe_face_model)

        def _load_face_detector() -> Any:
            if not model_path.is_file():
                raise ServiceUnavailableError(
                    f"Required MediaPipe model '{self._settings.mediapipe_face_model}' is missing."
                )
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            options = vision.FaceDetectorOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                min_detection_confidence=request.min_detection_confidence,
                min_suppression_threshold=request.min_suppression_threshold,
            )
            return vision.FaceDetector.create_from_options(options)

        model_key = "mediapipe_face"
        config_key = (request.min_detection_confidence, request.min_suppression_threshold)
        inference_lock = self._model_manager.get_inference_lock(model_key)

        with inference_lock:
            detector = self._model_manager.get_or_load(
                model_key,
                loader=_load_face_detector,
                unloader=self._close_task_instance,
                config_key=config_key,
            )
            mp_image = self._to_mp_image(image_bgr)
            start = time.perf_counter()
            detection_result = detector.detect(mp_image)
            inference_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

        faces: list[FaceDetectionItem] = []
        for det in getattr(detection_result, "detections", None) or ():
            raw_box = det.bounding_box
            x1 = float(max(0, raw_box.origin_x))
            y1 = float(max(0, raw_box.origin_y))
            x2 = float(min(img_w, raw_box.origin_x + raw_box.width))
            y2 = float(min(img_h, raw_box.origin_y + raw_box.height))
            if x2 <= x1 or y2 <= y1:
                continue

            categories = getattr(det, "categories", None) or ()
            score = (
                round(float(categories[0].score), 4)
                if categories and getattr(categories[0], "score", None) is not None
                else None
            )
            faces.append(
                FaceDetectionItem(
                    score=score,
                    bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )

        report_id = uuid4().hex
        annotated_url: str | None = None
        if request.save_annotated:
            canvas = image_bgr.copy()
            for face in faces:
                if request.blur_faces:
                    canvas = apply_face_blur(
                        canvas,
                        face.bbox,
                        blur_style=request.blur_style,
                        blur_strength=request.blur_strength,
                    )
                else:
                    fx1, fy1 = int(round(face.bbox.x1)), int(round(face.bbox.y1))
                    fx2, fy2 = int(round(face.bbox.x2)), int(round(face.bbox.y2))
                    cv2.rectangle(canvas, (fx1, fy1), (fx2, fy2), (40, 220, 80), 2)
                    label = f"face {face.score:.2f}" if face.score is not None else "face"
                    cv2.putText(
                        canvas,
                        label,
                        (fx1, max(16, fy1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (40, 220, 80),
                        1,
                        cv2.LINE_AA,
                    )

            output_filename = f"{request.media_id}_{report_id}_faces.jpg"
            annotated_url = self._save_output_image(
                canvas, filename=output_filename, report_id=report_id
            )

        created_at = datetime.now(UTC).isoformat()
        response = FaceAnalyzeResponse(
            report_id=report_id,
            media_id=request.media_id,
            image_width=img_w,
            image_height=img_h,
            face_count=len(faces),
            faces=faces,
            blurred=request.blur_faces,
            blur_style=request.blur_style if request.blur_faces else None,
            inference_ms=inference_ms,
            annotated_url=annotated_url,
            caveat=_FACE_CAVEAT,
            created_at=created_at,
        )

        self._reports.save_report(
            report_id,
            {
                "report_type": "face_detection",
                "min_detection_confidence": request.min_detection_confidence,
                "min_suppression_threshold": request.min_suppression_threshold,
                "blur_strength": request.blur_strength if request.blur_faces else None,
                **response.model_dump(),
            },
        )
        logger.info(
            "Completed MediaPipe face analysis",
            extra={
                "report_id": report_id,
                "media_id": request.media_id,
                "face_count": len(faces),
                "blurred": request.blur_faces,
            },
        )
        return response

    def analyze_hands(self, request: HandAnalyzeRequest) -> HandAnalyzeResponse:
        """Detect hand landmarks and per-finger states using MediaPipe HandLandmarker."""
        self._settings.ensure_directories()
        image_bgr, img_w, img_h = load_uploaded_bgr_image(self._storage, request.media_id)
        model_path = self._resolve_model_path(self._settings.mediapipe_hand_model)

        def _load_hand_landmarker() -> Any:
            if not model_path.is_file():
                raise ServiceUnavailableError(
                    f"Required MediaPipe model '{self._settings.mediapipe_hand_model}' is missing."
                )
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision

            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.IMAGE,
                num_hands=request.num_hands,
                min_hand_detection_confidence=request.min_hand_detection_confidence,
                min_hand_presence_confidence=request.min_hand_presence_confidence,
                min_tracking_confidence=request.min_tracking_confidence,
            )
            return vision.HandLandmarker.create_from_options(options)

        model_key = "mediapipe_hand"
        config_key = (
            request.num_hands,
            request.min_hand_detection_confidence,
            request.min_hand_presence_confidence,
            request.min_tracking_confidence,
        )
        inference_lock = self._model_manager.get_inference_lock(model_key)

        with inference_lock:
            landmarker = self._model_manager.get_or_load(
                model_key,
                loader=_load_hand_landmarker,
                unloader=self._close_task_instance,
                config_key=config_key,
            )
            mp_image = self._to_mp_image(image_bgr)
            start = time.perf_counter()
            result = landmarker.detect(mp_image)
            inference_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

        raw_hands = getattr(result, "hand_landmarks", None) or ()
        raw_handedness = getattr(result, "handedness", None) or ()

        hands: list[HandDetectionItem] = []
        canvas = image_bgr.copy() if request.save_annotated else None

        for idx, hand_lms in enumerate(raw_hands):
            landmarks: list[LandmarkPoint] = []
            landmarks_px: list[tuple[float, float]] = []

            for lm_idx, lm in enumerate(hand_lms):
                px_x_f = float(lm.x) * img_w
                px_y_f = float(lm.y) * img_h
                landmarks_px.append((px_x_f, px_y_f))
                name = HAND_LANDMARK_NAMES[lm_idx] if lm_idx < len(HAND_LANDMARK_NAMES) else f"LANDMARK_{lm_idx}"
                landmarks.append(
                    LandmarkPoint(
                        index=lm_idx,
                        name=name,
                        x=round(float(lm.x), 6),
                        y=round(float(lm.y), 6),
                        z=round(float(lm.z), 6),
                        px_x=int(round(px_x_f)),
                        px_y=int(round(px_y_f)),
                    )
                )

            handedness_label: str | None = None
            handedness_score: float | None = None
            if idx < len(raw_handedness) and raw_handedness[idx]:
                cat = raw_handedness[idx][0]
                handedness_label = getattr(cat, "category_name", None)
                raw_score = getattr(cat, "score", None)
                if raw_score is not None:
                    handedness_score = round(float(raw_score), 4)

            fingers = classify_finger_states(landmarks_px) if len(landmarks_px) >= 21 else []
            extended_count = sum(1 for item in fingers if item.status == "extended")

            hands.append(
                HandDetectionItem(
                    hand_index=idx,
                    handedness=handedness_label,
                    handedness_score=handedness_score,
                    landmarks=landmarks,
                    fingers=fingers,
                    extended_count=extended_count,
                )
            )

            if canvas is not None:
                overlay_label = (
                    f"{handedness_label} ({extended_count}/5)"
                    if handedness_label
                    else f"Hand #{idx + 1} ({extended_count}/5)"
                )
                canvas = draw_hand_skeleton(canvas, landmarks, handedness_label=overlay_label)

        fallback_hand_boxes: list[FallbackHandBox] = []
        yoloe_fallback_used = False
        warnings: list[str] = []
        total_ms = inference_ms
        if request.include_yoloe_hand_fallback:
            record = self._storage.get_record(request.media_id)
            input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
            mp_hand_boxes = [
                box
                for box in (
                    derive_hand_bbox_from_landmarks(hand.landmarks, img_w, img_h)
                    for hand in hands
                )
                if box is not None
            ]
            try:
                kept_fallback_dets, fallback_ms = run_yoloe_hand_fallback(
                    settings=self._settings,
                    model_manager=self._model_manager,
                    input_path=input_path,
                    existing_hand_boxes=mp_hand_boxes,
                    conf=request.fallback_conf,
                    imgsz=960,
                    iou_threshold=0.50,
                    use_nms=True,
                    dedup_iou=0.40,
                )
                total_ms = max(round(inference_ms + fallback_ms, 3), 0.001)
                yoloe_fallback_used = True
                for det in kept_fallback_dets:
                    fallback_hand_boxes.append(
                        FallbackHandBox(
                            class_name="hand",
                            confidence=det.confidence,
                            bbox=det.bbox,
                            source="yoloe26s_hand",
                        )
                    )
                if canvas is not None and kept_fallback_dets:
                    draw_items = [
                        DetectionItem(
                            class_id=det.class_id,
                            class_name="hand",
                            confidence=det.confidence,
                            bbox=det.bbox,
                            source="yoloe26s_hand",
                            tier="low_conf",
                        )
                        for det in kept_fallback_dets
                    ]
                    canvas = draw_detections_overlay(
                        canvas,
                        [],
                        low_conf_detections=draw_items,
                        include_low_conf=True,
                    )
            except Exception as exc:
                logger.warning("HandLandmarker YOLOE-26s hand fallback skipped: %s", exc)
                warnings.append(f"YOLOE-26s hand box fallback unavailable ({exc}).")

        report_id = uuid4().hex
        annotated_url: str | None = None
        if canvas is not None:
            output_filename = f"{request.media_id}_{report_id}_hands.jpg"
            annotated_url = self._save_output_image(
                canvas, filename=output_filename, report_id=report_id
            )

        created_at = datetime.now(UTC).isoformat()
        response = HandAnalyzeResponse(
            report_id=report_id,
            media_id=request.media_id,
            image_width=img_w,
            image_height=img_h,
            hand_count=len(hands),
            hands=hands,
            fallback_hand_count=len(fallback_hand_boxes),
            fallback_hand_boxes=fallback_hand_boxes,
            yoloe_fallback_used=yoloe_fallback_used,
            warnings=warnings,
            inference_ms=total_ms,
            annotated_url=annotated_url,
            caveat=_HAND_CAVEAT,
            created_at=created_at,
        )

        self._reports.save_report(
            report_id,
            {
                "report_type": "hand_landmarks",
                "num_hands": request.num_hands,
                "include_yoloe_hand_fallback": request.include_yoloe_hand_fallback,
                **response.model_dump(),
            },
        )
        logger.info(
            "Completed MediaPipe hand landmark analysis",
            extra={
                "report_id": report_id,
                "media_id": request.media_id,
                "hand_count": len(hands),
                "fallback_hand_count": len(fallback_hand_boxes),
            },
        )
        return response
