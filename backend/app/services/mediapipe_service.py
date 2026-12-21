"""MediaPipe Tasks API service for face detection/privacy blur and hand/finger landmark analysis."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ServiceUnavailableError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox, DetectionItem
from app.schemas.mediapipe_tasks import (
    FaceAnalyzeRequest,
    FaceAnalyzeResponse,
    FaceDetectionItem,
    FallbackHandBox,
    FingerName,
    FingerState,
    FingerStatus,
    HandAnalyzeRequest,
    HandAnalyzeResponse,
    HandDetectionItem,
    LandmarkPoint,
)
from app.schemas.video import (
    FingerTrackStats,
    SelectedHand,
    VideoFingerSummary,
    VideoPeopleSummary,
)
from app.services.detector_loader import derive_hand_bbox_from_landmarks, run_yoloe_hand_fallback
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import (
    FINGER_COLORS_BGR,
    compute_finger_bbox,
    draw_detections_overlay,
    evaluate_finger_open,
    extract_finger_joint_points,
    get_class_color_bgr,
    hex_to_bgr,
    landmarks_to_pixel_coords,
    load_uploaded_bgr_image,
)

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

    def get_or_load_face_detector(
        self,
        *,
        min_detection_confidence: float,
        min_suppression_threshold: float = 0.3,
    ) -> Any:
        """Lazily load and cache MediaPipe FaceDetector under MAX_ACTIVE_MODELS=1."""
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
                min_detection_confidence=min_detection_confidence,
                min_suppression_threshold=min_suppression_threshold,
            )
            return vision.FaceDetector.create_from_options(options)

        config_key = (min_detection_confidence, min_suppression_threshold)
        return self._model_manager.get_or_load(
            "mediapipe_face",
            loader=_load_face_detector,
            unloader=self._close_task_instance,
            config_key=config_key,
        )

    def extract_faces_from_frame(
        self,
        detector: Any,
        frame_bgr: np.ndarray,
    ) -> tuple[list[FaceDetectionItem], float]:
        """Run FaceDetector on a single BGR frame and parse bounded face detections."""
        img_h, img_w = frame_bgr.shape[:2]
        mp_image = self._to_mp_image(frame_bgr)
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
        return faces, inference_ms

    def analyze_faces(self, request: FaceAnalyzeRequest) -> FaceAnalyzeResponse:
        """Detect faces using MediaPipe FaceDetector with optional privacy blur."""
        import cv2

        self._settings.ensure_directories()
        image_bgr, img_w, img_h = load_uploaded_bgr_image(self._storage, request.media_id)
        inference_lock = self._model_manager.get_inference_lock("mediapipe_face")

        with inference_lock:
            detector = self.get_or_load_face_detector(
                min_detection_confidence=request.min_detection_confidence,
                min_suppression_threshold=request.min_suppression_threshold,
            )
            faces, inference_ms = self.extract_faces_from_frame(detector, image_bgr)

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

    def get_or_load_hand_landmarker(
        self,
        *,
        num_hands: int,
        min_hand_detection_confidence: float,
        min_hand_presence_confidence: float,
        min_tracking_confidence: float,
    ) -> Any:
        """Lazily load and cache MediaPipe HandLandmarker under MAX_ACTIVE_MODELS=1."""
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
                num_hands=num_hands,
                min_hand_detection_confidence=min_hand_detection_confidence,
                min_hand_presence_confidence=min_hand_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return vision.HandLandmarker.create_from_options(options)

        config_key = (
            num_hands,
            min_hand_detection_confidence,
            min_hand_presence_confidence,
            min_tracking_confidence,
        )
        return self._model_manager.get_or_load(
            "mediapipe_hand",
            loader=_load_hand_landmarker,
            unloader=self._close_task_instance,
            config_key=config_key,
        )

    def extract_hands_from_frame(
        self,
        landmarker: Any,
        frame_bgr: np.ndarray,
    ) -> tuple[list[HandDetectionItem], float]:
        """Run HandLandmarker on a single BGR frame and parse 21-point landmarks + finger states."""
        img_h, img_w = frame_bgr.shape[:2]
        mp_image = self._to_mp_image(frame_bgr)
        start = time.perf_counter()
        result = landmarker.detect(mp_image)
        inference_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

        raw_hands = getattr(result, "hand_landmarks", None) or ()
        raw_handedness = getattr(result, "handedness", None) or ()

        hands: list[HandDetectionItem] = []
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
        return hands, inference_ms

    def analyze_hands(self, request: HandAnalyzeRequest) -> HandAnalyzeResponse:
        """Detect hand landmarks and per-finger states using MediaPipe HandLandmarker."""
        self._settings.ensure_directories()
        image_bgr, img_w, img_h = load_uploaded_bgr_image(self._storage, request.media_id)
        inference_lock = self._model_manager.get_inference_lock("mediapipe_hand")

        with inference_lock:
            landmarker = self.get_or_load_hand_landmarker(
                num_hands=request.num_hands,
                min_hand_detection_confidence=request.min_hand_detection_confidence,
                min_hand_presence_confidence=request.min_hand_presence_confidence,
                min_tracking_confidence=request.min_tracking_confidence,
            )
            hands, inference_ms = self.extract_hands_from_frame(landmarker, image_bgr)

        canvas = image_bgr.copy() if request.save_annotated else None
        for idx, hand in enumerate(hands):
            if canvas is not None:
                overlay_label = (
                    f"{hand.handedness} ({hand.extended_count}/5)"
                    if hand.handedness
                    else f"Hand #{idx + 1} ({hand.extended_count}/5)"
                )
                canvas = draw_hand_skeleton(canvas, hand.landmarks, handedness_label=overlay_label)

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


def draw_hand_skeletons_on_frame(
    frame_bgr: np.ndarray,
    hands: Sequence[HandDetectionItem],
    *,
    dimmed: bool = False,
) -> np.ndarray:
    """Draw 21-point MediaPipe hand skeletons (optionally faint when highlighting one finger)."""
    import cv2

    if not hands:
        return frame_bgr
    if not dimmed:
        canvas = frame_bgr.copy()
        for hand in hands:
            canvas = draw_hand_skeleton(canvas, hand.landmarks, handedness_label=None)
        return canvas

    canvas = frame_bgr.copy()
    img_h, img_w = int(canvas.shape[0]), int(canvas.shape[1])
    for hand in hands:
        if len(hand.landmarks) < 21:
            continue
        pts = [
            (
                max(0, min(img_w - 1, int(round(float(lm.x) * img_w)))),
                max(0, min(img_h - 1, int(round(float(lm.y) * img_h)))),
            )
            for lm in hand.landmarks
        ]
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(canvas, pts[start_idx], pts[end_idx], (120, 130, 140), 1, cv2.LINE_AA)
        for px_x, px_y in pts:
            cv2.circle(canvas, (px_x, px_y), 2, (150, 160, 170), -1, cv2.LINE_AA)
    return canvas


def select_hand_for_finger(
    hands: Sequence[HandDetectionItem],
    *,
    selected_hand: SelectedHand = "any",
    preferred_handedness: str | None = None,
) -> HandDetectionItem | None:
    """Pick the best matching hand (filtering by Left/Right or keeping side consistency)."""
    candidates = [hand for hand in hands if len(hand.landmarks) >= 21]
    if not candidates:
        return None

    if selected_hand in {"left", "right"}:
        candidates = [
            hand
            for hand in candidates
            if (hand.handedness or "").strip().lower() == selected_hand
        ]
        if not candidates:
            return None
    elif preferred_handedness is not None:
        side_matches = [
            hand
            for hand in candidates
            if (hand.handedness or "").strip().lower() == preferred_handedness
            and (hand.handedness_score is None or hand.handedness_score >= 0.35)
        ]
        if side_matches:
            candidates = side_matches

    return max(
        candidates,
        key=lambda hand: float(hand.handedness_score) if hand.handedness_score is not None else 0.0,
    )


class _FingerChannel:
    """Independent per-finger state and sliding fingertip trail."""

    def __init__(self, finger_name: FingerName, *, trail_maxlen: int, max_missing_steps: int) -> None:
        self.finger_name: FingerName = finger_name
        self.max_missing_steps = max_missing_steps
        self.trail: deque[tuple[int, int]] = deque(maxlen=max(2, trail_maxlen))
        self.frames_present: int = 0
        self.open_frames: int = 0
        self.folded_skipped_frames: int = 0
        self.is_open: bool = False
        self.max_confidence: float | None = None
        self.trail_points_recorded: int = 0
        self.missing_streak: int = 0
        self.last_handedness: str | None = None
        self.last_tip: tuple[int, int] | None = None
        self.last_confidence: float | None = None
        self.last_joint_points: list[tuple[int, int]] = []
        self.last_bbox: BoundingBox | None = None
        self.last_label: str = finger_name
        self.last_folded_bbox: BoundingBox | None = None
        self.last_folded_label: str | None = None

    def mark_missing(self) -> None:
        self.missing_streak += 1
        self.last_joint_points = []
        self.last_bbox = None
        self.last_confidence = None
        self.last_folded_bbox = None
        self.last_folded_label = None
        if self.missing_streak > self.max_missing_steps:
            self.trail.clear()
            self.is_open = False
            self.last_tip = None
            self.last_handedness = None

    def mark_folded(
        self,
        cur_handedness: str | None,
        *,
        folded_bbox: BoundingBox | None = None,
        folded_label: str | None = None,
    ) -> None:
        self.missing_streak = 0
        self.folded_skipped_frames += 1
        self.is_open = False
        self.last_joint_points = []
        self.last_bbox = None
        self.last_confidence = None
        self.last_tip = None
        self.last_handedness = cur_handedness
        self.last_folded_bbox = folded_bbox
        self.last_folded_label = folded_label
        self.trail.clear()


class MultiFingerVideoTracker:
    """Tracks 1–5 selected fingers independently with distinct colors and fingertip trails."""

    def __init__(
        self,
        *,
        selected_fingers: Sequence[FingerName],
        selected_hand: SelectedHand = "any",
        draw_finger_trail: bool = True,
        only_open_fingers: bool = False,
        show_folded_labels: bool = False,
        trail_maxlen: int = 30,
        max_missing_steps: int = 3,
    ) -> None:
        self.selected_fingers: list[FingerName] = list(selected_fingers)
        self.selected_hand: SelectedHand = selected_hand
        self.draw_finger_trail = draw_finger_trail
        self.only_open_fingers = only_open_fingers
        self.show_folded_labels = show_folded_labels
        self.max_missing_steps = max_missing_steps
        self._preferred_handedness: str | None = None
        self._hand_missing_streak: int = 0
        self.channels: dict[FingerName, _FingerChannel] = {
            finger: _FingerChannel(
                finger,
                trail_maxlen=trail_maxlen,
                max_missing_steps=max_missing_steps,
            )
            for finger in self.selected_fingers
        }

    def update_analyzed_frame(
        self,
        hands: Sequence[HandDetectionItem],
        *,
        frame_w: int,
        frame_h: int,
    ) -> None:
        """Advance each selected finger on an analyzed frame; reset gaps > max_missing_steps or folds."""
        matched = select_hand_for_finger(
            hands,
            selected_hand=self.selected_hand,
            preferred_handedness=self._preferred_handedness,
        )
        if matched is None:
            self._hand_missing_streak += 1
            if self._hand_missing_streak > self.max_missing_steps:
                self._preferred_handedness = None
            for channel in self.channels.values():
                channel.mark_missing()
            return

        self._hand_missing_streak = 0
        cur_handedness = matched.handedness.strip().lower() if matched.handedness else None
        if cur_handedness is not None:
            self._preferred_handedness = cur_handedness

        evaluate_open_state = self.only_open_fingers or self.show_folded_labels
        landmarks_px = (
            landmarks_to_pixel_coords(matched.landmarks, frame_w=frame_w, frame_h=frame_h)
            if evaluate_open_state
            else []
        )
        frame_diag = max(1.0, math.hypot(frame_w, frame_h))
        for finger, channel in self.channels.items():
            side_reset = (
                channel.last_handedness is not None
                and cur_handedness is not None
                and cur_handedness != channel.last_handedness
            )
            if side_reset:
                channel.trail.clear()
                channel.is_open = False

            base_label = (
                f"{matched.handedness} {finger}"
                if (self.selected_hand != "any" and matched.handedness)
                else finger
            )

            if evaluate_open_state:
                open_now = evaluate_finger_open(landmarks_px, finger, was_open=channel.is_open)
                channel.is_open = open_now
                if not open_now:
                    folded_bbox: BoundingBox | None = None
                    folded_label: str | None = None
                    if self.show_folded_labels:
                        f_pts = extract_finger_joint_points(
                            matched.landmarks, finger, frame_w=frame_w, frame_h=frame_h
                        )
                        if len(f_pts) >= 4:
                            folded_bbox = compute_finger_bbox(f_pts, frame_w=frame_w, frame_h=frame_h)
                        folded_label = f"{base_label} · FOLDED"
                    channel.mark_folded(
                        cur_handedness,
                        folded_bbox=folded_bbox,
                        folded_label=folded_label,
                    )
                    continue

            pts = extract_finger_joint_points(
                matched.landmarks,
                finger,
                frame_w=frame_w,
                frame_h=frame_h,
            )
            if len(pts) < 4:
                channel.mark_missing()
                continue

            bbox = compute_finger_bbox(pts, frame_w=frame_w, frame_h=frame_h)
            if bbox is None:
                channel.mark_missing()
                continue

            tip = pts[-1]
            gap_reset = channel.missing_streak > channel.max_missing_steps
            jump_reset = (
                channel.last_tip is not None
                and math.hypot(tip[0] - channel.last_tip[0], tip[1] - channel.last_tip[1])
                > 0.40 * frame_diag
            )
            if gap_reset or jump_reset:
                channel.trail.clear()

            channel.missing_streak = 0
            channel.frames_present += 1
            if evaluate_open_state:
                channel.open_frames += 1

            if matched.handedness_score is not None:
                score_val = round(float(matched.handedness_score), 4)
                channel.last_confidence = score_val
                channel.max_confidence = (
                    score_val
                    if channel.max_confidence is None
                    else max(channel.max_confidence, score_val)
                )
            else:
                channel.last_confidence = None

            if self.draw_finger_trail:
                channel.trail.append(tip)
                channel.trail_points_recorded += 1

            channel.last_handedness = cur_handedness
            channel.last_tip = tip
            channel.last_joint_points = pts
            channel.last_bbox = bbox
            channel.last_folded_bbox = None
            channel.last_folded_label = None
            channel.last_label = (
                f"{base_label} · OPEN" if self.show_folded_labels else base_label
            )

    def overlay_items(self) -> list[Any]:
        """Return box+pill overlay items for open selected fingers (and muted pills for folded when enabled)."""
        items: list[Any] = []
        for finger, channel in self.channels.items():
            if channel.last_bbox is not None:
                items.append(
                    SimpleNamespace(
                        class_name=finger,
                        confidence=channel.last_confidence,
                        bbox=channel.last_bbox,
                        display_label=channel.last_label,
                    )
                )
            elif self.show_folded_labels and channel.last_folded_bbox is not None:
                items.append(
                    SimpleNamespace(
                        class_name=finger,
                        confidence=None,
                        bbox=channel.last_folded_bbox,
                        display_label=channel.last_folded_label or f"{finger} · FOLDED",
                        is_muted_overlay=True,
                    )
                )
        return items

    def to_summary(self) -> VideoFingerSummary:
        """Build final report summary keyed by each selected finger."""
        return VideoFingerSummary(
            hand_filter=self.selected_hand,
            only_open_fingers=self.only_open_fingers,
            show_folded_labels=self.show_folded_labels,
            fingers={
                finger: FingerTrackStats(
                    frames_present=channel.frames_present,
                    open_frames=channel.open_frames,
                    folded_skipped_frames=channel.folded_skipped_frames,
                    max_confidence=channel.max_confidence,
                    trail_points=(channel.trail_points_recorded if self.draw_finger_trail else 0),
                )
                for finger, channel in self.channels.items()
            },
        )


def draw_multi_finger_overlay(
    frame_bgr: np.ndarray,
    tracker: MultiFingerVideoTracker,
    *,
    class_colors: dict[str, str] | None = None,
) -> np.ndarray:
    """Draw distinct colored bone segments, fingertip dots, and sliding trails for tracked fingers."""
    import cv2
    import numpy as np

    any_active = any(
        (tracker.draw_finger_trail and len(ch.trail) >= 2) or len(ch.last_joint_points) >= 4
        for ch in tracker.channels.values()
    )
    if not any_active:
        return frame_bgr.copy()

    annotated = frame_bgr.copy()
    img_h, img_w = int(annotated.shape[0]), int(annotated.shape[1])
    long_side = max(1, img_h, img_w)
    bone_thickness = max(3, min(6, round(long_side / 260)))
    trail_thickness = max(2, min(4, round(long_side / 360)))
    joint_radius = max(3, min(6, round(long_side / 260)))
    tip_radius = max(5, min(9, round(long_side / 160)))

    for finger, channel in tracker.channels.items():
        has_trail = tracker.draw_finger_trail and len(channel.trail) >= 2
        has_joints = len(channel.last_joint_points) >= 4
        if not has_trail and not has_joints:
            continue

        hex_val = (class_colors or {}).get(finger.lower())
        color_bgr = (
            hex_to_bgr(hex_val)
            if hex_val
            else FINGER_COLORS_BGR.get(finger, get_class_color_bgr(finger))
        )

        if has_trail:
            poly = np.array(list(channel.trail), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                annotated,
                [poly],
                isClosed=False,
                color=color_bgr,
                thickness=trail_thickness,
                lineType=cv2.LINE_AA,
            )

        if has_joints:
            pts = channel.last_joint_points
            for i in range(3):
                cv2.line(annotated, pts[i], pts[i + 1], color_bgr, bone_thickness, cv2.LINE_AA)
            for pt in pts[:-1]:
                cv2.circle(annotated, pt, joint_radius, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(annotated, pt, joint_radius, color_bgr, 1, cv2.LINE_AA)
            tip = pts[-1]
            cv2.circle(annotated, tip, tip_radius + 1, (16, 20, 26), -1, cv2.LINE_AA)
            cv2.circle(annotated, tip, tip_radius, color_bgr, -1, cv2.LINE_AA)

    return annotated


def build_people_overlay_items(
    faces: Sequence[FaceDetectionItem],
    hands: Sequence[HandDetectionItem],
    *,
    frame_w: int,
    frame_h: int,
) -> list[Any]:
    """Convert MediaPipe face and hand results into overlay items for draw_detections_overlay."""
    items: list[Any] = []
    for face in faces:
        items.append(
            SimpleNamespace(
                class_name="face",
                confidence=face.score,
                bbox=face.bbox,
            )
        )
    for hand in hands:
        bbox = derive_hand_bbox_from_landmarks(hand.landmarks, frame_w, frame_h)
        if bbox is None:
            continue
        if hand.handedness == "Left":
            label = "hand (L)"
        elif hand.handedness == "Right":
            label = "hand (R)"
        else:
            label = "hand"
        items.append(
            SimpleNamespace(
                class_name="hand",
                confidence=None,
                bbox=bbox,
                display_label=label,
            )
        )
    return items


def run_video_face_pass(
    *,
    mediapipe_service: MediaPipeService,
    model_manager: ModelManager,
    input_path: Path,
    sampled_frame_indices: set[int],
    target_size: tuple[int, int],
    max_frames: int | None,
    face_conf_threshold: float,
    cancel_event: threading.Event,
    progress_callback: Callable[..., None] | None = None,
    progress_range: tuple[float, float] = (50.0, 75.0),
    total_frames_target: int | None = None,
) -> tuple[dict[int, list[FaceDetectionItem]], int, int, float | None, float, bool]:
    """Sequential video pass running MediaPipe FaceDetector once on sampled frames."""
    import cv2

    if not sampled_frame_indices:
        return {}, 0, 0, None, 0.0, False

    pass_start = time.perf_counter()
    faces_by_frame: dict[int, list[FaceDetectionItem]] = {}
    peak_per_frame = 0
    frames_present = 0
    max_confidence: float | None = None
    cancelled = False
    max_sampled_idx = max(sampled_frame_indices)
    cap: Any = None

    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise BadRequestError("Unable to re-open video stream for MediaPipe face pass.")

        inference_lock = model_manager.get_inference_lock("mediapipe_face")
        with inference_lock:
            detector = mediapipe_service.get_or_load_face_detector(
                min_detection_confidence=face_conf_threshold,
                min_suppression_threshold=0.3,
            )
            frame_index = 0
            frames_read = 0
            while True:
                if cancel_event.is_set():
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

                    faces, _inf_ms = mediapipe_service.extract_faces_from_frame(
                        detector, working_frame
                    )
                    faces_by_frame[frame_index] = faces
                    if faces:
                        frames_present += 1
                        peak_per_frame = max(peak_per_frame, len(faces))
                        for face in faces:
                            if face.score is not None:
                                max_confidence = (
                                    face.score
                                    if max_confidence is None
                                    else max(max_confidence, face.score)
                                )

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
    return faces_by_frame, peak_per_frame, frames_present, max_confidence, pass_ms, cancelled


def run_video_hand_pass(
    *,
    mediapipe_service: MediaPipeService,
    model_manager: ModelManager,
    input_path: Path,
    sampled_frame_indices: set[int],
    target_size: tuple[int, int],
    max_frames: int | None,
    hand_conf_threshold: float,
    max_hands: int,
    cancel_event: threading.Event,
    progress_callback: Callable[..., None] | None = None,
    progress_range: tuple[float, float] = (50.0, 75.0),
    total_frames_target: int | None = None,
) -> tuple[dict[int, list[HandDetectionItem]], int, int, int, float, bool]:
    """Sequential video pass running MediaPipe HandLandmarker once on sampled frames."""
    import cv2

    if not sampled_frame_indices:
        return {}, 0, 0, 0, 0.0, False

    pass_start = time.perf_counter()
    hands_by_frame: dict[int, list[HandDetectionItem]] = {}
    peak_per_frame = 0
    frames_present = 0
    zero_frames = 0
    cancelled = False
    max_sampled_idx = max(sampled_frame_indices)
    cap: Any = None

    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise BadRequestError("Unable to re-open video stream for MediaPipe hand pass.")

        inference_lock = model_manager.get_inference_lock("mediapipe_hand")
        with inference_lock:
            landmarker = mediapipe_service.get_or_load_hand_landmarker(
                num_hands=max_hands,
                min_hand_detection_confidence=hand_conf_threshold,
                min_hand_presence_confidence=hand_conf_threshold,
                min_tracking_confidence=hand_conf_threshold,
            )
            frame_index = 0
            frames_read = 0
            while True:
                if cancel_event.is_set():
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

                    hands, _inf_ms = mediapipe_service.extract_hands_from_frame(
                        landmarker, working_frame
                    )
                    hands_by_frame[frame_index] = hands
                    if hands:
                        frames_present += 1
                        peak_per_frame = max(peak_per_frame, len(hands))
                    else:
                        zero_frames += 1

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
    return hands_by_frame, peak_per_frame, frames_present, zero_frames, pass_ms, cancelled


def build_video_people_summary(
    *,
    faces_enabled: bool,
    face_peak_per_frame: int,
    face_frames_present: int,
    face_max_confidence: float | None,
    hands_enabled: bool,
    hand_peak_per_frame: int,
    hand_frames_present: int,
    hand_zero_frames: int,
    finger_summary: VideoFingerSummary | None = None,
) -> VideoPeopleSummary:
    """Build honest per-video face/hand summary (hand confidence stays None; never summed)."""
    return VideoPeopleSummary(
        faces_enabled=faces_enabled,
        face_peak_per_frame=face_peak_per_frame if faces_enabled else 0,
        face_frames_present=face_frames_present if faces_enabled else 0,
        face_max_confidence=face_max_confidence if faces_enabled else None,
        hands_enabled=hands_enabled,
        hand_peak_per_frame=hand_peak_per_frame if hands_enabled else 0,
        hand_frames_present=hand_frames_present if hands_enabled else 0,
        hand_max_confidence=None,
        hand_zero_frames=hand_zero_frames if hands_enabled else 0,
        finger_summary=finger_summary,
    )
