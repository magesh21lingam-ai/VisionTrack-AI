"""YOLO26n image object detection service using lazy ModelManager loading."""

from __future__ import annotations

import logging
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.analysis import ColorAnalyzeRequest, VisibilityAnalyzeRequest
from app.schemas.detection import (
    AnalyzeAllRequest,
    AnalyzeAllResponse,
    BoundingBox,
    CompositeDetectionItem,
    DetectionItem,
    DetectorModel,
    ImageAnalysisRequest,
    ImageAnalysisResponse,
)
from app.schemas.mediapipe_tasks import FaceAnalyzeRequest, HandAnalyzeRequest, LandmarkPoint
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    YOLOE_PF_CAVEAT,
    compute_bbox_iou,
    derive_hand_bbox_from_landmarks,
    detector_model_key_and_filename,
    extract_detections_from_result,
    load_detector_for_request,
    resolve_detector_weights_path,
    run_yoloe_hand_fallback,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.utils.image_ops import assign_frame_class_colors, draw_detections_overlay

logger = logging.getLogger(__name__)

MAX_LOW_CONF_DETECTIONS = 25


def compute_bbox_iomin(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute containment ratio `intersection / min(area_a, area_b)` in `[0.0, 1.0]`."""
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
    min_area = min(area_a, area_b)
    if min_area <= 0.0:
        return 0.0
    return inter_area / min_area


def filter_hybrid_secondary_detections(
    secondary: list[DetectionItem],
    *,
    frame_width: int,
    frame_height: int,
    primary_coco_classes: set[str],
    coco_primary_only: bool,
    max_open_vocab_area_ratio: float,
) -> tuple[list[DetectionItem], dict[str, int]]:
    """Filter secondary open-vocab detections by COCO ownership and max frame area ratio."""
    frame_area = float(max(1, frame_width * frame_height))
    kept: list[DetectionItem] = []
    coco_duplicates = 0
    oversized_boxes = 0

    for cand in secondary:
        cand_cls = cand.class_name.strip().lower()
        if coco_primary_only and cand_cls in primary_coco_classes:
            coco_duplicates += 1
            continue
        if max_open_vocab_area_ratio < 1.0:
            box_area = max(0.0, cand.bbox.x2 - cand.bbox.x1) * max(
                0.0, cand.bbox.y2 - cand.bbox.y1
            )
            if (box_area / frame_area) >= max_open_vocab_area_ratio:
                oversized_boxes += 1
                continue
        kept.append(cand)

    filtered_counts: dict[str, int] = {}
    if coco_duplicates > 0:
        filtered_counts["coco_duplicates"] = coco_duplicates
    if oversized_boxes > 0:
        filtered_counts["oversized_boxes"] = oversized_boxes
    return kept, filtered_counts


def merge_detections(
    primary: list[DetectionItem],
    secondary: list[DetectionItem],
    iou_threshold: float = 0.50,
    *,
    primary_source: str = "yolo26n",
    secondary_source: str = "yoloe26s_pf",
    same_class_containment_threshold: float | None = None,
) -> list[DetectionItem]:
    """Keep all primary boxes and append non-overlapping secondary boxes sorted by confidence."""
    kept_primary: list[DetectionItem] = [
        item.model_copy(update={"source": item.source or primary_source})
        for item in primary
    ]
    kept_secondary: list[DetectionItem] = []

    for cand in sorted(secondary, key=lambda d: d.confidence, reverse=True):
        if any(compute_bbox_iou(cand.bbox, p.bbox) >= iou_threshold for p in kept_primary):
            continue
        cand_cls = cand.class_name.strip().lower()
        if any(
            s.class_name.strip().lower() == cand_cls
            and compute_bbox_iou(cand.bbox, s.bbox) >= iou_threshold
            for s in kept_secondary
        ):
            continue
        if same_class_containment_threshold is not None and any(
            existing.class_name.strip().lower() == cand_cls
            and compute_bbox_iomin(cand.bbox, existing.bbox) >= same_class_containment_threshold
            for existing in (*kept_primary, *kept_secondary)
        ):
            continue
        kept_secondary.append(
            cand.model_copy(update={"source": cand.source or secondary_source})
        )

    merged = kept_primary + kept_secondary
    merged.sort(key=lambda d: d.confidence, reverse=True)
    return merged


def split_detection_tiers(
    merged: list[DetectionItem],
    *,
    primary_conf: float,
    low_conf_threshold: float,
    iou_threshold: float,
    max_low_conf: int = MAX_LOW_CONF_DETECTIONS,
    open_vocab_primary_conf: float | None = None,
    open_vocab_source: str = "yoloe26s_pf",
) -> tuple[list[DetectionItem], list[DetectionItem]]:
    """Split detections into primary and deduplicated `low_conf` tiers."""
    sorted_all = sorted(merged, key=lambda d: d.confidence, reverse=True)
    primary_items: list[DetectionItem] = []
    low_candidates: list[DetectionItem] = []

    for item in sorted_all:
        tier_threshold = (
            max(primary_conf, open_vocab_primary_conf)
            if (open_vocab_primary_conf is not None and item.source == open_vocab_source)
            else primary_conf
        )
        if item.confidence >= tier_threshold:
            primary_items.append(item.model_copy(update={"tier": "primary"}))
        elif item.confidence >= low_conf_threshold:
            low_candidates.append(item)

    low_items: list[DetectionItem] = []
    for item in low_candidates:
        if any(compute_bbox_iou(item.bbox, p.bbox) >= iou_threshold for p in primary_items):
            continue
        low_items.append(item.model_copy(update={"tier": "low_conf"}))
        if len(low_items) >= max_low_conf:
            break

    return primary_items, low_items


def _format_hand_display_label(handedness: str | None) -> str:
    if not handedness:
        return "hand"
    norm = handedness.strip().lower()
    if norm.startswith("l"):
        return "hand (L)"
    if norm.startswith("r"):
        return "hand (R)"
    return f"hand ({handedness.strip()})"


class DetectionService:
    """Runs CPU-based YOLO26n object detection on uploaded images without mutating originals."""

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

    def _run_single_detector(
        self,
        *,
        detector_model: DetectorModel,
        custom_classes: list[str] | None,
        input_path: Path,
        conf: float,
        imgsz: int,
        iou_threshold: float,
        use_nms: bool,
    ) -> tuple[Any, str, list[DetectionItem], dict[str, int], float]:
        """Run one detector model under its lock while respecting MAX_ACTIVE_MODELS=1."""
        model_key, weights_filename = detector_model_key_and_filename(
            self._settings, detector_model
        )
        nms_arg = None if use_nms else False
        predict_kwargs: dict[str, Any] = {
            "source": str(input_path),
            "conf": conf,
            "imgsz": imgsz,
            "iou": iou_threshold,
            "device": self._settings.inference_device,
            "nms": nms_arg,
            "verbose": False,
        }
        if use_nms and detector_model in {"yoloe26s", "yoloe26s_pf"}:
            predict_kwargs["agnostic_nms"] = True

        inference_lock = self._model_manager.get_inference_lock(model_key)
        with inference_lock:
            model, _key, weights_filename = load_detector_for_request(
                self._settings,
                self._model_manager,
                detector_model,
                custom_classes,
            )
            start = time.perf_counter()
            results = model.predict(**predict_kwargs)
            elapsed_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

        if not results:
            raise VisionTrackError("YOLO model produced no inference result.")

        result = results[0]
        detections, class_counts = self.extract_detections(result, source=detector_model)
        return result, weights_filename, detections, class_counts, elapsed_ms

    def analyze_image(self, request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        """Run real YOLO26n, YOLOE-26s, Prompt-Free, or sequential Hybrid inference on an image."""
        self._settings.ensure_directories()

        record = self._storage.get_record(request.media_id)
        if record.media_type != "image":
            raise BadRequestError(
                "Image analysis requires an uploaded image.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )

        input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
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

        warnings: list[str] = []
        notes: list[str] = []
        hybrid_filtered_counts: dict[str, int] = {}

        if request.detector_model == "hybrid":
            resolve_detector_weights_path(self._settings, "yolo26n")
            result, primary_weights, primary_dets, _primary_counts, primary_ms = (
                self._run_single_detector(
                    detector_model="yolo26n",
                    custom_classes=None,
                    input_path=input_path,
                    conf=effective_conf,
                    imgsz=imgsz,
                    iou_threshold=request.iou_threshold,
                    use_nms=request.use_nms,
                )
            )
            orig_h, orig_w = int(result.orig_shape[0]), int(result.orig_shape[1])
            primary_coco_classes = {
                str(name).strip().lower()
                for name in (getattr(result, "names", None) or {}).values()
            }

            pf_dets: list[DetectionItem] = []
            pf_weights: str | None = None
            pf_ms = 0.0
            pf_conf = (
                max(request.low_conf_threshold, 0.10)
                if request.include_low_conf
                else max(conf, request.pf_min_conf)
            )
            try:
                _pf_res, pf_weights, pf_dets, _pf_counts, pf_ms = self._run_single_detector(
                    detector_model="yoloe26s_pf",
                    custom_classes=None,
                    input_path=input_path,
                    conf=pf_conf,
                    imgsz=imgsz,
                    iou_threshold=request.iou_threshold,
                    use_nms=request.use_nms,
                )
                notes.append(YOLOE_PF_CAVEAT)
            except Exception as exc:
                logger.warning("Hybrid YOLOE-26s Prompt-Free step fell back to YOLO26n: %s", exc)
                warnings.append(
                    f"YOLOE-26s Prompt-Free step unavailable ({exc}); returned YOLO26n detections only."
                )

            filtered_pf_dets, hybrid_filtered_counts = filter_hybrid_secondary_detections(
                pf_dets,
                frame_width=orig_w,
                frame_height=orig_h,
                primary_coco_classes=primary_coco_classes,
                coco_primary_only=request.hybrid_coco_primary_only,
                max_open_vocab_area_ratio=request.hybrid_max_open_vocab_area_ratio,
            )
            all_detections = merge_detections(
                primary_dets,
                filtered_pf_dets,
                iou_threshold=request.iou_threshold,
                same_class_containment_threshold=(
                    None if request.hybrid_coco_primary_only else 0.70
                ),
            )
            weights_filename = (
                f"{primary_weights} + {pf_weights}" if pf_weights else primary_weights
            )
            elapsed_ms = max(round(primary_ms + pf_ms, 3), 0.001)
        else:
            resolve_detector_weights_path(self._settings, request.detector_model)
            result, weights_filename, raw_detections, _counts, elapsed_ms = (
                self._run_single_detector(
                    detector_model=request.detector_model,
                    custom_classes=request.custom_classes,
                    input_path=input_path,
                    conf=effective_conf,
                    imgsz=imgsz,
                    iou_threshold=request.iou_threshold,
                    use_nms=request.use_nms,
                )
            )
            all_detections = sorted(raw_detections, key=lambda d: d.confidence, reverse=True)
            if request.detector_model == "yoloe26s":
                notes.append(YOLOE_CAVEAT)
            elif request.detector_model == "yoloe26s_pf":
                notes.append(YOLOE_PF_CAVEAT)

        if request.include_low_conf:
            detections, low_conf_detections = split_detection_tiers(
                all_detections,
                primary_conf=conf,
                low_conf_threshold=request.low_conf_threshold,
                iou_threshold=request.iou_threshold,
            )
        else:
            detections = all_detections
            low_conf_detections = []

        class_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        for det in detections:
            class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1
            if det.source:
                source_counts[det.source] = source_counts.get(det.source, 0) + 1

        orig_h, orig_w = int(result.orig_shape[0]), int(result.orig_shape[1])

        report_id = uuid4().hex
        output_filename = f"{record.media_id}_{report_id}_annotated.jpg"
        output_path = (self._settings.outputs_dir / output_filename).resolve()
        temp_output = (self._settings.temp_dir / f"{report_id}_annotated.jpg").resolve()

        import cv2

        source_bgr = getattr(result, "orig_img", None)
        if source_bgr is None:
            source_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if source_bgr is None or source_bgr.size == 0:
            raise VisionTrackError("Unable to decode image frame for annotation rendering.")

        class_colors = assign_frame_class_colors(
            d.class_name for d in (*detections, *low_conf_detections)
        )
        annotated_bgr = draw_detections_overlay(
            source_bgr,
            detections,
            low_conf_detections=low_conf_detections,
            include_low_conf=request.include_low_conf,
            class_colors=class_colors,
        )
        try:
            if not cv2.imwrite(str(temp_output), annotated_bgr):
                raise VisionTrackError("Failed to encode annotated image output.")
            os.replace(temp_output, output_path)
        finally:
            if temp_output.exists():
                temp_output.unlink(missing_ok=True)

        created_at = datetime.now(UTC).isoformat()
        annotated_url = f"/api/v1/files/outputs/{output_filename}"

        response = ImageAnalysisResponse(
            report_id=report_id,
            media_id=record.media_id,
            detector_model=request.detector_model,
            custom_classes=request.custom_classes,
            model_name=weights_filename,
            device=self._settings.inference_device,
            used_nms=request.use_nms,
            image_width=orig_w,
            image_height=orig_h,
            inference_ms=elapsed_ms,
            detection_count=len(detections),
            class_counts=class_counts,
            source_counts=source_counts,
            hybrid_filtered_counts=hybrid_filtered_counts,
            warnings=warnings,
            include_low_conf=request.include_low_conf,
            low_conf_count=len(low_conf_detections),
            detections=detections,
            low_conf_detections=low_conf_detections,
            class_colors=class_colors,
            annotated_url=annotated_url,
            created_at=created_at,
        )

        report_payload: dict[str, Any] = {
            "report_type": "image_detection",
            "conf_threshold": conf,
            "imgsz": imgsz,
            "iou_threshold": request.iou_threshold,
            "low_conf_threshold": request.low_conf_threshold if request.include_low_conf else None,
            "hybrid_coco_primary_only": (
                request.hybrid_coco_primary_only if request.detector_model == "hybrid" else None
            ),
            "hybrid_max_open_vocab_area_ratio": (
                request.hybrid_max_open_vocab_area_ratio
                if request.detector_model == "hybrid"
                else None
            ),
            **response.model_dump(),
        }
        if notes or warnings:
            report_payload["notes"] = [*notes, *warnings]
        self._reports.save_report(report_id, report_payload)

        logger.info(
            "Completed image object detection",
            extra={
                "report_id": report_id,
                "media_id": record.media_id,
                "detection_count": len(detections),
                "inference_ms": elapsed_ms,
            },
        )
        return response

    @staticmethod
    def extract_detections(
        result: Any,
        *,
        source: str | None = None,
    ) -> tuple[list[DetectionItem], dict[str, int]]:
        return extract_detections_from_result(result, source=source)

    def analyze_all(
        self,
        request: AnalyzeAllRequest,
        *,
        mediapipe_service: Any,
        visibility_service: Any,
        color_service: Any,
    ) -> AnalyzeAllResponse:
        """Sequentially run YOLO26n, Prompt-Free open-vocab, MediaPipe faces & hands, visibility, and colour."""
        self._settings.ensure_directories()

        record = self._storage.get_record(request.media_id)
        if record.media_type != "image":
            raise BadRequestError(
                "Image analysis requires an uploaded image.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )

        input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
        resolve_detector_weights_path(self._settings, "yolo26n")

        effective_conf = (
            request.low_conf_threshold if request.include_low_conf else request.confidence
        )
        warnings: list[str] = []
        notes: list[str] = []
        filtered_stats: dict[str, int] = {}
        total_ms = 0.0

        # Stage 1: YOLO26n (required primary COCO detector)
        result, _yolo_weights, primary_dets, _counts, yolo_ms = self._run_single_detector(
            detector_model="yolo26n",
            custom_classes=None,
            input_path=input_path,
            conf=effective_conf,
            imgsz=request.imgsz,
            iou_threshold=request.iou_threshold,
            use_nms=request.use_nms,
        )
        total_ms += yolo_ms
        orig_h, orig_w = int(result.orig_shape[0]), int(result.orig_shape[1])
        primary_coco_classes = {
            str(name).strip().lower()
            for name in (getattr(result, "names", None) or {}).values()
        }

        # Stage 2: YOLOE-26s Prompt-Free (optional non-COCO open-vocab detector)
        all_object_dets: list[DetectionItem] = sorted(
            primary_dets, key=lambda d: d.confidence, reverse=True
        )
        if request.include_open_vocab:
            pf_conf = (
                max(request.low_conf_threshold, 0.12)
                if request.include_low_conf
                else max(request.confidence, request.open_vocab_min_conf)
            )
            try:
                _pf_res, _pf_weights, pf_dets, _pf_counts, pf_ms = self._run_single_detector(
                    detector_model="yoloe26s_pf",
                    custom_classes=None,
                    input_path=input_path,
                    conf=pf_conf,
                    imgsz=request.imgsz,
                    iou_threshold=request.iou_threshold,
                    use_nms=request.use_nms,
                )
                total_ms += pf_ms
                notes.append(YOLOE_PF_CAVEAT)
                filtered_pf_dets, pf_filter_counts = filter_hybrid_secondary_detections(
                    pf_dets,
                    frame_width=orig_w,
                    frame_height=orig_h,
                    primary_coco_classes=primary_coco_classes,
                    coco_primary_only=request.hybrid_coco_primary_only,
                    max_open_vocab_area_ratio=request.hybrid_max_open_vocab_area_ratio,
                )
                filtered_stats.update(pf_filter_counts)

                all_object_dets = merge_detections(
                    primary_dets,
                    filtered_pf_dets,
                    iou_threshold=request.iou_threshold,
                    same_class_containment_threshold=(
                        None if request.hybrid_coco_primary_only else 0.70
                    ),
                )
                kept_pf_count = sum(1 for d in all_object_dets if d.source == "yoloe26s_pf")
                iou_dropped = len(filtered_pf_dets) - kept_pf_count
                if iou_dropped > 0:
                    filtered_stats["iou_duplicates"] = (
                        filtered_stats.get("iou_duplicates", 0) + iou_dropped
                    )
            except Exception as exc:
                logger.warning("Analyze-all Stage 2 YOLOE-26s PF skipped: %s", exc)
                warnings.append(
                    f"YOLOE-26s Prompt-Free unavailable ({exc}); continued with YOLO26n objects."
                )

        if request.include_low_conf:
            primary_objects, low_conf_objects = split_detection_tiers(
                all_object_dets,
                primary_conf=request.confidence,
                low_conf_threshold=request.low_conf_threshold,
                iou_threshold=request.iou_threshold,
                open_vocab_primary_conf=request.open_vocab_min_conf,
            )
        else:
            primary_ov_threshold = max(request.confidence, request.open_vocab_min_conf)
            primary_objects = [
                d
                for d in all_object_dets
                if (
                    d.source != "yoloe26s_pf" or d.confidence >= primary_ov_threshold
                )
            ]
            low_conf_objects = []

        # Stage 3: MediaPipe FaceDetector (optional)
        face_items: list[CompositeDetectionItem] = []
        if request.include_faces:
            try:
                face_res = mediapipe_service.analyze_faces(
                    FaceAnalyzeRequest(
                        media_id=request.media_id,
                        min_detection_confidence=request.face_conf,
                        blur_faces=False,
                        save_annotated=False,
                    )
                )
                total_ms += float(face_res.inference_ms)
                for face in face_res.faces:
                    if face.score is not None and face.score < request.face_conf:
                        continue
                    face_items.append(
                        CompositeDetectionItem(
                            class_id=None,
                            class_name="face",
                            confidence=face.score,
                            bbox=face.bbox,
                            source="mediapipe_face",
                            tier="primary",
                        )
                    )
            except Exception as exc:
                logger.warning("Analyze-all Stage 3 MediaPipe Face skipped: %s", exc)
                warnings.append(f"MediaPipe FaceDetector unavailable ({exc}).")

        # Stage 4: MediaPipe HandLandmarker (optional)
        hand_items: list[CompositeDetectionItem] = []
        hand_landmarks_list: list[list[LandmarkPoint]] = []
        if request.include_hands:
            try:
                hand_res = mediapipe_service.analyze_hands(
                    HandAnalyzeRequest(
                        media_id=request.media_id,
                        num_hands=request.max_hands,
                        min_hand_detection_confidence=request.hand_conf,
                        min_hand_presence_confidence=request.hand_conf,
                        min_tracking_confidence=request.hand_conf,
                        save_annotated=False,
                    )
                )
                total_ms += float(hand_res.inference_ms)
                for hand in hand_res.hands:
                    hand_bbox = derive_hand_bbox_from_landmarks(hand.landmarks, orig_w, orig_h)
                    if hand_bbox is None:
                        continue
                    hand_items.append(
                        CompositeDetectionItem(
                            class_id=None,
                            class_name="hand",
                            confidence=None,
                            bbox=hand_bbox,
                            source="mediapipe_hand",
                            tier="primary",
                            display_label=_format_hand_display_label(hand.handedness),
                            handedness=hand.handedness,
                            handedness_score=hand.handedness_score,
                        )
                    )
                    hand_landmarks_list.append(hand.landmarks)
            except Exception as exc:
                logger.warning("Analyze-all Stage 4 MediaPipe Hand skipped: %s", exc)
                warnings.append(f"MediaPipe HandLandmarker unavailable ({exc}).")

        # Stage 4b: Text-Prompted Hand Recovery via YOLOE-26s (["hand"] only)
        fallback_primary_hands: list[CompositeDetectionItem] = []
        fallback_low_hands: list[CompositeDetectionItem] = []
        if request.include_hands and request.include_hand_text_fallback:
            hand_fallback_imgsz = max(request.imgsz, 960)
            try:
                kept_hf_dets, hf_ms = run_yoloe_hand_fallback(
                    settings=self._settings,
                    model_manager=self._model_manager,
                    input_path=input_path,
                    existing_hand_boxes=[item.bbox for item in hand_items],
                    conf=request.hand_text_conf,
                    imgsz=hand_fallback_imgsz,
                    iou_threshold=request.iou_threshold,
                    use_nms=request.use_nms,
                    dedup_iou=0.40,
                )
                total_ms += hf_ms
                if YOLOE_CAVEAT not in notes:
                    notes.append(YOLOE_CAVEAT)

                for cand in kept_hf_dets:
                    tier: str = "primary" if cand.confidence >= request.confidence else "low_conf"
                    recovered = CompositeDetectionItem(
                        class_id=cand.class_id,
                        class_name="hand",
                        confidence=cand.confidence,
                        bbox=cand.bbox,
                        source="yoloe26s_hand",
                        tier=tier,
                    )
                    if tier == "primary":
                        fallback_primary_hands.append(recovered)
                    else:
                        fallback_low_hands.append(recovered)
            except Exception as exc:
                logger.warning("Analyze-all Stage 4b YOLOE-26s hand fallback skipped: %s", exc)
                warnings.append(f"YOLOE-26s hand fallback unavailable ({exc}).")

        # Drop any secondary open-vocab boxes overlapping MediaPipe face/hand or recovered hand boxes
        specialized_boxes = [
            item.bbox
            for item in (*face_items, *hand_items, *fallback_primary_hands, *fallback_low_hands)
        ]
        if specialized_boxes:
            kept_primary_objs: list[DetectionItem] = []
            for obj in primary_objects:
                if obj.source == "yoloe26s_pf" and any(
                    compute_bbox_iou(obj.bbox, sp_box) >= request.iou_threshold
                    for sp_box in specialized_boxes
                ):
                    filtered_stats["iou_duplicates"] = filtered_stats.get("iou_duplicates", 0) + 1
                    continue
                kept_primary_objs.append(obj)
            primary_objects = kept_primary_objs

            kept_low_objs: list[DetectionItem] = []
            for obj in low_conf_objects:
                if obj.source == "yoloe26s_pf" and any(
                    compute_bbox_iou(obj.bbox, sp_box) >= request.iou_threshold
                    for sp_box in specialized_boxes
                ):
                    filtered_stats["iou_duplicates"] = filtered_stats.get("iou_duplicates", 0) + 1
                    continue
                kept_low_objs.append(obj)
            low_conf_objects = kept_low_objs

        primary_composite: list[CompositeDetectionItem] = [
            CompositeDetectionItem(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=d.bbox,
                source=d.source or "yolo26n",
                tier="primary",
            )
            for d in primary_objects
        ] + face_items + hand_items + fallback_primary_hands

        max_obj_low_slots = max(0, MAX_LOW_CONF_DETECTIONS - len(fallback_low_hands))
        low_conf_composite_objs: list[CompositeDetectionItem] = [
            CompositeDetectionItem(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=d.bbox,
                source=d.source or "yolo26n",
                tier="low_conf",
            )
            for d in low_conf_objects[:max_obj_low_slots]
        ]
        low_conf_composite: list[CompositeDetectionItem] = sorted(
            [*low_conf_composite_objs, *fallback_low_hands],
            key=lambda item: float(item.confidence) if item.confidence is not None else 0.0,
            reverse=True,
        )

        # Stage 5 & 6: Visibility & Dominant Colour
        visibility_res: Any = None
        try:
            visibility_res = visibility_service.analyze_visibility(
                VisibilityAnalyzeRequest(media_id=request.media_id)
            )
        except Exception as exc:
            logger.warning("Analyze-all Stage 5 Visibility skipped: %s", exc)
            warnings.append(f"Visibility check failed ({exc}).")

        color_res: Any = None
        try:
            color_res = color_service.analyze_image_color(
                ColorAnalyzeRequest(media_id=request.media_id, top_k=3)
            )
        except Exception as exc:
            logger.warning("Analyze-all Stage 6 Colour skipped: %s", exc)
            warnings.append(f"Colour analysis failed ({exc}).")

        class_counts: dict[str, int] = {}
        source_counts: dict[str, int] = {}
        for item in primary_composite:
            class_counts[item.class_name] = class_counts.get(item.class_name, 0) + 1
            source_counts[item.source] = source_counts.get(item.source, 0) + 1

        report_id = uuid4().hex
        output_filename = f"{record.media_id}_{report_id}_analyze_all.jpg"
        output_path = (self._settings.outputs_dir / output_filename).resolve()
        temp_output = (self._settings.temp_dir / f"{report_id}_analyze_all.jpg").resolve()

        import cv2

        source_bgr = getattr(result, "orig_img", None)
        if source_bgr is None:
            source_bgr = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
        if source_bgr is None or source_bgr.size == 0:
            raise VisionTrackError("Unable to decode image frame for composite rendering.")

        render_base = source_bgr.copy()
        if request.draw_hand_skeleton and hand_landmarks_list:
            from app.services.mediapipe_service import draw_hand_skeleton

            for lms in hand_landmarks_list:
                render_base = draw_hand_skeleton(render_base, lms, handedness_label=None)

        class_colors = assign_frame_class_colors(
            d.class_name for d in (*primary_composite, *low_conf_composite)
        )
        include_low_conf_render = bool(request.include_low_conf or fallback_low_hands)
        annotated_bgr = draw_detections_overlay(
            render_base,
            primary_composite,
            low_conf_detections=low_conf_composite,
            include_low_conf=include_low_conf_render,
            class_colors=class_colors,
        )
        try:
            if not cv2.imwrite(str(temp_output), annotated_bgr):
                raise VisionTrackError("Failed to encode composite annotated image output.")
            os.replace(temp_output, output_path)
        finally:
            if temp_output.exists():
                temp_output.unlink(missing_ok=True)

        created_at = datetime.now(UTC).isoformat()
        annotated_url = f"/api/v1/files/outputs/{output_filename}"
        elapsed_ms = max(round(total_ms, 3), 0.001)
        mediapipe_hand_count = len(hand_items)
        fallback_hand_count = len(fallback_primary_hands) + len(fallback_low_hands)
        total_hand_count = mediapipe_hand_count + fallback_hand_count

        response = AnalyzeAllResponse(
            report_id=report_id,
            media_id=record.media_id,
            device=self._settings.inference_device,
            imgsz=request.imgsz,
            used_nms=request.use_nms,
            confidence=request.confidence,
            include_low_conf=include_low_conf_render,
            low_conf_threshold=request.low_conf_threshold if include_low_conf_render else None,
            image_width=orig_w,
            image_height=orig_h,
            inference_ms=elapsed_ms,
            detection_count=len(primary_composite),
            object_count=len(primary_objects),
            low_conf_count=len(low_conf_composite),
            face_count=len(face_items),
            hand_count=total_hand_count,
            mediapipe_hand_count=mediapipe_hand_count,
            fallback_hand_count=fallback_hand_count,
            class_counts=class_counts,
            source_counts=source_counts,
            filtered_stats=filtered_stats,
            class_colors=class_colors,
            detections=primary_composite,
            low_conf_detections=low_conf_composite,
            visibility=visibility_res,
            color=color_res,
            warnings=warnings,
            notes=notes,
            annotated_url=annotated_url,
            created_at=created_at,
        )

        self._reports.save_report(
            report_id,
            {
                "report_type": "image_analyze_all",
                "detector_model": "all_in_one",
                **response.model_dump(),
            },
        )
        logger.info(
            "Completed composite analyze-all image pipeline",
            extra={
                "report_id": report_id,
                "media_id": record.media_id,
                "object_count": len(primary_objects),
                "low_conf_count": len(low_conf_composite),
                "face_count": len(face_items),
                "hand_count": total_hand_count,
                "mediapipe_hand_count": mediapipe_hand_count,
                "fallback_hand_count": fallback_hand_count,
            },
        )
        return response
