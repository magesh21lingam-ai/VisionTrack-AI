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
from app.schemas.detection import (
    BoundingBox,
    DetectionItem,
    ImageAnalysisRequest,
    ImageAnalysisResponse,
)
from app.services.detector_loader import (
    YOLOE_CAVEAT,
    detector_model_key_and_filename,
    load_detector_for_request,
    resolve_detector_weights_path,
)
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

logger = logging.getLogger(__name__)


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

    def analyze_image(self, request: ImageAnalysisRequest) -> ImageAnalysisResponse:
        """Run real YOLO26n or YOLOE-26s inference on an uploaded image and save output + report."""
        self._settings.ensure_directories()

        record = self._storage.get_record(request.media_id)
        if record.media_type != "image":
            raise BadRequestError(
                "Image analysis requires an uploaded image.",
                details={"media_id": request.media_id, "media_type": record.media_type},
            )

        input_path = self._storage.resolve_file_path("uploads", record.stored_filename)
        resolve_detector_weights_path(self._settings, request.detector_model)
        model_key, weights_filename = detector_model_key_and_filename(
            self._settings, request.detector_model
        )

        conf = (
            request.conf_threshold
            if request.conf_threshold is not None
            else self._settings.yolo_confidence_threshold
        )
        imgsz = request.imgsz if request.imgsz is not None else self._settings.yolo_image_size
        nms_arg = None if request.use_nms else False

        inference_lock = self._model_manager.get_inference_lock(model_key)
        with inference_lock:
            model, _key, weights_filename = load_detector_for_request(
                self._settings,
                self._model_manager,
                request.detector_model,
                request.custom_classes,
            )
            start = time.perf_counter()
            results = model.predict(
                source=str(input_path),
                conf=conf,
                imgsz=imgsz,
                device=self._settings.inference_device,
                nms=nms_arg,
                verbose=False,
            )
            elapsed_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

        if not results:
            raise VisionTrackError("YOLO model produced no inference result.")

        result = results[0]
        orig_h, orig_w = int(result.orig_shape[0]), int(result.orig_shape[1])

        detections, class_counts = self.extract_detections(result)

        report_id = uuid4().hex
        output_filename = f"{record.media_id}_{report_id}_annotated.jpg"
        output_path = (self._settings.outputs_dir / output_filename).resolve()
        temp_output = (self._settings.temp_dir / f"{report_id}_annotated.jpg").resolve()

        import cv2

        annotated_bgr = result.plot()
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
            detections=detections,
            annotated_url=annotated_url,
            created_at=created_at,
        )

        report_payload: dict[str, Any] = {
            "report_type": "image_detection",
            "conf_threshold": conf,
            "imgsz": imgsz,
            **response.model_dump(),
        }
        if request.detector_model == "yoloe26s":
            report_payload["notes"] = [YOLOE_CAVEAT]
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
    def extract_detections(result: Any) -> tuple[list[DetectionItem], dict[str, int]]:
        detections: list[DetectionItem] = []
        class_counts: dict[str, int] = {}

        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections, class_counts

        names: dict[int, str] = getattr(result, "names", None) or {}
        xyxy_list = boxes.xyxy.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()

        for coords, raw_cls, raw_conf in zip(xyxy_list, cls_list, conf_list, strict=True):
            class_id = int(raw_cls)
            class_name = str(names.get(class_id, f"class_{class_id}"))
            confidence = round(float(raw_conf), 4)
            detections.append(
                DetectionItem(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=BoundingBox(
                        x1=round(float(coords[0]), 2),
                        y1=round(float(coords[1]), 2),
                        x2=round(float(coords[2]), 2),
                        y2=round(float(coords[3]), 2),
                    ),
                )
            )
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        return detections, class_counts
