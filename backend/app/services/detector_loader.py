"""Shared lazy loader for default YOLO26n and optional open-vocabulary YOLOE-26s detectors."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_DIR, Settings
from app.core.exceptions import BadRequestError, ServiceUnavailableError, VisionTrackError
from app.core.model_manager import ModelManager
from app.schemas.detection import BoundingBox, DetectionItem, DetectorModel
from app.schemas.mediapipe_tasks import LandmarkPoint

logger = logging.getLogger(__name__)

YOLOE_MODEL_KEY = "yoloe26s"
YOLOE_WEIGHTS_FILENAME = "yoloe-26s-seg.pt"
YOLOE_PF_MODEL_KEY = "yoloe26s_pf"
YOLOE_PF_WEIGHTS_FILENAME = "yoloe-26s-seg-pf.pt"
MOBILECLIP_FILENAME = "mobileclip2_b.ts"

YOLOE_CAVEAT = (
    "Open-vocabulary YOLOE-26s matches text prompts via MobileCLIP embeddings; "
    "accuracy varies by prompt wording and is typically lower than a custom-trained detector."
)
YOLOE_PF_CAVEAT = (
    "Open-vocabulary YOLOE-26s Prompt-Free detects across a fixed 4,585-class built-in "
    "vocabulary without text prompts; confidence scores and fine-grained labels can be "
    "noisier than a task-specific trained detector."
)

_PROMPT_CACHE_LOCK = threading.Lock()
_YOLOE_PROMPT_CACHE: dict[int, tuple[str, ...]] = {}


def detector_model_key_and_filename(
    settings: Settings,
    detector_model: DetectorModel,
) -> tuple[str, str]:
    """Return `(model_manager_key, weights_filename)` for the requested detector."""
    if detector_model == "yoloe26s":
        return YOLOE_MODEL_KEY, YOLOE_WEIGHTS_FILENAME
    if detector_model == "yoloe26s_pf":
        return YOLOE_PF_MODEL_KEY, YOLOE_PF_WEIGHTS_FILENAME
    return Path(settings.yolo_model_name).stem, settings.yolo_model_name


def _resolve_mobileclip_dir() -> Path | None:
    if (Path.cwd() / MOBILECLIP_FILENAME).is_file():
        return Path.cwd()
    if (BACKEND_DIR / MOBILECLIP_FILENAME).is_file():
        return BACKEND_DIR
    return None


def resolve_detector_weights_path(
    settings: Settings,
    detector_model: DetectorModel,
) -> Path:
    """Resolve detector weights path, verifying local files for non-auto-downloading checkpoints."""
    _key, filename = detector_model_key_and_filename(settings, detector_model)
    weights_path = (settings.models_dir / filename).resolve()
    if detector_model == "yoloe26s_pf":
        # Allow Ultralytics YOLOE to download yoloe-26s-seg-pf.pt into models_dir on first use.
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        return weights_path
    if not weights_path.is_file():
        raise ServiceUnavailableError(
            f"Required detector weights '{filename}' are missing.",
            details={"model_name": filename, "detector_model": detector_model},
        )
    if detector_model == "yoloe26s" and _resolve_mobileclip_dir() is None:
        raise ServiceUnavailableError(
            f"Required text encoder '{MOBILECLIP_FILENAME}' is missing for YOLOE-26s.",
            details={"encoder_name": MOBILECLIP_FILENAME, "detector_model": detector_model},
        )
    return weights_path


def _clear_ultralytics_predictor(model: Any) -> None:
    predictor = getattr(model, "predictor", None)
    if predictor is None:
        return
    for tracker in getattr(predictor, "trackers", None) or ():
        if hasattr(tracker, "reset"):
            tracker.reset()
    model.predictor = None


def _unload_yolo_detector(model: Any) -> None:
    with _PROMPT_CACHE_LOCK:
        _YOLOE_PROMPT_CACHE.pop(id(model), None)
    _clear_ultralytics_predictor(model)


def _apply_yoloe_classes(model: Any, prompt_tuple: tuple[str, ...]) -> None:
    _clear_ultralytics_predictor(model)

    encoder_dir = _resolve_mobileclip_dir()
    if encoder_dir is None:
        raise ServiceUnavailableError(
            f"Required text encoder '{MOBILECLIP_FILENAME}' is missing for YOLOE-26s."
        )

    prev_cwd: Path | None = None
    try:
        if not (Path.cwd() / MOBILECLIP_FILENAME).is_file():
            prev_cwd = Path.cwd()
            os.chdir(encoder_dir)
        model.set_classes(list(prompt_tuple))
    finally:
        if prev_cwd is not None:
            os.chdir(prev_cwd)

    with _PROMPT_CACHE_LOCK:
        _YOLOE_PROMPT_CACHE[id(model)] = prompt_tuple


def load_detector_for_request(
    settings: Settings,
    model_manager: ModelManager,
    detector_model: DetectorModel,
    custom_classes: list[str] | None = None,
) -> tuple[Any, str, str]:
    """Lazily load `yolo26n`, `yoloe26s_pf`, or `yoloe26s` via ModelManager."""
    model_key, filename = detector_model_key_and_filename(settings, detector_model)
    weights_path = resolve_detector_weights_path(settings, detector_model)

    if detector_model == "yolo26n":
        def _load_yolo() -> Any:
            if not weights_path.is_file():
                raise ServiceUnavailableError(
                    f"Required detector weights '{filename}' are missing.",
                    details={"model_name": filename},
                )
            model_manager.ensure_torch_cpu_threads()
            from ultralytics import YOLO

            return YOLO(str(weights_path), task="detect")

        model = model_manager.get_or_load(
            model_key,
            loader=_load_yolo,
            unloader=_unload_yolo_detector,
        )
        return model, model_key, filename

    if detector_model == "yoloe26s_pf":
        def _load_yoloe_pf() -> Any:
            model_manager.ensure_torch_cpu_threads()
            from ultralytics import YOLOE

            try:
                return YOLOE(str(weights_path))
            except Exception as exc:
                raise ServiceUnavailableError(
                    f"Failed to load or download prompt-free detector '{filename}'.",
                    details={"model_name": filename, "reason": str(exc)},
                ) from exc

        model = model_manager.get_or_load(
            model_key,
            loader=_load_yoloe_pf,
            unloader=_unload_yolo_detector,
        )
        # Prompt-free checkpoints carry a built-in 4,585-class vocab; never call set_classes().
        return model, model_key, filename

    if not custom_classes:
        raise BadRequestError("custom_classes is required when detector_model is 'yoloe26s'.")

    prompt_tuple = tuple(custom_classes)

    def _load_yoloe() -> Any:
        if not weights_path.is_file():
            raise ServiceUnavailableError(
                f"Required detector weights '{filename}' are missing.",
                details={"model_name": filename},
            )
        model_manager.ensure_torch_cpu_threads()
        from ultralytics import YOLOE

        return YOLOE(str(weights_path))

    model = model_manager.get_or_load(
        model_key,
        loader=_load_yoloe,
        unloader=_unload_yolo_detector,
    )

    with _PROMPT_CACHE_LOCK:
        cached_prompts = _YOLOE_PROMPT_CACHE.get(id(model))

    if cached_prompts != prompt_tuple:
        try:
            _apply_yoloe_classes(model, prompt_tuple)
        except RuntimeError:
            logger.warning("Reloading YOLOE-26s after set_classes state reset")
            model_manager.unload_all()
            model = model_manager.get_or_load(
                model_key,
                loader=_load_yoloe,
                unloader=_unload_yolo_detector,
            )
            _apply_yoloe_classes(model, prompt_tuple)

    return model, model_key, filename


def compute_bbox_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute axis-aligned Intersection-over-Union in `[0.0, 1.0]`."""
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
    return inter_area / union


def derive_hand_bbox_from_landmarks(
    landmarks: Sequence[LandmarkPoint],
    img_w: int,
    img_h: int,
) -> BoundingBox | None:
    """Derive a clamped pixel bounding box with ~12% padding from 21 normalized hand landmarks."""
    if not landmarks or img_w < 1 or img_h < 1:
        return None
    xs = [float(lm.x) * img_w for lm in landmarks]
    ys = [float(lm.y) * img_h for lm in landmarks]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    pad_x = max(4.0, (max_x - min_x) * 0.12)
    pad_y = max(4.0, (max_y - min_y) * 0.12)

    x1 = round(max(0.0, min(float(img_w - 1), min_x - pad_x)), 2)
    y1 = round(max(0.0, min(float(img_h - 1), min_y - pad_y)), 2)
    x2 = round(max(x1 + 1.0, min(float(img_w), max_x + pad_x)), 2)
    y2 = round(max(y1 + 1.0, min(float(img_h), max_y + pad_y)), 2)
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def extract_detections_from_result(
    result: Any,
    *,
    source: str | None = None,
) -> tuple[list[DetectionItem], dict[str, int]]:
    """Extract normalized `DetectionItem` list and class counts from a single YOLO/YOLOE result."""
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
                source=source,
            )
        )
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    return detections, class_counts


def run_yoloe_hand_fallback(
    *,
    settings: Settings,
    model_manager: ModelManager,
    input_path: Path,
    existing_hand_boxes: Sequence[BoundingBox],
    conf: float = 0.08,
    imgsz: int = 960,
    iou_threshold: float = 0.50,
    use_nms: bool = True,
    dedup_iou: float = 0.40,
) -> tuple[list[DetectionItem], float]:
    """Sequentially run text-prompted YOLOE-26s (`["hand"]` only) and deduplicate vs existing hands."""
    nms_arg = None if use_nms else False
    predict_kwargs: dict[str, Any] = {
        "source": str(input_path),
        "conf": conf,
        "imgsz": imgsz,
        "iou": iou_threshold,
        "device": settings.inference_device,
        "nms": nms_arg,
        "verbose": False,
    }
    if use_nms:
        predict_kwargs["agnostic_nms"] = True

    inference_lock = model_manager.get_inference_lock(YOLOE_MODEL_KEY)
    with inference_lock:
        model, _key, _weights_filename = load_detector_for_request(
            settings,
            model_manager,
            "yoloe26s",
            ["hand"],
        )
        start = time.perf_counter()
        results = model.predict(**predict_kwargs)
        elapsed_ms = max(round((time.perf_counter() - start) * 1000.0, 3), 0.001)

    if not results:
        raise VisionTrackError("YOLOE hand fallback produced no inference result.")

    raw_dets, _counts = extract_detections_from_result(results[0], source="yoloe26s_hand")
    kept_hand_boxes: list[BoundingBox] = list(existing_hand_boxes)
    kept_dets: list[DetectionItem] = []
    for cand in sorted(raw_dets, key=lambda d: d.confidence, reverse=True):
        if any(compute_bbox_iou(cand.bbox, kept_box) >= dedup_iou for kept_box in kept_hand_boxes):
            continue
        kept_hand_boxes.append(cand.bbox)
        kept_dets.append(cand.model_copy(update={"class_name": "hand", "source": "yoloe26s_hand"}))

    return kept_dets, elapsed_ms
