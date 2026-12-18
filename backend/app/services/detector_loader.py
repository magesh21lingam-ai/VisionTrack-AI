"""Shared lazy loader for default YOLO26n and optional open-vocabulary YOLOE-26s detectors."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_DIR, Settings
from app.core.exceptions import BadRequestError, ServiceUnavailableError
from app.core.model_manager import ModelManager
from app.schemas.detection import DetectorModel

logger = logging.getLogger(__name__)

YOLOE_MODEL_KEY = "yoloe26s"
YOLOE_WEIGHTS_FILENAME = "yoloe-26s-seg.pt"
MOBILECLIP_FILENAME = "mobileclip2_b.ts"

YOLOE_CAVEAT = (
    "Open-vocabulary YOLOE-26s matches text prompts via MobileCLIP embeddings; "
    "accuracy varies by prompt wording and is typically lower than a custom-trained detector."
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
    """Verify local detector weights (and MobileCLIP encoder for YOLOE-26s) exist without downloading."""
    _key, filename = detector_model_key_and_filename(settings, detector_model)
    weights_path = (settings.models_dir / filename).resolve()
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
    """Lazily load `yolo26n` or `yoloe26s` via ModelManager, configuring prompts if changed."""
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
