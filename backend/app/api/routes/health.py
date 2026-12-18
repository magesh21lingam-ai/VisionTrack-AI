"""Health check route mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.schemas.health import HealthResponse

router = APIRouter(tags=["System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health and runtime configuration",
    description=(
        "Returns liveness status, CPU resource constraints, currently loaded AI models "
        "(empty until first model request), and optional enhancement/segmentation feature flags."
    ),
)
def get_health(
    settings: Annotated[Settings, Depends(get_settings)],
    model_manager: Annotated[ModelManager, Depends(get_model_manager)],
) -> HealthResponse:
    """Return service health and active configuration metadata."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_env=settings.app_env,
        device=settings.inference_device,
        cpu_threads=settings.cpu_threads,
        max_active_models=settings.max_active_models,
        loaded_models=model_manager.loaded_models(),
        memory_mb=None,
        sam2_enabled=settings.enable_sam2,
        realesrgan_enabled=settings.enable_realesrgan,
        gfpgan_enabled=settings.enable_gfpgan,
    )
