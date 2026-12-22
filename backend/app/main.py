"""FastAPI application factory and entrypoint for VisionTrack AI."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.color import router as color_router
from app.api.routes.enhancement import router as enhancement_router
from app.api.routes.files import router as files_router
from app.api.routes.health import router as health_router
from app.api.routes.image import router as image_router
from app.api.routes.jobs import router as jobs_router
from app.api.routes.live import router as live_router
from app.api.routes.media import router as media_router
from app.api.routes.mediapipe_routes import router as mediapipe_router
from app.api.routes.reports import router as reports_router
from app.api.routes.target_tracking import router as target_tracking_router
from app.api.routes.threats import router as threats_router
from app.api.routes.tracking import router as tracking_router
from app.api.routes.video import router as video_router
from app.api.routes.visibility import router as visibility_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import setup_logging
from app.core.model_manager import ModelManager
from app.services.job_service import JobService

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize structured logging and local storage directories on startup."""
    settings = get_settings()
    setup_logging(settings.log_level)
    settings.ensure_directories()
    logger.info(
        "VisionTrack AI backend initialized",
        extra={
            "app_env": settings.app_env,
            "device": settings.inference_device,
            "cpu_threads": settings.cpu_threads,
            "max_active_models": settings.max_active_models,
        },
    )
    yield
    job_service: JobService | None = getattr(_app.state, "job_service", None)
    if job_service is not None:
        job_service.shutdown()
        logger.info("Shut down video background job executor")

    manager: ModelManager | None = getattr(_app.state, "model_manager", None)
    if manager is not None:
        unloaded = manager.unload_all()
        if unloaded:
            logger.info("Unloaded active models on shutdown", extra={"unloaded_models": unloaded})
    logger.info("VisionTrack AI backend shutting down")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        description=(
            "Modular, CPU-optimized multi-source surveillance and computer vision API "
            "for image, video, CCTV, and drone analytics."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Frame-Width", "X-Frame-Height", "X-Frame-Count", "X-Frame-Index"],
    )

    register_exception_handlers(application)
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(media_router, prefix="/api/v1")
    application.include_router(files_router, prefix="/api/v1")
    application.include_router(image_router, prefix="/api/v1")
    application.include_router(video_router, prefix="/api/v1")
    application.include_router(tracking_router, prefix="/api/v1")
    application.include_router(target_tracking_router, prefix="/api/v1")
    application.include_router(jobs_router, prefix="/api/v1")
    application.include_router(reports_router, prefix="/api/v1")
    application.include_router(visibility_router, prefix="/api/v1")
    application.include_router(color_router, prefix="/api/v1")
    application.include_router(threats_router, prefix="/api/v1")
    application.include_router(enhancement_router, prefix="/api/v1")
    application.include_router(mediapipe_router, prefix="/api/v1")
    application.include_router(live_router, prefix="/api/v1")

    return application


app = create_app()
