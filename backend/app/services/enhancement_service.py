"""Disabled-by-default interface for optional Real-ESRGAN / GFPGAN / SAM 2 integrations."""

from __future__ import annotations

import importlib.util

from app.core.config import Settings
from app.core.exceptions import FeatureNotImplementedError
from app.schemas.analysis import EnhancementRequest, EnhancementStatusResponse
from app.services.storage_service import StorageService

_ENHANCEMENT_NOTES: list[str] = [
    "Optional heavy restoration and segmentation models (SAM 2, Real-ESRGAN, GFPGAN) are disabled by default and deferred on CPU / 8 GB RAM hardware.",
    "AI restoration can invent plausible but inaccurate visual details that were not present in the original source media.",
    "Original uploaded media in uploads/ always remains immutable and separate from any future AI-enhanced outputs.",
]


class EnhancementService:
    """Reports enhancement capability status and rejects disabled restoration requests cleanly."""

    def __init__(self, settings: Settings, storage_service: StorageService) -> None:
        self._settings = settings
        self._storage = storage_service

    def get_status(self) -> EnhancementStatusResponse:
        """Return configured feature flags, local package availability, and safety notes."""
        realesrgan_installed = (
            self._settings.enable_realesrgan
            and importlib.util.find_spec("realesrgan") is not None
        )
        gfpgan_installed = (
            self._settings.enable_gfpgan
            and importlib.util.find_spec("gfpgan") is not None
        )
        return EnhancementStatusResponse(
            sam2_enabled=self._settings.enable_sam2,
            realesrgan_enabled=self._settings.enable_realesrgan,
            gfpgan_enabled=self._settings.enable_gfpgan,
            available_locally=bool(realesrgan_installed or gfpgan_installed),
            notes=list(_ENHANCEMENT_NOTES),
        )

    def request_enhancement(self, request: EnhancementRequest) -> None:
        """Validate target media exists and raise 501 while enhancement is disabled."""
        self._storage.get_record(request.media_id)

        flag_name = (
            "ENABLE_REALESRGAN"
            if request.mode == "super_resolution"
            else "ENABLE_GFPGAN"
        )
        raise FeatureNotImplementedError(
            f"Optional enhancement mode '{request.mode}' is disabled by default ({flag_name}=false) and not integrated in this CPU phase.",
            details={"mode": request.mode, "flag": flag_name},
        )
