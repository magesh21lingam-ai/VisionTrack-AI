"""Pydantic v2 response schema for the system health endpoint."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health and runtime configuration summary for VisionTrack AI."""

    status: str = Field(default="ok", description="Service liveness status.")
    app_name: str = Field(description="Configured application display name.")
    app_env: str = Field(description="Active deployment environment.")
    device: str = Field(description="Configured inference device (cpu).")
    cpu_threads: int = Field(description="Configured CPU thread limit.")
    max_active_models: int = Field(description="Maximum models permitted in memory simultaneously.")
    loaded_models: list[str] = Field(
        default_factory=list,
        description="Names of models currently loaded in memory.",
    )
    memory_mb: float | None = Field(
        default=None,
        description="Process resident memory in MB when telemetry is available, otherwise null.",
    )
    sam2_enabled: bool = Field(default=False, description="Whether optional SAM 2 integration is enabled.")
    realesrgan_enabled: bool = Field(
        default=False,
        description="Whether optional Real-ESRGAN integration is enabled.",
    )
    gfpgan_enabled: bool = Field(default=False, description="Whether optional GFPGAN integration is enabled.")
