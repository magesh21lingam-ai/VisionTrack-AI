"""Application configuration loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


def _parse_csv_list(value: Any, *, lowercase: bool = False) -> list[str]:
    """Parse a comma-separated string or iterable into a clean list of strings."""
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, (list, tuple, set)):
        items = [str(part).strip() for part in value if str(part).strip()]
    else:
        raise ValueError("Expected a comma-separated string or list of strings.")  # noqa: TRY004

    if lowercase:
        return [item.lower() for item in items]
    return items


class Settings(BaseSettings):
    """Typed runtime settings for the VisionTrack AI backend."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application & server
    app_name: str = Field(default="VisionTrack AI", min_length=1)
    app_env: str = Field(default="development", min_length=1)
    log_level: str = Field(default="INFO", min_length=1)
    api_host: str = Field(default="127.0.0.1", min_length=1)
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # Local storage paths (resolved against BACKEND_DIR when relative)
    storage_root: Path = Field(default=Path("./storage"))
    uploads_dir: Path = Field(default=Path("./storage/uploads"))
    outputs_dir: Path = Field(default=Path("./storage/outputs"))
    reports_dir: Path = Field(default=Path("./storage/reports"))
    temp_dir: Path = Field(default=Path("./storage/temp"))
    models_dir: Path = Field(default=Path("./models"))

    # Upload limits & media validation
    max_image_size_mb: int = Field(default=20, ge=1, le=500)
    max_video_size_mb: int = Field(default=250, ge=1, le=4096)
    allowed_image_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png"]
    )
    allowed_video_extensions: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [".mp4", ".avi", ".mov", ".mkv"]
    )

    # CPU & RAM optimization settings
    inference_device: str = Field(default="cpu", min_length=1)
    cpu_threads: int = Field(default=4, ge=1, le=64)
    idle_model_unload_seconds: int = Field(default=300, ge=0, le=86400)
    max_active_models: int = Field(default=1, ge=1, le=10)

    # YOLO26n & ByteTrack settings
    yolo_model_name: str = Field(default="yolo26n.pt", min_length=1)
    yolo_image_size: int = Field(default=640, ge=64, le=2048)
    yolo_confidence_threshold: float = Field(default=0.25, gt=0.0, le=1.0)
    video_process_max_width: int = Field(default=960, ge=64, le=3840)
    video_frame_stride: int = Field(default=1, ge=1, le=60)

    # MediaPipe settings
    mediapipe_hand_model: str = Field(default="hand_landmarker.task", min_length=1)
    mediapipe_face_model: str = Field(default="blaze_face_short_range.tflite", min_length=1)
    hand_max_num_hands: int = Field(default=2, ge=1, le=4)
    face_min_detection_confidence: float = Field(default=0.5, gt=0.0, le=1.0)

    # Optional heavy feature flags (disabled by default)
    enable_sam2: bool = Field(default=False)
    enable_realesrgan: bool = Field(default=False)
    enable_gfpgan: bool = Field(default=False)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _validate_cors_origins(cls, value: Any) -> list[str]:
        return _parse_csv_list(value)

    @field_validator("allowed_image_extensions", "allowed_video_extensions", mode="before")
    @classmethod
    def _validate_extensions(cls, value: Any) -> list[str]:
        extensions = _parse_csv_list(value, lowercase=True)
        return [ext if ext.startswith(".") else f".{ext}" for ext in extensions]

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, value: Any) -> str:
        level = str(value).strip().upper()
        valid_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if level not in valid_levels:
            raise ValueError(f"Unsupported LOG_LEVEL '{value}'. Expected one of {sorted(valid_levels)}.")
        return level

    @field_validator(
        "storage_root",
        "uploads_dir",
        "outputs_dir",
        "reports_dir",
        "temp_dir",
        "models_dir",
        mode="after",
    )
    @classmethod
    def _resolve_backend_path(cls, path: Path) -> Path:
        if path.is_absolute():
            return path.resolve()
        return (BACKEND_DIR / path).resolve()

    @property
    def max_image_size_bytes(self) -> int:
        """Return maximum permitted image upload size in bytes."""
        return self.max_image_size_mb * 1024 * 1024

    @property
    def max_video_size_bytes(self) -> int:
        """Return maximum permitted video upload size in bytes."""
        return self.max_video_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required local storage and model directories if they do not exist."""
        for directory in (
            self.storage_root,
            self.uploads_dir,
            self.outputs_dir,
            self.reports_dir,
            self.temp_dir,
            self.models_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
