"""Pydantic v2 schemas for uploaded media metadata and listings."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class MediaMetadata(BaseModel):
    """Technical metadata extracted from uploaded media without fabricating unknown fields."""

    width: int | None = Field(default=None, description="Pixel width when determinable.")
    height: int | None = Field(default=None, description="Pixel height when determinable.")
    fps: float | None = Field(default=None, description="Frames per second (populated in video stage).")
    frame_count: int | None = Field(default=None, description="Total frames (populated in video stage).")
    duration_seconds: float | None = Field(default=None, description="Duration in seconds (populated in video stage).")


class MediaRecord(BaseModel):
    """Persisted record describing an immutable uploaded image or video."""

    media_id: str = Field(description="Unique hexadecimal identifier for the uploaded media.")
    media_type: Literal["image", "video"] = Field(description="Classified media category.")
    original_filename: str = Field(description="Sanitized leaf filename provided at upload.")
    stored_filename: str = Field(description="Collision-free filename stored in uploads/.")
    content_type: str = Field(description="MIME type reported or inferred for the upload.")
    size_bytes: int = Field(ge=1, description="Exact byte size of the stored file.")
    created_at: str = Field(description="UTC creation timestamp in ISO-8601 format.")
    metadata: MediaMetadata = Field(default_factory=MediaMetadata)
    original_url: str = Field(description="API URL for retrieving the original uploaded file.")
    outputs: list[dict[str, Any] | str] = Field(
        default_factory=list,
        description="Derived output entries or URLs linked to this media.",
    )


class MediaListResponse(BaseModel):
    """Paginated list of stored media records."""

    items: list[MediaRecord] = Field(default_factory=list)
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class MediaDeleteResponse(BaseModel):
    """Outcome of deleting an uploaded media file and its metadata record."""

    deleted: bool = True
    media_id: str
    file_deleted: bool
    metadata_deleted: bool
