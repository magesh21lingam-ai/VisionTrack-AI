"""Media upload, listing, and metadata retrieval routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Query, UploadFile, status

from app.core.config import Settings, get_settings
from app.schemas.media import MediaListResponse, MediaRecord
from app.services.storage_service import StorageService

router = APIRouter(prefix="/media", tags=["Media"])


def get_storage_service(settings: Annotated[Settings, Depends(get_settings)]) -> StorageService:
    """Provide a StorageService bound to current application settings."""
    return StorageService(settings)


@router.post(
    "/upload",
    response_model=MediaRecord,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and validate image or video media",
    description=(
        "Streams an image or video upload in chunks, enforces extension, size, and magic-byte "
        "validation, stores an immutable copy in `uploads/`, and persists metadata JSON."
    ),
)
async def upload_media(
    file: Annotated[UploadFile, File(...)],
    storage: Annotated[StorageService, Depends(get_storage_service)],
) -> MediaRecord:
    """Validate and store an uploaded image or video file."""
    return await storage.save_upload(file)


@router.get(
    "",
    response_model=MediaListResponse,
    summary="List uploaded media records",
    description="Returns paginated uploaded media records sorted newest first.",
)
def list_media(
    storage: Annotated[StorageService, Depends(get_storage_service)],
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
    media_type: Annotated[Literal["image", "video"] | None, Query()] = None,
) -> MediaListResponse:
    """List uploaded media metadata with pagination and optional media_type filter."""
    return storage.list_records(limit=limit, offset=offset, media_type=media_type)


@router.get(
    "/{media_id}",
    response_model=MediaRecord,
    summary="Get uploaded media metadata",
    description="Retrieves metadata for a single uploaded image or video by `media_id`.",
)
def get_media(
    media_id: str,
    storage: Annotated[StorageService, Depends(get_storage_service)],
) -> MediaRecord:
    """Return a single MediaRecord or 404 if not found."""
    return storage.get_record(media_id)
