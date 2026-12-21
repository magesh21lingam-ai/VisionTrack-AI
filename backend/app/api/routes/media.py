"""Media upload, listing, and metadata retrieval routes mounted under `/api/v1`."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status

from app.core.config import Settings, get_settings
from app.core.exceptions import BadRequestError
from app.schemas.media import MediaDeleteResponse, MediaListResponse, MediaRecord
from app.services.storage_service import StorageService
from app.services.video_service import extract_video_frame_jpeg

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


@router.get(
    "/{media_id}/frame",
    summary="Extract a single JPEG preview frame from an uploaded video",
    description=(
        "Reads one frame from `storage/uploads/` by `frame_index` using OpenCV VideoCapture "
        "for interactive ROI selection without loading the whole video into RAM."
    ),
)
def get_video_frame(
    media_id: str,
    storage: Annotated[StorageService, Depends(get_storage_service)],
    frame_index: Annotated[int, Query(ge=0)] = 0,
) -> Response:
    """Return JPEG bytes for `frame_index` plus frame dimension/count headers."""
    record = storage.get_record(media_id)
    if record.media_type != "video":
        raise BadRequestError(
            "Video frame preview requires an uploaded video.",
            details={"media_id": media_id, "media_type": record.media_type},
        )
    upload_path = storage.resolve_file_path("uploads", record.stored_filename)
    jpeg_bytes, frame_w, frame_h, frame_count, resolved_idx = extract_video_frame_jpeg(
        upload_path,
        frame_index=frame_index,
    )
    return Response(
        content=jpeg_bytes,
        media_type="image/jpeg",
        headers={
            "X-Frame-Width": str(frame_w),
            "X-Frame-Height": str(frame_h),
            "X-Frame-Count": str(frame_count) if frame_count is not None else "unknown",
            "X-Frame-Index": str(resolved_idx),
            "Cache-Control": "no-store",
        },
    )


@router.delete(
    "/{media_id}",
    response_model=MediaDeleteResponse,
    summary="Delete an uploaded media file and metadata record",
    description=(
        "Safely deletes the stored upload inside `storage/uploads/` (if still present on disk) "
        "and removes its metadata JSON without modifying historical reports."
    ),
)
def delete_media(
    media_id: str,
    storage: Annotated[StorageService, Depends(get_storage_service)],
) -> MediaDeleteResponse:
    """Delete an uploaded media item and its metadata record cleanly."""
    return storage.delete_media(media_id)
