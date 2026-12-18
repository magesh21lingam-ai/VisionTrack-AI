"""Safe file serving and download routes mounted under `/api/v1`."""

from __future__ import annotations

import mimetypes
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.services.storage_service import StorageService

router = APIRouter(prefix="/files", tags=["Files"])


_EXPLICIT_MEDIA_TYPES: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
}


def get_storage_service(settings: Annotated[Settings, Depends(get_settings)]) -> StorageService:
    """Provide a StorageService bound to current application settings."""
    return StorageService(settings)


@router.get(
    "/{bucket}/{filename}",
    summary="Serve or download stored media and reports",
    description=(
        "Serves validated files strictly from `uploads`, `outputs`, or `reports` buckets. "
        "Blocks directory traversal, hidden files, and internal temp storage."
    ),
)
def serve_file(
    bucket: str,
    filename: str,
    storage: Annotated[StorageService, Depends(get_storage_service)],
    download: Annotated[bool, Query()] = False,
) -> FileResponse:
    """Return a stored file inline or as a downloadable attachment."""
    file_path = storage.resolve_file_path(bucket, filename)
    suffix = file_path.suffix.lower()
    guessed_type, _ = mimetypes.guess_type(file_path.name)
    media_type = _EXPLICIT_MEDIA_TYPES.get(suffix) or guessed_type or "application/octet-stream"
    disposition_type = "attachment" if download else "inline"

    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=file_path.name,
        content_disposition_type=disposition_type,
    )
