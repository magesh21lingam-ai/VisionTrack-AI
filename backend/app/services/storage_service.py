"""Local filesystem storage service for immutable uploads, metadata, and safe file serving."""

from __future__ import annotations

import logging
import mimetypes
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError, PayloadTooLargeError
from app.schemas.media import MediaDeleteResponse, MediaListResponse, MediaMetadata, MediaRecord
from app.utils.file_validation import (
    classify_extension,
    extract_image_dimensions,
    extract_original_filename,
    sanitize_filename_parts,
    validate_magic_bytes,
)

logger = logging.getLogger(__name__)

_CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MB streaming chunks
_VALID_MEDIA_ID = re.compile(r"^[a-f0-9]{32}$")
_SERVABLE_BUCKETS = frozenset({"uploads", "outputs", "reports"})


class StorageService:
    """Manages safe local media persistence, per-media metadata JSON, and path validation."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def metadata_dir(self) -> Path:
        """Directory storing per-media metadata JSON files separate from `uploads/` and `reports/`."""
        return (self._settings.storage_root / "metadata").resolve()

    def _bucket_directory(self, bucket: str) -> Path:
        if bucket not in _SERVABLE_BUCKETS:
            raise BadRequestError(
                f"Storage bucket '{bucket}' is not accessible.",
                details={"allowed_buckets": sorted(_SERVABLE_BUCKETS)},
            )
        mapping = {
            "uploads": self._settings.uploads_dir,
            "outputs": self._settings.outputs_dir,
            "reports": self._settings.reports_dir,
        }
        return mapping[bucket].resolve()

    def _ensure_storage_dirs(self) -> None:
        self._settings.ensure_directories()
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    async def save_upload(self, upload_file: UploadFile) -> MediaRecord:
        """Stream, validate, and atomically persist an uploaded image or video."""
        self._ensure_storage_dirs()

        original_leaf = extract_original_filename(upload_file.filename)
        sanitized_stem, ext = sanitize_filename_parts(original_leaf)
        media_type = classify_extension(ext, self._settings)

        max_bytes = (
            self._settings.max_image_size_bytes
            if media_type == "image"
            else self._settings.max_video_size_bytes
        )

        media_id = uuid4().hex
        stored_filename = f"{media_id}_{sanitized_stem}{ext}"
        temp_path = (self._settings.temp_dir / f"{media_id}_upload{ext}.part").resolve()
        dest_path = (self._settings.uploads_dir / stored_filename).resolve()

        total_bytes = 0
        moved_to_dest = False
        try:
            with temp_path.open("wb") as buffer:
                while True:
                    chunk = await upload_file.read(_CHUNK_SIZE_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        limit_label = (
                            f"{max_bytes // (1024 * 1024)} MB"
                            if max_bytes >= 1024 * 1024
                            else f"{max_bytes} bytes"
                        )
                        raise PayloadTooLargeError(
                            f"Uploaded {media_type} exceeds the maximum allowed size of {limit_label}.",
                            details={"max_bytes": max_bytes, "media_type": media_type},
                        )
                    buffer.write(chunk)

            validate_magic_bytes(temp_path, ext)

            if media_type == "image":
                width, height = extract_image_dimensions(temp_path, ext)
                metadata = MediaMetadata(width=width, height=height)
            else:
                # Video container parsing (fps, frame_count, duration) is deferred to Stage 4 OpenCV.
                metadata = MediaMetadata()

            if dest_path.exists():
                raise BadRequestError("Target filename collision occurred; please retry.")

            os.replace(temp_path, dest_path)
            moved_to_dest = True

            guessed_type, _ = mimetypes.guess_type(stored_filename)
            content_type = upload_file.content_type or guessed_type or "application/octet-stream"

            record = MediaRecord(
                media_id=media_id,
                media_type=media_type,
                original_filename=original_leaf,
                stored_filename=stored_filename,
                content_type=content_type,
                size_bytes=total_bytes,
                created_at=datetime.now(UTC).isoformat(),
                metadata=metadata,
                original_url=f"/api/v1/files/uploads/{stored_filename}",
                outputs=[],
            )
            self._write_metadata_record(record)
            logger.info(
                "Stored uploaded media",
                extra={
                    "media_id": media_id,
                    "media_type": media_type,
                    "size_bytes": total_bytes,
                },
            )
            return record
        except Exception:
            if moved_to_dest and dest_path.exists():
                dest_path.unlink(missing_ok=True)
            raise
        finally:
            await upload_file.close()
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def _write_metadata_record(self, record: MediaRecord) -> None:
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        target = (self.metadata_dir / f"{record.media_id}.json").resolve()
        temp_meta = (self._settings.temp_dir / f"{record.media_id}.meta.tmp").resolve()
        try:
            temp_meta.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temp_meta, target)
        finally:
            if temp_meta.exists():
                temp_meta.unlink(missing_ok=True)

    def get_record(self, media_id: str) -> MediaRecord:
        """Load a persisted MediaRecord by ID or raise NotFoundError."""
        if not _VALID_MEDIA_ID.fullmatch(media_id):
            raise NotFoundError("Media record not found.", details={"media_id": media_id})

        meta_path = (self.metadata_dir / f"{media_id}.json").resolve()
        if not meta_path.is_relative_to(self.metadata_dir) or not meta_path.is_file():
            raise NotFoundError("Media record not found.", details={"media_id": media_id})

        return MediaRecord.model_validate_json(meta_path.read_text(encoding="utf-8"))

    def update_media_metadata(
        self,
        media_id: str,
        metadata: MediaMetadata,
        output_entry: dict[str, Any] | None = None,
    ) -> MediaRecord:
        """Atomically update extracted media metadata and optional output entry without touching uploads/."""
        record = self.get_record(media_id)
        updated_outputs = list(record.outputs)
        if output_entry is not None:
            updated_outputs.append(output_entry)

        updated = record.model_copy(update={"metadata": metadata, "outputs": updated_outputs})
        self._write_metadata_record(updated)
        return updated

    def _safe_upload_candidate(self, stored_filename: str) -> Path | None:
        if (
            not stored_filename
            or "/" in stored_filename
            or "\\" in stored_filename
            or ".." in stored_filename
            or stored_filename.startswith(".")
            or Path(stored_filename).is_absolute()
        ):
            return None
        uploads_dir = self._bucket_directory("uploads")
        candidate = (uploads_dir / stored_filename).resolve()
        if not candidate.is_relative_to(uploads_dir):
            return None
        return candidate

    def list_records(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        media_type: Literal["image", "video"] | None = None,
    ) -> MediaListResponse:
        """Return paginated media records whose upload file exists on disk, newest first."""
        if not self.metadata_dir.exists():
            return MediaListResponse(items=[], total=0, limit=limit, offset=offset)

        records: list[MediaRecord] = []
        for meta_file in self.metadata_dir.glob("*.json"):
            record = MediaRecord.model_validate_json(meta_file.read_text(encoding="utf-8"))
            if media_type is not None and record.media_type != media_type:
                continue
            upload_path = self._safe_upload_candidate(record.stored_filename)
            if upload_path is None or not upload_path.is_file():
                continue
            records.append(record)

        records.sort(key=lambda item: item.created_at, reverse=True)
        total = len(records)
        paged = records[offset : offset + limit]
        return MediaListResponse(items=paged, total=total, limit=limit, offset=offset)

    def delete_media(self, media_id: str) -> MediaDeleteResponse:
        """Safely delete an uploaded file (if present) and its metadata record without touching reports."""
        if (
            not media_id
            or "/" in media_id
            or "\\" in media_id
            or ".." in media_id
            or media_id.startswith(".")
        ):
            raise BadRequestError("Invalid media_id.")

        record = self.get_record(media_id)
        upload_path = self._safe_upload_candidate(record.stored_filename)
        if upload_path is None:
            raise BadRequestError("Invalid upload file path.")

        file_deleted = False
        if upload_path.is_file():
            upload_path.unlink()
            file_deleted = True

        meta_path = (self.metadata_dir / f"{media_id}.json").resolve()
        if not meta_path.is_relative_to(self.metadata_dir):
            raise BadRequestError("Invalid metadata path.")

        metadata_deleted = False
        if meta_path.is_file():
            meta_path.unlink()
            metadata_deleted = True

        logger.info(
            "Deleted uploaded media record",
            extra={
                "media_id": media_id,
                "file_deleted": file_deleted,
                "metadata_deleted": metadata_deleted,
            },
        )
        return MediaDeleteResponse(
            deleted=True,
            media_id=media_id,
            file_deleted=file_deleted,
            metadata_deleted=metadata_deleted,
        )

    def resolve_file_path(self, bucket: str, filename: str) -> Path:
        """Resolve a downloadable/servable file inside an allowed bucket without path traversal."""
        bucket_dir = self._bucket_directory(bucket)

        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or ".." in filename
            or filename.startswith(".")
            or Path(filename).is_absolute()
        ):
            raise BadRequestError("Invalid filename requested.")

        if bucket == "uploads" and Path(filename).suffix.lower() == ".json":
            raise BadRequestError("Metadata files cannot be served from the uploads bucket.")

        candidate = (bucket_dir / filename).resolve()
        if not candidate.is_relative_to(bucket_dir):
            raise BadRequestError("Invalid file path.")
        if not candidate.is_file():
            raise NotFoundError("Requested file was not found.")

        return candidate
