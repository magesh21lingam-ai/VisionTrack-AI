"""Pure-stdlib filename sanitization, header signature checks, and image dimension parsing."""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Literal

from app.core.config import Settings
from app.core.exceptions import BadRequestError, UnsupportedMediaError

MediaType = Literal["image", "video"]

_MAX_STEM_LENGTH = 64
_UNSAFE_STEM_CHARS = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_UNDERSCORE = re.compile(r"_+")

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JPEG_SOI = b"\xff\xd8\xff"
_MKV_SIGNATURE = b"\x1a\x45\xdf\xa3"

_JPEG_SOF_MARKERS = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
_JPEG_STANDALONE_MARKERS = frozenset({0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9})


def extract_original_filename(raw_filename: str | None) -> str:
    """Strip any directory components from an uploaded filename and reject empty names."""
    if not raw_filename:
        raise BadRequestError("Uploaded file must include a non-empty filename.")

    # Split on both POSIX and Windows separators regardless of server OS.
    leaf = raw_filename.replace("\\", "/").split("/")[-1].strip()
    if not leaf or leaf in {".", ".."}:
        raise BadRequestError("Uploaded filename is invalid.")
    return leaf


def sanitize_filename_parts(raw_filename: str | None) -> tuple[str, str]:
    """Return `(sanitized_stem, lowercase_extension)` from an uploaded filename."""
    leaf = extract_original_filename(raw_filename)
    parsed = Path(leaf)
    extension = parsed.suffix.lower()
    raw_stem = parsed.stem

    cleaned = _UNSAFE_STEM_CHARS.sub("_", raw_stem)
    cleaned = _MULTI_UNDERSCORE.sub("_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "upload"
    cleaned = cleaned[:_MAX_STEM_LENGTH].rstrip("._-") or "upload"

    return cleaned, extension


def classify_extension(extension: str, settings: Settings) -> MediaType:
    """Validate extension against configured image/video allowlists."""
    ext = extension.lower()
    if not ext:
        raise UnsupportedMediaError("Uploaded file must have a supported file extension.")
    if ext in settings.allowed_image_extensions:
        return "image"
    if ext in settings.allowed_video_extensions:
        return "video"
    raise UnsupportedMediaError(
        f"Unsupported file extension '{ext}'.",
        details={
            "extension": ext,
            "allowed_image_extensions": settings.allowed_image_extensions,
            "allowed_video_extensions": settings.allowed_video_extensions,
        },
    )


def validate_magic_bytes(file_path: Path, extension: str) -> None:
    """Verify file is non-empty and its leading bytes match the claimed media extension."""
    size = file_path.stat().st_size
    if size == 0:
        raise BadRequestError("Uploaded file is empty.")

    with file_path.open("rb") as handle:
        header = handle.read(32)

    ext = extension.lower()
    if ext in {".jpg", ".jpeg"}:
        valid = header.startswith(_JPEG_SOI)
    elif ext == ".png":
        valid = header.startswith(_PNG_SIGNATURE)
    elif ext in {".mp4", ".mov"}:
        valid = len(header) >= 12 and header[4:8] == b"ftyp"
    elif ext == ".avi":
        valid = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    elif ext == ".mkv":
        valid = header.startswith(_MKV_SIGNATURE)
    else:
        raise UnsupportedMediaError(f"Unsupported file extension '{ext}'.")

    if not valid:
        raise UnsupportedMediaError(
            f"File contents do not match the '{ext}' file signature.",
            details={"extension": ext},
        )


def _extract_png_dimensions(file_path: Path) -> tuple[int, int] | tuple[None, None]:
    with file_path.open("rb") as handle:
        header = handle.read(24)

    if len(header) < 24 or not header.startswith(_PNG_SIGNATURE):
        return None, None
    if header[12:16] != b"IHDR":
        return None, None

    width, height = struct.unpack(">II", header[16:24])
    if width <= 0 or height <= 0:
        return None, None
    return int(width), int(height)


def _extract_jpeg_dimensions(file_path: Path) -> tuple[int, int] | tuple[None, None]:
    with file_path.open("rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            return None, None

        while True:
            byte = handle.read(1)
            if not byte:
                return None, None
            if byte != b"\xff":
                continue

            # Skip consecutive 0xFF fill bytes before the marker byte.
            marker_byte = handle.read(1)
            while marker_byte == b"\xff":
                marker_byte = handle.read(1)
            if not marker_byte:
                return None, None

            marker = marker_byte[0]
            if marker == 0x00:
                continue
            if marker in (0xD9, 0xDA):  # EOI or Start of Scan
                return None, None
            if marker in _JPEG_STANDALONE_MARKERS:
                continue

            length_bytes = handle.read(2)
            if len(length_bytes) < 2:
                return None, None
            segment_length = struct.unpack(">H", length_bytes)[0]
            if segment_length < 2:
                return None, None

            if marker in _JPEG_SOF_MARKERS:
                sof_header = handle.read(5)
                if len(sof_header) < 5:
                    return None, None
                _precision, height, width = struct.unpack(">BHH", sof_header)
                if width <= 0 or height <= 0:
                    return None, None
                return int(width), int(height)

            handle.seek(segment_length - 2, 1)


def extract_image_dimensions(file_path: Path, extension: str) -> tuple[int | None, int | None]:
    """Extract `(width, height)` for PNG/JPEG images using pure stdlib, or `(None, None)`."""
    ext = extension.lower()
    try:
        if ext == ".png":
            return _extract_png_dimensions(file_path)
        if ext in {".jpg", ".jpeg"}:
            return _extract_jpeg_dimensions(file_path)
    except OSError:
        return None, None
    return None, None
