"""Tests for Stage 2B media validation, upload storage, metadata listing, and safe file serving."""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app


def _make_minimal_png(width: int = 64, height: int = 32) -> bytes:
    """Build a minimal valid PNG header with an IHDR chunk."""
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr_chunk = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend_chunk = struct.pack(">I", 0) + b"IEND" + b"\xaeB`\x82"
    return signature + ihdr_chunk + iend_chunk


def _make_minimal_jpeg(width: int = 120, height: int = 80) -> bytes:
    """Build a minimal valid JPEG header containing SOI, SOF0 dimensions, and EOI."""
    soi = b"\xff\xd8"
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0_payload = struct.pack(">BHHB", 8, height, width, 1) + b"\x01\x11\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload
    eoi = b"\xff\xd9"
    return soi + app0 + sof0 + eoi


def _make_minimal_mp4() -> bytes:
    """Build a minimal MP4 header with `ftyp` box at byte offset 4."""
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 16


def _build_test_settings(tmp_path: Path, *, max_image_size_mb: int = 20) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=tmp_path / "models",
        max_image_size_mb=max_image_size_mb,
    )


@pytest.fixture
def isolated_client(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    """Provide a FastAPI TestClient wired to an isolated temporary storage directory."""
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as client:
        yield client, test_settings
    app.dependency_overrides.clear()


def test_upload_valid_png_extracts_dimensions_and_persists_record(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    png_bytes = _make_minimal_png(width=64, height=32)

    response = client.post(
        "/api/v1/media/upload",
        files={"file": ("../unsafe/drone frame #1.PNG", png_bytes, "image/png")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["media_type"] == "image"
    assert payload["original_filename"] == "drone frame #1.PNG"
    assert payload["stored_filename"].endswith(".png")
    assert payload["stored_filename"].startswith(payload["media_id"])
    assert payload["size_bytes"] == len(png_bytes)
    assert payload["metadata"] == {
        "width": 64,
        "height": 32,
        "fps": None,
        "frame_count": None,
        "duration_seconds": None,
    }
    assert payload["original_url"] == f"/api/v1/files/uploads/{payload['stored_filename']}"
    assert payload["outputs"] == []

    assert (settings.uploads_dir / payload["stored_filename"]).is_file()
    assert (settings.storage_root / "metadata" / f"{payload['media_id']}.json").is_file()
    assert list(settings.temp_dir.iterdir()) == []


def test_upload_valid_jpeg_extracts_dimensions(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    jpeg_bytes = _make_minimal_jpeg(width=120, height=80)

    response = client.post(
        "/api/v1/media/upload",
        files={"file": ("cctv_cam01.jpeg", jpeg_bytes, "image/jpeg")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["media_type"] == "image"
    assert payload["metadata"]["width"] == 120
    assert payload["metadata"]["height"] == 80
    assert list(settings.temp_dir.iterdir()) == []


def test_upload_valid_mp4_leaves_video_metrics_none(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    mp4_bytes = _make_minimal_mp4()

    response = client.post(
        "/api/v1/media/upload",
        files={"file": ("patrol.mp4", mp4_bytes, "video/mp4")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["media_type"] == "video"
    assert payload["metadata"] == {
        "width": None,
        "height": None,
        "fps": None,
        "frame_count": None,
        "duration_seconds": None,
    }
    assert list(settings.temp_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("filename", "content", "expected_status"),
    [
        ("spoofed.jpg", b"plain text masquerading as jpeg", 415),
        ("empty.png", b"", 400),
        ("malware.exe", b"MZ\x90\x00", 415),
        ("anim.gif", b"GIF89a\x01\x00\x01\x00", 415),
    ],
)
def test_upload_rejects_invalid_files_and_cleans_temp(
    isolated_client: tuple[TestClient, Settings],
    filename: str,
    content: bytes,
    expected_status: int,
) -> None:
    client, settings = isolated_client

    response = client.post(
        "/api/v1/media/upload",
        files={"file": (filename, content, "application/octet-stream")},
    )

    assert response.status_code == expected_status
    assert "error" in response.json()
    assert list(settings.temp_dir.iterdir()) == []
    assert list(settings.uploads_dir.iterdir()) == []


def test_upload_rejects_oversized_file_with_413_and_cleans_temp(tmp_path: Path) -> None:
    test_settings = _build_test_settings(tmp_path, max_image_size_mb=1)
    test_settings.ensure_directories()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings

    oversized_png = _make_minimal_png() + (b"\x00" * (1024 * 1024 + 64))

    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/media/upload",
                files={"file": ("huge.png", oversized_png, "image/png")},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"
    assert list(test_settings.temp_dir.iterdir()) == []
    assert list(test_settings.uploads_dir.iterdir()) == []


def test_list_and_get_media_pagination_and_404(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_client
    first = client.post(
        "/api/v1/media/upload",
        files={"file": ("img1.png", _make_minimal_png(), "image/png")},
    ).json()
    second = client.post(
        "/api/v1/media/upload",
        files={"file": ("vid1.mp4", _make_minimal_mp4(), "video/mp4")},
    ).json()
    third = client.post(
        "/api/v1/media/upload",
        files={"file": ("img2.png", _make_minimal_png(), "image/png")},
    ).json()

    page = client.get("/api/v1/media?limit=2&offset=0").json()
    assert page["total"] == 3
    assert page["limit"] == 2
    assert page["offset"] == 0
    assert [item["media_id"] for item in page["items"]] == [third["media_id"], second["media_id"]]

    images_only = client.get("/api/v1/media?media_type=image").json()
    assert images_only["total"] == 2
    assert all(item["media_type"] == "image" for item in images_only["items"])

    fetched = client.get(f"/api/v1/media/{first['media_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["media_id"] == first["media_id"]

    missing = client.get("/api/v1/media/00000000000000000000000000000000")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_serve_file_inline_and_download_headers(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_client
    png_bytes = _make_minimal_png()
    uploaded = client.post(
        "/api/v1/media/upload",
        files={"file": ("view.png", png_bytes, "image/png")},
    ).json()
    stored_filename = uploaded["stored_filename"]

    inline_res = client.get(f"/api/v1/files/uploads/{stored_filename}")
    assert inline_res.status_code == 200
    assert inline_res.content == png_bytes
    assert inline_res.headers["content-disposition"].startswith("inline;")

    download_res = client.get(f"/api/v1/files/uploads/{stored_filename}?download=true")
    assert download_res.status_code == 200
    assert download_res.content == png_bytes
    assert download_res.headers["content-disposition"].startswith("attachment;")


def test_serve_file_blocks_traversal_temp_bucket_json_and_missing(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    (settings.uploads_dir / "leak.json").write_text("{}", encoding="utf-8")
    (settings.temp_dir / "secret.txt").write_text("temp", encoding="utf-8")

    traversal_encoded = client.get("/api/v1/files/uploads/..%2F.env")
    assert traversal_encoded.status_code in {400, 404}
    assert str(settings.storage_root) not in traversal_encoded.text

    dotdot = client.get("/api/v1/files/uploads/..secret.png")
    assert dotdot.status_code == 400

    env_file = client.get("/api/v1/files/uploads/.env")
    assert env_file.status_code == 400

    temp_bucket = client.get("/api/v1/files/temp/secret.txt")
    assert temp_bucket.status_code == 400

    json_in_uploads = client.get("/api/v1/files/uploads/leak.json")
    assert json_in_uploads.status_code == 400

    missing = client.get("/api/v1/files/uploads/missing_file.png")
    assert missing.status_code == 404
    assert str(settings.uploads_dir) not in missing.text


def test_list_media_skips_orphaned_missing_uploads_without_touching_reports(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    keep = client.post(
        "/api/v1/media/upload",
        files={"file": ("keep.png", _make_minimal_png(), "image/png")},
    ).json()
    orphan = client.post(
        "/api/v1/media/upload",
        files={"file": ("orphan.png", _make_minimal_png(), "image/png")},
    ).json()

    report_path = settings.reports_dir / "historical_report.json"
    report_path.write_text('{"report_id": "historical_report"}', encoding="utf-8")

    # Simulate manual file deletion from storage/uploads/
    orphan_upload_path = settings.uploads_dir / orphan["stored_filename"]
    assert orphan_upload_path.is_file()
    orphan_upload_path.unlink()

    listing = client.get("/api/v1/media?limit=20&offset=0")
    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] == 1
    assert [item["media_id"] for item in body["items"]] == [keep["media_id"]]
    assert report_path.is_file()


def test_delete_media_removes_file_and_metadata_and_rejects_invalid_ids(
    isolated_client: tuple[TestClient, Settings],
) -> None:
    client, settings = isolated_client
    uploaded = client.post(
        "/api/v1/media/upload",
        files={"file": ("remove.png", _make_minimal_png(), "image/png")},
    ).json()
    media_id = uploaded["media_id"]
    upload_path = settings.uploads_dir / uploaded["stored_filename"]
    meta_path = settings.storage_root / "metadata" / f"{media_id}.json"
    assert upload_path.is_file()
    assert meta_path.is_file()

    del_res = client.delete(f"/api/v1/media/{media_id}")
    assert del_res.status_code == 200
    assert del_res.json() == {
        "deleted": True,
        "media_id": media_id,
        "file_deleted": True,
        "metadata_deleted": True,
    }
    assert not upload_path.exists()
    assert not meta_path.exists()
    assert client.get(f"/api/v1/media/{media_id}").status_code == 404

    # Deleting when file was already removed manually should still succeed cleanly (no 500)
    manual = client.post(
        "/api/v1/media/upload",
        files={"file": ("manual_gone.png", _make_minimal_png(), "image/png")},
    ).json()
    manual_id = manual["media_id"]
    (settings.uploads_dir / manual["stored_filename"]).unlink()
    del_manual = client.delete(f"/api/v1/media/{manual_id}")
    assert del_manual.status_code == 200
    assert del_manual.json() == {
        "deleted": True,
        "media_id": manual_id,
        "file_deleted": False,
        "metadata_deleted": True,
    }
    assert not (settings.storage_root / "metadata" / f"{manual_id}.json").exists()

    # Path traversal and invalid IDs rejected safely
    assert client.delete("/api/v1/media/..%2F.env").status_code in {400, 404}
    assert client.delete("/api/v1/media/..secret").status_code == 400
    assert client.delete("/api/v1/media/.env").status_code == 400
    assert client.delete("/api/v1/media/not-a-valid-hex-id").status_code == 404
    assert client.delete("/api/v1/media/00000000000000000000000000000000").status_code == 404
