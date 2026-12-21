"""Tests for deleting single persisted reports and clearing the reports store safely."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import create_app
from app.services.report_service import ReportService


def _build_reports_settings(tmp_path: Path) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=tmp_path / "models",
        max_active_models=1,
    )


@pytest.fixture
def isolated_reports_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, ReportService]]:
    test_settings = _build_reports_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(application) as client:
            yield client, test_settings, ReportService(test_settings)
    finally:
        application.dependency_overrides.clear()


def test_delete_single_report_missing_404_and_path_traversal(
    isolated_reports_app: tuple[TestClient, Settings, ReportService],
) -> None:
    client, settings, reports = isolated_reports_app

    keep_upload = settings.uploads_dir / "immutable_sample.jpg"
    keep_upload.write_bytes(b"\xff\xd8\xff\xd9")

    reports.save_report(
        "rep_keep",
        {"report_id": "rep_keep", "report_type": "image_detection", "created_at": "2026-12-19T10:00:00+00:00"},
    )
    reports.save_report(
        "rep_drop",
        {"report_id": "rep_drop", "report_type": "video_detection", "created_at": "2026-12-19T11:00:00+00:00"},
    )

    # Single delete succeeds and removes only target file
    del_res = client.delete("/api/v1/reports/rep_drop")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "report_id": "rep_drop"}
    assert not (settings.reports_dir / "rep_drop.json").exists()
    assert (settings.reports_dir / "rep_keep.json").is_file()
    assert keep_upload.read_bytes() == b"\xff\xd8\xff\xd9"

    # Deleting missing or already-deleted ID -> 404
    missing_res = client.delete("/api/v1/reports/rep_drop")
    assert missing_res.status_code == 404
    assert client.delete("/api/v1/reports/does_not_exist").status_code == 404

    # Path traversal / invalid IDs rejected safely
    assert client.delete("/api/v1/reports/..%2F.env").status_code in {400, 404}
    assert client.delete("/api/v1/reports/.hidden").status_code == 400
    assert client.delete("/api/v1/reports/..secret").status_code == 400
    assert client.delete("/api/v1/reports/bad%5Cpath").status_code == 400


def test_clear_all_reports_preserves_uploads_and_gitkeep(
    isolated_reports_app: tuple[TestClient, Settings, ReportService],
) -> None:
    client, settings, reports = isolated_reports_app

    gitkeep = settings.reports_dir / ".gitkeep"
    gitkeep.write_text("", encoding="utf-8")
    keep_upload = settings.uploads_dir / "original_video.mp4"
    keep_upload.write_bytes(b"mp4-placeholder")

    for idx in range(3):
        rid = f"rep_{idx}"
        reports.save_report(
            rid,
            {"report_id": rid, "report_type": "image_detection", "created_at": f"2026-12-19T10:0{idx}:00+00:00"},
        )

    assert client.get("/api/v1/reports").json()["total"] == 3

    clear_res = client.delete("/api/v1/reports")
    assert clear_res.status_code == 200
    assert clear_res.json() == {"cleared": True, "deleted_count": 3}

    assert client.get("/api/v1/reports").json()["total"] == 0
    assert gitkeep.is_file()
    assert keep_upload.read_bytes() == b"mp4-placeholder"

    # Second clear when empty returns deleted_count=0 cleanly
    second_clear = client.delete("/api/v1/reports")
    assert second_clear.status_code == 200
    assert second_clear.json() == {"cleared": True, "deleted_count": 0}
