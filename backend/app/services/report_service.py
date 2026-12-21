"""Local JSON persistence and retrieval for analysis reports."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.schemas.report import (
    ReportClearResponse,
    ReportDeleteResponse,
    ReportListResponse,
    ReportSummary,
)

_VALID_REPORT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ReportService:
    """Atomically stores and queries analysis reports under `settings.reports_dir`."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    @property
    def reports_dir(self) -> Path:
        return self._settings.reports_dir.resolve()

    def _validate_report_id(self, report_id: str) -> str:
        if (
            not report_id
            or "/" in report_id
            or "\\" in report_id
            or ".." in report_id
            or report_id.startswith(".")
            or not _VALID_REPORT_ID.fullmatch(report_id)
        ):
            raise BadRequestError("Invalid report identifier.")
        return report_id

    def save_report(self, report_id: str, payload: dict[str, Any]) -> Path:
        """Atomically persist a JSON report payload into `reports/`."""
        safe_id = self._validate_report_id(report_id)
        self._settings.ensure_directories()

        target_path = (self.reports_dir / f"{safe_id}.json").resolve()
        if not target_path.is_relative_to(self.reports_dir):
            raise BadRequestError("Invalid report path.")

        temp_path = (self._settings.temp_dir / f"{safe_id}.report.tmp").resolve()
        try:
            temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(temp_path, target_path)
            return target_path
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    def get_report(self, report_id: str) -> dict[str, Any]:
        """Load a persisted report dictionary by `report_id` or raise 404/400."""
        safe_id = self._validate_report_id(report_id)
        target_path = (self.reports_dir / f"{safe_id}.json").resolve()
        if not target_path.is_relative_to(self.reports_dir):
            raise BadRequestError("Invalid report path.")
        if not target_path.is_file():
            raise NotFoundError("Report not found.", details={"report_id": safe_id})

        return json.loads(target_path.read_text(encoding="utf-8"))

    def list_reports(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        report_type: str | None = None,
    ) -> ReportListResponse:
        """Return paginated report summaries ordered newest first."""
        if not self.reports_dir.exists():
            return ReportListResponse(items=[], total=0, limit=limit, offset=offset)

        summaries: list[ReportSummary] = []
        for report_file in self.reports_dir.glob("*.json"):
            data = json.loads(report_file.read_text(encoding="utf-8"))
            current_type = str(data.get("report_type", "unknown"))
            if report_type is not None and current_type != report_type:
                continue

            summaries.append(
                ReportSummary(
                    report_id=str(data.get("report_id", report_file.stem)),
                    report_type=current_type,
                    media_id=data.get("media_id"),
                    created_at=str(data.get("created_at", "")),
                    summary={
                        key: data[key]
                        for key in (
                            "detector_model",
                            "custom_classes",
                            "model_name",
                            "detection_count",
                            "class_counts",
                            "inference_ms",
                            "annotated_url",
                        )
                        if key in data
                    },
                )
            )

        summaries.sort(key=lambda item: item.created_at, reverse=True)
        total = len(summaries)
        paged = summaries[offset : offset + limit]
        return ReportListResponse(items=paged, total=total, limit=limit, offset=offset)

    def delete_report(self, report_id: str) -> ReportDeleteResponse:
        """Safely delete a single persisted report JSON inside `reports_dir`."""
        safe_id = self._validate_report_id(report_id)
        target_path = (self.reports_dir / f"{safe_id}.json").resolve()
        if not target_path.is_relative_to(self.reports_dir):
            raise BadRequestError("Invalid report path.")
        if not target_path.is_file():
            raise NotFoundError("Report not found.", details={"report_id": safe_id})

        target_path.unlink()
        return ReportDeleteResponse(deleted=True, report_id=safe_id)

    def clear_reports(self) -> ReportClearResponse:
        """Delete all persisted report `.json` files inside `reports_dir`, preserving uploads and `.gitkeep`."""
        if not self.reports_dir.exists():
            return ReportClearResponse(cleared=True, deleted_count=0)

        deleted_count = 0
        for report_file in self.reports_dir.glob("*.json"):
            resolved = report_file.resolve()
            if not resolved.is_relative_to(self.reports_dir) or not resolved.is_file():
                continue
            resolved.unlink()
            deleted_count += 1

        return ReportClearResponse(cleared=True, deleted_count=deleted_count)
