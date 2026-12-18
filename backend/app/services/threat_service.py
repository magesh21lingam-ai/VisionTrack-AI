"""Human-reviewed potential-threat alert scanning and persistence service."""

from __future__ import annotations

import logging
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConflictError, NotFoundError
from app.schemas.analysis import (
    AlertStatus,
    ThreatAlertListResponse,
    ThreatAlertRecord,
    ThreatConfigResponse,
    ThreatScanRequest,
    ThreatScanResponse,
)
from app.schemas.detection import BoundingBox
from app.services.report_service import ReportService

logger = logging.getLogger(__name__)

_VALID_ALERT_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

DEFAULT_WATCHLIST_CLASSES: list[str] = ["knife", "scissors", "baseball bat"]

THREAT_CAVEAT = (
    "Detections are potential alerts generated from pretrained COCO classes, not confirmed "
    "threats. Human verification is required before action. Custom dangerous-object categories "
    "(e.g., firearms) require a separately trained model and labelled dataset."
)


class ThreatService:
    """Scans real detection reports for watchlist items and persists human-review alerts."""

    def __init__(self, settings: Settings, report_service: ReportService) -> None:
        self._settings = settings
        self._reports = report_service

    @property
    def alerts_dir(self) -> Path:
        return (self._settings.storage_root / "alerts").resolve()

    @staticmethod
    def get_config() -> ThreatConfigResponse:
        """Return default COCO-limited watchlist classes and safety caveat."""
        return ThreatConfigResponse(
            default_watchlist_classes=list(DEFAULT_WATCHLIST_CLASSES),
            caveat=THREAT_CAVEAT,
        )

    def _validate_alert_id(self, alert_id: str) -> str:
        if (
            not alert_id
            or "/" in alert_id
            or "\\" in alert_id
            or ".." in alert_id
            or alert_id.startswith(".")
            or not _VALID_ALERT_ID.fullmatch(alert_id)
        ):
            raise BadRequestError("Invalid threat alert identifier.")
        return alert_id

    def _save_alert(self, record: ThreatAlertRecord) -> None:
        self._settings.ensure_directories()
        self.alerts_dir.mkdir(parents=True, exist_ok=True)
        target = (self.alerts_dir / f"{record.alert_id}.json").resolve()
        if not target.is_relative_to(self.alerts_dir):
            raise BadRequestError("Invalid alert path.")

        temp_path = (self._settings.temp_dir / f"{record.alert_id}.alert.tmp").resolve()
        try:
            temp_path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temp_path, target)
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    @staticmethod
    def _dedup_key(
        *,
        source_report_id: str,
        frame_index: int | None,
        class_name: str,
        bbox: BoundingBox,
    ) -> tuple[str, int | None, str, float, float, float, float]:
        return (
            source_report_id,
            frame_index,
            class_name.lower(),
            round(bbox.x1, 1),
            round(bbox.y1, 1),
            round(bbox.x2, 1),
            round(bbox.y2, 1),
        )

    def _load_existing_alerts(self) -> list[ThreatAlertRecord]:
        if not self.alerts_dir.exists():
            return []
        records: list[ThreatAlertRecord] = []
        for alert_file in self.alerts_dir.glob("*.json"):
            records.append(ThreatAlertRecord.model_validate_json(alert_file.read_text(encoding="utf-8")))
        return records

    def scan_report(self, source_report_id: str, request: ThreatScanRequest) -> ThreatScanResponse:
        """Scan an `image_detection` or `video_detection` report and create deduplicated pending alerts."""
        report = self._reports.get_report(source_report_id)
        report_type = str(report.get("report_type", ""))
        media_id = str(report.get("media_id", ""))

        candidates: list[tuple[int | None, float | None, dict[str, Any]]] = []
        if report_type == "image_detection":
            for det in report.get("detections", []):
                candidates.append((None, None, det))
        elif report_type == "video_detection":
            for frame in report.get("per_frame", []):
                frame_idx = frame.get("frame_index")
                ts = frame.get("timestamp_seconds")
                for det in frame.get("detections", []):
                    candidates.append((frame_idx, ts, det))
        else:
            raise BadRequestError(
                "Threat scanning supports 'image_detection' and 'video_detection' reports only.",
                details={"report_type": report_type},
            )

        raw_watchlist = request.watchlist_classes or DEFAULT_WATCHLIST_CLASSES
        watchlist_display = [item.strip() for item in raw_watchlist if item.strip()]
        if not watchlist_display:
            watchlist_display = list(DEFAULT_WATCHLIST_CLASSES)
        watchlist_set = {item.lower() for item in watchlist_display}

        existing_keys = {
            self._dedup_key(
                source_report_id=alert.source_report_id,
                frame_index=alert.frame_index,
                class_name=alert.class_name,
                bbox=alert.bbox,
            )
            for alert in self._load_existing_alerts()
            if alert.source_report_id == source_report_id
        }

        created_alerts: list[ThreatAlertRecord] = []
        skipped_existing_count = 0

        for frame_index, timestamp_seconds, det in candidates:
            class_name = str(det.get("class_name", ""))
            confidence = float(det.get("confidence", 0.0))
            if class_name.lower() not in watchlist_set or confidence < request.min_confidence:
                continue

            bbox = BoundingBox.model_validate(det["bbox"])
            key = self._dedup_key(
                source_report_id=source_report_id,
                frame_index=frame_index,
                class_name=class_name,
                bbox=bbox,
            )
            if key in existing_keys:
                skipped_existing_count += 1
                continue

            existing_keys.add(key)
            alert = ThreatAlertRecord(
                alert_id=uuid4().hex,
                source_report_id=source_report_id,
                media_id=media_id,
                class_name=class_name,
                confidence=round(confidence, 4),
                bbox=bbox,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                status="pending",
                created_at=datetime.now(UTC).isoformat(),
                caveat=THREAT_CAVEAT,
            )
            self._save_alert(alert)
            created_alerts.append(alert)

        logger.info(
            "Scanned report for potential threat alerts",
            extra={
                "source_report_id": source_report_id,
                "created_count": len(created_alerts),
                "skipped_existing_count": skipped_existing_count,
            },
        )
        return ThreatScanResponse(
            source_report_id=source_report_id,
            watchlist_classes=watchlist_display,
            min_confidence=request.min_confidence,
            created_count=len(created_alerts),
            skipped_existing_count=skipped_existing_count,
            alerts=created_alerts,
            caveat=THREAT_CAVEAT,
        )

    def get_alert(self, alert_id: str) -> ThreatAlertRecord:
        """Retrieve a persisted ThreatAlertRecord or raise 400/404."""
        safe_id = self._validate_alert_id(alert_id)
        target = (self.alerts_dir / f"{safe_id}.json").resolve()
        if not target.is_relative_to(self.alerts_dir):
            raise BadRequestError("Invalid alert path.")
        if not target.is_file():
            raise NotFoundError("Threat alert not found.", details={"alert_id": safe_id})
        return ThreatAlertRecord.model_validate_json(target.read_text(encoding="utf-8"))

    def list_alerts(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: AlertStatus | None = None,
    ) -> ThreatAlertListResponse:
        """Return paginated potential-threat alerts ordered newest first."""
        alerts = self._load_existing_alerts()
        if status is not None:
            alerts = [item for item in alerts if item.status == status]
        alerts.sort(key=lambda item: item.created_at, reverse=True)
        total = len(alerts)
        return ThreatAlertListResponse(
            items=alerts[offset : offset + limit],
            total=total,
            limit=limit,
            offset=offset,
        )

    def review_alert(
        self,
        alert_id: str,
        *,
        decision: Literal["confirmed", "dismissed"],
        reviewer_name: str,
        review_note: str | None = None,
    ) -> ThreatAlertRecord:
        """Record a human operator verification decision for a pending alert."""
        clean_reviewer = reviewer_name.strip()
        if not clean_reviewer:
            raise BadRequestError("reviewer_name must not be blank.")

        alert = self.get_alert(alert_id)
        if alert.status != "pending":
            raise ConflictError(
                f"Threat alert '{alert.alert_id}' is already finalized with status '{alert.status}'.",
                details={"alert_id": alert.alert_id, "status": alert.status},
            )

        updated = alert.model_copy(
            update={
                "status": decision,
                "reviewer_name": clean_reviewer,
                "review_note": review_note,
                "reviewed_at": datetime.now(UTC).isoformat(),
            }
        )
        self._save_alert(updated)
        logger.info(
            "Recorded human review decision for threat alert",
            extra={
                "alert_id": updated.alert_id,
                "decision": decision,
                "reviewer_name": clean_reviewer,
            },
        )
        return updated
