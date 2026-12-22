"""Human-reviewed potential-threat alert scanning and persistence service."""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from app.core.config import Settings
from app.core.exceptions import BadRequestError, ConflictError, NotFoundError, VisionTrackError
from app.schemas.analysis import (
    AlertStatus,
    ThreatAlertEvidenceResponse,
    ThreatAlertListResponse,
    ThreatAlertRecord,
    ThreatConfigResponse,
    ThreatScanRequest,
    ThreatScanResponse,
)
from app.schemas.detection import BoundingBox
from app.services.report_service import ReportService
from app.services.storage_service import StorageService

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

    def __init__(
        self,
        settings: Settings,
        report_service: ReportService,
        storage_service: StorageService | None = None,
    ) -> None:
        self._settings = settings
        self._reports = report_service
        self._storage = storage_service or StorageService(settings)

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
        """Scan an `image_detection`, `video_detection`, or `video_tracking` report for alerts."""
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
        elif report_type == "video_tracking":
            for frame in report.get("per_frame", []):
                frame_idx = frame.get("frame_index")
                ts = frame.get("timestamp_seconds")
                for track in frame.get("tracks", []):
                    candidates.append((frame_idx, ts, track))
        else:
            raise BadRequestError(
                "Threat scanning supports 'image_detection', 'video_detection', and 'video_tracking' reports only.",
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
            raw_cands = det.get("candidate_person_track_ids")
            cand_ids = (
                [int(cid) for cid in raw_cands]
                if isinstance(raw_cands, list)
                else []
            )
            raw_pbox = det.get("associated_person_bbox")
            pbox = (
                [float(coord) for coord in raw_pbox]
                if isinstance(raw_pbox, list) and len(raw_pbox) == 4
                else None
            )
            raw_pid = det.get("associated_person_track_id")
            raw_ascore = det.get("association_score")
            alert = ThreatAlertRecord(
                alert_id=uuid4().hex,
                source_report_id=source_report_id,
                media_id=media_id,
                class_name=class_name,
                confidence=round(confidence, 4),
                bbox=bbox,
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                associated_person_track_id=int(raw_pid) if raw_pid is not None else None,
                associated_person_bbox=pbox,
                association_status=det.get("association_status"),
                association_method=det.get("association_method"),
                association_score=float(raw_ascore) if raw_ascore is not None else None,
                candidate_person_track_ids=cand_ids,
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

    def _resolve_original_upload(self, media_id: str) -> tuple[Path | None, str | None]:
        """Resolve an uploaded original file safely inside `uploads/`, returning `(path, url)`."""
        try:
            record = self._storage.get_record(media_id)
            path = self._storage.resolve_file_path("uploads", record.stored_filename)
            return path, record.original_url
        except (BadRequestError, NotFoundError):
            return None, None

    def _resolve_annotated_output(self, output_url: str | None) -> tuple[Path | None, str | None]:
        """Safely resolve a report's `/api/v1/files/outputs/<name>` URL to a verified outputs file."""
        if not output_url or not isinstance(output_url, str):
            return None, None
        prefix = "/api/v1/files/outputs/"
        clean_url = output_url.split("?", 1)[0].strip()
        if not clean_url.startswith(prefix):
            return None, None
        filename = clean_url[len(prefix) :]
        try:
            path = self._storage.resolve_file_path("outputs", filename)
            return path, clean_url
        except (BadRequestError, NotFoundError):
            return None, None

    def _processing_dimensions(
        self,
        report: dict[str, Any],
        report_type: str,
    ) -> tuple[int, int] | None:
        """Infer `(width, height)` coordinate space in which report bounding boxes were recorded."""
        if report_type == "image_detection":
            w = report.get("image_width")
            h = report.get("image_height")
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                return w, h
            return None

        meta = report.get("video_metadata") or {}
        src_w = meta.get("width")
        src_h = meta.get("height")
        if isinstance(src_w, int) and isinstance(src_h, int) and src_w > 0 and src_h > 0:
            max_w = int(self._settings.video_process_max_width)
            if src_w > max_w:
                scale = max_w / float(src_w)
                return max_w, max(2, int(round(src_h * scale)))
            return src_w, src_h
        return None

    @staticmethod
    def _extract_video_props(video_path: Path) -> tuple[int | None, int | None, float | None]:
        """Read `(width, height, fps)` cleanly with `VideoCapture` and release immediately."""
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            return None, None, None
        try:
            raw_w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            raw_h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
            w = int(round(raw_w)) if math.isfinite(raw_w) and raw_w > 0 else None
            h = int(round(raw_h)) if math.isfinite(raw_h) and raw_h > 0 else None
            fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else None
            return w, h, fps
        finally:
            cap.release()

    def get_alert_evidence(self, alert_id: str) -> ThreatAlertEvidenceResponse:
        """Return read-only evidence metadata, timestamp, dimensions, and preview URLs."""
        alert = self.get_alert(alert_id)
        report = self._reports.get_report(alert.source_report_id)
        report_type = str(report.get("report_type", "unknown"))

        orig_path, orig_url = self._resolve_original_upload(alert.media_id)
        raw_out_url = report.get("output_url") or report.get("annotated_url")
        ann_path, ann_url = self._resolve_annotated_output(
            str(raw_out_url) if raw_out_url else None
        )

        if orig_path is not None:
            source_kind: Literal["original", "annotated", "missing"] = "original"
            active_path: Path | None = orig_path
        elif ann_path is not None:
            source_kind = "annotated"
            active_path = ann_path
        else:
            source_kind = "missing"
            active_path = None

        timestamp_seconds = alert.timestamp_seconds
        if timestamp_seconds is None and alert.frame_index is not None:
            for pf in report.get("per_frame", []):
                if pf.get("frame_index") == alert.frame_index and pf.get("timestamp_seconds") is not None:
                    timestamp_seconds = float(pf["timestamp_seconds"])
                    break

        frame_width: int | None = None
        frame_height: int | None = None
        if report_type == "image_detection":
            w = report.get("image_width")
            h = report.get("image_height")
            frame_width = int(w) if isinstance(w, int) and w > 0 else None
            frame_height = int(h) if isinstance(h, int) and h > 0 else None
        else:
            meta = report.get("video_metadata") or {}
            w = meta.get("width")
            h = meta.get("height")
            fps = meta.get("fps")
            frame_width = int(w) if isinstance(w, int) and w > 0 else None
            frame_height = int(h) if isinstance(h, int) and h > 0 else None
            if (
                timestamp_seconds is None
                and alert.frame_index is not None
                and isinstance(fps, (int, float))
                and math.isfinite(float(fps))
                and float(fps) > 0
            ):
                timestamp_seconds = round(float(alert.frame_index) / float(fps), 3)

        if active_path is not None and (
            frame_width is None
            or frame_height is None
            or (report_type != "image_detection" and alert.frame_index is not None and timestamp_seconds is None)
        ):
            if report_type == "image_detection" or alert.frame_index is None:
                import cv2

                img = cv2.imread(str(active_path))
                if img is not None:
                    frame_height, frame_width = int(img.shape[0]), int(img.shape[1])
            else:
                vid_w, vid_h, vid_fps = self._extract_video_props(active_path)
                if frame_width is None:
                    frame_width = vid_w
                if frame_height is None:
                    frame_height = vid_h
                if timestamp_seconds is None and vid_fps is not None and vid_fps > 0:
                    timestamp_seconds = round(float(alert.frame_index) / float(vid_fps), 3)

        return ThreatAlertEvidenceResponse(
            alert_id=alert.alert_id,
            report_id=alert.source_report_id,
            report_type=report_type,
            frame_index=alert.frame_index,
            timestamp_seconds=timestamp_seconds,
            bbox=alert.bbox,
            frame_width=frame_width,
            frame_height=frame_height,
            snapshot_url=f"/api/v1/threats/alerts/{alert.alert_id}/frame?mode=full",
            crop_url=f"/api/v1/threats/alerts/{alert.alert_id}/frame?mode=crop",
            annotated_media_url=ann_url,
            original_media_url=orig_url,
            source_kind=source_kind,
        )

    def render_alert_frame_jpeg(
        self,
        alert_id: str,
        *,
        mode: Literal["full", "crop"] = "full",
    ) -> bytes:
        """Load the exact evidence frame/image via OpenCV and render a full+box snapshot or zoomed crop."""
        import cv2

        alert = self.get_alert(alert_id)
        report = self._reports.get_report(alert.source_report_id)
        report_type = str(report.get("report_type", "unknown"))

        orig_path, _orig_url = self._resolve_original_upload(alert.media_id)
        raw_out_url = report.get("output_url") or report.get("annotated_url")
        ann_path, _ann_url = self._resolve_annotated_output(
            str(raw_out_url) if raw_out_url else None
        )

        if orig_path is not None:
            source_path = orig_path
            using_original = True
        elif ann_path is not None:
            source_path = ann_path
            using_original = False
        else:
            raise NotFoundError(
                "Visual evidence source media was not found on disk.",
                details={"alert_id": alert.alert_id},
            )

        if report_type == "image_detection" or alert.frame_index is None:
            frame_bgr = cv2.imread(str(source_path))
            if frame_bgr is None or frame_bgr.size == 0:
                raise NotFoundError("Evidence image could not be decoded.", details={"alert_id": alert.alert_id})
        else:
            target_idx = max(0, int(alert.frame_index))
            cap = cv2.VideoCapture(str(source_path))
            if not cap.isOpened():
                cap.release()
                raise NotFoundError("Evidence video stream could not be opened.", details={"alert_id": alert.alert_id})
            try:
                if target_idx > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                ok, frame_bgr = cap.read()
                if (not ok or frame_bgr is None) and 0 < target_idx <= 120:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    for _ in range(target_idx + 1):
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            break
            finally:
                cap.release()

            if not ok or frame_bgr is None or frame_bgr.size == 0:
                raise NotFoundError(
                    f"Requested evidence frame {target_idx} could not be read.",
                    details={"alert_id": alert.alert_id, "frame_index": target_idx},
                )

        img_h, img_w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        x1, y1, x2, y2 = alert.bbox.x1, alert.bbox.y1, alert.bbox.x2, alert.bbox.y2
        proc_dims = self._processing_dimensions(report, report_type)
        if using_original and proc_dims is not None:
            proc_w, proc_h = proc_dims
            if proc_w > 0 and proc_h > 0 and (proc_w != img_w or proc_h != img_h):
                sx = img_w / float(proc_w)
                sy = img_h / float(proc_h)
                x1, y1, x2, y2 = x1 * sx, y1 * sy, x2 * sx, y2 * sy

        # Safe coordinate clamping guarantees valid non-empty boxes even on OOB coords
        cx1 = max(0, min(img_w - 2, int(math.floor(min(x1, x2)))))
        cy1 = max(0, min(img_h - 2, int(math.floor(min(y1, y2)))))
        cx2 = max(cx1 + 1, min(img_w - 1, int(math.ceil(max(x1, x2)))))
        cy2 = max(cy1 + 1, min(img_h - 1, int(math.ceil(max(y1, y2)))))

        if mode == "crop":
            bw = max(1, cx2 - cx1)
            bh = max(1, cy2 - cy1)
            pad_x = max(8, int(round(bw * 0.20)))
            pad_y = max(8, int(round(bh * 0.20)))
            kx1 = max(0, cx1 - pad_x)
            ky1 = max(0, cy1 - pad_y)
            kx2 = min(img_w, cx2 + pad_x)
            ky2 = min(img_h, cy2 + pad_y)
            if (kx2 - kx1) < 16 and img_w >= 16:
                mid_x = (kx1 + kx2) // 2
                kx1 = max(0, min(img_w - 16, mid_x - 8))
                kx2 = kx1 + 16
            if (ky2 - ky1) < 16 and img_h >= 16:
                mid_y = (ky1 + ky2) // 2
                ky1 = max(0, min(img_h - 16, mid_y - 8))
                ky2 = ky1 + 16
            output_img = frame_bgr[ky1:ky2, kx1:kx2]
            if output_img.size == 0:
                raise NotFoundError("Unable to extract non-empty crop for evidence.", details={"alert_id": alert.alert_id})
        else:
            output_img = frame_bgr.copy()
            long_side = max(1, img_h, img_w)
            thickness = max(2, min(4, round(long_side / 420)))
            font_scale = max(0.42, min(0.85, long_side / 1400.0))
            txt_thick = max(1, min(2, round(long_side / 950)))

            # Optional linked-person box and connector in full frame mode only (never widens crop).
            if (
                isinstance(alert.associated_person_bbox, list)
                and len(alert.associated_person_bbox) == 4
            ):
                px_raw1, py_raw1, px_raw2, py_raw2 = alert.associated_person_bbox
                if using_original and proc_dims is not None:
                    proc_w, proc_h = proc_dims
                    if proc_w > 0 and proc_h > 0 and (proc_w != img_w or proc_h != img_h):
                        sx = img_w / float(proc_w)
                        sy = img_h / float(proc_h)
                        px_raw1, py_raw1, px_raw2, py_raw2 = (
                            px_raw1 * sx,
                            py_raw1 * sy,
                            px_raw2 * sx,
                            py_raw2 * sy,
                        )
                p_x1 = max(0, min(img_w - 2, int(math.floor(min(px_raw1, px_raw2)))))
                p_y1 = max(0, min(img_h - 2, int(math.floor(min(py_raw1, py_raw2)))))
                p_x2 = max(p_x1 + 1, min(img_w - 1, int(math.ceil(max(px_raw1, px_raw2)))))
                p_y2 = max(p_y1 + 1, min(img_h - 1, int(math.ceil(max(py_raw1, py_raw2)))))

                amber_bgr = (0, 200, 255)
                p_thick = max(1, thickness - 1)
                cv2.rectangle(output_img, (p_x1, p_y1), (p_x2, p_y2), amber_bgr, p_thick)
                wcx = max(0, min(img_w - 1, (cx1 + cx2) // 2))
                wcy = max(0, min(img_h - 1, (cy1 + cy2) // 2))
                pcx = max(0, min(img_w - 1, (p_x1 + p_x2) // 2))
                pcy = max(0, min(img_h - 1, int(round(p_y1 + 0.35 * (p_y2 - p_y1)))))
                cv2.line(output_img, (wcx, wcy), (pcx, pcy), amber_bgr, 1, cv2.LINE_AA)

                p_label = (
                    f"Possible holder P#{alert.associated_person_track_id}"
                    if alert.associated_person_track_id is not None
                    else "Possible holder"
                )
                p_scale = max(0.38, font_scale * 0.85)
                (ptw, pth), pbase = cv2.getTextSize(
                    p_label, cv2.FONT_HERSHEY_SIMPLEX, p_scale, 1
                )
                ppad_x, ppad_y = 4, 3
                ppill_w = min(img_w, ptw + 2 * ppad_x)
                ppill_h = min(img_h, pth + pbase + 2 * ppad_y)
                ppx1 = max(0, min(img_w - ppill_w, p_x1))
                ppy1 = max(0, min(img_h - ppill_h, p_y1 - ppill_h if p_y1 >= ppill_h else p_y1))
                cv2.rectangle(
                    output_img,
                    (ppx1, ppy1),
                    (ppx1 + ppill_w, ppy1 + ppill_h),
                    (28, 36, 48),
                    thickness=-1,
                )
                cv2.rectangle(
                    output_img,
                    (ppx1, ppy1),
                    (ppx1 + ppill_w, ppy1 + ppill_h),
                    amber_bgr,
                    thickness=1,
                )
                cv2.putText(
                    output_img,
                    p_label,
                    (min(img_w - 1, ppx1 + ppad_x), min(img_h - 1, ppy1 + ppad_y + pth)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    p_scale,
                    (245, 224, 150),
                    1,
                    cv2.LINE_AA,
                )

            cv2.rectangle(output_img, (cx1, cy1), (cx2, cy2), (0, 0, 230), thickness)

            conf_pct = f"{alert.confidence * 100:.1f}%"
            label = (
                f"{alert.class_name} {conf_pct} f{alert.frame_index}"
                if alert.frame_index is not None
                else f"{alert.class_name} {conf_pct}"
            )
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, txt_thick
            )
            pad_px = max(4, round(font_scale * 8))
            pad_py = max(3, round(font_scale * 6))
            pill_w = min(img_w, tw + 2 * pad_px)
            pill_h = min(img_h, th + baseline + 2 * pad_py)
            px1 = max(0, min(img_w - pill_w, cx1))
            py1 = cy1 - pill_h if cy1 - pill_h >= 0 else cy1
            py1 = max(0, min(img_h - pill_h, py1))
            px2 = px1 + pill_w
            py2 = py1 + pill_h
            cv2.rectangle(output_img, (px1, py1), (px2, py2), (0, 0, 195), thickness=-1)
            cv2.putText(
                output_img,
                label,
                (min(img_w - 1, px1 + pad_px), min(img_h - 1, py1 + pad_py + th)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                txt_thick,
                cv2.LINE_AA,
            )

        enc_ok, encoded = cv2.imencode(".jpg", output_img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not enc_ok:
            raise VisionTrackError("Failed to encode alert evidence image to JPEG.")
        return encoded.tobytes()
