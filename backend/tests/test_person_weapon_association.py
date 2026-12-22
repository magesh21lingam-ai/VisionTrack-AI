"""Unit tests for Person-to-Weapon association, temporal smoothing, sequential pass, and alert previews."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager
from app.main import create_app
from app.schemas.detection import BoundingBox
from app.schemas.media import MediaMetadata, MediaRecord
from app.schemas.tracking import VideoTrackingRequest
from app.services import tracking_service, video_service
from app.services.association_service import PersonWeaponAssociator
from app.services.report_service import ReportService
from app.services.storage_service import StorageService
from app.services.tracking_service import TrackingService
from app.services.video_service import VideoService


def _make_hand_landmarks_at(palm_xy: tuple[float, float]) -> list[tuple[float, float]]:
    """Build 21 pixel landmarks centered tightly around `palm_xy`."""
    px, py = palm_xy
    pts: list[tuple[float, float]] = [(px, py + 8.0)] * 21
    pts[0] = (px, py + 6.0)
    pts[5] = (px - 6.0, py - 4.0)
    pts[9] = (px - 2.0, py - 6.0)
    pts[13] = (px + 2.0, py - 6.0)
    pts[17] = (px + 6.0, py - 4.0)
    pts[8] = (px, py - 14.0)
    return pts


class _FakeTensor:
    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def cpu(self) -> _FakeTensor:
        return self

    def tolist(self) -> list[Any]:
        return list(self._rows)


class _FakeBoxes:
    def __init__(self, detections: list[tuple[list[float], int, float]]) -> None:
        self._detections = detections
        self.xyxy = _FakeTensor([d[0] for d in detections])
        self.cls = _FakeTensor([d[1] for d in detections])
        self.conf = _FakeTensor([d[2] for d in detections])

    def __len__(self) -> int:
        return len(self._detections)


class _SpyByteTracker:
    """Deterministic per-call tracker assigning local IDs starting at 1 per instance."""

    def __init__(self) -> None:
        self._seen: dict[int, int] = {}
        self._next_id = 1

    def update(self, boxes: Any, _frame: Any) -> np.ndarray:
        n = len(boxes)
        if n == 0:
            return np.zeros((0, 7), dtype=np.float32)
        rows = []
        for idx in range(n):
            cls_id = int(boxes.cls[idx])
            tid = self._seen.get(cls_id)
            if tid is None:
                tid = self._next_id
                self._seen[cls_id] = tid
                self._next_id += 1
            x1, y1, x2, y2 = boxes.xyxy[idx]
            rows.append([x1, y1, x2, y2, float(tid), float(boxes.conf[idx]), float(cls_id)])
        return np.asarray(rows, dtype=np.float32)


def _build_test_settings(tmp_path: Path) -> Settings:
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


def _create_synthetic_mp4(
    target_path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 5.0,
    frame_count: int = 4,
) -> bytes:
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), 160, dtype=np.uint8)
            cv2.rectangle(frame, (40 + idx * 4, 40), (140 + idx * 4, 210), (30, 60, 180), -1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _save_test_video(storage: StorageService, video_bytes: bytes, filename: str) -> Any:
    storage._settings.ensure_directories()
    storage._settings.uploads_dir.mkdir(parents=True, exist_ok=True)
    media_id = uuid4().hex
    stored_filename = f"{media_id}_{filename}"
    (storage._settings.uploads_dir / stored_filename).write_bytes(video_bytes)
    record = MediaRecord(
        media_id=media_id,
        media_type="video",
        original_filename=filename,
        stored_filename=stored_filename,
        content_type="video/mp4",
        size_bytes=len(video_bytes),
        created_at=datetime.now(UTC).isoformat(),
        metadata=MediaMetadata(),
        original_url=f"/api/v1/files/uploads/{stored_filename}",
        outputs=[],
    )
    storage._write_metadata_record(record)
    return record


def test_spatial_overlap_links_weapon_inside_person_without_hands() -> None:
    assoc = PersonWeaponAssociator(min_association_score=0.25)
    decisions = assoc.update_frame(
        frame_index=0,
        weapons=[{"track_id": 10, "class_name": "knife", "confidence": 0.85, "bbox": [90, 95, 130, 135]}],
        persons=[{"track_id": 4, "confidence": 0.92, "bbox": [60, 30, 170, 230]}],
        hands=[],
    )
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.association_status == "linked"
    assert dec.association_method == "spatial_overlap"
    assert dec.associated_person_track_id == 4
    assert dec.association_score is not None and dec.association_score >= 0.85


def test_hand_proximity_prefers_hand_owner_among_overlapping_people() -> None:
    assoc = PersonWeaponAssociator(min_association_score=0.25)
    # Weapon sits in the overlap of P#1 (large background person) and P#2, with P#2's hand right on it.
    persons = [
        {"track_id": 1, "confidence": 0.90, "bbox": [40, 20, 220, 230]},
        {"track_id": 2, "confidence": 0.91, "bbox": [110, 40, 210, 220]},
    ]
    hands = [
        {
            "landmarks": _make_hand_landmarks_at((125.0, 105.0)),
            "bbox": [112.0, 90.0, 138.0, 120.0],
        }
    ]
    weapons = [
        {"track_id": 7, "class_name": "gun", "confidence": 0.78, "bbox": [115, 92, 145, 118]}
    ]
    decisions = assoc.update_frame(
        frame_index=0,
        weapons=weapons,
        persons=persons,
        hands=hands,
    )
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.association_status == "linked"
    assert dec.association_method == "hand_proximity"
    assert dec.associated_person_track_id == 2
    assert dec.hand_anchor is not None


def test_upper_torso_proximity_fallback_when_just_outside_person_bbox() -> None:
    assoc = PersonWeaponAssociator(min_association_score=0.25)
    decisions = assoc.update_frame(
        frame_index=0,
        weapons=[{"track_id": 3, "class_name": "rifle", "confidence": 0.72, "bbox": [165, 80, 205, 105]}],
        persons=[{"track_id": 8, "confidence": 0.90, "bbox": [80, 40, 155, 220]}],
        hands=[],
    )
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.association_status == "linked"
    assert dec.association_method == "torso_proximity"
    assert dec.associated_person_track_id == 8


def test_distant_weapon_stays_unassigned() -> None:
    assoc = PersonWeaponAssociator(min_association_score=0.25)
    decisions = assoc.update_frame(
        frame_index=0,
        weapons=[{"track_id": 9, "class_name": "knife", "confidence": 0.65, "bbox": [480, 320, 520, 355]}],
        persons=[{"track_id": 2, "confidence": 0.94, "bbox": [20, 30, 110, 220]}],
        hands=[],
    )
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.association_status == "unassigned"
    assert dec.associated_person_track_id is None
    assert dec.association_method == "none"


def test_equidistant_people_without_hand_tiebreak_are_ambiguous() -> None:
    assoc = PersonWeaponAssociator(min_association_score=0.25)
    persons = [
        {"track_id": 11, "confidence": 0.90, "bbox": [40, 40, 140, 220]},
        {"track_id": 12, "confidence": 0.90, "bbox": [180, 40, 280, 220]},
    ]
    # Equidistant from both torso boxes (gap = 5px on each side)
    weapons = [
        {"track_id": 5, "class_name": "gun", "confidence": 0.80, "bbox": [145, 95, 175, 115]}
    ]
    decisions = assoc.update_frame(
        frame_index=0,
        weapons=weapons,
        persons=persons,
        hands=[],
    )
    assert len(decisions) == 1
    dec = decisions[0]
    assert dec.association_status == "ambiguous"
    assert dec.associated_person_track_id is None
    assert dec.candidate_person_track_ids == [11, 12]


def test_temporal_smoothing_resists_flip_holds_dropout_and_stops_on_weapon_drop() -> None:
    assoc = PersonWeaponAssociator(
        min_association_score=0.25,
        window_size=6,
        switch_margin=0.15,
        max_hold_steps=2,
    )
    p1 = {"track_id": 1, "confidence": 0.95, "bbox": [50, 30, 150, 230]}
    p2 = {"track_id": 2, "confidence": 0.92, "bbox": [130, 30, 230, 230]}
    weapon = {"track_id": 99, "class_name": "handgun", "confidence": 0.82, "bbox": [90, 90, 125, 115]}

    # Frames 0..2: firmly inside P#1
    for f_idx in range(3):
        dec = assoc.update_frame(frame_index=f_idx, weapons=[weapon], persons=[p1])[0]
        assert dec.associated_person_track_id == 1
        assert dec.association_status == "linked"

    # Frame 3: 1-frame flip where weapon shifts onto P#2 briefly — P#1 stays active holder
    flipped_weapon = {"track_id": 99, "class_name": "handgun", "confidence": 0.82, "bbox": [138, 90, 172, 115]}
    dec_flip = assoc.update_frame(frame_index=3, weapons=[flipped_weapon], persons=[p1, p2])[0]
    assert dec_flip.associated_person_track_id == 1

    # Frame 4: person box drops out for 1 frame -> temporal_hold keeps P#1
    dec_hold1 = assoc.update_frame(frame_index=4, weapons=[weapon], persons=[])[0]
    assert dec_hold1.association_status == "linked"
    assert dec_hold1.association_method == "temporal_hold"
    assert dec_hold1.associated_person_track_id == 1

    # Frame 5: person box drops out a 2nd consecutive frame (<= max_hold_steps)
    dec_hold2 = assoc.update_frame(frame_index=5, weapons=[weapon], persons=[])[0]
    assert dec_hold2.association_status == "linked"
    assert dec_hold2.association_method == "temporal_hold"
    assert dec_hold2.associated_person_track_id == 1

    # Frame 6: person still absent past max_hold_steps -> unassigned
    dec_expired = assoc.update_frame(frame_index=6, weapons=[weapon], persons=[])[0]
    assert dec_expired.association_status == "unassigned"
    assert dec_expired.associated_person_track_id is None

    # Re-establish lock on Frame 7, then drop the weapon on Frame 8 -> 0 outputs (no ghost boxes)
    assoc.update_frame(frame_index=7, weapons=[weapon], persons=[p1])
    dec_dropped = assoc.update_frame(frame_index=8, weapons=[], persons=[p1])
    assert dec_dropped == []
    # Reappearing weapon on Frame 9 with NO persons must NOT resurrect old hold across a weapon gap
    dec_after_drop = assoc.update_frame(frame_index=9, weapons=[weapon], persons=[])[0]
    assert dec_after_drop.association_status == "unassigned"

    summary = assoc.build_summary()
    linked_rows = [row for row in summary if row["status"] == "linked"]
    assert len(linked_rows) == 1
    assert linked_rows[0]["weapon_track_id"] == 99
    assert linked_rows[0]["weapon_class"] == "handgun"
    assert linked_rows[0]["person_track_id"] == 1
    assert linked_rows[0]["frames_linked"] == 7
    assert linked_rows[0]["primary_method"] == "spatial_overlap"
    assert linked_rows[0]["first_frame"] == 0
    assert linked_rows[0]["last_frame"] == 7
    assert linked_rows[0]["peak_score"] >= 0.85


def test_sequential_person_pass_enforces_max_active_models_1_and_avoids_id_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(test_settings)
    reports = ReportService(test_settings)
    manager = ModelManager(test_settings)

    video_bytes = _create_synthetic_mp4(tmp_path / "seq_assoc.mp4", frame_count=3)
    record = _save_test_video(storage, video_bytes, "seq_assoc.mp4")

    lifecycle_events: list[str] = []
    max_concurrent_models = 0

    class _FakeYoloeModel:
        predictor = None

        def predict(self, **_kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    names={0: "handgun"},
                    boxes=_FakeBoxes([([95.0, 95.0, 125.0, 120.0], 0, 0.88)]),
                )
            ]

    class _FakeYoloPersonModel:
        predictor = None

        def predict(self, **kwargs: Any) -> list[Any]:
            assert kwargs.get("classes") == [0]
            return [
                SimpleNamespace(
                    names={0: "person"},
                    boxes=_FakeBoxes([([60.0, 35.0, 165.0, 225.0], 0, 0.93)]),
                )
            ]

    def _fake_resolve(_settings: Settings, detector_model: str) -> Path:
        return test_settings.models_dir / f"{detector_model}.pt"

    def _fake_load(
        _settings: Settings,
        mgr: ModelManager,
        detector_model: str,
        _custom_classes: list[str] | None = None,
    ) -> tuple[Any, str, str]:
        nonlocal max_concurrent_models
        if detector_model == "yoloe26s":
            model = mgr.get_or_load(
                "yoloe26s",
                loader=lambda: lifecycle_events.append("load:yoloe26s") or _FakeYoloeModel(),
                unloader=lambda _m: lifecycle_events.append("unload:yoloe26s"),
            )
            max_concurrent_models = max(max_concurrent_models, len(mgr.loaded_models()))
            assert mgr.loaded_models() == ["yoloe26s"]
            return model, "yoloe26s", "yoloe-26s-seg.pt"

        # By the time YOLO26n loads, YOLOE-26s must already be unloaded (MAX_ACTIVE_MODELS=1).
        assert "yoloe26s" not in mgr.loaded_models()
        model = mgr.get_or_load(
            "yolo26n",
            loader=lambda: lifecycle_events.append("load:yolo26n") or _FakeYoloPersonModel(),
            unloader=lambda _m: lifecycle_events.append("unload:yolo26n"),
        )
        max_concurrent_models = max(max_concurrent_models, len(mgr.loaded_models()))
        assert mgr.loaded_models() == ["yolo26n"]
        return model, "yolo26n", "yolo26n.pt"

    monkeypatch.setattr(tracking_service, "resolve_detector_weights_path", _fake_resolve)
    monkeypatch.setattr(video_service, "resolve_detector_weights_path", _fake_resolve)
    monkeypatch.setattr(tracking_service, "load_detector_for_request", _fake_load)
    monkeypatch.setattr(video_service, "load_detector_for_request", _fake_load)
    monkeypatch.setattr(
        tracking_service, "create_bytetrack_tracker", lambda *_a, **_kw: _SpyByteTracker()
    )

    service = TrackingService(
        settings=test_settings,
        model_manager=manager,
        storage_service=storage,
        report_service=reports,
    )
    req = VideoTrackingRequest(
        media_id=record.media_id,
        detector_model="yoloe26s",
        custom_classes=["handgun"],
        danger_highlight_enabled=True,
        danger_watchlist=["handgun"],
        associate_person_weapon=True,
        include_low_conf=False,
        preferred_codec="mp4v",
    )
    cancel_event = tracking_service.threading.Event()
    outcome = service.process_video_tracking_job(req, cancel_event=cancel_event)

    assert outcome.status == "completed"
    assert outcome.person_source == "yolo26n_sequential_pass"
    assert max_concurrent_models == 1
    assert lifecycle_events == [
        "load:yoloe26s",
        "unload:yoloe26s",
        "load:yolo26n",
        "unload:yolo26n",
    ]
    assert "person_pass_ms" in outcome.stage_timings_ms
    assert len(outcome.person_weapon_associations) == 1
    link = outcome.person_weapon_associations[0]
    # Both trackers assign local ID 1, stored separately and linked without collision
    assert link["weapon_track_id"] == 1
    assert link["person_track_id"] == 1
    assert link["status"] == "linked"
    assert link["primary_method"] == "spatial_overlap"
    assert link["frames_linked"] == 3

    saved = reports.get_report(outcome.report_id or "")
    assert saved["person_source"] == "yolo26n_sequential_pass"
    first_track = saved["per_frame"][0]["tracks"][0]
    assert first_track["associated_person_track_id"] == 1
    assert first_track["association_status"] == "linked"
    assert first_track["association_method"] == "spatial_overlap"
    assert first_track["associated_person_bbox"] == [60.0, 35.0, 165.0, 225.0]


def test_primary_detector_reuse_avoids_extra_person_pass_and_supports_class_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(test_settings)
    reports = ReportService(test_settings)
    manager = ModelManager(test_settings)

    video_bytes = _create_synthetic_mp4(tmp_path / "primary_reuse.mp4", frame_count=2)
    record = _save_test_video(storage, video_bytes, "primary_reuse.mp4")

    load_calls: list[str] = []

    class _FakeYoloCocoModel:
        predictor = None

        def predict(self, **_kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    names={0: "person", 43: "knife"},
                    boxes=_FakeBoxes(
                        [
                            ([55.0, 30.0, 165.0, 225.0], 0, 0.94),
                            ([95.0, 95.0, 125.0, 125.0], 43, 0.86),
                        ]
                    ),
                )
            ]

    def _fake_resolve(_settings: Settings, detector_model: str) -> Path:
        return test_settings.models_dir / f"{detector_model}.pt"

    def _fake_load(
        _settings: Settings,
        mgr: ModelManager,
        detector_model: str,
        _custom_classes: list[str] | None = None,
    ) -> tuple[Any, str, str]:
        load_calls.append(detector_model)
        model = mgr.get_or_load(
            detector_model,
            loader=lambda: _FakeYoloCocoModel(),
            unloader=lambda _m: None,
        )
        return model, detector_model, "yolo26n.pt"

    monkeypatch.setattr(tracking_service, "resolve_detector_weights_path", _fake_resolve)
    monkeypatch.setattr(tracking_service, "load_detector_for_request", _fake_load)
    monkeypatch.setattr(
        tracking_service, "create_bytetrack_tracker", lambda *_a, **_kw: _SpyByteTracker()
    )

    service = TrackingService(
        settings=test_settings,
        model_manager=manager,
        storage_service=storage,
        report_service=reports,
    )
    req = VideoTrackingRequest(
        media_id=record.media_id,
        detector_model="yolo26n",
        class_filter=["knife"],
        associate_person_weapon=True,
        include_low_conf=False,
        preferred_codec="mp4v",
    )
    outcome = service.process_video_tracking_job(
        req, cancel_event=tracking_service.threading.Event()
    )
    assert outcome.status == "completed"
    assert outcome.person_source == "primary_detector"
    # Single pass only (no extra YOLO26n load)
    assert len(load_calls) == 1
    assert len(outcome.person_weapon_associations) == 1
    assert outcome.person_weapon_associations[0]["status"] == "linked"
    assert outcome.person_weapon_associations[0]["person_track_id"] == 1
    assert "person_pass_ms" not in outcome.stage_timings_ms


def test_video_detection_supports_associate_person_weapon_default_off_and_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    storage = StorageService(test_settings)
    reports = ReportService(test_settings)
    manager = ModelManager(test_settings)

    video_bytes = _create_synthetic_mp4(tmp_path / "vid_det.mp4", frame_count=2)
    record = _save_test_video(storage, video_bytes, "vid_det.mp4")

    class _FakeYoloCocoModel:
        predictor = None

        def predict(self, **_kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    names={0: "person", 43: "knife"},
                    boxes=_FakeBoxes(
                        [
                            ([55.0, 30.0, 165.0, 225.0], 0, 0.94),
                            ([95.0, 95.0, 125.0, 125.0], 43, 0.86),
                        ]
                    ),
                )
            ]

    monkeypatch.setattr(
        video_service,
        "resolve_detector_weights_path",
        lambda _s, m: test_settings.models_dir / f"{m}.pt",
    )
    monkeypatch.setattr(
        video_service,
        "load_detector_for_request",
        lambda _s, mgr, m, _c=None: (
            mgr.get_or_load(m, loader=lambda: _FakeYoloCocoModel(), unloader=lambda _x: None),
            m,
            "yolo26n.pt",
        ),
    )

    service = VideoService(
        settings=test_settings,
        model_manager=manager,
        storage_service=storage,
        report_service=reports,
    )
    req_default = video_service.VideoAnalysisRequest(
        media_id=record.media_id,
        include_low_conf=False,
        preferred_codec="mp4v",
    )
    assert req_default.associate_person_weapon is False
    out_default = service.process_video_job(
        req_default, cancel_event=video_service.threading.Event()
    )
    assert out_default.person_source == "none"
    assert out_default.person_weapon_associations == []

    req_enabled = video_service.VideoAnalysisRequest(
        media_id=record.media_id,
        include_low_conf=False,
        associate_person_weapon=True,
        preferred_codec="mp4v",
    )
    out_enabled = service.process_video_job(
        req_enabled, cancel_event=video_service.threading.Event()
    )
    assert out_enabled.person_source == "primary_detector"
    assert len(out_enabled.person_weapon_associations) == 1
    assert out_enabled.person_weapon_associations[0]["status"] == "linked"


def test_threat_scan_and_frame_evidence_with_and_without_association(
    tmp_path: Path,
) -> None:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    storage = StorageService(test_settings)
    reports = ReportService(test_settings)

    video_bytes = _create_synthetic_mp4(tmp_path / "alert_assoc.mp4", frame_count=4)
    record = _save_test_video(storage, video_bytes, "alert_assoc.mp4")

    legacy_report_id = "legacy_assoc_rep"
    reports.save_report(
        legacy_report_id,
        {
            "report_id": legacy_report_id,
            "report_type": "video_tracking",
            "media_id": record.media_id,
            "video_metadata": {"width": 320, "height": 240, "fps": 5.0, "frame_count": 4},
            "per_frame": [
                {
                    "frame_index": 0,
                    "timestamp_seconds": 0.0,
                    "tracks": [
                        {
                            "track_id": 1,
                            "class_id": 43,
                            "class_name": "knife",
                            "confidence": 0.85,
                            "bbox": {"x1": 90.0, "y1": 95.0, "x2": 130.0, "y2": 135.0},
                            "center_x": 110.0,
                            "center_y": 115.0,
                        }
                    ],
                }
            ],
        },
    )

    assoc_report_id = "linked_assoc_rep"
    reports.save_report(
        assoc_report_id,
        {
            "report_id": assoc_report_id,
            "report_type": "video_tracking",
            "media_id": record.media_id,
            "video_metadata": {"width": 320, "height": 240, "fps": 5.0, "frame_count": 4},
            "per_frame": [
                {
                    "frame_index": 1,
                    "timestamp_seconds": 0.2,
                    "tracks": [
                        {
                            "track_id": 2,
                            "class_id": 0,
                            "class_name": "handgun",
                            "confidence": 0.81,
                            "bbox": {"x1": 95.0, "y1": 95.0, "x2": 130.0, "y2": 125.0},
                            "center_x": 112.5,
                            "center_y": 110.0,
                            "associated_person_track_id": 4,
                            "associated_person_bbox": [55.0, 30.0, 175.0, 225.0],
                            "association_status": "linked",
                            "association_method": "spatial_overlap",
                            "association_score": 0.78,
                            "candidate_person_track_ids": [4],
                        }
                    ],
                }
            ],
        },
    )

    try:
        with TestClient(application) as client:
            legacy_scan = client.post(
                f"/api/v1/threats/scan/{legacy_report_id}",
                json={"watchlist_classes": ["knife"], "min_confidence": 0.4},
            )
            assert legacy_scan.status_code == 200
            legacy_alert = legacy_scan.json()["alerts"][0]
            assert legacy_alert["associated_person_track_id"] is None
            assert legacy_alert["association_status"] is None

            legacy_frame = client.get(
                f"/api/v1/threats/alerts/{legacy_alert['alert_id']}/frame?mode=full"
            )
            assert legacy_frame.status_code == 200
            assert legacy_frame.headers["content-type"] == "image/jpeg"

            assoc_scan = client.post(
                f"/api/v1/threats/scan/{assoc_report_id}",
                json={"watchlist_classes": ["handgun"], "min_confidence": 0.4},
            )
            assert assoc_scan.status_code == 200
            assoc_alert = assoc_scan.json()["alerts"][0]
            assert assoc_alert["associated_person_track_id"] == 4
            assert assoc_alert["associated_person_bbox"] == [55.0, 30.0, 175.0, 225.0]
            assert assoc_alert["association_status"] == "linked"
            assert assoc_alert["association_method"] == "spatial_overlap"
            assert assoc_alert["association_score"] == 0.78

            full_res = client.get(
                f"/api/v1/threats/alerts/{assoc_alert['alert_id']}/frame?mode=full"
            )
            assert full_res.status_code == 200
            assert full_res.headers["content-type"] == "image/jpeg"
            full_img = cv2.imdecode(np.frombuffer(full_res.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert full_img is not None and full_img.shape[:2] == (240, 320)

            crop_res = client.get(
                f"/api/v1/threats/alerts/{assoc_alert['alert_id']}/frame?mode=crop"
            )
            assert crop_res.status_code == 200
            crop_img = cv2.imdecode(np.frombuffer(crop_res.content, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert crop_img is not None and crop_img.shape[0] < 100
    finally:
        application.dependency_overrides.clear()
