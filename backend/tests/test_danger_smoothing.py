"""Unit and integration tests for danger-alert smoothing: cross-class IoU dedup, hysteresis, and banner hold."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.schemas.detection import BoundingBox, DetectionItem
from app.schemas.video import VideoAnalysisRequest
from app.services.tracking_service import draw_tracking_overlay, update_danger_hysteresis_step
from app.services.video_service import (
    apply_danger_watchlist_to_items,
    dedupe_overlapping_boxes,
    evaluate_banner_hold_step,
    resolve_priority_frame_items,
)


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
    width: int = 180,
    height: int = 120,
    fps: float = 6.0,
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
            frame = np.full((height, width, 3), 195, dtype=np.uint8)
            x0 = 20 + idx * 8
            cv2.rectangle(frame, (x0, 25), (x0 + 45, 90), (30, 80, 170), thickness=-1)
            writer.write(frame)
    finally:
        writer.release()
    return target_path.read_bytes()


def _poll_until_terminal(client: TestClient, job_id: str, timeout_s: float = 15.0) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/api/v1/jobs/{job_id}")
        assert res.status_code == 200
        body = res.json()
        if body["status"] in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(0.03)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s.")


class _FakeBoxes:
    def __init__(self, rows: list[tuple[list[float], int, float]]) -> None:
        if rows:
            self.xyxy = torch.tensor([row[0] for row in rows], dtype=torch.float32)
            self.cls = torch.tensor([row[1] for row in rows], dtype=torch.float32)
            self.conf = torch.tensor([row[2] for row in rows], dtype=torch.float32)
        else:
            self.xyxy = torch.zeros((0, 4), dtype=torch.float32)
            self.cls = torch.zeros((0,), dtype=torch.float32)
            self.conf = torch.zeros((0,), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


@pytest.fixture
def isolated_smoothing_app(
    tmp_path: Path,
) -> Iterator[tuple[TestClient, Settings, ModelManager]]:
    test_settings = _build_test_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    manager = ModelManager(test_settings)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    application.dependency_overrides[get_model_manager] = lambda: manager
    try:
        with TestClient(application) as client:
            yield client, test_settings, manager
    finally:
        manager.unload_all()
        application.dependency_overrides.clear()


def test_dedupe_overlapping_boxes_collapses_synonyms_and_suppresses_low_conf_overlap() -> None:
    gun_low = DetectionItem(
        class_id=0,
        class_name="gun",
        confidence=0.115,
        bbox=BoundingBox(x1=20, y1=20, x2=100, y2=100),
        tier="low_conf",
    )
    handgun_low = DetectionItem(
        class_id=1,
        class_name="handgun",
        confidence=0.081,
        bbox=BoundingBox(x1=22, y1=22, x2=98, y2=98),  # IoU > 0.85 with gun_low
        tier="low_conf",
    )
    far_gun = DetectionItem(
        class_id=0,
        class_name="gun",
        confidence=0.140,
        bbox=BoundingBox(x1=130, y1=20, x2=180, y2=95),  # non-overlapping separate object
        tier="low_conf",
    )

    kept_low, removed_low = dedupe_overlapping_boxes([handgun_low, gun_low, far_gun], iou_threshold=0.55)
    assert removed_low == 1
    assert [(d.class_name, d.confidence) for d in kept_low] == [("gun", 0.14), ("gun", 0.115)]

    # Suppress dashed '?' box if it overlaps a primary detection with IoU >= 0.55
    primary_gun = DetectionItem(
        class_id=0,
        class_name="gun",
        confidence=0.62,
        bbox=BoundingBox(x1=20, y1=20, x2=100, y2=100),
        tier="primary",
    )
    kept_vs_pri, removed_vs_pri = dedupe_overlapping_boxes(
        [gun_low, handgun_low, far_gun],
        iou_threshold=0.55,
        reference_items=[primary_gun],
    )
    assert removed_vs_pri == 2
    assert [d.bbox.x1 for d in kept_vs_pri] == [130]


def test_bytetrack_danger_hysteresis_and_zero_ghost_boxes() -> None:
    active_danger: dict[int, int] = {}
    watchlist = frozenset({"handgun"})

    # Step 0: track #12 hits at 0.56 (>= 0.35) -> enters danger state
    track_12_high = SimpleNamespace(
        track_id=12,
        class_id=0,
        class_name="handgun",
        confidence=0.56,
        bbox=BoundingBox(x1=25, y1=25, x2=95, y2=95),
    )
    forced0, kept0 = update_danger_hysteresis_step(
        [track_12_high],
        active_danger_tracks=active_danger,
        step_index=0,
        track_buffer=5,
        danger_enabled=True,
        smooth_enabled=True,
        watchlist_set=watchlist,
        danger_min_conf=0.35,
        danger_keep_conf=0.20,
    )
    assert forced0 == frozenset()
    assert kept0 == 0
    assert active_danger == {12: 0}

    # Step 1: live track #12 dips to 0.21 (>= danger_keep_conf=0.20) -> stays highlighted red
    track_12_dip = SimpleNamespace(
        track_id=12,
        class_id=0,
        class_name="handgun",
        confidence=0.21,
        bbox=BoundingBox(x1=26, y1=25, x2=96, y2=95),
    )
    forced1, kept1 = update_danger_hysteresis_step(
        [track_12_dip],
        active_danger_tracks=active_danger,
        step_index=1,
        track_buffer=5,
        danger_enabled=True,
        smooth_enabled=True,
        watchlist_set=watchlist,
        danger_min_conf=0.35,
        danger_keep_conf=0.20,
    )
    assert forced1 == frozenset({12})
    assert kept1 == 1

    overlays, banner = apply_danger_watchlist_to_items(
        [track_12_dip],
        enabled=True,
        watchlist_set=watchlist,
        min_conf=0.35,
        img_w=180,
        img_h=120,
        include_track_id=True,
        forced_danger_track_ids=forced1,
    )
    assert banner == "POTENTIAL DANGER - VERIFY"
    assert overlays[0].is_danger_hit is True
    assert "POTENTIAL DANGER: #12 handgun 21.0%" == overlays[0].display_label

    # Step 2: no live box at all -> zero ghost boxes emitted
    forced2, kept2 = update_danger_hysteresis_step(
        [],
        active_danger_tracks=active_danger,
        step_index=2,
        track_buffer=5,
        danger_enabled=True,
        smooth_enabled=True,
        watchlist_set=watchlist,
        danger_min_conf=0.35,
        danger_keep_conf=0.20,
    )
    assert forced2 == frozenset()
    assert kept2 == 0
    empty_frame = np.full((120, 180, 3), 200, dtype=np.uint8)
    rendered_empty = draw_tracking_overlay(
        empty_frame,
        [],
        {},
        danger_enabled=True,
        danger_watchlist_set=watchlist,
        danger_min_conf=0.35,
        forced_danger_track_ids=forced2,
        force_banner=False,
    )
    assert np.array_equal(rendered_empty, empty_frame)

    # Step 9 (> track_buffer=5 unseen) -> #12 pruned cleanly
    forced_pruned, kept_pruned = update_danger_hysteresis_step(
        [track_12_dip],
        active_danger_tracks=active_danger,
        step_index=9,
        track_buffer=5,
        danger_enabled=True,
        smooth_enabled=True,
        watchlist_set=watchlist,
        danger_min_conf=0.35,
        danger_keep_conf=0.20,
    )
    assert forced_pruned == frozenset()
    assert kept_pruned == 0


def test_banner_hold_and_priority_mode_do_not_suppress_zero_hit_frames() -> None:
    hold = 0
    # Step 0: hit -> banner on, hold reset to 2
    show0, hold = evaluate_banner_hold_step(
        1, hold_remaining=hold, hold_steps=2, enabled=True, smooth_enabled=True
    )
    assert (show0, hold) == (True, 2)
    # Steps 1 & 2: 0 hits -> banner stays ON while hold decrements 2 -> 1 -> 0
    show1, hold = evaluate_banner_hold_step(
        0, hold_remaining=hold, hold_steps=2, enabled=True, smooth_enabled=True
    )
    assert (show1, hold) == (True, 1)
    show2, hold = evaluate_banner_hold_step(
        0, hold_remaining=hold, hold_steps=2, enabled=True, smooth_enabled=True
    )
    assert (show2, hold) == (True, 0)
    # Step 3: hold exhausted -> banner clears
    show3, hold = evaluate_banner_hold_step(
        0, hold_remaining=hold, hold_steps=2, enabled=True, smooth_enabled=True
    )
    assert (show3, hold) == (False, 0)

    # When 0 hits exist on a held frame, priority_only does NOT suppress normal objects
    person = SimpleNamespace(
        class_name="person",
        confidence=0.88,
        bbox=BoundingBox(x1=20, y1=20, x2=70, y2=90),
    )
    kept, priority_active = resolve_priority_frame_items(
        [person],
        priority_enabled=True,
        watchlist_set=frozenset({"knife"}),
        min_conf=0.25,
    )
    assert priority_active is False
    assert len(kept) == 1
    overlays, banner = apply_danger_watchlist_to_items(
        kept,
        enabled=True,
        watchlist_set=frozenset({"knife"}),
        min_conf=0.25,
        img_w=180,
        img_h=120,
        force_banner=True,
    )
    assert len(overlays) == 1
    assert banner == "POTENTIAL DANGER - VERIFY"


def test_e2e_danger_smoothing_validation_agnostic_nms_hysteresis_and_default_off(
    isolated_smoothing_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert VideoAnalysisRequest(media_id="m1").smooth_danger_alerts is False
    assert VideoAnalysisRequest(media_id="m1").danger_banner_hold_steps == 4

    client, settings, _manager = isolated_smoothing_app
    (settings.models_dir / "yoloe-26s-seg.pt").write_bytes(b"fake-yoloe")
    (settings.models_dir.parent / "mobileclip2_b.ts").write_bytes(b"fake-clip")
    monkeypatch.setattr("app.services.detector_loader._resolve_mobileclip_dir", lambda: settings.models_dir.parent)

    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert client.post(endpoint, json={"media_id": "m1", "danger_banner_hold_steps": -1}).status_code == 422
        assert client.post(endpoint, json={"media_id": "m1", "danger_banner_hold_steps": 16}).status_code == 422

    recorded_agnostic: list[bool | None] = []
    frame_idx = {"i": 0}

    class _FakeYOLOE:
        def __init__(self, _path: str) -> None:
            self.names = {0: "0", 1: "1"}
            self.predictor = None

        def set_classes(self, classes: list[str]) -> None:
            self.names = {idx: name for idx, name in enumerate(classes)}

        def predict(self, source: np.ndarray, **kwargs: object) -> list[SimpleNamespace]:
            recorded_agnostic.append(kwargs.get("agnostic_nms"))  # type: ignore[arg-type]
            i = frame_idx["i"]
            frame_idx["i"] += 1
            if i == 0:
                # gun primary trigger + overlapping primary synonym handgun + low-conf overlap
                rows = [
                    ([20.0, 25.0, 65.0, 90.0], 0, 0.56),   # gun primary
                    ([21.0, 25.0, 64.0, 89.0], 1, 0.42),   # overlapping primary handgun
                ]
            elif i == 1:
                # track #1 dips below danger_min_conf (0.35) to 0.21 (>= danger_keep_conf=0.18),
                # plus two overlapping low-conf synonyms (gun 0.115 + handgun 0.081)
                rows = [
                    ([26.0, 25.0, 71.0, 90.0], 0, 0.21),   # primary track #1 dip (>= conf_threshold=0.15)
                    ([100.0, 25.0, 145.0, 90.0], 0, 0.115),
                    ([101.0, 26.0, 144.0, 89.0], 1, 0.081),
                ]
            else:
                rows = []
            return [
                SimpleNamespace(
                    orig_img=source,
                    orig_shape=(source.shape[0], source.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(rows),
                )
            ]

    class _FakeTracker:
        def reset(self) -> None:
            return None

        def update(self, det_results: object, _img: object) -> np.ndarray:
            xyxy = det_results.xyxy
            confs = det_results.conf
            clss = det_results.cls
            rows = []
            for idx in range(len(xyxy)):
                x1, y1, x2, y2 = xyxy[idx].tolist()
                rows.append([x1, y1, x2, y2, 1.0, float(confs[idx]), float(clss[idx]), float(idx)])
            return np.asarray(rows, dtype=np.float32)

    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)
    monkeypatch.setattr(
        "ultralytics.trackers.byte_tracker.BYTETracker",
        lambda *_a, **_kw: _FakeTracker(),
    )

    video_bytes = _create_synthetic_mp4(tmp_path / "smooth.mp4", frame_count=3)
    upload = client.post("/api/v1/media/upload", files={"file": ("smooth.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    # 1) smooth_danger_alerts=False preserves existing behavior (no agnostic_nms, 0 dedup/hysteresis)
    off_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "detector_model": "yoloe26s",
            "custom_classes": ["gun", "handgun"],
            "use_nms": True,
            "conf_threshold": 0.15,
            "danger_highlight_enabled": True,
            "danger_watchlist": ["gun", "handgun"],
            "danger_min_conf": 0.35,
            "smooth_danger_alerts": False,
        },
    )
    assert off_res.status_code == 202
    off_done = _poll_until_terminal(client, off_res.json()["job_id"])
    assert off_done["status"] == "completed", off_done.get("error")
    assert all(val is None for val in recorded_agnostic)
    assert off_done["danger_summary"]["frames_with_hits"] == 1
    assert off_done["danger_summary"]["hysteresis_kept_hits"] == 0
    assert off_done["danger_summary"]["deduped_overlap_count"] == 0

    # 2) smooth_danger_alerts=True activates agnostic_nms, low-conf dedup, hysteresis, and banner hold
    recorded_agnostic.clear()
    frame_idx["i"] = 0
    on_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "detector_model": "yoloe26s",
            "custom_classes": ["gun", "handgun"],
            "use_nms": True,
            "conf_threshold": 0.15,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
            "danger_highlight_enabled": True,
            "danger_watchlist": ["gun", "handgun"],
            "danger_min_conf": 0.35,
            "danger_keep_conf": 0.18,
            "danger_banner_hold_steps": 3,
            "smooth_danger_alerts": True,
        },
    )
    assert on_res.status_code == 202
    on_done = _poll_until_terminal(client, on_res.json()["job_id"])
    assert on_done["status"] == "completed", on_done.get("error")
    assert on_done["smooth_danger_alerts"] is True
    assert recorded_agnostic and all(val is True for val in recorded_agnostic)

    ds = on_done["danger_summary"]
    assert ds["frames_with_hits"] == 2  # frame 0 primary trigger + frame 1 hysteresis keep
    assert ds["hysteresis_kept_hits"] == 1
    assert ds["deduped_overlap_count"] >= 2  # frame 0 low-conf vs primary + frame 1 synonym low-conf

    report = client.get(f"/api/v1/reports/{on_done['report_id']}").json()
    assert report["smooth_danger_alerts"] is True
    assert report["danger_banner_hold_steps"] == 3
    assert report["danger_keep_conf"] == pytest.approx(0.18, abs=1e-4)
    assert report["danger_summary"] == ds
