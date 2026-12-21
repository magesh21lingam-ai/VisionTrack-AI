"""Unit and integration tests for Weapon-Priority Mode, custom hex colours, and OPEN/FOLDED finger labels."""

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
from app.schemas.detection import BoundingBox
from app.schemas.mediapipe_tasks import HandDetectionItem, LandmarkPoint
from app.schemas.tracking import VideoTrackingRequest
from app.schemas.video import VideoAnalysisRequest
from app.services.mediapipe_service import MultiFingerVideoTracker
from app.services.tracking_service import draw_tracking_overlay
from app.services.video_service import resolve_priority_frame_items
from app.utils.image_ops import FINGER_LANDMARKS, match_custom_hex_colors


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


def _create_test_mp4(
    target_path: Path,
    *,
    width: int = 200,
    height: int = 120,
    fps: float = 6.0,
    frame_count: int = 3,
) -> bytes:
    writer = cv2.VideoWriter(
        str(target_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for _idx in range(frame_count):
            frame = np.full((height, width, 3), 205, dtype=np.uint8)
            # Teal car box [10, 20, 65, 95] -> #008080 (BGR: 128, 128, 0)
            cv2.rectangle(frame, (10, 20), (65, 95), (128, 128, 0), thickness=-1)
            # Blue truck box [75, 20, 130, 95] -> BGR (230, 50, 15)
            cv2.rectangle(frame, (75, 20), (130, 95), (230, 50, 15), thickness=-1)
            # Black knife box [140, 20, 190, 95] -> BGR (12, 12, 12)
            cv2.rectangle(frame, (140, 20), (190, 95), (12, 12, 12), thickness=-1)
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


def _build_synthetic_hand_px(
    *,
    finger_state_map: dict[str, str],
) -> list[tuple[float, float]]:
    """Build 21 deterministic pixel coordinates matching MediaPipe topology."""
    pts: list[tuple[float, float]] = [(300.0, 520.0)] * 21
    # Thumb
    if finger_state_map.get("thumb", "open") == "open":
        pts[1], pts[2], pts[3], pts[4] = (260.0, 490.0), (220.0, 450.0), (190.0, 415.0), (160.0, 380.0)
    else:
        pts[1], pts[2], pts[3], pts[4] = (260.0, 490.0), (235.0, 465.0), (245.0, 445.0), (350.0, 410.0)

    bases = {"index": 240.0, "middle": 285.0, "ring": 330.0, "pinky": 375.0}
    for fname, base_x in bases.items():
        mcp, pip, dip, tip = FINGER_LANDMARKS[fname]
        state = finger_state_map.get(fname, "open")
        pts[mcp] = (base_x, 380.0)
        pts[pip] = (base_x, 310.0)
        if state == "open":
            pts[dip] = (base_x, 250.0)
            pts[tip] = (base_x, 195.0)
        else:
            pts[dip] = (base_x + 12.0, 355.0)
            pts[tip] = (base_x + 20.0, 410.0)
    return pts


def _px_to_hand_item(
    pts_px: list[tuple[float, float]],
    *,
    frame_w: int = 1280,
    frame_h: int = 720,
    handedness: str = "Right",
    score: float = 0.91,
) -> HandDetectionItem:
    return HandDetectionItem(
        hand_index=0,
        handedness=handedness,
        handedness_score=score,
        landmarks=[
            LandmarkPoint(
                index=idx,
                name=f"LM_{idx}",
                x=round(pt[0] / frame_w, 5),
                y=round(pt[1] / frame_h, 5),
                z=0.0,
                px_x=int(round(pt[0])),
                px_y=int(round(pt[1])),
            )
            for idx, pt in enumerate(pts_px)
        ],
        finger_states=[],
        extended_count=0,
        extended_fingers=[],
    )


@pytest.fixture
def isolated_final_app(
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


def test_custom_hex_match_shades_neutral_and_circular_red_wrap() -> None:
    shades = [
        ("#008080", (128, 128, 0)),    # teal
        ("#800020", (32, 0, 128)),     # maroon
        ("#d4af37", (55, 175, 212)),   # gold
        ("#c0c0c0", (192, 192, 192)),  # silver (neutral ts < 45)
    ]
    for expected_hex, bgr in shades:
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[:, :] = bgr
        matched_hex, share = match_custom_hex_colors(
            frame, (10, 10, 90, 90), [expected_hex], class_name="car"
        )
        assert matched_hex == expected_hex
        assert share > 0.9

    # Silver neutral check must reject black box cleanly
    dark_frame = np.full((100, 100, 3), 10, dtype=np.uint8)
    assert match_custom_hex_colors(dark_frame, (10, 10, 90, 90), ["#c0c0c0"]) == (None, 0.0)

    # Red-wrap circular hue distance check near #ff0022 vs frame painted #e60012 (avoid uint8 underflow)
    wrap_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    wrap_frame[:, :] = (18, 0, 230)  # RGB (230, 0, 18) -> H ~ 178
    matched_wrap, share_wrap = match_custom_hex_colors(
        wrap_frame, (10, 10, 90, 90), ["#ff0022", "#008080"]
    )
    assert matched_wrap == "#ff0022"
    assert share_wrap > 0.9


def test_final_modes_schema_defaults_and_422_validation(
    isolated_final_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    vid_def = VideoAnalysisRequest(media_id="m1")
    assert vid_def.danger_priority_only is False
    assert vid_def.custom_hex_colors == []
    assert vid_def.show_folded_labels is False

    trk_auto = VideoTrackingRequest(
        media_id="m1",
        custom_hex_colors=[" #008080 ", "#008080"],
        custom_color_labels={"#008080": "teal"},
    )
    assert trk_auto.object_color_enabled is True
    assert trk_auto.custom_hex_colors == ["#008080"]
    assert trk_auto.custom_color_labels == {"#008080": "teal"}

    client, _settings, _manager = isolated_final_app
    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert client.post(endpoint, json={"media_id": "m1", "custom_hex_colors": ["blue"]}).status_code == 422
        assert client.post(endpoint, json={"media_id": "m1", "custom_hex_colors": ["#12345"]}).status_code == 422
        assert client.post(
            endpoint,
            json={"media_id": "m1", "custom_hex_colors": [f"#{i:06x}" for i in range(11)]},
        ).status_code == 422
        assert client.post(endpoint, json={"media_id": "m1", "custom_color_min_share": 0.02}).status_code == 422
        assert client.post(endpoint, json={"media_id": "m1", "custom_color_min_share": 0.95}).status_code == 422


def test_weapon_priority_helper_and_overlay_suppression() -> None:
    person = SimpleNamespace(class_name="person", confidence=0.90, bbox=BoundingBox(x1=10, y1=10, x2=60, y2=90))
    knife = SimpleNamespace(class_name="knife", confidence=0.82, bbox=BoundingBox(x1=70, y1=20, x2=110, y2=80))

    # Hit frame -> returns ONLY knife and priority_active=True
    kept, active = resolve_priority_frame_items(
        [person, knife],
        priority_enabled=True,
        watchlist_set=frozenset({"knife"}),
        min_conf=0.25,
    )
    assert active is True
    assert [item.class_name for item in kept] == ["knife"]

    # Non-hit frame -> keeps all items and priority_active=False
    kept2, active2 = resolve_priority_frame_items(
        [person],
        priority_enabled=True,
        watchlist_set=frozenset({"knife"}),
        min_conf=0.25,
    )
    assert active2 is False
    assert [item.class_name for item in kept2] == ["person"]

    # Priority mode in draw_tracking_overlay suppresses non-weapon red/blue overlays when knife present
    frame = np.full((120, 180, 3), 210, dtype=np.uint8)
    rendered = draw_tracking_overlay(
        frame,
        tracked_objects=[
            SimpleNamespace(
                track_id=1,
                class_id=0,
                class_name="person",
                confidence=0.90,
                bbox=BoundingBox(x1=10, y1=20, x2=50, y2=90),
            ),
            SimpleNamespace(
                track_id=2,
                class_id=43,
                class_name="knife",
                confidence=0.85,
                bbox=BoundingBox(x1=80, y1=20, x2=120, y2=90),
            ),
        ],
        trails={1: [(30, 55), (35, 60)], 2: [(100, 55), (105, 60)]},
        draw_trajectories=True,
        class_colors={"person": "#22c55e", "knife": "#3b82f6"},
        danger_enabled=True,
        danger_watchlist_set=frozenset({"knife"}),
        danger_min_conf=0.25,
        danger_priority_only=True,
    )
    # Person region border pixel should remain unchanged gray (210, 210, 210) because person was suppressed
    assert tuple(int(c) for c in rendered[55, 10]) == (210, 210, 210)
    # Knife border pixel should be painted red (0, 0, 230)
    assert rendered[55, 80, 2] == 230


def test_show_folded_labels_tracker_states_and_trail_reset() -> None:
    open_hand = _px_to_hand_item(
        _build_synthetic_hand_px(finger_state_map={"thumb": "open", "index": "open"})
    )
    folded_index_hand = _px_to_hand_item(
        _build_synthetic_hand_px(finger_state_map={"thumb": "open", "index": "folded"})
    )

    tracker = MultiFingerVideoTracker(
        selected_fingers=["thumb", "index"],
        selected_hand="any",
        draw_finger_trail=True,
        only_open_fingers=True,
        show_folded_labels=True,
        trail_maxlen=30,
        max_missing_steps=3,
    )

    # Frames 0 & 1: both open -> OPEN pills & trails accumulate
    tracker.update_analyzed_frame([open_hand], frame_w=1280, frame_h=720)
    tracker.update_analyzed_frame([open_hand], frame_w=1280, frame_h=720)
    items_open = {it.class_name: it for it in tracker.overlay_items()}
    assert items_open["index"].display_label == "index · OPEN"
    assert not getattr(items_open["index"], "is_muted_overlay", False)
    assert len(tracker.channels["index"].trail) == 2

    # Frames 2 & 3: index folds -> trail cleared immediately + FOLDED muted pill emitted, open_frames unchanged
    tracker.update_analyzed_frame([folded_index_hand], frame_w=1280, frame_h=720)
    tracker.update_analyzed_frame([folded_index_hand], frame_w=1280, frame_h=720)
    assert len(tracker.channels["index"].trail) == 0
    assert tracker.channels["index"].last_joint_points == []
    items_mixed = {it.class_name: it for it in tracker.overlay_items()}
    assert items_mixed["thumb"].display_label == "thumb · OPEN"
    assert items_mixed["index"].display_label == "index · FOLDED"
    assert getattr(items_mixed["index"], "is_muted_overlay", False) is True

    summary = tracker.to_summary()
    assert summary.show_folded_labels is True
    assert summary.fingers["index"].open_frames == 2
    assert summary.fingers["index"].folded_skipped_frames == 2
    assert summary.fingers["thumb"].open_frames == 4


def test_e2e_weapon_priority_custom_hex_and_bytetrack_continuity(
    isolated_final_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, _manager = isolated_final_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"fake-yolo")

    frame_counter = {"n": 0}

    class _FakeYOLO:
        def __init__(self, _path: str, **_kwargs: object) -> None:
            self.names = {0: "car", 1: "truck", 2: "knife"}
            self.predictor = None

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            idx = frame_counter["n"]
            frame_counter["n"] += 1
            # Frames 0 & 2 have knife + teal car + blue truck; Frame 1 has NO knife (car + truck only)
            rows = [
                ([10.0, 20.0, 65.0, 95.0], 0, 0.88),  # teal car (#008080)
                ([75.0, 20.0, 130.0, 95.0], 1, 0.82), # blue truck
            ]
            if idx != 1:
                rows.append(([140.0, 20.0, 190.0, 95.0], 2, 0.85))  # black knife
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
                cls_id = int(clss[idx])
                rows.append([x1, y1, x2, y2, float(cls_id + 1), float(confs[idx]), float(cls_id), float(idx)])
            return np.asarray(rows, dtype=np.float32)

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.trackers.BYTETracker", lambda *_a, **_kw: _FakeTracker())

    video_bytes = _create_test_mp4(tmp_path / "modes.mp4", frame_count=3)
    upload = client.post("/api/v1/media/upload", files={"file": ("modes.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    # Video Detection with custom_hex_colors (#008080 -> teal) + danger_priority_only=True
    vid_res = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "custom_hex_colors": ["#008080"],
            "custom_color_labels": {"#008080": "teal"},
            "danger_highlight_enabled": True,
            "danger_watchlist": ["knife"],
            "danger_priority_only": True,
        },
    )
    assert vid_res.status_code == 202
    vid_done = _poll_until_terminal(client, vid_res.json()["job_id"])
    assert vid_done["status"] == "completed", vid_done.get("error")

    assert vid_done["danger_priority_only"] is True
    assert vid_done["danger_summary"]["priority_only"] is True
    assert vid_done["danger_summary"]["frames_with_hits"] == 2
    assert vid_done["danger_summary"]["priority_suppressed_frames"] == 2

    csum = vid_done["object_color_summary"]
    assert csum["enabled"] is True
    assert csum["custom_hex_colors"] == ["#008080"]
    assert csum["custom_color_counts"] == {"teal": 3}
    assert "truck" not in csum["by_class_color"]  # blue truck filtered out, black knife preserved by safety override

    report = client.get(f"/api/v1/reports/{vid_done['report_id']}").json()
    assert report["danger_priority_only"] is True
    assert report["custom_hex_colors"] == ["#008080"]
    assert report["custom_color_labels"] == {"#008080": "teal"}
    frame0_dets = report["per_frame"][0]["detections"]
    assert frame0_dets[0]["class_name"] == "car"
    assert frame0_dets[0]["custom_color_label"] == "teal"

    # ByteTrack Tracking with danger_priority_only=True still keeps car track alive on all frames!
    frame_counter["n"] = 0
    trk_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "danger_highlight_enabled": True,
            "danger_watchlist": ["knife"],
            "danger_priority_only": True,
        },
    )
    assert trk_res.status_code == 202
    trk_done = _poll_until_terminal(client, trk_res.json()["job_id"])
    assert trk_done["status"] == "completed", trk_done.get("error")
    assert trk_done["danger_summary"]["priority_only"] is True
    assert trk_done["danger_summary"]["priority_suppressed_frames"] == 2

    trk_report = client.get(f"/api/v1/reports/{trk_done['report_id']}").json()
    track_names = sorted(t["class_name"] for t in trk_report["tracks"])
    assert track_names == ["car", "knife", "truck"]
    car_track = next(t for t in trk_report["tracks"] if t["class_name"] == "car")
    assert car_track["observation_count"] == 3
