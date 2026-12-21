"""Mocked unit tests for 1–5 finger tracking on Video Detection & ByteTrack Tracking."""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.schemas.mediapipe_tasks import HandDetectionItem, LandmarkPoint
from app.schemas.video import VideoAnalysisRequest
from app.services.mediapipe_service import MultiFingerVideoTracker, select_hand_for_finger
from app.utils.image_ops import (
    FINGER_COLORS_BGR,
    FINGER_COLORS_HEX,
    FINGER_LANDMARKS,
    FINGER_TIP_INDEX,
    compute_finger_bbox,
    evaluate_finger_open,
    extract_finger_joint_points,
    landmarks_to_pixel_coords,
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
    width: int = 160,
    height: int = 120,
    fps: float = 6.0,
    frame_count: int = 6,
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
            frame = np.full((height, width, 3), 190, dtype=np.uint8)
            x_offset = 15 + idx * 10
            cv2.rectangle(frame, (x_offset, 24), (x_offset + 34, 88), (25, 85, 175), thickness=-1)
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


def _make_norm_landmarks(x_base: float = 0.25, y_base: float = 0.35) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            x=min(0.95, x_base + (idx % 5) * 0.03),
            y=min(0.95, y_base + (idx // 5) * 0.04),
            z=-0.01 * idx,
        )
        for idx in range(21)
    ]


def _make_hand_item(
    *,
    hand_index: int = 0,
    handedness: str = "Right",
    score: float = 0.9,
    x_base: float = 0.25,
    y_base: float = 0.35,
) -> HandDetectionItem:
    raw = _make_norm_landmarks(x_base=x_base, y_base=y_base)
    lms = [
        LandmarkPoint(
            index=i,
            name=f"LM_{i}",
            x=pt.x,
            y=pt.y,
            z=pt.z,
            px_x=int(round(pt.x * 160)),
            px_y=int(round(pt.y * 120)),
        )
        for i, pt in enumerate(raw)
    ]
    return HandDetectionItem(
        hand_index=hand_index,
        handedness=handedness,
        handedness_score=score,
        landmarks=lms,
        fingers=[],
        extended_count=0,
    )


def _install_fake_mp_hands(
    monkeypatch: pytest.MonkeyPatch,
    *,
    manager: ModelManager,
    hand_schedule: list[list[tuple[str, float, list[SimpleNamespace]]]],
    events: list[str],
) -> dict[str, int]:
    counters = {"hand_inits": 0, "hand_closes": 0}

    class _FakeMPImage:
        def __init__(self, image_format: object, data: np.ndarray) -> None:
            self.image_format = image_format
            self.data = data

    class _FakeHandLandmarker:
        def __init__(self) -> None:
            self._idx = 0

        def detect(self, _mp_image: _FakeMPImage) -> SimpleNamespace:
            assert manager.loaded_models() == ["mediapipe_hand"]
            row = hand_schedule[min(self._idx, len(hand_schedule) - 1)]
            self._idx += 1
            hand_landmarks = [lms for _side, _score, lms in row]
            handedness = [
                [SimpleNamespace(category_name=side, score=score)]
                for side, score, _lms in row
            ]
            return SimpleNamespace(hand_landmarks=hand_landmarks, handedness=handedness)

        def close(self) -> None:
            counters["hand_closes"] += 1
            events.append("hand_close")

    fake_mp = ModuleType("mediapipe")
    fake_mp.ImageFormat = SimpleNamespace(SRGB="SRGB")  # type: ignore[attr-defined]
    fake_mp.Image = _FakeMPImage  # type: ignore[attr-defined]

    fake_tasks = ModuleType("mediapipe.tasks")
    fake_python = ModuleType("mediapipe.tasks.python")
    fake_python.BaseOptions = lambda model_asset_path: SimpleNamespace(  # type: ignore[attr-defined]
        model_asset_path=model_asset_path
    )

    fake_vision = ModuleType("mediapipe.tasks.python.vision")
    fake_vision.RunningMode = SimpleNamespace(IMAGE="IMAGE")  # type: ignore[attr-defined]
    fake_vision.HandLandmarkerOptions = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]

    def _create_hand_landmarker(_options: object) -> _FakeHandLandmarker:
        assert manager.loaded_models() == []
        counters["hand_inits"] += 1
        events.append("hand_init")
        return _FakeHandLandmarker()

    fake_vision.HandLandmarker = SimpleNamespace(create_from_options=_create_hand_landmarker)  # type: ignore[attr-defined]
    fake_tasks.python = fake_python  # type: ignore[attr-defined]
    fake_python.vision = fake_vision  # type: ignore[attr-defined]
    fake_mp.tasks = fake_tasks  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", fake_python)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)
    return counters


@pytest.fixture
def isolated_finger_app(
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


def test_exact_finger_landmark_mapping_and_distinct_colors() -> None:
    assert FINGER_LANDMARKS == {
        "thumb": (1, 2, 3, 4),
        "index": (5, 6, 7, 8),
        "middle": (9, 10, 11, 12),
        "ring": (13, 14, 15, 16),
        "pinky": (17, 18, 19, 20),
    }
    assert FINGER_TIP_INDEX == {
        "thumb": 4,
        "index": 8,
        "middle": 12,
        "ring": 16,
        "pinky": 20,
    }
    assert len(set(FINGER_COLORS_BGR.values())) == 5
    assert len(set(FINGER_COLORS_HEX.values())) == 5

    hand = _make_hand_item()
    for finger_name in FINGER_LANDMARKS:
        pts = extract_finger_joint_points(hand.landmarks, finger_name, frame_w=320, frame_h=240)
        assert len(pts) == 4
        tip_lm = hand.landmarks[FINGER_TIP_INDEX[finger_name]]
        assert pts[-1] == (int(round(tip_lm.x * 320)), int(round(tip_lm.y * 240)))
        bbox = compute_finger_bbox(pts, frame_w=320, frame_h=240)
        assert bbox is not None
        assert bbox.x2 > bbox.x1 and bbox.y2 > bbox.y1


def test_multi_finger_request_dedup_alias_and_validation_422(
    isolated_finger_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    # Deduplicate and preserve canonical order, including backwards-compatible `selected_finger` alias
    req = VideoAnalysisRequest(
        media_id="abc",
        selected_fingers=["pinky", "index", "pinky", "thumb"],
        selected_finger="index",
    )
    assert req.selected_fingers == ["thumb", "index", "pinky"]
    assert req.include_hands is True

    client, _settings, _manager = isolated_finger_app

    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert (
            client.post(endpoint, json={"media_id": "abc", "selected_fingers": ["palm"]}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "selected_finger": "palm"}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "selected_hand": "both"}).status_code
            == 422
        )
        assert (
            client.post(
                endpoint,
                json={"media_id": "abc", "selected_fingers": ["index"], "include_hands": False},
            ).status_code
            == 422
        )


def test_multi_finger_tracker_independent_trails_gap_reset_and_hand_filter() -> None:
    left_hand = _make_hand_item(hand_index=0, handedness="Left", score=0.72, x_base=0.15)
    right_hand = _make_hand_item(hand_index=1, handedness="Right", score=0.95, x_base=0.55)

    assert select_hand_for_finger([left_hand, right_hand], selected_hand="left") is left_hand
    assert select_hand_for_finger([left_hand, right_hand], selected_hand="right") is right_hand
    assert select_hand_for_finger([right_hand], selected_hand="left") is None

    tracker = MultiFingerVideoTracker(
        selected_fingers=["thumb", "index"],
        selected_hand="left",
        draw_finger_trail=True,
        trail_maxlen=30,
        max_missing_steps=3,
    )
    # 2 valid left-hand detections -> independent trails of length 2 with distinct tips
    tracker.update_analyzed_frame([left_hand, right_hand], frame_w=160, frame_h=120)
    tracker.update_analyzed_frame([left_hand, right_hand], frame_w=160, frame_h=120)
    assert len(tracker.channels["thumb"].trail) == 2
    assert len(tracker.channels["index"].trail) == 2
    assert tracker.channels["thumb"].trail[-1] != tracker.channels["index"].trail[-1]

    # 3 consecutive missing frames keeps trails intact
    for _ in range(3):
        tracker.update_analyzed_frame([right_hand], frame_w=160, frame_h=120)
    assert len(tracker.channels["thumb"].trail) == 2
    assert len(tracker.channels["index"].trail) == 2

    # 4th consecutive missing frame (> 3 gap) resets trails cleanly
    tracker.update_analyzed_frame([right_hand], frame_w=160, frame_h=120)
    assert len(tracker.channels["thumb"].trail) == 0
    assert len(tracker.channels["index"].trail) == 0

    # Reappears -> restarts with fresh trail length 1
    tracker.update_analyzed_frame([left_hand], frame_w=160, frame_h=120)
    assert len(tracker.channels["thumb"].trail) == 1
    assert len(tracker.channels["index"].trail) == 1

    summary = tracker.to_summary()
    assert summary.hand_filter == "left"
    assert set(summary.fingers.keys()) == {"thumb", "index"}
    for fname in ("thumb", "index"):
        assert summary.fingers[fname].frames_present == 3
        assert summary.fingers[fname].max_confidence == pytest.approx(0.72, abs=1e-4)
        assert summary.fingers[fname].trail_points == 3


def test_empty_selected_fingers_preserves_existing_behavior(
    isolated_finger_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_finger_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / settings.mediapipe_hand_model).write_bytes(b"stub-hand")

    events: list[str] = []
    _install_fake_mp_hands(
        monkeypatch,
        manager=manager,
        hand_schedule=[[("Right", 0.91, _make_norm_landmarks())]],
        events=events,
    )

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes([([15.0, 20.0, 55.0, 90.0], 0, 0.88)]))]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    video_bytes = _create_synthetic_mp4(tmp_path / "normal_hands.mp4", frame_count=2)
    upload = client.post("/api/v1/media/upload", files={"file": ("normal_hands.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    job_res = client.post(
        "/api/v1/video/analyze",
        json={"media_id": media_id, "include_hands": True, "selected_fingers": []},
    )
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert done["people_summary"]["finger_summary"] is None
    assert "hand" in done["class_colors"]

    report = client.get(f"/api/v1/reports/{done['report_id']}").json()
    assert report["selected_fingers"] == []
    assert report["people_summary"]["finger_summary"] is None


def test_bytetrack_all_five_fingers_e2e_sequential_and_excludes_from_bytetrack(
    isolated_finger_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_finger_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / settings.mediapipe_hand_model).write_bytes(b"stub-hand")

    events: list[str] = []
    # 6 frames: Left hand present on frames 0, 1, 5 (missing on 2, 3, 4; Right ignored)
    hand_schedule = [
        [("Left", 0.86, _make_norm_landmarks(0.20, 0.30)), ("Right", 0.94, _make_norm_landmarks(0.60, 0.30))],
        [("Left", 0.91, _make_norm_landmarks(0.24, 0.32))],
        [("Right", 0.92, _make_norm_landmarks(0.62, 0.32))],
        [("Right", 0.93, _make_norm_landmarks(0.64, 0.34))],
        [],
        [("Left", 0.89, _make_norm_landmarks(0.26, 0.34))],
    ]
    counters = _install_fake_mp_hands(
        monkeypatch,
        manager=manager,
        hand_schedule=hand_schedule,
        events=events,
    )

    tracker_input_counts: list[int] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            events.append("yolo_init")
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes([([15.0, 20.0, 55.0, 90.0], 0, 0.90)]))]

    class _SpyByteTracker:
        def update(self, detections: object, _img: object) -> np.ndarray:
            tracker_input_counts.append(int(len(detections.xyxy)))  # type: ignore[attr-defined]
            return np.array([[15.0, 20.0, 55.0, 90.0, 1.0, 0.90, 0.0]], dtype=np.float32)

        def reset(self) -> None:
            pass

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    from app.services import tracking_service

    monkeypatch.setattr(tracking_service, "create_bytetrack_tracker", lambda *_a, **_kw: _SpyByteTracker())

    video_bytes = _create_synthetic_mp4(tmp_path / "all_five_track.mp4", frame_count=6)
    upload = client.post("/api/v1/media/upload", files={"file": ("all_five_track.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    # Pass all 5 out of order with a duplicate; omit include_hands -> schema deduplicates + auto-enables
    job_res = client.post(
        "/api/v1/video/track",
        json={
            "media_id": media_id,
            "selected_fingers": ["pinky", "index", "thumb", "index", "ring", "middle"],
            "selected_hand": "left",
            "draw_finger_trail": True,
        },
    )
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert events == ["yolo_init", "hand_init", "hand_close"]
    assert counters["hand_inits"] == 1
    assert manager.loaded_models() == []
    assert tracker_input_counts == [1] * 6

    report = client.get(f"/api/v1/reports/{done['report_id']}").json()
    assert report["include_hands"] is True
    assert report["selected_fingers"] == ["thumb", "index", "middle", "ring", "pinky"]
    assert report["selected_hand"] == "left"
    assert report["draw_finger_trail"] is True
    assert report["unique_track_count"] == 1
    assert [t["class_name"] for t in report["tracks"]] == ["person"]

    for fname, expected_hex in FINGER_COLORS_HEX.items():
        assert report["class_colors"][fname] == expected_hex

    fs = report["people_summary"]["finger_summary"]
    assert fs["hand_filter"] == "left"
    assert fs["only_open_fingers"] is False
    assert list(fs["fingers"].keys()) == ["thumb", "index", "middle", "ring", "pinky"]
    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        stats = fs["fingers"][fname]
        assert stats["frames_present"] == 3
        assert stats["open_frames"] == 0
        assert stats["folded_skipped_frames"] == 0
        assert stats["max_confidence"] == pytest.approx(0.91, abs=1e-4)
        assert stats["trail_points"] == 3


def _build_synthetic_hand_px(
    *,
    finger_state_map: dict[str, str] | None = None,
    rotate_90_deg: bool = False,
) -> list[tuple[float, float]]:
    """Construct realistic 21-point hand pixel geometry (upright or 90-deg rotated for 1366x720)."""
    states = finger_state_map or {f: "open" for f in FINGER_LANDMARKS}
    pts: list[tuple[float, float]] = [(0.0, 0.0)] * 21
    pts[0] = (0.0, 0.0)  # wrist

    # Finger rays for index..pinky: base x offset across palm
    finger_x = {"index": -24.0, "middle": -6.0, "ring": 12.0, "pinky": 30.0}
    for fname, bx in finger_x.items():
        mcp_idx, pip_idx, dip_idx, tip_idx = FINGER_LANDMARKS[fname]
        mcp = (bx, -90.0)
        pip = (bx, -135.0)
        mode = states.get(fname, "open")
        if mode == "open":
            dip = (bx, -165.0)
            tip = (bx, -195.0)
        elif mode == "half_fold":
            # 45+45 fold: 90-deg bend at PIP sideways/forward -> bend_angle ~ 90 deg (< 140)
            dip = (bx + 25.0, -135.0)
            tip = (bx + 45.0, -120.0)
        elif mode == "hysteresis_132":
            # Interior angle at PIP == 132 deg (48 deg deflection from straight -y), long tip -> wrist_ratio >= 1.15
            rad = math.radians(48.0)
            dip = (bx + 28.0 * math.sin(rad), -135.0 - 28.0 * math.cos(rad))
            tip = (bx + 65.0 * math.sin(rad), -135.0 - 65.0 * math.cos(rad))
        else:  # curled tight toward palm
            dip = (bx, -110.0)
            tip = (bx, -75.0)
        pts[mcp_idx] = mcp
        pts[pip_idx] = pip
        pts[dip_idx] = dip
        pts[tip_idx] = tip

    # Thumb relative to wrist (0,0) and pinky_mcp (30, -90)
    pts[1] = (-30.0, -25.0)
    pts[2] = (-48.0, -55.0)
    thumb_mode = states.get("thumb", "open")
    if thumb_mode == "open":
        pts[3] = (-68.0, -82.0)
        pts[4] = (-88.0, -110.0)  # straight out left/up -> ip_angle ~ 179 deg, high pinky & wrist ratios
    else:  # tucked across palm toward pinky_mcp (30, -90)
        pts[3] = (-25.0, -78.0)
        pts[4] = (18.0, -86.0)

    cx, cy = 680.0, 420.0
    transformed: list[tuple[float, float]] = []
    for px, py in pts:
        if rotate_90_deg:
            rx, ry = -py, px
            transformed.append((cx + rx, cy + ry))
        else:
            transformed.append((cx + px, cy + py))
    return transformed


def _px_to_hand_item(
    pts_px: list[tuple[float, float]],
    *,
    width: int = 1366,
    height: int = 720,
    handedness: str = "Right",
    score: float = 0.92,
) -> HandDetectionItem:
    lms = [
        LandmarkPoint(
            index=i,
            name=f"LM_{i}",
            x=pt[0] / width,
            y=pt[1] / height,
            z=0.0,
            px_x=int(round(pt[0])),
            px_y=int(round(pt[1])),
        )
        for i, pt in enumerate(pts_px)
    ]
    return HandDetectionItem(
        hand_index=0,
        handedness=handedness,
        handedness_score=score,
        landmarks=lms,
        fingers=[],
        extended_count=0,
    )


def test_evaluate_finger_open_orientation_invariant_fold_thumb_and_hysteresis() -> None:
    # Upright open & 90-degree rotated sideways on 1366x720 aspect ratio
    open_upright = _build_synthetic_hand_px(rotate_90_deg=False)
    open_rotated = _build_synthetic_hand_px(rotate_90_deg=True)
    # Also verify round-trip normalized -> pixel conversion on 1366x720 keeps orientation invariance
    rotated_hand_item = _px_to_hand_item(open_rotated, width=1366, height=720)
    roundtrip_px = landmarks_to_pixel_coords(
        rotated_hand_item.landmarks, frame_w=1366, frame_h=720
    )

    for fname in FINGER_LANDMARKS:
        assert evaluate_finger_open(open_upright, fname, was_open=False) is True
        assert evaluate_finger_open(open_rotated, fname, was_open=False) is True
        assert evaluate_finger_open(roundtrip_px, fname, was_open=False) is True

    # Half-folded (45+45) & curled fingers + tucked thumb
    folded = _build_synthetic_hand_px(
        finger_state_map={
            "thumb": "folded",
            "index": "half_fold",
            "middle": "half_fold",
            "ring": "curled",
            "pinky": "curled",
        }
    )
    for fname in FINGER_LANDMARKS:
        assert evaluate_finger_open(folded, fname, was_open=False) is False
        assert evaluate_finger_open(folded, fname, was_open=True) is False

    # Degenerate zero-length vectors return False cleanly instead of dividing by zero
    degenerate = [(100.0, 100.0)] * 21
    for fname in FINGER_LANDMARKS:
        assert evaluate_finger_open(degenerate, fname, was_open=False) is False
        assert evaluate_finger_open(degenerate, fname, was_open=True) is False

    # Hysteresis: bend_angle = 132 deg stays True if was_open=True, stays False if was_open=False
    boundary = _build_synthetic_hand_px(finger_state_map={"index": "hysteresis_132"})
    assert evaluate_finger_open(boundary, "index", was_open=False) is False
    assert evaluate_finger_open(boundary, "index", was_open=True) is True


def test_only_open_fingers_open_fold_reopen_clears_trail_no_jump() -> None:
    open_hand = _px_to_hand_item(_build_synthetic_hand_px(finger_state_map={"thumb": "open", "index": "open"}))
    folded_index_hand = _px_to_hand_item(
        _build_synthetic_hand_px(finger_state_map={"thumb": "open", "index": "half_fold"})
    )
    shifted_reopen_px = [(x + 180.0, y + 60.0) for (x, y) in _build_synthetic_hand_px(finger_state_map={"thumb": "open", "index": "open"})]
    reopen_hand = _px_to_hand_item(shifted_reopen_px)

    tracker = MultiFingerVideoTracker(
        selected_fingers=["thumb", "index"],
        selected_hand="any",
        draw_finger_trail=True,
        only_open_fingers=True,
        trail_maxlen=30,
        max_missing_steps=3,
    )

    # Frame 0 & 1: both thumb and index open -> highlighted + trailed
    tracker.update_analyzed_frame([open_hand], frame_w=1366, frame_h=720)
    tracker.update_analyzed_frame([open_hand], frame_w=1366, frame_h=720)
    assert len(tracker.channels["index"].trail) == 2
    assert len(tracker.channels["thumb"].trail) == 2
    assert {item.class_name for item in tracker.overlay_items()} == {"thumb", "index"}

    # Frame 2 & 3: index folds while thumb stays open -> index overlay skipped & trail cleared immediately
    tracker.update_analyzed_frame([folded_index_hand], frame_w=1366, frame_h=720)
    assert len(tracker.channels["index"].trail) == 0
    assert {item.class_name for item in tracker.overlay_items()} == {"thumb"}
    tracker.update_analyzed_frame([folded_index_hand], frame_w=1366, frame_h=720)
    assert len(tracker.channels["index"].trail) == 0

    # Frame 4: index reopens at new location -> starts fresh trail of length 1 (no old points / jump line)
    tracker.update_analyzed_frame([reopen_hand], frame_w=1366, frame_h=720)
    assert len(tracker.channels["index"].trail) == 1
    assert {item.class_name for item in tracker.overlay_items()} == {"thumb", "index"}

    summary = tracker.to_summary()
    assert summary.only_open_fingers is True
    assert summary.fingers["index"].open_frames == 3
    assert summary.fingers["index"].frames_present == 3
    assert summary.fingers["index"].folded_skipped_frames == 2
    assert summary.fingers["index"].trail_points == 3
    assert summary.fingers["thumb"].open_frames == 5
    assert summary.fingers["thumb"].folded_skipped_frames == 0


def test_video_analyze_only_open_fingers_e2e_persistence(
    isolated_finger_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_finger_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / settings.mediapipe_hand_model).write_bytes(b"stub-hand")

    open_lms = [
        SimpleNamespace(x=pt[0] / 1366.0, y=pt[1] / 720.0, z=0.0)
        for pt in _build_synthetic_hand_px(finger_state_map={"index": "open", "thumb": "open"})
    ]
    folded_lms = [
        SimpleNamespace(x=pt[0] / 1366.0, y=pt[1] / 720.0, z=0.0)
        for pt in _build_synthetic_hand_px(finger_state_map={"index": "half_fold", "thumb": "open"})
    ]

    events: list[str] = []
    _install_fake_mp_hands(
        monkeypatch,
        manager=manager,
        hand_schedule=[
            [("Right", 0.90, open_lms)],
            [("Right", 0.89, folded_lms)],
            [("Right", 0.93, open_lms)],
        ],
        events=events,
    )

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes([([10.0, 20.0, 50.0, 90.0], 0, 0.85)]))]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    video_bytes = _create_synthetic_mp4(tmp_path / "open_filter.mp4", frame_count=3)
    upload = client.post("/api/v1/media/upload", files={"file": ("open_filter.mp4", video_bytes, "video/mp4")})
    media_id = upload.json()["media_id"]

    job_res = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "selected_fingers": ["index"],
            "only_open_fingers": True,
        },
    )
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert done["only_open_fingers"] is True

    report = client.get(f"/api/v1/reports/{done['report_id']}").json()
    assert report["only_open_fingers"] is True
    fs = report["people_summary"]["finger_summary"]
    assert fs["only_open_fingers"] is True
    assert fs["fingers"]["index"]["open_frames"] == 2
    assert fs["fingers"]["index"]["folded_skipped_frames"] == 1
    assert fs["fingers"]["index"]["frames_present"] == 2

