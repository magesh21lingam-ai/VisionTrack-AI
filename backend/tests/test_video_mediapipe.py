"""Mocked unit tests for Step 2 sequential MediaPipe Face/Hand passes on Video & ByteTrack."""

from __future__ import annotations

import json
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
        for idx in range(frame_count):
            frame = np.full((height, width, 3), 185, dtype=np.uint8)
            x_offset = 12 + idx * 14
            cv2.rectangle(frame, (x_offset, 24), (x_offset + 34, 88), (30, 90, 170), thickness=-1)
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


def _make_hand_landmarks(x_offset: float = 0.25) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            x=min(0.95, x_offset + (idx % 5) * 0.02),
            y=min(0.95, 0.35 + (idx // 5) * 0.03),
            z=-0.01 * idx,
        )
        for idx in range(21)
    ]


def _install_fake_mediapipe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    manager: ModelManager,
    face_schedule: list[list[tuple[tuple[int, int, int, int], float]]],
    hand_schedule: list[list[tuple[str, float, list[SimpleNamespace]]]],
    events: list[str],
) -> dict[str, int]:
    counters = {"face_inits": 0, "face_closes": 0, "hand_inits": 0, "hand_closes": 0}

    class _FakeMPImage:
        def __init__(self, image_format: object, data: np.ndarray) -> None:
            self.image_format = image_format
            self.data = data

    class _FakeFaceDetector:
        def __init__(self) -> None:
            self._idx = 0

        def detect(self, _mp_image: _FakeMPImage) -> SimpleNamespace:
            assert manager.loaded_models() == ["mediapipe_face"]
            row = face_schedule[min(self._idx, len(face_schedule) - 1)]
            self._idx += 1
            detections = [
                SimpleNamespace(
                    bounding_box=SimpleNamespace(origin_x=x, origin_y=y, width=w, height=h),
                    categories=[SimpleNamespace(score=score)],
                )
                for (x, y, w, h), score in row
            ]
            return SimpleNamespace(detections=detections)

        def close(self) -> None:
            counters["face_closes"] += 1
            events.append("face_close")

    class _FakeHandLandmarker:
        def __init__(self) -> None:
            self._idx = 0

        def detect(self, _mp_image: _FakeMPImage) -> SimpleNamespace:
            assert manager.loaded_models() == ["mediapipe_hand"]
            row = hand_schedule[min(self._idx, len(hand_schedule) - 1)]
            self._idx += 1
            hand_landmarks = [lms for _label, _score, lms in row]
            handedness = [
                [SimpleNamespace(category_name=label, score=score)]
                for label, score, _lms in row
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
    fake_vision.FaceDetectorOptions = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    fake_vision.HandLandmarkerOptions = lambda **kwargs: SimpleNamespace(**kwargs)  # type: ignore[attr-defined]

    def _create_face_detector(_options: object) -> _FakeFaceDetector:
        assert manager.loaded_models() == []
        counters["face_inits"] += 1
        events.append("face_init")
        return _FakeFaceDetector()

    def _create_hand_landmarker(_options: object) -> _FakeHandLandmarker:
        assert manager.loaded_models() == []
        counters["hand_inits"] += 1
        events.append("hand_init")
        return _FakeHandLandmarker()

    fake_vision.FaceDetector = SimpleNamespace(create_from_options=_create_face_detector)  # type: ignore[attr-defined]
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
def isolated_video_mp_app(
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


def test_mediapipe_video_validation_422(
    isolated_video_mp_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_video_mp_app

    for endpoint in ("/api/v1/video/analyze", "/api/v1/video/track"):
        assert (
            client.post(endpoint, json={"media_id": "abc", "face_conf_threshold": 0.05}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "face_conf_threshold": 0.99}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "hand_conf_threshold": 0.05}).status_code
            == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "max_hands": 0}).status_code == 422
        )
        assert (
            client.post(endpoint, json={"media_id": "abc", "max_hands": 11}).status_code == 422
        )


def test_default_flags_skip_mediapipe_passes(
    isolated_video_mp_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_video_mp_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    events: list[str] = []
    counters = _install_fake_mediapipe(
        monkeypatch,
        manager=manager,
        face_schedule=[],
        hand_schedule=[],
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

    video_bytes = _create_synthetic_mp4(tmp_path / "default_clip.mp4", frame_count=2)
    upload = client.post("/api/v1/media/upload", files={"file": ("default_clip.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    job_res = client.post("/api/v1/video/analyze", json={"media_id": media_id})
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed"
    assert counters["face_inits"] == 0
    assert counters["hand_inits"] == 0
    assert done["people_summary"]["faces_enabled"] is False
    assert done["people_summary"]["hands_enabled"] is False
    assert "detection_ms" in done["stage_timings_ms"]
    assert "render_ms" in done["stage_timings_ms"]
    assert "faces_ms" not in done["stage_timings_ms"]
    assert "hands_ms" not in done["stage_timings_ms"]


def test_video_detection_sequential_mediapipe_eviction_and_people_summary(
    isolated_video_mp_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_video_mp_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / settings.mediapipe_face_model).write_bytes(b"stub-face")
    (settings.models_dir / settings.mediapipe_hand_model).write_bytes(b"stub-hand")

    events: list[str] = []
    face_schedule = [
        [((15, 12, 24, 24), 0.82), ((70, 14, 22, 22), 0.65)],
        [((20, 14, 26, 26), 0.91)],
        [],
    ]
    hand_schedule = [
        [("Right", 0.94, _make_hand_landmarks(0.25))],
        [("Left", 0.88, _make_hand_landmarks(0.20)), ("Right", 0.92, _make_hand_landmarks(0.55))],
        [],
    ]
    counters = _install_fake_mediapipe(
        monkeypatch,
        manager=manager,
        face_schedule=face_schedule,
        hand_schedule=hand_schedule,
        events=events,
    )

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            events.append("yolo_init")
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: np.ndarray, **_kwargs: object) -> list[SimpleNamespace]:
            assert manager.loaded_models() == ["yolo26n"]
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes([([10.0, 20.0, 60.0, 100.0], 0, 0.87)]))]

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    video_bytes = _create_synthetic_mp4(tmp_path / "people_clip.mp4", frame_count=3)
    upload = client.post("/api/v1/media/upload", files={"file": ("people_clip.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    job_res = client.post(
        "/api/v1/video/analyze",
        json={
            "media_id": media_id,
            "include_faces": True,
            "include_hands": True,
            "face_conf_threshold": 0.35,
            "hand_conf_threshold": 0.25,
            "max_hands": 4,
        },
    )
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert manager.loaded_models() == []

    # Strictly sequential: yolo -> face -> face_close -> hand -> hand_close
    assert events == ["yolo_init", "face_init", "face_close", "hand_init", "hand_close"]
    assert counters["face_inits"] == 1
    assert counters["hand_inits"] == 1

    ps = done["people_summary"]
    assert ps["faces_enabled"] is True
    assert ps["face_peak_per_frame"] == 2
    assert ps["face_frames_present"] == 2
    assert ps["face_max_confidence"] == pytest.approx(0.91, abs=1e-4)
    assert ps["hands_enabled"] is True
    assert ps["hand_peak_per_frame"] == 2
    assert ps["hand_frames_present"] == 2
    assert ps["hand_zero_frames"] == 1
    assert ps["hand_max_confidence"] is None

    assert {"detection_ms", "faces_ms", "hands_ms", "render_ms"} <= set(done["stage_timings_ms"].keys())
    assert "face" in done["class_colors"]
    assert "hand" in done["class_colors"]

    report_path = settings.reports_dir / f"{done['report_id']}.json"
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["people_summary"] == ps
    assert "landmarks" not in json.dumps(saved)


def test_bytetrack_excludes_faces_and_hands_from_track_ids(
    isolated_video_mp_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_video_mp_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / settings.mediapipe_face_model).write_bytes(b"stub-face")
    (settings.models_dir / settings.mediapipe_hand_model).write_bytes(b"stub-hand")

    events: list[str] = []
    _install_fake_mediapipe(
        monkeypatch,
        manager=manager,
        face_schedule=[[((18, 16, 20, 20), 0.85)], [((22, 16, 20, 20), 0.89)]],
        hand_schedule=[[("Right", 0.91, _make_hand_landmarks(0.30))], []],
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
            return [SimpleNamespace(names=self.names, boxes=_FakeBoxes([([15.0, 20.0, 55.0, 95.0], 0, 0.90)]))]

    class _SpyByteTracker:
        def update(self, detections: object, _img: object) -> np.ndarray:
            tracker_input_counts.append(int(len(detections.xyxy)))  # type: ignore[attr-defined]
            return np.array([[15.0, 20.0, 55.0, 95.0, 1.0, 0.90, 0.0]], dtype=np.float32)

        def reset(self) -> None:
            pass

    fake_ultralytics = ModuleType("ultralytics")
    fake_ultralytics.YOLO = _FakeYOLO  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    from app.services import tracking_service

    monkeypatch.setattr(tracking_service, "create_bytetrack_tracker", lambda _fps: _SpyByteTracker())

    video_bytes = _create_synthetic_mp4(tmp_path / "track_people.mp4", frame_count=2)
    upload = client.post("/api/v1/media/upload", files={"file": ("track_people.mp4", video_bytes, "video/mp4")})
    assert upload.status_code == 201
    media_id = upload.json()["media_id"]

    job_res = client.post(
        "/api/v1/video/track",
        json={"media_id": media_id, "include_faces": True, "include_hands": True},
    )
    assert job_res.status_code == 202
    done = _poll_until_terminal(client, job_res.json()["job_id"])
    assert done["status"] == "completed", done.get("error")
    assert events == ["yolo_init", "face_init", "face_close", "hand_init", "hand_close"]
    assert tracker_input_counts == [1, 1]

    report_res = client.get(f"/api/v1/reports/{done['report_id']}")
    assert report_res.status_code == 200
    report = report_res.json()
    assert report["unique_track_count"] == 1
    assert [track["class_name"] for track in report["tracks"]] == ["person"]
    assert report["people_summary"]["face_frames_present"] == 2
    assert report["people_summary"]["hand_frames_present"] == 1
    assert report["people_summary"]["hand_zero_frames"] == 1
    assert {"tracking_ms", "faces_ms", "hands_ms", "render_ms"} <= set(report["stage_timings_ms"].keys())
