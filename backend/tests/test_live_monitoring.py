"""Unit tests for single-flight browser-webcam Live Monitoring endpoints and MAX_ACTIVE_MODELS=1."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.schemas.detection import BoundingBox
from app.schemas.mediapipe_tasks import FingerState, HandDetectionItem, LandmarkPoint
from app.services import live_service
from app.services.mediapipe_service import HAND_LANDMARK_NAMES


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


def _build_live_settings(tmp_path: Path) -> Settings:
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


def _encode_jpeg_bytes(*, width: int = 320, height: int = 240) -> bytes:
    img = np.full((height, width, 3), 150, dtype=np.uint8)
    cv2.rectangle(img, (40, 30), (140, 180), (30, 75, 210), -1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def _make_hand_item_thumb_index_open(*, img_w: int = 320, img_h: int = 240) -> HandDetectionItem:
    """Construct 21 landmarks where thumb & index are clearly OPEN and middle/ring/pinky FOLDED."""
    pts_px: list[tuple[float, float]] = [(160.0, 200.0)] * 21
    # Wrist & pinky MCP anchor
    pts_px[0] = (160.0, 200.0)
    # Thumb: IP=3 near wrist/pinky_mcp, TIP=4 stretched upward-left far from both wrist(0) and pinky_mcp(17)
    pts_px[1] = (145.0, 190.0)
    pts_px[2] = (130.0, 175.0)
    pts_px[3] = (118.0, 160.0)
    pts_px[4] = (92.0, 132.0)
    # Index: straight line upward MCP=5 -> PIP=6 -> DIP=7 -> TIP=8
    pts_px[5] = (148.0, 155.0)
    pts_px[6] = (148.0, 128.0)
    pts_px[7] = (148.0, 108.0)
    pts_px[8] = (148.0, 88.0)
    # Middle: folded tight back toward wrist (tip closer to wrist than PIP, sharp bend)
    pts_px[9] = (160.0, 152.0)
    pts_px[10] = (160.0, 125.0)
    pts_px[11] = (160.0, 145.0)
    pts_px[12] = (160.0, 165.0)
    # Ring: folded back toward wrist
    pts_px[13] = (172.0, 156.0)
    pts_px[14] = (172.0, 132.0)
    pts_px[15] = (172.0, 152.0)
    pts_px[16] = (172.0, 170.0)
    # Pinky: folded back toward wrist
    pts_px[17] = (184.0, 162.0)
    pts_px[18] = (184.0, 142.0)
    pts_px[19] = (184.0, 158.0)
    pts_px[20] = (184.0, 175.0)

    landmarks = [
        LandmarkPoint(
            index=idx,
            name=HAND_LANDMARK_NAMES[idx],
            x=round(px / float(img_w), 6),
            y=round(py / float(img_h), 6),
            z=0.0,
            px_x=int(round(px)),
            px_y=int(round(py)),
        )
        for idx, (px, py) in enumerate(pts_px)
    ]
    return HandDetectionItem(
        hand_index=0,
        handedness="Right",
        handedness_score=0.95,
        landmarks=landmarks,
        fingers=[FingerState(finger=f, status="uncertain") for f in ("thumb", "index", "middle", "ring", "pinky")],
        extended_count=2,
    )


@pytest.fixture
def isolated_live_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, ModelManager]]:
    settings = _build_live_settings(tmp_path)
    settings.ensure_directories()
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    manager = ModelManager(settings)

    application = create_app()
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_model_manager] = lambda: manager
    try:
        with TestClient(application) as client:
            yield client, settings, manager
    finally:
        manager.unload_all()
        application.dependency_overrides.clear()


def test_live_status_lists_modes_and_max_active_models_1(
    isolated_live_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_live_app
    resp = client.get("/api/v1/live/status")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["max_active_models"] == 1
    assert payload["active_mode"] is None
    assert payload["busy"] is False
    mode_ids = [item["mode"] for item in payload["available_modes"]]
    assert mode_ids == ["objects", "fingers", "weapons"]


def test_live_frame_validation_rejects_invalid_and_oversized_payloads(
    isolated_live_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_live_app

    bad_resp = client.post(
        "/api/v1/live/frame",
        data={"mode": "objects"},
        files={"file": ("bad.jpg", b"not-a-valid-image-buffer", "image/jpeg")},
    )
    assert bad_resp.status_code == 400

    oversized_bytes = b"A" * (live_service.MAX_LIVE_FRAME_BYTES + 128)
    big_resp = client.post(
        "/api/v1/live/frame",
        data={"mode": "objects"},
        files={"file": ("big.jpg", oversized_bytes, "image/jpeg")},
    )
    assert big_resp.status_code == 413


def test_live_mode_switching_enforces_max_active_models_1_and_stop_is_idempotent(
    isolated_live_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings, manager = isolated_live_app
    lifecycle: list[str] = []

    class _FakeYoloObjects:
        def predict(self, **_kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    names={0: "person"},
                    boxes=_FakeBoxes([([40.0, 30.0, 140.0, 190.0], 0, 0.91)]),
                )
            ]

    class _FakeYoloeWeapons:
        def predict(self, **_kwargs: Any) -> list[Any]:
            return [
                SimpleNamespace(
                    names={0: "gun", 1: "glasses"},
                    boxes=_FakeBoxes(
                        [
                            ([80.0, 80.0, 150.0, 130.0], 0, 0.76),
                            ([160.0, 40.0, 210.0, 75.0], 1, 0.68),
                        ]
                    ),
                )
            ]

    def _fake_load(
        _settings: Settings,
        mgr: ModelManager,
        detector_model: str,
        _custom_classes: list[str] | None = None,
    ) -> tuple[Any, str, str]:
        if detector_model == "yolo26n":
            mdl = mgr.get_or_load(
                "yolo26n",
                loader=lambda: lifecycle.append("load:yolo26n") or _FakeYoloObjects(),
                unloader=lambda _m: lifecycle.append("unload:yolo26n"),
            )
            assert len(mgr.loaded_models()) == 1
            return mdl, "yolo26n", "yolo26n.pt"
        mdl = mgr.get_or_load(
            "yoloe26s",
            loader=lambda: lifecycle.append("load:yoloe26s") or _FakeYoloeWeapons(),
            unloader=lambda _m: lifecycle.append("unload:yoloe26s"),
        )
        assert len(mgr.loaded_models()) == 1
        return mdl, "yoloe26s", "yoloe-26s-seg.pt"

    def _fake_get_hand_landmarker(
        _self: Any,
        **_kwargs: Any,
    ) -> Any:
        mdl = manager.get_or_load(
            "mediapipe_hand",
            loader=lambda: lifecycle.append("load:mediapipe_hand") or object(),
            unloader=lambda _m: lifecycle.append("unload:mediapipe_hand"),
        )
        assert len(manager.loaded_models()) == 1
        return mdl

    monkeypatch.setattr(
        live_service,
        "resolve_detector_weights_path",
        lambda _s, m: settings.models_dir / f"{m}.pt",
    )
    monkeypatch.setattr(live_service, "load_detector_for_request", _fake_load)
    monkeypatch.setattr(
        live_service.MediaPipeService,
        "_resolve_model_path",
        lambda self, fname: settings.models_dir / fname,
    )
    monkeypatch.setattr(
        live_service.MediaPipeService,
        "get_or_load_hand_landmarker",
        _fake_get_hand_landmarker,
    )
    monkeypatch.setattr(
        live_service.MediaPipeService,
        "extract_hands_from_frame",
        lambda _self, _lm, _frame: ([_make_hand_item_thumb_index_open()], 12.5),
    )

    jpeg_bytes = _encode_jpeg_bytes()

    # 1. Objects mode
    res_obj = client.post(
        "/api/v1/live/frame",
        data={"mode": "objects", "conf": "0.25", "imgsz": "640"},
        files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert res_obj.status_code == 200
    body_obj = res_obj.json()
    assert body_obj["dropped"] is False
    assert body_obj["active_model"] == "yolo26n"
    assert len(body_obj["detections"]) == 1
    assert body_obj["detections"][0]["class_name"] == "person"
    assert body_obj["detections"][0]["is_potential_danger"] is False

    # 2. Switch -> Fingers mode (must unload yolo26n before loading mediapipe_hand)
    res_fingers = client.post(
        "/api/v1/live/frame",
        data={"mode": "fingers", "min_hand_conf": "0.25", "max_hands": "2"},
        files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert res_fingers.status_code == 200
    body_fingers = res_fingers.json()
    assert body_fingers["active_model"] == "mediapipe_hand"
    assert len(body_fingers["hands"]) == 1
    hand = body_fingers["hands"][0]
    assert hand["handedness"] == "Right"
    assert hand["finger_states"]["thumb"] == "OPEN"
    assert hand["finger_states"]["index"] == "OPEN"
    assert hand["finger_states"]["middle"] == "FOLDED"
    assert hand["finger_states"]["ring"] == "FOLDED"
    assert hand["finger_states"]["pinky"] == "FOLDED"
    assert hand["open_count"] == 2
    assert hand["folded_count"] == 3

    # 3. Switch -> Weapons mode (must unload mediapipe_hand before loading yoloe26s)
    res_weapons = client.post(
        "/api/v1/live/frame",
        data={
            "mode": "weapons",
            "conf": "0.25",
            "imgsz": "640",
            "custom_classes": "gun, glasses",
            "watchlist": "gun",
        },
        files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert res_weapons.status_code == 200
    body_weapons = res_weapons.json()
    assert body_weapons["active_model"] == "yoloe26s"
    assert body_weapons["potential_danger_detected"] is True
    assert body_weapons["warning"] == "POTENTIAL DANGER - VERIFY"
    by_cls = {d["class_name"]: d for d in body_weapons["detections"]}
    assert by_cls["gun"]["is_potential_danger"] is True
    assert by_cls["glasses"]["is_potential_danger"] is False

    # 4. Stop (called twice for idempotency)
    stop1 = client.post("/api/v1/live/stop")
    assert stop1.status_code == 200
    assert stop1.json()["stopped"] is True
    assert stop1.json()["unloaded_models"] == ["yoloe26s"]

    stop2 = client.post("/api/v1/live/stop")
    assert stop2.status_code == 200
    assert stop2.json()["unloaded_models"] == []

    assert lifecycle == [
        "load:yolo26n",
        "unload:yolo26n",
        "load:mediapipe_hand",
        "unload:mediapipe_hand",
        "load:yoloe26s",
        "unload:yoloe26s",
    ]


def test_live_busy_lock_drops_frame_without_queueing(
    isolated_live_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_live_app
    # Prime app.state.live_service via /status
    assert client.get("/api/v1/live/status").status_code == 200
    svc = client.app.state.live_service
    jpeg_bytes = _encode_jpeg_bytes()

    assert svc._live_lock.acquire(blocking=False) is True
    try:
        res = client.post(
            "/api/v1/live/frame",
            data={"mode": "objects"},
            files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["dropped"] is True
        assert payload["reason"] == "busy"
    finally:
        svc._live_lock.release()


def test_live_snapshot_alert_persists_evidence_for_review_queue(
    isolated_live_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_live_app
    jpeg_bytes = _encode_jpeg_bytes(width=320, height=240)

    snap_res = client.post(
        "/api/v1/live/snapshot-alert",
        data={
            "mode": "weapons",
            "class_name": "handgun",
            "confidence": "0.82",
            "x1": "60",
            "y1": "50",
            "x2": "150",
            "y2": "130",
        },
        files={"file": ("../../evil_name.jpg", jpeg_bytes, "image/jpeg")},
    )
    assert snap_res.status_code == 200
    body = snap_res.json()
    alert = body["alert"]
    assert alert["class_name"] == "handgun"
    assert alert["status"] == "pending"

    ev_res = client.get(f"/api/v1/threats/alerts/{alert['alert_id']}/evidence")
    assert ev_res.status_code == 200
    ev = ev_res.json()
    assert ev["report_type"] == "image_detection"
    assert ev["source_kind"] == "original"

    full_img = client.get(f"/api/v1/threats/alerts/{alert['alert_id']}/frame?mode=full")
    assert full_img.status_code == 200
    assert full_img.headers["content-type"] == "image/jpeg"

    crop_img = client.get(f"/api/v1/threats/alerts/{alert['alert_id']}/frame?mode=crop")
    assert crop_img.status_code == 200
    assert crop_img.headers["content-type"] == "image/jpeg"
