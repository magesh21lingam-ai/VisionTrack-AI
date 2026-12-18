"""Tests for Stage 8 MediaPipe Tasks face detection/privacy blur and hand/finger analysis."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.main import create_app
from app.schemas.detection import BoundingBox
from app.schemas.mediapipe_tasks import LandmarkPoint
from app.services.mediapipe_service import (
    HAND_LANDMARK_NAMES,
    apply_face_blur,
    classify_finger_states,
    draw_hand_skeleton,
)


def _build_stage8_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
    storage_root = tmp_path / "storage"
    return Settings(
        storage_root=storage_root,
        uploads_dir=storage_root / "uploads",
        outputs_dir=storage_root / "outputs",
        reports_dir=storage_root / "reports",
        temp_dir=storage_root / "temp",
        models_dir=models_dir if models_dir is not None else (tmp_path / "models"),
        max_active_models=1,
    )


def _encode_textured_png(width: int = 160, height: int = 160) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            img[y : y + 8, x : x + 8] = (225, 225, 225) if ((x // 8 + y // 8) % 2 == 0) else (35, 35, 35)
    ok, encoded = cv2.imencode(".png", img)
    assert ok
    return encoded.tobytes()


def _minimal_mp4_bytes() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 16


@pytest.fixture
def isolated_mediapipe_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings]]:
    test_settings = _build_stage8_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings
    application.dependency_overrides.clear()


def test_mediapipe_routes_validation_and_missing_models(
    isolated_mediapipe_app: tuple[TestClient, Settings],
) -> None:
    client, _settings = isolated_mediapipe_app

    # Unknown media_id -> 404
    assert (
        client.post(
            "/api/v1/face/analyze",
            json={"media_id": "00000000000000000000000000000000"},
        ).status_code
        == 404
    )
    assert (
        client.post(
            "/api/v1/hands/analyze",
            json={"media_id": "00000000000000000000000000000000"},
        ).status_code
        == 404
    )

    # Video media_id -> 400
    vid_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("clip.mp4", _minimal_mp4_bytes(), "video/mp4")},
    )
    assert vid_res.status_code == 201
    video_id = vid_res.json()["media_id"]

    assert client.post("/api/v1/face/analyze", json={"media_id": video_id}).status_code == 400
    assert client.post("/api/v1/hands/analyze", json={"media_id": video_id}).status_code == 400

    # Field validation -> 422
    assert (
        client.post(
            "/api/v1/face/analyze",
            json={"media_id": video_id, "blur_strength": 30},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/face/analyze",
            json={"media_id": video_id, "min_detection_confidence": 0.0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/hands/analyze",
            json={"media_id": video_id, "num_hands": 0},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/hands/analyze",
            json={"media_id": video_id, "num_hands": 5},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/hands/analyze",
            json={"media_id": video_id, "min_hand_detection_confidence": 1.5},
        ).status_code
        == 422
    )

    # Missing model artifacts -> 503
    img_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("frame.png", _encode_textured_png(), "image/png")},
    )
    assert img_res.status_code == 201
    image_id = img_res.json()["media_id"]

    assert client.post("/api/v1/face/analyze", json={"media_id": image_id}).status_code == 503
    assert client.post("/api/v1/hands/analyze", json={"media_id": image_id}).status_code == 503


def test_apply_face_blur_gaussian_and_pixelate() -> None:
    base = np.zeros((100, 100, 3), dtype=np.uint8)
    for y in range(0, 100, 4):
        for x in range(0, 100, 4):
            base[y : y + 4, x : x + 4] = (240, 240, 240) if ((x // 4 + y // 4) % 2 == 0) else (20, 20, 20)
    original_copy = base.copy()
    bbox = BoundingBox(x1=20.0, y1=20.0, x2=70.0, y2=70.0)

    for style in ("gaussian", "pixelate"):
        blurred = apply_face_blur(base, bbox, blur_style=style, blur_strength=31)  # type: ignore[arg-type]
        assert blurred.shape == base.shape
        assert blurred.dtype == base.dtype
        assert np.array_equal(base, original_copy)
        # Inside bbox modified
        assert not np.array_equal(blurred[20:70, 20:70], base[20:70, 20:70])
        # Outside bbox unchanged
        assert np.array_equal(blurred[:20, :], base[:20, :])
        assert np.array_equal(blurred[70:, :], base[70:, :])
        assert np.array_equal(blurred[:, :20], base[:, :20])
        assert np.array_equal(blurred[:, 70:], base[:, 70:])


def test_classify_finger_states_open_hand_and_curled_fist() -> None:
    # Open hand facing camera: wrist at bottom, fingers extending upward, thumb out left
    open_landmarks = [
        (100.0, 200.0),  # 0 WRIST
        (80.0, 185.0),   # 1 THUMB_CMC
        (65.0, 165.0),   # 2 THUMB_MCP
        (55.0, 145.0),   # 3 THUMB_IP
        (30.0, 125.0),   # 4 THUMB_TIP (farther from pinky_mcp 130,145 than IP)
        (80.0, 140.0),   # 5 INDEX_MCP
        (78.0, 115.0),   # 6 INDEX_PIP
        (76.0, 95.0),    # 7 INDEX_DIP
        (75.0, 75.0),    # 8 INDEX_TIP
        (98.0, 135.0),   # 9 MIDDLE_MCP
        (98.0, 108.0),   # 10 MIDDLE_PIP
        (98.0, 85.0),    # 11 MIDDLE_DIP
        (98.0, 62.0),    # 12 MIDDLE_TIP
        (115.0, 140.0),  # 13 RING_MCP
        (117.0, 115.0),  # 14 RING_PIP
        (118.0, 94.0),   # 15 RING_DIP
        (119.0, 74.0),   # 16 RING_TIP
        (130.0, 145.0),  # 17 PINKY_MCP
        (133.0, 125.0),  # 18 PINKY_PIP
        (135.0, 108.0),  # 19 PINKY_DIP
        (137.0, 90.0),   # 20 PINKY_TIP
    ]
    open_states = classify_finger_states(open_landmarks)
    assert len(open_states) == 5
    assert all(item.status == "extended" for item in open_states)

    # Curled fist: tips tucked closer to wrist than PIPs; thumb tip tucked near pinky_mcp
    curled_landmarks = [
        (100.0, 200.0),  # 0 WRIST
        (80.0, 185.0),   # 1 THUMB_CMC
        (75.0, 165.0),   # 2 THUMB_MCP
        (80.0, 150.0),   # 3 THUMB_IP
        (110.0, 150.0),  # 4 THUMB_TIP (closer to pinky_mcp 130,145 than IP 80,150)
        (80.0, 140.0),   # 5 INDEX_MCP
        (80.0, 120.0),   # 6 INDEX_PIP
        (82.0, 145.0),   # 7 INDEX_DIP
        (84.0, 165.0),   # 8 INDEX_TIP
        (98.0, 135.0),   # 9 MIDDLE_MCP
        (98.0, 115.0),   # 10 MIDDLE_PIP
        (98.0, 142.0),   # 11 MIDDLE_DIP
        (98.0, 165.0),   # 12 MIDDLE_TIP
        (115.0, 140.0),  # 13 RING_MCP
        (115.0, 120.0),  # 14 RING_PIP
        (115.0, 145.0),  # 15 RING_DIP
        (115.0, 166.0),  # 16 RING_TIP
        (130.0, 145.0),  # 17 PINKY_MCP
        (130.0, 125.0),  # 18 PINKY_PIP
        (128.0, 148.0),  # 19 PINKY_DIP
        (126.0, 168.0),  # 20 PINKY_TIP
    ]
    curled_states = classify_finger_states(curled_landmarks)
    assert len(curled_states) == 5
    assert all(item.status == "curled" for item in curled_states)


def test_draw_hand_skeleton_preserves_shape_and_dtype() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    landmarks = [
        LandmarkPoint(
            index=idx,
            name=HAND_LANDMARK_NAMES[idx],
            x=0.3 + (idx % 5) * 0.05,
            y=0.8 - (idx // 5) * 0.12,
            z=0.0,
            px_x=96 + (idx % 5) * 16,
            px_y=192 - (idx // 5) * 28,
        )
        for idx in range(21)
    ]

    rendered = draw_hand_skeleton(frame, landmarks, handedness_label="Right (5/5)")
    assert rendered.shape == frame.shape
    assert rendered.dtype == frame.dtype
    assert np.array_equal(frame, np.zeros((240, 320, 3), dtype=np.uint8))
    assert not np.array_equal(rendered, frame)


def test_real_mediapipe_face_and_hand_end_to_end_and_model_eviction(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    face_model = real_models_dir / "blaze_face_short_range.tflite"
    hand_model = real_models_dir / "hand_landmarker.task"
    if not face_model.is_file() or not hand_model.is_file():
        pytest.skip("MediaPipe face/hand model weights are absent.")

    test_settings = _build_stage8_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _encode_textured_png(160, 160)

    try:
        with TestClient(application) as client:
            up = client.post(
                "/api/v1/media/upload",
                files={"file": ("subject.png", original_bytes, "image/png")},
            )
            assert up.status_code == 201
            uploaded = up.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            # 1. FaceDetector with privacy blur
            face_res = client.post(
                "/api/v1/face/analyze",
                json={"media_id": media_id, "blur_faces": True, "blur_style": "gaussian"},
            )
            assert face_res.status_code == 200
            face_data = face_res.json()
            assert face_data["media_id"] == media_id
            assert face_data["blurred"] is True
            assert face_data["blur_style"] == "gaussian"
            assert face_data["face_count"] == len(face_data["faces"])
            assert face_data["inference_ms"] > 0.0
            assert face_data["annotated_url"].startswith("/api/v1/files/outputs/")
            assert "face recognition" in face_data["caveat"].lower()

            face_img = client.get(face_data["annotated_url"])
            assert face_img.status_code == 200
            assert face_img.content.startswith(b"\xff\xd8\xff")
            assert original_upload_path.read_bytes() == original_bytes

            face_report = client.get(f"/api/v1/reports/{face_data['report_id']}")
            assert face_report.status_code == 200
            assert face_report.json()["report_type"] == "face_detection"

            health_after_face = client.get("/api/v1/health").json()
            assert health_after_face["loaded_models"] == ["mediapipe_face"]

            # 2. HandLandmarker immediately after -> evicts mediapipe_face (MAX_ACTIVE_MODELS=1)
            hand_res = client.post(
                "/api/v1/hands/analyze",
                json={"media_id": media_id, "num_hands": 2},
            )
            assert hand_res.status_code == 200
            hand_data = hand_res.json()
            assert hand_data["media_id"] == media_id
            assert hand_data["hand_count"] == len(hand_data["hands"])
            assert hand_data["inference_ms"] > 0.0
            assert hand_data["annotated_url"].startswith("/api/v1/files/outputs/")
            assert "handedness" in hand_data["caveat"].lower()

            hand_img = client.get(hand_data["annotated_url"])
            assert hand_img.status_code == 200
            assert hand_img.content.startswith(b"\xff\xd8\xff")

            hand_report = client.get(f"/api/v1/reports/{hand_data['report_id']}")
            assert hand_report.status_code == 200
            assert hand_report.json()["report_type"] == "hand_landmarks"

            health_after_hand = client.get("/api/v1/health").json()
            assert health_after_hand["loaded_models"] == ["mediapipe_hand"]

            # 3. Reconfigure HandLandmarker options -> recreates cleanly under MAX_ACTIVE_MODELS=1
            hand_res_reconf = client.post(
                "/api/v1/hands/analyze",
                json={"media_id": media_id, "num_hands": 1},
            )
            assert hand_res_reconf.status_code == 200
            assert client.get("/api/v1/health").json()["loaded_models"] == ["mediapipe_hand"]
    finally:
        application.dependency_overrides.clear()


def test_hands_analyze_yoloe_fallback_sequential_dedup_and_default_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    import torch
    from app.core.model_manager import ModelManager, get_model_manager
    from app.schemas.mediapipe_tasks import HandAnalyzeRequest

    assert HandAnalyzeRequest(media_id="x").include_yoloe_hand_fallback is False
    assert HandAnalyzeRequest(media_id="x").fallback_conf == 0.08

    test_settings = _build_stage8_settings(tmp_path)
    test_settings.ensure_directories()
    test_settings.models_dir.mkdir(parents=True, exist_ok=True)
    (test_settings.models_dir / test_settings.mediapipe_hand_model).write_bytes(b"stub-hand-task")
    (tmp_path / "mobileclip2_b.ts").write_bytes(b"stub-clip")

    manager = ModelManager(test_settings)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    application.dependency_overrides[get_model_manager] = lambda: manager

    events: list[tuple[str, int]] = []
    set_classes_calls: list[list[str]] = []
    predict_imgsz_calls: list[int] = []
    hand_lms = [SimpleNamespace(x=0.25 + (i % 5) * 0.03, y=0.25 + (i // 5) * 0.03, z=0.0) for i in range(21)]

    class _FakeHandLandmarker:
        def detect(self, _mp_image: object) -> SimpleNamespace:
            events.append(("mediapipe_detect", len(manager.loaded_models())))
            return SimpleNamespace(
                hand_landmarks=[hand_lms],
                handedness=[[SimpleNamespace(category_name="Left", score=0.94)]],
            )

        def close(self) -> None:
            events.append(("mediapipe_close", len(manager.loaded_models())))

    class _FakeBoxes:
        def __init__(self, rows: list[tuple[list[float], int, float]]) -> None:
            self.xyxy = torch.tensor([r[0] for r in rows], dtype=torch.float32)
            self.cls = torch.tensor([r[1] for r in rows], dtype=torch.float32)
            self.conf = torch.tensor([r[2] for r in rows], dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

    class _FakeYOLOE:
        def __init__(self, _path: str) -> None:
            self.predictor = None
            self.names = {0: "0"}

        def set_classes(self, classes: list[str]) -> None:
            set_classes_calls.append(list(classes))
            self.names = {idx: name for idx, name in enumerate(classes)}

        def predict(self, source: str, **kwargs: object) -> list[SimpleNamespace]:
            events.append(("yoloe_predict", len(manager.loaded_models())))
            predict_imgsz_calls.append(int(kwargs["imgsz"]))
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            # MediaPipe hand spans roughly x=[38..62], y=[38..62] on 160x160 image
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(
                        [
                            ([39.0, 39.0, 61.0, 61.0], 0, 0.52),   # overlaps MediaPipe -> dropped
                            ([110.0, 100.0, 145.0, 138.0], 0, 0.14), # blurred second hand -> kept
                        ]
                    ),
                )
            ]

    from mediapipe.tasks.python import vision

    monkeypatch.setattr(
        vision.HandLandmarker,
        "create_from_options",
        lambda *_args, **_kwargs: _FakeHandLandmarker(),
    )
    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)
    monkeypatch.setattr("app.services.detector_loader._resolve_mobileclip_dir", lambda: tmp_path)

    try:
        with TestClient(application) as client:
            up = client.post(
                "/api/v1/media/upload",
                files={"file": ("hands.png", _encode_textured_png(160, 160), "image/png")},
            )
            assert up.status_code == 201
            media_id = up.json()["media_id"]

            # 1. Invalid fallback_conf -> 422
            bad_req = client.post(
                "/api/v1/hands/analyze",
                json={"media_id": media_id, "include_yoloe_hand_fallback": True, "fallback_conf": 0.01},
            )
            assert bad_req.status_code == 422

            # 2. Default include_yoloe_hand_fallback=False leaves fallback off
            default_res = client.post("/api/v1/hands/analyze", json={"media_id": media_id})
            assert default_res.status_code == 200
            default_body = default_res.json()
            assert default_body["hand_count"] == 1
            assert default_body["fallback_hand_count"] == 0
            assert default_body["fallback_hand_boxes"] == []
            assert default_body["yoloe_fallback_used"] is False
            assert set_classes_calls == []

            # 3. Enabled fallback while weights are missing -> graceful warning, keeps MediaPipe result
            missing_res = client.post(
                "/api/v1/hands/analyze",
                json={"media_id": media_id, "include_yoloe_hand_fallback": True},
            )
            assert missing_res.status_code == 200
            missing_body = missing_res.json()
            assert missing_body["hand_count"] == 1
            assert missing_body["fallback_hand_count"] == 0
            assert missing_body["yoloe_fallback_used"] is False
            assert len(missing_body["warnings"]) == 1

            # 4. Enabled fallback with weights present -> sequential swap, IoU dedup, box-only recovery
            (test_settings.models_dir / "yoloe-26s-seg.pt").write_bytes(b"stub-yoloe")
            events.clear()
            fb_res = client.post(
                "/api/v1/hands/analyze",
                json={
                    "media_id": media_id,
                    "include_yoloe_hand_fallback": True,
                    "fallback_conf": 0.08,
                },
            )
            assert fb_res.status_code == 200
            fb_body = fb_res.json()

            assert set_classes_calls == [["hand"]]
            assert predict_imgsz_calls == [960]
            assert [name for name, _c in events] == [
                "mediapipe_detect",
                "mediapipe_close",
                "yoloe_predict",
            ]
            assert all(count <= 1 for _name, count in events)

            assert fb_body["hand_count"] == 1
            assert len(fb_body["hands"]) == 1
            assert fb_body["fallback_hand_count"] == 1
            assert fb_body["yoloe_fallback_used"] is True
            assert len(fb_body["fallback_hand_boxes"]) == 1
            assert fb_body["fallback_hand_boxes"][0]["class_name"] == "hand"
            assert fb_body["fallback_hand_boxes"][0]["source"] == "yoloe26s_hand"
            assert fb_body["fallback_hand_boxes"][0]["confidence"] == pytest.approx(0.14, abs=1e-3)
            assert fb_body["warnings"] == []
            assert client.get(fb_body["annotated_url"]).status_code == 200
    finally:
        manager.unload_all()
        application.dependency_overrides.clear()
