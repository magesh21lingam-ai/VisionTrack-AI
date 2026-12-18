"""Tests for unified sequential Stage 11 Analyze All pipeline and composite rendering."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.core.exceptions import ServiceUnavailableError
from app.core.model_manager import ModelManager, get_model_manager
from app.main import create_app
from app.schemas.detection import AnalyzeAllRequest, BoundingBox, CompositeDetectionItem
from app.schemas.mediapipe_tasks import (
    FaceAnalyzeResponse,
    FaceDetectionItem,
    FingerState,
    HandAnalyzeResponse,
    HandDetectionItem,
    LandmarkPoint,
)
from app.services.detection_service import derive_hand_bbox_from_landmarks
from app.utils.image_ops import (
    assign_frame_class_colors,
    draw_detections_overlay,
    rect_intersection_area,
    resolve_pill_rect,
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


def _encode_test_jpeg(width: int = 320, height: int = 240) -> bytes:
    canvas = np.full((height, width, 3), 185, dtype=np.uint8)
    cv2.rectangle(canvas, (30, 30), (140, 200), (40, 90, 175), thickness=-1)
    cv2.circle(canvas, (235, 110), 38, (45, 145, 65), thickness=-1)
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    return encoded.tobytes()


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


def _make_sample_landmarks(
    points: list[tuple[float, float]],
    *,
    img_w: int = 320,
    img_h: int = 240,
) -> list[LandmarkPoint]:
    return [
        LandmarkPoint(
            index=idx,
            name=f"LM_{idx}",
            x=x_norm,
            y=y_norm,
            z=0.0,
            px_x=int(round(x_norm * img_w)),
            px_y=int(round(y_norm * img_h)),
        )
        for idx, (x_norm, y_norm) in enumerate(points)
    ]


@pytest.fixture
def isolated_analyze_all_app(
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


def test_derive_hand_bbox_from_landmarks_clamping_and_empty() -> None:
    assert derive_hand_bbox_from_landmarks([], 320, 240) is None
    assert derive_hand_bbox_from_landmarks(_make_sample_landmarks([(0.5, 0.5)]), 0, 240) is None

    single_point = _make_sample_landmarks([(0.5, 0.5), (0.5, 0.5)], img_w=320, img_h=240)
    padded_point = derive_hand_bbox_from_landmarks(single_point, 320, 240)
    assert padded_point is not None
    assert padded_point.x2 - padded_point.x1 >= 8.0
    assert padded_point.y2 - padded_point.y1 >= 8.0

    edge_landmarks = _make_sample_landmarks(
        [(-0.05, -0.02), (0.15, 0.25), (1.04, 1.03)],
        img_w=320,
        img_h=240,
    )
    bbox = derive_hand_bbox_from_landmarks(edge_landmarks, 320, 240)
    assert bbox is not None
    assert bbox.x1 == 0.0
    assert bbox.y1 == 0.0
    assert bbox.x2 == 320.0
    assert bbox.y2 == 240.0

    interior = _make_sample_landmarks([(0.25, 0.25), (0.50, 0.50)], img_w=200, img_h=200)
    interior_box = derive_hand_bbox_from_landmarks(interior, 200, 200)
    assert interior_box is not None
    assert 0.0 <= interior_box.x1 < 50.0
    assert 0.0 <= interior_box.y1 < 50.0
    assert 100.0 < interior_box.x2 <= 200.0
    assert 100.0 < interior_box.y2 <= 200.0


def test_draw_detections_overlay_composite_styles_and_uint8() -> None:
    base = np.full((240, 320, 3), 180, dtype=np.uint8)

    unchanged = draw_detections_overlay(base, [])
    assert unchanged.shape == base.shape
    assert unchanged.dtype == np.uint8
    assert np.array_equal(unchanged, base)

    primary_items = [
        CompositeDetectionItem(
            class_id=0,
            class_name="person",
            confidence=0.82,
            bbox=BoundingBox(x1=20.0, y1=25.0, x2=110.0, y2=210.0),
            source="yolo26n",
            tier="primary",
        ),
        CompositeDetectionItem(
            class_id=None,
            class_name="face",
            confidence=0.45,
            bbox=BoundingBox(x1=45.0, y1=32.0, x2=85.0, y2=72.0),
            source="mediapipe_face",
            tier="primary",
        ),
        CompositeDetectionItem(
            class_id=None,
            class_name="hand",
            confidence=None,
            bbox=BoundingBox(x1=130.0, y1=90.0, x2=185.0, y2=155.0),
            source="mediapipe_hand",
            tier="primary",
            display_label="hand (L)",
            handedness="Left",
            handedness_score=0.97,
        ),
    ]
    low_conf_items = [
        CompositeDetectionItem(
            class_id=2,
            class_name="car",
            confidence=0.14,
            bbox=BoundingBox(x1=200.0, y1=120.0, x2=305.0, y2=200.0),
            source="yolo26n",
            tier="low_conf",
        )
    ]

    rendered = draw_detections_overlay(
        base,
        primary_items,
        low_conf_detections=low_conf_items,
        include_low_conf=True,
    )
    assert rendered.shape == base.shape
    assert rendered.dtype == np.uint8
    assert not np.array_equal(rendered, base)
    # Dashed low-confidence region should also have rendered pixels
    assert not np.array_equal(rendered[115:210, 195:310], base[115:210, 195:310])


def test_analyze_all_sequential_max_active_models_and_composite_response(
    isolated_analyze_all_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings, manager = isolated_analyze_all_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / "yoloe-26s-seg-pf.pt").write_bytes(b"stub-yoloe-pf")

    observed_events: list[tuple[str, int]] = []
    pf_set_classes_calls: list[list[str]] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person", 2: "car"}

        def predict(self, source: str, **_kwargs: object) -> list[SimpleNamespace]:
            observed_events.append(("yolo26n_predict", len(manager.loaded_models())))
            assert len(manager.loaded_models()) == 1
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(
                        [
                            ([20.0, 20.0, 120.0, 210.0], 0, 0.82),  # primary person
                            ([210.0, 130.0, 305.0, 210.0], 2, 0.14),  # low_conf car
                        ]
                    ),
                )
            ]

    class _FakeYOLOE:
        def __init__(self, _path: str) -> None:
            self.predictor = None
            self.names = {0: "person", 1: "backpack", 2: "street scene", 3: "portrait"}

        def set_classes(self, classes: list[str]) -> None:
            pf_set_classes_calls.append(classes)
            raise AssertionError("set_classes() must never be called on prompt-free YOLOE-26s!")

        def predict(self, source: str, **_kwargs: object) -> list[SimpleNamespace]:
            observed_events.append(("yoloe26s_pf_predict", len(manager.loaded_models())))
            assert len(manager.loaded_models()) == 1
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(
                        [
                            ([22.0, 22.0, 118.0, 208.0], 0, 0.60),  # COCO duplicate -> filtered
                            ([0.0, 0.0, 300.0, 220.0], 2, 0.55),  # >70% frame area -> filtered
                            ([145.0, 35.0, 195.0, 85.0], 3, 0.50),  # overlaps face -> iou_duplicates
                            ([130.0, 110.0, 190.0, 190.0], 1, 0.41),  # kept non-COCO backpack
                        ]
                    ),
                )
            ]

    def _fake_analyze_faces(self: object, request: object) -> FaceAnalyzeResponse:
        manager.get_or_load("mediapipe_face", loader=lambda: object(), unloader=lambda _m: None)
        observed_events.append(("mediapipe_face", len(manager.loaded_models())))
        assert len(manager.loaded_models()) == 1
        return FaceAnalyzeResponse(
            report_id="face_stub",
            media_id=request.media_id,
            image_width=320,
            image_height=240,
            face_count=1,
            faces=[
                FaceDetectionItem(
                    score=0.45,
                    bbox=BoundingBox(x1=145.0, y1=35.0, x2=195.0, y2=85.0),
                )
            ],
            blurred=False,
            blur_style=None,
            inference_ms=4.2,
            annotated_url=None,
            caveat="Face detector stub.",
            created_at="2026-12-18T00:00:00+00:00",
        )

    def _fake_analyze_hands(self: object, request: object) -> HandAnalyzeResponse:
        manager.get_or_load("mediapipe_hand", loader=lambda: object(), unloader=lambda _m: None)
        observed_events.append(("mediapipe_hand", len(manager.loaded_models())))
        assert len(manager.loaded_models()) == 1
        landmarks = _make_sample_landmarks(
            [(0.55, 0.35), (0.62, 0.48), (0.68, 0.55)],
            img_w=320,
            img_h=240,
        )
        return HandAnalyzeResponse(
            report_id="hand_stub",
            media_id=request.media_id,
            image_width=320,
            image_height=240,
            hand_count=1,
            hands=[
                HandDetectionItem(
                    hand_index=0,
                    handedness="Left",
                    handedness_score=0.98,
                    landmarks=landmarks,
                    fingers=[FingerState(finger="index", status="extended")],
                    extended_count=1,
                )
            ],
            inference_ms=3.8,
            annotated_url=None,
            caveat="Hand landmarker stub.",
            created_at="2026-12-18T00:00:00+00:00",
        )

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_faces", _fake_analyze_faces)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_hands", _fake_analyze_hands)

    original_bytes = _encode_test_jpeg()
    upload_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("scene.jpg", original_bytes, "image/jpeg")},
    )
    assert upload_res.status_code == 201
    uploaded = upload_res.json()
    media_id = uploaded["media_id"]
    original_upload_path = settings.uploads_dir / uploaded["stored_filename"]

    res = client.post(
        "/api/v1/image/analyze-all",
        json={
            "media_id": media_id,
            "confidence": 0.25,
            "include_low_conf": True,
            "low_conf_threshold": 0.08,
            "imgsz": 640,
        },
    )
    assert res.status_code == 200
    body = res.json()

    assert pf_set_classes_calls == []
    assert [step for step, _count in observed_events] == [
        "yolo26n_predict",
        "yoloe26s_pf_predict",
        "mediapipe_face",
        "mediapipe_hand",
    ]
    assert all(count <= 1 for _step, count in observed_events)

    assert body["object_count"] == 2  # person + backpack
    assert body["face_count"] == 1
    assert body["hand_count"] == 1
    assert body["detection_count"] == 4  # person + backpack + face + hand
    assert body["low_conf_count"] == 1
    assert body["low_conf_detections"][0]["class_name"] == "car"
    assert body["low_conf_detections"][0]["tier"] == "low_conf"

    assert body["filtered_stats"]["coco_duplicates"] == 1
    assert body["filtered_stats"]["oversized_boxes"] == 1
    assert body["filtered_stats"]["iou_duplicates"] == 1

    hand_items = [item for item in body["detections"] if item["source"] == "mediapipe_hand"]
    assert len(hand_items) == 1
    assert hand_items[0]["class_name"] == "hand"
    assert hand_items[0]["confidence"] is None
    assert hand_items[0]["display_label"] == "hand (L)"
    assert hand_items[0]["handedness"] == "Left"

    assert body["visibility"] is not None
    assert body["color"] is not None
    assert body["annotated_url"].startswith("/api/v1/files/outputs/")

    annotated_res = client.get(body["annotated_url"])
    assert annotated_res.status_code == 200
    assert annotated_res.content.startswith(b"\xff\xd8\xff")
    assert original_upload_path.read_bytes() == original_bytes

    report_res = client.get(f"/api/v1/reports/{body['report_id']}")
    assert report_res.status_code == 200
    assert report_res.json()["report_type"] == "image_analyze_all"


def test_analyze_all_graceful_optional_fallback_with_warnings(
    isolated_analyze_all_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, settings, _manager = isolated_analyze_all_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.task = task
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: str, **_kwargs: object) -> list[SimpleNamespace]:
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes([([25.0, 25.0, 110.0, 195.0], 0, 0.77)]),
                )
            ]

    def _failing_yoloe(_path: str) -> object:
        raise RuntimeError("weights offline")

    def _failing_faces(self: object, _request: object) -> FaceAnalyzeResponse:
        raise ServiceUnavailableError("blaze_face_short_range.tflite missing")

    def _failing_hands(self: object, _request: object) -> HandAnalyzeResponse:
        raise RuntimeError("hand_landmarker.task missing")

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.YOLOE", _failing_yoloe)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_faces", _failing_faces)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_hands", _failing_hands)

    upload_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("fallback.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert upload_res.status_code == 201
    media_id = upload_res.json()["media_id"]

    res = client.post(
        "/api/v1/image/analyze-all",
        json={"media_id": media_id, "imgsz": 640},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["object_count"] == 1
    assert body["face_count"] == 0
    assert body["hand_count"] == 0
    assert body["detection_count"] == 1
    assert len(body["warnings"]) == 4
    assert any("Prompt-Free" in w for w in body["warnings"])
    assert any("FaceDetector" in w for w in body["warnings"])
    assert any("HandLandmarker" in w for w in body["warnings"])
    assert any("hand fallback" in w for w in body["warnings"])


def test_analyze_all_validation_422(
    isolated_analyze_all_app: tuple[TestClient, Settings, ModelManager],
) -> None:
    client, _settings, _manager = isolated_analyze_all_app

    invalid_payloads = [
        {"media_id": "abc", "confidence": 0.20, "include_low_conf": True, "low_conf_threshold": 0.20},
        {"media_id": "abc", "confidence": 0.01},
        {"media_id": "abc", "confidence": 0.99},
        {"media_id": "abc", "face_conf": 0.05},
        {"media_id": "abc", "hand_conf": 0.99},
        {"media_id": "abc", "hand_text_conf": 0.01},
        {"media_id": "abc", "hand_text_conf": 0.95},
        {"media_id": "abc", "open_vocab_min_conf": 0.0},
        {"media_id": "abc", "hybrid_max_open_vocab_area_ratio": 0.1},
    ]
    for payload in invalid_payloads:
        res = client.post("/api/v1/image/analyze-all", json=payload)
        assert res.status_code == 422, f"Expected 422 for {payload}, got {res.status_code}"


def test_pill_placement_avoids_overlap_on_crowded_boxes() -> None:
    img_w, img_h = 640, 480
    placed: list[tuple[int, int, int, int]] = []
    for idx in range(6):
        rect = resolve_pill_rect(
            40,
            60,
            180,
            200,
            110,
            24,
            img_w,
            img_h,
            placed,
        )
        assert 0 <= rect[0] < rect[2] <= img_w
        assert 0 <= rect[1] < rect[3] <= img_h
        for prev in placed:
            assert rect_intersection_area(rect, prev) == 0, f"Overlap at pill {idx}: {rect} vs {prev}"
        placed.append(rect)


def test_assign_frame_class_colors_distinct_up_to_16_and_order_independent() -> None:
    classes_a = [f"class_{i}" for i in range(16)]
    classes_b = list(reversed(classes_a))

    map_a = assign_frame_class_colors(classes_a)
    map_b = assign_frame_class_colors(classes_b)
    assert map_a == map_b
    assert len(map_a) == 16
    assert len(set(map_a.values())) == 16
    assert all(val.startswith("#") and len(val) == 7 for val in map_a.values())

    expanded = assign_frame_class_colors([*classes_a, "class_16", "class_17"])
    assert len(expanded) == 18
    assert len(set(expanded.values())) == 16


def test_analyze_all_hand_text_fallback_recovery_and_dedup(
    isolated_analyze_all_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    client, settings, manager = isolated_analyze_all_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / "yoloe-26s-seg-pf.pt").write_bytes(b"stub-pf")
    (settings.models_dir / "yoloe-26s-seg.pt").write_bytes(b"stub-yoloe")
    (tmp_path / "mobileclip2_b.ts").write_bytes(b"stub-clip")

    text_set_classes_calls: list[list[str]] = []
    yolo_predict_imgsz: list[int] = []
    pf_predict_imgsz: list[int] = []
    hand_predict_imgsz: list[int] = []
    loaded_counts: list[int] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: str, **kwargs: object) -> list[SimpleNamespace]:
            yolo_predict_imgsz.append(int(kwargs["imgsz"]))
            loaded_counts.append(len(manager.loaded_models()))
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes([([10.0, 20.0, 120.0, 220.0], 0, 0.88)]),
                )
            ]

    class _FakeYOLOE:
        def __init__(self, path: str) -> None:
            self.predictor = None
            self.is_pf = path.endswith("-pf.pt")
            self.names = {0: "hand"} if not self.is_pf else {0: "guitar"}

        def set_classes(self, classes: list[str]) -> None:
            assert not self.is_pf, "set_classes() must never be called on PF!"
            text_set_classes_calls.append(list(classes))
            self.names = {idx: name for idx, name in enumerate(classes)}

        def predict(self, source: str, **kwargs: object) -> list[SimpleNamespace]:
            loaded_counts.append(len(manager.loaded_models()))
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            if self.is_pf:
                pf_predict_imgsz.append(int(kwargs["imgsz"]))
                return [
                    SimpleNamespace(
                        orig_img=img,
                        orig_shape=(img.shape[0], img.shape[1]),
                        names=self.names,
                        boxes=_FakeBoxes([]),
                    )
                ]
            hand_predict_imgsz.append(int(kwargs["imgsz"]))
            # MediaPipe hand will be roughly [160..210, 72..132]
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(
                        [
                            ([162.0, 74.0, 212.0, 130.0], 0, 0.55),  # duplicates MediaPipe -> dropped
                            ([220.0, 40.0, 265.0, 95.0], 0, 0.42),   # >= 0.25 -> primary recovered
                            ([240.0, 150.0, 285.0, 195.0], 0, 0.11), # < 0.25 -> faint low_conf hand
                        ]
                    ),
                )
            ]

    def _fake_analyze_faces(self: object, request: object) -> FaceAnalyzeResponse:
        manager.get_or_load("mediapipe_face", loader=lambda: object(), unloader=lambda _m: None)
        loaded_counts.append(len(manager.loaded_models()))
        return FaceAnalyzeResponse(
            report_id="f1",
            media_id=request.media_id,
            image_width=320,
            image_height=240,
            face_count=0,
            faces=[],
            blurred=False,
            blur_style=None,
            inference_ms=2.0,
            annotated_url=None,
            caveat="stub",
            created_at="2026-12-18T00:00:00+00:00",
        )

    def _fake_analyze_hands(self: object, request: object) -> HandAnalyzeResponse:
        manager.get_or_load("mediapipe_hand", loader=lambda: object(), unloader=lambda _m: None)
        loaded_counts.append(len(manager.loaded_models()))
        lms = _make_sample_landmarks([(0.53, 0.34), (0.63, 0.50)], img_w=320, img_h=240)
        return HandAnalyzeResponse(
            report_id="h1",
            media_id=request.media_id,
            image_width=320,
            image_height=240,
            hand_count=1,
            hands=[
                HandDetectionItem(
                    hand_index=0,
                    handedness="Right",
                    handedness_score=0.96,
                    landmarks=lms,
                    fingers=[FingerState(finger="index", status="extended")],
                    extended_count=1,
                )
            ],
            inference_ms=2.5,
            annotated_url=None,
            caveat="stub",
            created_at="2026-12-18T00:00:00+00:00",
        )

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)
    monkeypatch.setattr("app.services.detector_loader._resolve_mobileclip_dir", lambda: tmp_path)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_faces", _fake_analyze_faces)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_hands", _fake_analyze_hands)

    upload_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("hands.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert upload_res.status_code == 201
    media_id = upload_res.json()["media_id"]

    res = client.post(
        "/api/v1/image/analyze-all",
        json={"media_id": media_id, "imgsz": 640, "confidence": 0.25},
    )
    assert res.status_code == 200
    body = res.json()

    assert text_set_classes_calls == [["hand"]]
    assert yolo_predict_imgsz == [640]
    assert pf_predict_imgsz == [640]
    assert hand_predict_imgsz == [960]
    assert all(c <= 1 for c in loaded_counts)

    assert body["mediapipe_hand_count"] == 1
    assert body["fallback_hand_count"] == 2
    assert body["hand_count"] == 3

    fb_primary = [d for d in body["detections"] if d["source"] == "yoloe26s_hand"]
    fb_low = [d for d in body["low_conf_detections"] if d["source"] == "yoloe26s_hand"]
    assert len(fb_primary) == 1
    assert fb_primary[0]["confidence"] == pytest.approx(0.42, abs=1e-3)
    assert fb_primary[0]["tier"] == "primary"
    assert len(fb_low) == 1
    assert fb_low[0]["confidence"] == pytest.approx(0.11, abs=1e-3)
    assert fb_low[0]["tier"] == "low_conf"

    assert set(body["class_colors"].keys()) == {"person", "hand"}
    assert body["class_colors"]["person"] != body["class_colors"]["hand"]


def test_analyze_all_tightened_defaults_and_open_vocab_tiering(
    isolated_analyze_all_app: tuple[TestClient, Settings, ModelManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = AnalyzeAllRequest(media_id="sample")
    assert defaults.imgsz == 640
    assert defaults.hybrid_max_open_vocab_area_ratio == 0.55
    assert defaults.open_vocab_min_conf == 0.35
    assert defaults.face_conf == 0.35
    assert defaults.include_hand_text_fallback is True
    assert defaults.hand_text_conf == 0.08

    client, settings, _manager = isolated_analyze_all_app
    (settings.models_dir / "yolo26n.pt").write_bytes(b"stub-yolo")
    (settings.models_dir / "yoloe-26s-seg-pf.pt").write_bytes(b"stub-pf")

    observed_face_thresh: list[float] = []

    class _FakeYOLO:
        def __init__(self, _path: str, task: str = "detect") -> None:
            self.predictor = None
            self.names = {0: "person"}

        def predict(self, source: str, **_kwargs: object) -> list[SimpleNamespace]:
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes([([15.0, 20.0, 110.0, 210.0], 0, 0.85)]),
                )
            ]

    class _FakeYOLOE:
        def __init__(self, _path: str) -> None:
            self.predictor = None
            self.names = {0: "dress shirt", 1: "backdrop", 2: "sunglasses"}

        def predict(self, source: str, **_kwargs: object) -> list[SimpleNamespace]:
            img = cv2.imread(source, cv2.IMREAD_COLOR)
            # Frame is 320x240 = 76,800 px^2
            # Box 1 covers [0,0,260,200] = 52,000 px^2 -> 67.7% >= 55% -> filtered!
            # Box 0 ("dress shirt") conf 0.28 < open_vocab_min_conf 0.35 -> routed to low_conf!
            # Box 2 ("sunglasses") conf 0.44 >= 0.35 -> stays primary!
            return [
                SimpleNamespace(
                    orig_img=img,
                    orig_shape=(img.shape[0], img.shape[1]),
                    names=self.names,
                    boxes=_FakeBoxes(
                        [
                            ([125.0, 80.0, 200.0, 190.0], 0, 0.28),
                            ([0.0, 0.0, 260.0, 200.0], 1, 0.65),
                            ([220.0, 30.0, 290.0, 75.0], 2, 0.44),
                        ]
                    ),
                )
            ]

    def _fake_analyze_faces(self: object, request: object) -> FaceAnalyzeResponse:
        observed_face_thresh.append(float(request.min_detection_confidence))
        return FaceAnalyzeResponse(
            report_id="f_def",
            media_id=request.media_id,
            image_width=320,
            image_height=240,
            face_count=0,
            faces=[],
            blurred=False,
            blur_style=None,
            inference_ms=2.0,
            annotated_url=None,
            caveat="stub",
            created_at="2026-12-18T00:00:00+00:00",
        )

    monkeypatch.setattr("ultralytics.YOLO", _FakeYOLO)
    monkeypatch.setattr("ultralytics.YOLOE", _FakeYOLOE)
    monkeypatch.setattr("app.services.mediapipe_service.MediaPipeService.analyze_faces", _fake_analyze_faces)

    upload_res = client.post(
        "/api/v1/media/upload",
        files={"file": ("defaults.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert upload_res.status_code == 201
    media_id = upload_res.json()["media_id"]

    res = client.post(
        "/api/v1/image/analyze-all",
        json={"media_id": media_id, "include_hands": False},
    )
    assert res.status_code == 200
    body = res.json()

    assert observed_face_thresh == [0.35]
    assert body["filtered_stats"]["oversized_boxes"] == 1
    primary_names = [d["class_name"] for d in body["detections"]]
    low_names = [d["class_name"] for d in body["low_conf_detections"]]
    assert "sunglasses" in primary_names
    assert "dress shirt" not in primary_names
    assert "dress shirt" in low_names
    assert "backdrop" not in primary_names and "backdrop" not in low_names
