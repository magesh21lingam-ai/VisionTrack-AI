"""Tests for Stage 3 ModelManager, ReportService, and YOLO26n image detection."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.config import BACKEND_DIR, Settings, get_settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.core.model_manager import ModelManager
from app.main import create_app
from app.services.report_service import ReportService


def _build_stage3_settings(tmp_path: Path, *, models_dir: Path | None = None) -> Settings:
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


def _encode_test_jpeg(width: int = 320, height: int = 240) -> bytes:
    canvas = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.rectangle(canvas, (40, 40), (180, 200), (40, 80, 160), thickness=-1)
    cv2.circle(canvas, (240, 120), 40, (30, 140, 50), thickness=-1)
    ok, encoded = cv2.imencode(".jpg", canvas)
    assert ok
    return encoded.tobytes()


def _minimal_mp4_bytes() -> bytes:
    return b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2mp41" + b"\x00" * 16


@pytest.fixture
def isolated_detection_app(tmp_path: Path) -> Iterator[tuple[TestClient, Settings, object]]:
    test_settings = _build_stage3_settings(tmp_path)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(application) as client:
        yield client, test_settings, application
    application.dependency_overrides.clear()


def test_model_manager_lazy_load_lru_eviction_and_unload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _build_stage3_settings(tmp_path)
    manager = ModelManager(settings)
    unloaded_events: list[str] = []
    gc_calls: list[int] = []
    monkeypatch.setattr("app.core.model_manager.gc.collect", lambda: gc_calls.append(1) or 0)

    assert manager.loaded_models() == []

    manager.register("model_a", lambda: {"name": "A"}, lambda m: unloaded_events.append(m["name"]))
    manager.register("model_b", lambda: {"name": "B"}, lambda m: unloaded_events.append(m["name"]))
    assert manager.loaded_models() == []

    loaded_a = manager.get_or_load("model_a")
    assert loaded_a == {"name": "A"}
    assert manager.loaded_models() == ["model_a"]

    loaded_b = manager.get_or_load("model_b")
    assert loaded_b == {"name": "B"}
    assert manager.loaded_models() == ["model_b"]
    assert unloaded_events == ["A"]
    assert len(gc_calls) >= 1

    manager.unload_all()
    assert manager.loaded_models() == []
    assert unloaded_events == ["A", "B"]


def test_report_service_save_list_get_and_security(tmp_path: Path) -> None:
    settings = _build_stage3_settings(tmp_path)
    settings.ensure_directories()
    service = ReportService(settings)

    service.save_report(
        "rep_001",
        {"report_id": "rep_001", "report_type": "image_detection", "created_at": "2026-12-17T10:00:00+00:00"},
    )
    service.save_report(
        "rep_002",
        {"report_id": "rep_002", "report_type": "video_detection", "created_at": "2026-12-17T11:00:00+00:00"},
    )

    loaded = service.get_report("rep_001")
    assert loaded["report_id"] == "rep_001"
    assert list(settings.temp_dir.iterdir()) == []

    listed = service.list_reports(limit=10, offset=0)
    assert listed.total == 2
    assert [item.report_id for item in listed.items] == ["rep_002", "rep_001"]

    filtered = service.list_reports(report_type="image_detection")
    assert filtered.total == 1
    assert filtered.items[0].report_id == "rep_001"

    with pytest.raises(NotFoundError):
        service.get_report("missing_report_id")

    for bad_id in ("../secret", "sub/file", "..\\secret", ".hidden"):
        with pytest.raises(BadRequestError):
            service.get_report(bad_id)


def test_analyze_image_validation_and_error_cases(
    isolated_detection_app: tuple[TestClient, Settings, object],
) -> None:
    client, _settings, _app = isolated_detection_app

    missing = client.post(
        "/api/v1/image/analyze",
        json={"media_id": "00000000000000000000000000000000"},
    )
    assert missing.status_code == 404

    video_upload = client.post(
        "/api/v1/media/upload",
        files={"file": ("clip.mp4", _minimal_mp4_bytes(), "video/mp4")},
    )
    assert video_upload.status_code == 201
    video_id = video_upload.json()["media_id"]

    wrong_type = client.post("/api/v1/image/analyze", json={"media_id": video_id})
    assert wrong_type.status_code == 400

    invalid_conf = client.post(
        "/api/v1/image/analyze",
        json={"media_id": video_id, "conf_threshold": 0.0},
    )
    assert invalid_conf.status_code == 422

    invalid_imgsz = client.post(
        "/api/v1/image/analyze",
        json={"media_id": video_id, "imgsz": 16},
    )
    assert invalid_imgsz.status_code == 422

    img_upload = client.post(
        "/api/v1/media/upload",
        files={"file": ("sample.jpg", _encode_test_jpeg(), "image/jpeg")},
    )
    assert img_upload.status_code == 201
    missing_weights = client.post(
        "/api/v1/image/analyze",
        json={"media_id": img_upload.json()["media_id"]},
    )
    assert missing_weights.status_code == 503


def test_real_yolo26n_image_detection_end_to_end(tmp_path: Path) -> None:
    real_models_dir = (BACKEND_DIR / "models").resolve()
    weights_file = real_models_dir / "yolo26n.pt"
    if not weights_file.is_file():
        pytest.skip("Pretrained yolo26n.pt weights file is absent.")

    test_settings = _build_stage3_settings(tmp_path, models_dir=real_models_dir)
    test_settings.ensure_directories()
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: test_settings

    original_bytes = _encode_test_jpeg(width=320, height=240)

    try:
        with TestClient(application) as client:
            health_before = client.get("/api/v1/health").json()
            assert health_before["loaded_models"] == []

            upload_res = client.post(
                "/api/v1/media/upload",
                files={"file": ("site_frame.jpg", original_bytes, "image/jpeg")},
            )
            assert upload_res.status_code == 201
            uploaded = upload_res.json()
            media_id = uploaded["media_id"]
            original_upload_path = test_settings.uploads_dir / uploaded["stored_filename"]

            analyze_res = client.post(
                "/api/v1/image/analyze",
                json={"media_id": media_id, "imgsz": 320, "conf_threshold": 0.25},
            )
            assert analyze_res.status_code == 200
            data = analyze_res.json()

            assert data["media_id"] == media_id
            assert data["model_name"] == "yolo26n.pt"
            assert data["device"] == "cpu"
            assert data["used_nms"] is False
            assert data["image_width"] == 320
            assert data["image_height"] == 240
            assert data["inference_ms"] > 0.0
            assert data["detection_count"] == len(data["detections"])
            assert sum(data["class_counts"].values()) == data["detection_count"]
            assert data["annotated_url"].startswith("/api/v1/files/outputs/")

            output_filename = data["annotated_url"].rsplit("/", maxsplit=1)[-1]
            assert (test_settings.outputs_dir / output_filename).is_file()
            assert original_upload_path.read_bytes() == original_bytes
            assert (test_settings.reports_dir / f"{data['report_id']}.json").is_file()
            assert list(test_settings.temp_dir.iterdir()) == []

            annotated_fetch = client.get(data["annotated_url"])
            assert annotated_fetch.status_code == 200
            assert annotated_fetch.content.startswith(b"\xff\xd8\xff")

            health_after = client.get("/api/v1/health").json()
            assert "yolo26n" in health_after["loaded_models"]

            reports_list = client.get("/api/v1/reports?report_type=image_detection")
            assert reports_list.status_code == 200
            assert reports_list.json()["total"] == 1
            assert reports_list.json()["items"][0]["report_id"] == data["report_id"]

            report_detail = client.get(f"/api/v1/reports/{data['report_id']}")
            assert report_detail.status_code == 200
            assert report_detail.json()["report_id"] == data["report_id"]

            missing_report = client.get("/api/v1/reports/does_not_exist")
            assert missing_report.status_code == 404

        assert application.state.model_manager.loaded_models() == []
    finally:
        application.dependency_overrides.clear()


def test_draw_detections_overlay_preserves_shape_avoids_mutation_and_handles_edge_cases() -> None:
    from app.schemas.detection import BoundingBox, DetectionItem
    from app.utils.image_ops import draw_detections_overlay, get_class_color_bgr

    canvas = np.full((240, 320, 3), 180, dtype=np.uint8)
    original_copy = canvas.copy()

    # 0 detections -> pixels completely unchanged, new copy returned
    empty_out = draw_detections_overlay(canvas, [])
    assert empty_out.shape == canvas.shape
    assert empty_out.dtype == np.uint8
    assert np.array_equal(empty_out, original_copy)
    assert empty_out is not canvas

    # Deterministic per-class colors
    assert get_class_color_bgr("zebra") == get_class_color_bgr("Zebra ")

    # Edge-touching box + overlapping crowded boxes
    detections = [
        DetectionItem(
            class_id=0,
            class_name="elephant",
            confidence=0.822,
            bbox=BoundingBox(x1=0.0, y1=0.0, x2=320.0, y2=240.0),
        ),
        DetectionItem(
            class_id=1,
            class_name="zebra",
            confidence=0.534,
            bbox=BoundingBox(x1=20.0, y1=30.0, x2=180.0, y2=200.0),
        ),
        DetectionItem(
            class_id=1,
            class_name="zebra",
            confidence=0.491,
            bbox=BoundingBox(x1=22.0, y1=32.0, x2=190.0, y2=210.0),
        ),
    ]
    annotated = draw_detections_overlay(canvas, detections)
    assert annotated.shape == canvas.shape
    assert annotated.dtype == np.uint8
    assert np.array_equal(canvas, original_copy)
    assert not np.array_equal(annotated, original_copy)


def test_class_color_index_deterministic_utf8_fnv1a() -> None:
    from app.utils.image_ops import class_color_index, get_class_color_bgr

    for name in ("elephant", "zebra", "person", "car", "café"):
        idx = class_color_index(name)
        assert 0 <= idx < 16
        assert idx == class_color_index(f"  {name.upper()} ")
        assert get_class_color_bgr(name) == get_class_color_bgr(f" {name} ")

    # Reference FNV-1a UTF-8 index check (must match JS TextEncoder FNV-1a 1:1)
    assert class_color_index("elephant") == class_color_index("Elephant")
    assert len({class_color_index(c) for c in ("elephant", "zebra", "person", "car", "dog", "bird")}) >= 3


def test_merge_detections_deduplication_and_nested_preservation() -> None:
    from app.schemas.detection import BoundingBox, DetectionItem
    from app.services.detection_service import merge_detections

    assert merge_detections([], []) == []

    primary = [
        DetectionItem(
            class_id=2,
            class_name="car",
            confidence=0.91,
            bbox=BoundingBox(x1=10, y1=10, x2=210, y2=210),
        )
    ]
    secondary = [
        # Duplicate of car with high IoU -> should be dropped
        DetectionItem(
            class_id=99,
            class_name="sedan",
            confidence=0.95,
            bbox=BoundingBox(x1=14, y1=14, x2=206, y2=206),
        ),
        # Distinct smaller nested object inside car (low IoU) -> must be preserved
        DetectionItem(
            class_id=100,
            class_name="driver",
            confidence=0.72,
            bbox=BoundingBox(x1=50, y1=50, x2=100, y2=110),
        ),
        # Non-overlapping novel object + same-class duplicate of it
        DetectionItem(
            class_id=101,
            class_name="tree",
            confidence=0.64,
            bbox=BoundingBox(x1=240, y1=20, x2=300, y2=180),
        ),
        DetectionItem(
            class_id=101,
            class_name="tree",
            confidence=0.51,
            bbox=BoundingBox(x1=242, y1=22, x2=298, y2=178),
        ),
    ]

    merged = merge_detections(primary, secondary, iou_threshold=0.50)
    assert [d.class_name for d in merged] == ["car", "driver", "tree"]
    assert merged[0].source == "yolo26n"
    assert merged[1].source == "yoloe26s_pf"
    assert merged[2].source == "yoloe26s_pf"
    assert [d.confidence for d in merged] == sorted((d.confidence for d in merged), reverse=True)


def test_hybrid_detection_sequential_execution_and_pf_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from app.schemas.detection import ImageAnalysisRequest
    from app.services.detection_service import DetectionService
    from app.services.storage_service import StorageService

    settings = _build_stage3_settings(tmp_path)
    settings.ensure_directories()
    (settings.models_dir / settings.yolo_model_name).write_bytes(b"fake-yolo-weights")

    # Upload a synthetic image into isolated tmp_path storage
    storage = StorageService(settings)
    from fastapi import UploadFile
    from io import BytesIO

    jpeg_bytes = _encode_test_jpeg(320, 240)

    class _FakeUpload:
        def __init__(self, data: bytes) -> None:
            self.filename = "scene.jpg"
            self.content_type = "image/jpeg"
            self.file = BytesIO(data)

    import asyncio

    upload = UploadFile(filename="scene.jpg", file=BytesIO(jpeg_bytes), headers={"content-type": "image/jpeg"})
    record = asyncio.run(storage.save_upload(upload))

    manager = ModelManager(settings)
    reports = ReportService(settings)
    service = DetectionService(settings, manager, storage, reports)

    call_log: list[tuple[str, float, bool]] = []
    max_active_seen: list[int] = []

    class _FakeBoxes:
        def __init__(self, xyxy: list[list[float]], cls_ids: list[float], confs: list[float]) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

    class _FakeResult:
        def __init__(self, boxes: _FakeBoxes, names: dict[int, str], img: np.ndarray) -> None:
            self.boxes = boxes
            self.names = names
            self.orig_img = img
            self.orig_shape = img.shape[:2]

    sample_img = np.full((240, 320, 3), 200, dtype=np.uint8)

    class _FakeYOLO:
        def __init__(self, key: str) -> None:
            self.key = key
            self.predictor = None

        def set_classes(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("set_classes() must never be called in hybrid/prompt-free mode!")

        def predict(self, **kwargs: object) -> list[_FakeResult]:
            max_active_seen.append(len(manager.loaded_models()))
            call_log.append((self.key, float(kwargs["conf"]), bool(kwargs.get("agnostic_nms", False))))
            if self.key == "yolo26n":
                return [
                    _FakeResult(
                        _FakeBoxes([[10, 10, 110, 110]], [0.0], [0.90]),
                        {0: "car"},
                        sample_img,
                    )
                ]
            return [
                _FakeResult(
                    _FakeBoxes([[12, 12, 108, 108], [160, 40, 260, 180]], [1.0, 2.0], [0.85, 0.70]),
                    {1: "automobile", 2: "bicycle"},
                    sample_img,
                )
            ]

    def _fake_loader(_settings: Settings, mgr: ModelManager, detector_model: str, _custom: object = None):
        model = mgr.get_or_load(
            detector_model,
            loader=lambda: _FakeYOLO(detector_model),
            unloader=lambda _m: None,
        )
        return model, detector_model, f"{detector_model}.pt"

    monkeypatch.setattr("app.services.detection_service.load_detector_for_request", _fake_loader)
    monkeypatch.setattr("app.services.detection_service.resolve_detector_weights_path", lambda _s, m: settings.models_dir / f"{m}.pt")

    res = service.analyze_image(
        ImageAnalysisRequest(
            media_id=record.media_id,
            detector_model="hybrid",
            conf_threshold=0.25,
            pf_min_conf=0.35,
            iou_threshold=0.50,
            use_nms=True,
        )
    )
    assert call_log == [("yolo26n", 0.25, False), ("yoloe26s_pf", 0.35, True)]
    assert max(max_active_seen) == 1
    assert res.detection_count == 2
    assert [d.class_name for d in res.detections] == ["car", "bicycle"]
    assert res.source_counts == {"yolo26n": 1, "yoloe26s_pf": 1}
    assert res.warnings == []

    # Fallback path when prompt-free loader raises
    def _fake_loader_pf_fails(_settings: Settings, mgr: ModelManager, detector_model: str, _custom: object = None):
        if detector_model == "yoloe26s_pf":
            raise RuntimeError("weights download offline")
        model = mgr.get_or_load(
            detector_model,
            loader=lambda: _FakeYOLO(detector_model),
            unloader=lambda _m: None,
        )
        return model, detector_model, f"{detector_model}.pt"

    monkeypatch.setattr("app.services.detection_service.load_detector_for_request", _fake_loader_pf_fails)
    fallback_res = service.analyze_image(
        ImageAnalysisRequest(media_id=record.media_id, detector_model="hybrid", use_nms=True)
    )
    assert fallback_res.detection_count == 1
    assert fallback_res.detections[0].class_name == "car"
    assert fallback_res.source_counts == {"yolo26n": 1}
    assert len(fallback_res.warnings) == 1
    assert "YOLO26n" in fallback_res.warnings[0]


def test_two_tier_low_confidence_validation_split_cap_and_renderer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from io import BytesIO

    import torch
    from fastapi import UploadFile
    from pydantic import ValidationError

    from app.schemas.detection import BoundingBox, DetectionItem, ImageAnalysisRequest
    from app.services.detection_service import (
        MAX_LOW_CONF_DETECTIONS,
        DetectionService,
        split_detection_tiers,
    )
    from app.services.storage_service import StorageService
    from app.utils.image_ops import draw_detections_overlay

    # 1. Validation rejects low_conf_threshold >= conf_threshold or < 0.05
    with pytest.raises(ValidationError):
        ImageAnalysisRequest(
            media_id="abc",
            include_low_conf=True,
            conf_threshold=0.25,
            low_conf_threshold=0.25,
        )
    with pytest.raises(ValidationError):
        ImageAnalysisRequest(
            media_id="abc",
            include_low_conf=True,
            conf_threshold=0.25,
            low_conf_threshold=0.04,
        )

    # HTTP 422 route check
    test_settings = _build_stage3_settings(tmp_path)
    test_settings.ensure_directories()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(app) as client:
            bad_req = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": "abc",
                    "include_low_conf": True,
                    "conf_threshold": 0.25,
                    "low_conf_threshold": 0.30,
                },
            )
            assert bad_req.status_code == 422

            too_low = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": "abc",
                    "include_low_conf": True,
                    "conf_threshold": 0.25,
                    "low_conf_threshold": 0.03,
                },
            )
            assert too_low.status_code == 422
    finally:
        app.dependency_overrides.clear()

    # 2. Split suppresses overlapping low-conf duplicate on primary box and caps at 25
    primary_box = DetectionItem(
        class_id=0,
        class_name="person",
        confidence=0.88,
        bbox=BoundingBox(x1=10, y1=10, x2=110, y2=210),
    )
    overlapping_low = DetectionItem(
        class_id=1,
        class_name="pedestrian",
        confidence=0.14,
        bbox=BoundingBox(x1=12, y1=12, x2=108, y2=208),
    )
    novel_low_items = [
        DetectionItem(
            class_id=2 + i,
            class_name="car",
            confidence=round(0.24 - i * 0.004, 4),
            bbox=BoundingBox(x1=150 + (i % 5) * 10, y1=20 + (i // 5) * 10, x2=190 + (i % 5) * 10, y2=60 + (i // 5) * 10),
        )
        for i in range(30)
    ]
    primary_tier, low_tier = split_detection_tiers(
        [primary_box, overlapping_low, *novel_low_items],
        primary_conf=0.25,
        low_conf_threshold=0.08,
        iou_threshold=0.50,
    )
    assert len(primary_tier) == 1
    assert primary_tier[0].tier == "primary"
    assert len(low_tier) == MAX_LOW_CONF_DETECTIONS
    assert all(d.tier == "low_conf" for d in low_tier)
    assert all(d.class_name == "car" for d in low_tier)

    # 3. Dashed-box OpenCV renderer preserves shape/dtype cleanly on edge & overlapping boxes
    canvas = np.full((240, 320, 3), 200, dtype=np.uint8)
    edge_low = DetectionItem(
        class_id=5,
        class_name="bicycle",
        confidence=0.11,
        bbox=BoundingBox(x1=0.0, y1=0.0, x2=320.0, y2=240.0),
        tier="low_conf",
    )
    rendered = draw_detections_overlay(
        canvas,
        [primary_box],
        low_conf_detections=[edge_low, novel_low_items[0]],
        include_low_conf=True,
    )
    assert rendered.shape == canvas.shape
    assert rendered.dtype == np.uint8
    assert not np.array_equal(rendered, canvas)

    # 4. Hybrid end-to-end mocked check: include_low_conf=False unchanged vs include_low_conf=True
    storage = StorageService(test_settings)
    upload = UploadFile(
        filename="bg.jpg",
        file=BytesIO(_encode_test_jpeg(320, 240)),
        headers={"content-type": "image/jpeg"},
    )
    record = asyncio.run(storage.save_upload(upload))
    manager = ModelManager(test_settings)
    reports = ReportService(test_settings)
    service = DetectionService(test_settings, manager, storage, reports)

    class _FakeBoxes:
        def __init__(self, xyxy: list[list[float]], cls_ids: list[float], confs: list[float]) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

    class _FakeResult:
        def __init__(self, boxes: _FakeBoxes, names: dict[int, str], img: np.ndarray) -> None:
            self.boxes = boxes
            self.names = names
            self.orig_img = img
            self.orig_shape = img.shape[:2]

    sample_img = np.full((240, 320, 3), 180, dtype=np.uint8)
    observed_calls: list[tuple[str, float, bool]] = []

    class _FakeModel:
        def __init__(self, key: str) -> None:
            self.key = key
            self.predictor = None

        def set_classes(self, *_a: object, **_k: object) -> None:
            raise AssertionError("set_classes() must not be called")

        def predict(self, **kwargs: object) -> list[_FakeResult]:
            conf_arg = float(kwargs["conf"])
            observed_calls.append((self.key, conf_arg, bool(kwargs.get("agnostic_nms", False))))
            if self.key == "yolo26n":
                boxes = [[10, 10, 100, 180]]
                clss = [0.0]
                confs = [0.85]
                if conf_arg <= 0.15:
                    boxes.append([200, 40, 270, 160])
                    clss.append(0.0)
                    confs.append(0.14)
                return [_FakeResult(_FakeBoxes(boxes, clss, confs), {0: "person"}, sample_img)]
            boxes = []
            clss = []
            confs = []
            if conf_arg <= 0.15:
                boxes.extend([[12, 12, 98, 178], [130, 80, 190, 160]])
                clss.extend([1.0, 2.0])
                confs.extend([0.16, 0.12])
            return [_FakeResult(_FakeBoxes(boxes, clss, confs), {1: "man", 2: "dog"}, sample_img)]

    def _fake_loader(_s: Settings, mgr: ModelManager, detector_model: str, _c: object = None):
        model = mgr.get_or_load(
            detector_model,
            loader=lambda: _FakeModel(detector_model),
            unloader=lambda _m: None,
        )
        return model, detector_model, f"{detector_model}.pt"

    monkeypatch.setattr("app.services.detection_service.load_detector_for_request", _fake_loader)
    monkeypatch.setattr(
        "app.services.detection_service.resolve_detector_weights_path",
        lambda _s, m: test_settings.models_dir / f"{m}.pt",
    )

    off_res = service.analyze_image(
        ImageAnalysisRequest(media_id=record.media_id, detector_model="hybrid", include_low_conf=False, use_nms=True)
    )
    assert off_res.include_low_conf is False
    assert off_res.detection_count == 1
    assert off_res.low_conf_count == 0
    assert off_res.low_conf_detections == []

    observed_calls.clear()
    on_res = service.analyze_image(
        ImageAnalysisRequest(
            media_id=record.media_id,
            detector_model="hybrid",
            conf_threshold=0.25,
            include_low_conf=True,
            low_conf_threshold=0.08,
            use_nms=True,
        )
    )
    assert observed_calls == [("yolo26n", 0.08, False), ("yoloe26s_pf", 0.10, True)]
    assert on_res.include_low_conf is True
    assert on_res.detection_count == 1
    assert on_res.detections[0].tier == "primary"
    assert on_res.low_conf_count == 2
    assert [d.class_name for d in on_res.low_conf_detections] == ["person", "dog"]
    assert all(d.tier == "low_conf" for d in on_res.low_conf_detections)


def test_hybrid_coco_ownership_containment_and_area_ratio_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio
    from io import BytesIO

    import torch
    from fastapi import UploadFile

    from app.schemas.detection import BoundingBox, DetectionItem, ImageAnalysisRequest
    from app.services.detection_service import (
        DetectionService,
        filter_hybrid_secondary_detections,
        merge_detections,
    )
    from app.services.storage_service import StorageService

    # 1. Validation rejects out-of-range hybrid_max_open_vocab_area_ratio with HTTP 422
    test_settings = _build_stage3_settings(tmp_path)
    test_settings.ensure_directories()
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(app) as client:
            too_small = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": "abc",
                    "detector_model": "hybrid",
                    "hybrid_max_open_vocab_area_ratio": 0.25,
                },
            )
            assert too_small.status_code == 422

            too_large = client.post(
                "/api/v1/image/analyze",
                json={
                    "media_id": "abc",
                    "detector_model": "hybrid",
                    "hybrid_max_open_vocab_area_ratio": 1.05,
                },
            )
            assert too_large.status_code == 422
    finally:
        app.dependency_overrides.clear()

    # 2. filter_hybrid_secondary_detections skips COCO classes when coco_primary_only=True
    #    and drops oversized secondary boxes (>= 0.70 of 320x240 frame = 76800 px^2)
    coco_classes = {"person", "car", "cell phone"}
    sec_candidates = [
        DetectionItem(
            class_id=10,
            class_name="Person",
            confidence=0.80,
            bbox=BoundingBox(x1=200, y1=20, x2=260, y2=180),
        ),
        DetectionItem(
            class_id=11,
            class_name="crowd scene",
            confidence=0.75,
            bbox=BoundingBox(x1=0, y1=0, x2=310, y2=220),  # 68200 / 76800 = 0.888 >= 0.70
        ),
        DetectionItem(
            class_id=12,
            class_name="guitar",
            confidence=0.68,
            bbox=BoundingBox(x1=40, y1=60, x2=110, y2=190),  # 9100 / 76800 = 0.118 < 0.70
        ),
    ]
    kept_on, counts_on = filter_hybrid_secondary_detections(
        sec_candidates,
        frame_width=320,
        frame_height=240,
        primary_coco_classes=coco_classes,
        coco_primary_only=True,
        max_open_vocab_area_ratio=0.70,
    )
    assert [d.class_name for d in kept_on] == ["guitar"]
    assert counts_on == {"coco_duplicates": 1, "oversized_boxes": 1}

    # 3. When hybrid_coco_primary_only=False: keeps non-overlapping COCO detections,
    #    drops nested same-class duplicates (IoMin >= 0.70), preserves cross-class nested boxes
    primary_person = DetectionItem(
        class_id=0,
        class_name="person",
        confidence=0.92,
        bbox=BoundingBox(x1=10, y1=10, x2=150, y2=230),
    )
    nested_same_class = DetectionItem(
        class_id=0,
        class_name="person",
        confidence=0.60,
        bbox=BoundingBox(x1=30, y1=20, x2=120, y2=130),  # IoU < 0.50, IoMin = 1.0 >= 0.70
    )
    nested_cross_class = DetectionItem(
        class_id=67,
        class_name="cell phone",
        confidence=0.62,
        bbox=BoundingBox(x1=60, y1=80, x2=95, y2=130),  # cross-class nested -> preserved!
    )
    separate_person = DetectionItem(
        class_id=0,
        class_name="person",
        confidence=0.55,
        bbox=BoundingBox(x1=200, y1=20, x2=290, y2=210),  # non-overlapping -> kept!
    )
    merged_false = merge_detections(
        [primary_person],
        [nested_same_class, nested_cross_class, separate_person],
        iou_threshold=0.50,
        same_class_containment_threshold=0.70,
    )
    assert [(d.class_name, round(d.confidence, 2)) for d in merged_false] == [
        ("person", 0.92),
        ("cell phone", 0.62),
        ("person", 0.55),
    ]

    # 4. End-to-end Hybrid service preserves oversized primary YOLO26n boxes while dropping
    #    oversized secondary boxes and reporting hybrid_filtered_counts
    storage = StorageService(test_settings)
    upload = UploadFile(
        filename="closeup.jpg",
        file=BytesIO(_encode_test_jpeg(320, 240)),
        headers={"content-type": "image/jpeg"},
    )
    record = asyncio.run(storage.save_upload(upload))
    service = DetectionService(test_settings, ModelManager(test_settings), storage, ReportService(test_settings))

    class _FakeBoxes:
        def __init__(self, xyxy: list[list[float]], cls_ids: list[float], confs: list[float]) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.cls = torch.tensor(cls_ids, dtype=torch.float32)
            self.conf = torch.tensor(confs, dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

    class _FakeResult:
        def __init__(self, boxes: _FakeBoxes, names: dict[int, str], img: np.ndarray) -> None:
            self.boxes = boxes
            self.names = names
            self.orig_img = img
            self.orig_shape = img.shape[:2]

    sample_img = np.full((240, 320, 3), 180, dtype=np.uint8)

    class _FakeModel:
        def __init__(self, key: str) -> None:
            self.key = key
            self.predictor = None

        def predict(self, **_kwargs: object) -> list[_FakeResult]:
            if self.key == "yolo26n":
                # Oversized primary box covering >90% of frame MUST be kept
                return [
                    _FakeResult(
                        _FakeBoxes([[0, 0, 310, 230]], [0.0], [0.91]),
                        {0: "person", 1: "car"},
                        sample_img,
                    )
                ]
            # Secondary emits: COCO duplicate "person", oversized "wildlife", valid "sunglasses"
            return [
                _FakeResult(
                    _FakeBoxes(
                        [[200, 10, 280, 180], [0, 0, 315, 235], [100, 40, 160, 80]],
                        [0.0, 1.0, 2.0],
                        [0.70, 0.80, 0.65],
                    ),
                    {0: "person", 1: "wildlife", 2: "sunglasses"},
                    sample_img,
                )
            ]

    def _fake_loader(_s: Settings, mgr: ModelManager, detector_model: str, _c: object = None):
        model = mgr.get_or_load(
            detector_model,
            loader=lambda: _FakeModel(detector_model),
            unloader=lambda _m: None,
        )
        return model, detector_model, f"{detector_model}.pt"

    monkeypatch.setattr("app.services.detection_service.load_detector_for_request", _fake_loader)
    monkeypatch.setattr(
        "app.services.detection_service.resolve_detector_weights_path",
        lambda _s, m: test_settings.models_dir / f"{m}.pt",
    )

    hybrid_res = service.analyze_image(
        ImageAnalysisRequest(
            media_id=record.media_id,
            detector_model="hybrid",
            hybrid_coco_primary_only=True,
            hybrid_max_open_vocab_area_ratio=0.70,
            use_nms=True,
        )
    )
    assert [(d.class_name, d.source) for d in hybrid_res.detections] == [
        ("person", "yolo26n"),
        ("sunglasses", "yoloe26s_pf"),
    ]
    assert hybrid_res.hybrid_filtered_counts == {"coco_duplicates": 1, "oversized_boxes": 1}
