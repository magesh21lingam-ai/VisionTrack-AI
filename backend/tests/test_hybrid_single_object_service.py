"""Synthetic OpenCV/NumPy unit tests for bidirectional single dark-object hybrid tracking helpers."""

from __future__ import annotations

import cv2
import numpy as np

from app.services.hybrid_single_object_service import (
    _split_yoloe_target_and_person,
    compute_horizon_y,
    find_dark_tire_blob,
    interpolate_records,
)


def _make_sand_background(*, width: int = 480, height: int = 320) -> np.ndarray:
    """Create a synthetic sunlit sand vertical gradient frame cleanly in NumPy."""
    y_grad = np.linspace(205.0, 175.0, height, dtype=np.float32)[:, None]
    x_wave = 6.0 * np.sin(np.linspace(0.0, 4.0 * np.pi, width, dtype=np.float32))[None, :]
    base = np.clip(y_grad + x_wave, 0, 255).astype(np.uint8)
    frame = np.stack(
        [
            np.clip(base.astype(np.int16) - 25, 0, 255).astype(np.uint8),
            np.clip(base.astype(np.int16) - 5, 0, 255).astype(np.uint8),
            base,
        ],
        axis=-1,
    )
    return frame


def test_thin_hollow_dark_ring_detected_without_morph_open_breakage() -> None:
    frame = _make_sand_background(width=480, height=320)
    center = (240, 180)
    # Draw a thin 3px hollow dark ring on sunlit sand (radius 22px, dark BGR)
    cv2.ellipse(
        frame,
        center=center,
        axes=(14, 24),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=(22, 24, 28),
        thickness=3,
    )

    box, contrast = find_dark_tire_blob(
        frame,
        pred_cx=245.0,
        pred_cy=176.0,
        roi_box=(160, 100, 320, 260),
        top_cut_px=0,
        min_area=10,
        max_area=int(0.06 * 480 * 320),
        local_delta=20.0,
        min_contrast=28.0,
        last_bh=48.0,
    )
    assert box is not None
    assert contrast >= 28.0
    x1, y1, x2, y2 = box
    assert x1 <= 232 and x2 >= 248
    assert y1 <= 160 and y2 >= 200


def test_blank_uniform_sand_returns_none_with_no_ghost_box() -> None:
    frame = _make_sand_background(width=480, height=320)
    box, contrast = find_dark_tire_blob(
        frame,
        pred_cx=240.0,
        pred_cy=180.0,
        roi_box=None,
        top_cut_px=0,
        min_area=10,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=28.0,
        last_bh=None,
    )
    assert box is None
    assert contrast == 0.0


def test_interpolate_records_fills_short_gap_and_skips_lost_gap() -> None:
    fps = 25.0
    records = {
        0: {"frame_idx": 0, "t_sec": 0.0, "box": [100, 100, 130, 150], "src": "YOLOE", "score": 0.8},
        # Short gap of 3 frames (0.12s <= 0.6s) should interpolate cleanly
        3: {"frame_idx": 3, "t_sec": 0.12, "box": [112, 106, 142, 156], "src": "CV_FALLBACK", "score": 45.0},
        # Long LOST gap (2.0s > 0.6s and box=None) must NOT bridge boxes
        25: {"frame_idx": 25, "t_sec": 1.0, "box": None, "src": "LOST", "score": 0.0},
        53: {"frame_idx": 53, "t_sec": 2.12, "box": [300, 140, 330, 190], "src": "CV_REACQ", "score": 52.0},
    }

    filled = interpolate_records(records, fps=fps, max_gap_s=0.6, max_jump_px=220.0)
    # Frames 1 and 2 interpolated between frame 0 and 3
    assert 1 in filled and filled[1]["src"] == "INTERP"
    assert filled[1]["box"] == [104, 102, 134, 152]
    assert 2 in filled and filled[2]["src"] == "INTERP"
    assert filled[2]["box"] == [108, 104, 138, 154]

    # Long LOST segment remains strictly free of ghost interpolated boxes
    for f_idx in range(4, 53):
        if f_idx == 25:
            assert filled[25]["box"] is None
            assert filled[25]["src"] == "LOST"
        else:
            assert f_idx not in filled


def test_reacq_rejects_wide_horizontal_shadow_and_accepts_upright_ring() -> None:
    frame = _make_sand_background(width=480, height=320)
    # Wide horizontal footprint / shadow bar (width ~ 110, height ~ 14 -> aspect > 2.5)
    cv2.rectangle(frame, (80, 220), (190, 234), (15, 16, 18), thickness=-1)

    shadow_only_box, shadow_contrast = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=38.0,
        mode="CV_REACQ",
    )
    assert shadow_only_box is None
    assert shadow_contrast == 0.0

    # Add an upright dark ring (aspect ~ 0.6) -> CV_REACQ should pick the upright ring, never the wide shadow
    cv2.ellipse(
        frame,
        center=(320, 190),
        axes=(14, 24),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=(18, 20, 24),
        thickness=4,
    )
    ring_box, ring_contrast = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=38.0,
        mode="CV_REACQ",
    )
    assert ring_box is not None
    assert ring_contrast >= 38.0
    assert ring_box[0] >= 295 and ring_box[2] <= 345


def test_person_exclusion_blocks_blob_inside_person_and_allows_ring_above() -> None:
    frame = _make_sand_background(width=480, height=320)
    person_box = (180, 120, 260, 290)

    # Dark blob centered squarely inside the person exclusion box
    cv2.rectangle(frame, (205, 180), (235, 225), (15, 18, 22), thickness=-1)
    blocked_box, _ = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=28.0,
        mode="CV_REACQ",
        person_boxes=[person_box],
    )
    assert blocked_box is None

    # Dark ring raised ABOVE the person's head (center y=75 < person y1=120) -> passes cleanly
    cv2.ellipse(
        frame,
        center=(220, 78),
        axes=(14, 22),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=(16, 18, 22),
        thickness=4,
    )
    above_box, above_contrast = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=28.0,
        mode="CV_REACQ",
        person_boxes=[person_box],
    )
    assert above_box is not None
    assert above_contrast >= 28.0
    assert above_box[3] <= person_box[1] + 5


def test_tilted_sky_and_jagged_orange_cliff_notch_rejected_in_favor_of_ground_ring() -> None:
    w, h = 480, 320
    # Smooth gray neutral ground across lower frame (BGR ~(165, 165, 165))
    frame = np.full((h, w, 3), 165, dtype=np.uint8)

    # Tilted blue sky dipping from y=12% on left to y=30% on right (BGR: B=235, G=165, R=105)
    for x in range(w):
        sky_bottom = int(round((0.12 + 0.18 * (x / float(w - 1))) * h))
        frame[0:sky_bottom, x] = (235, 165, 105)
        # Orange/rust mountain rock band right beneath tilted sky line (~30%..42% on right)
        rock_bottom = min(h, sky_bottom + int(0.14 * h))
        frame[sky_bottom:rock_bottom, x] = (30, 125, 225)

    # Jagged high-contrast dark mountain cliff notch around y=33% on the right half (x=360..392, y=98..122)
    cv2.rectangle(frame, (362, 100), (390, 122), (10, 12, 15), thickness=-1)
    # Bright sunlight cliff streaks around notch to simulate high-std rocky halo
    cv2.line(frame, (356, 98), (396, 104), (245, 240, 235), 2)
    cv2.line(frame, (356, 118), (396, 124), (20, 25, 30), 2)

    horizon_y = compute_horizon_y(frame, sky_margin_frac=0.08)
    # Horizon dips deeper on the right (below 30% sky + 8% margin -> past cliff notch)
    assert horizon_y[375] > int(0.32 * h)

    # Dark hollow ring on smooth gray ground at y=80% (y ~ 256)
    cv2.ellipse(
        frame,
        center=(240, int(0.80 * h)),
        axes=(14, 22),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=(20, 22, 26),
        thickness=4,
    )

    picked_box, contrast = find_dark_tire_blob(
        frame,
        pred_cx=235.0,
        pred_cy=248.0,
        roi_box=None,
        top_cut_px=int(0.15 * h),
        min_area=28,
        max_area=int(0.05 * w * h),
        local_delta=20.0,
        min_contrast=38.0,
        last_bh=44.0,
        mode="CV_REACQ",
        missed=4,
        horizon_y=horizon_y,
    )
    assert picked_box is not None
    assert contrast >= 38.0
    # Must select the smooth-ground ring near y=80% (256), never the cliff notch near y=33% (106)
    cy = (picked_box[1] + picked_box[3]) * 0.5
    assert cy >= int(0.65 * h)
    assert 215 <= (picked_box[0] + picked_box[2]) * 0.5 <= 265


def test_reacq_detects_smooth_ground_thin_edge_on_sliver_with_large_last_bh() -> None:
    frame = _make_sand_background(width=480, height=320)
    # 3x14 upright edge-on sliver on smooth sand (contourArea < 28, ratio 14/70 = 0.20 < 0.25)
    frame[210:224, 240:243] = (14, 16, 20)

    box, contrast = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=38.0,
        last_bh=70.0,
        mode="CV_REACQ",
        last_area=2000.0,
        missed=6,
    )
    assert box is not None
    assert contrast >= 38.0
    assert box[0] <= 241 <= box[2]
    assert box[1] <= 217 <= box[3]


def test_fallback_detects_thin_1_to_2px_upright_sliver() -> None:
    frame = _make_sand_background(width=480, height=320)
    # 2x11 thin upright sliver whose OpenCV contourArea can round below 6 px
    frame[180:191, 210:212] = (12, 14, 18)

    box, contrast = find_dark_tire_blob(
        frame,
        pred_cx=211.0,
        pred_cy=185.0,
        roi_box=(150, 120, 270, 250),
        top_cut_px=int(0.15 * 320),
        min_area=10,
        max_area=int(0.06 * 480 * 320),
        local_delta=20.0,
        min_contrast=28.0,
        last_bh=14.0,
        mode="CV_FALLBACK",
    )
    assert box is not None
    assert contrast >= 28.0
    assert box[0] <= 211 <= box[2]
    assert box[1] <= 185 <= box[3]


def test_reacq_rejects_jagged_small_speck_and_wide_shadow_while_keeping_clean_sliver() -> None:
    frame = _make_sand_background(width=480, height=320)
    # Wide flat shadow bar
    cv2.rectangle(frame, (40, 220), (140, 232), (10, 12, 15), thickness=-1)
    # Small 3x12 dark speck on a textured rock surface whose lighter/darker facets stay
    # within local_delta (< 20 below local mean), keeping halo_std (~18) > 12.0 so
    # the smooth-ground thin-sliver fast path rejects the jagged speck.
    for yy in range(86, 130, 4):
        for xx in range(306, 350, 4):
            val = 216 if ((xx + yy) // 4) % 2 == 0 else 180
            frame[yy : yy + 4, xx : xx + 4] = (val - 15, val - 5, val)
    frame[102:114, 325:328] = (8, 10, 12)

    rejected_box, _ = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=38.0,
        last_bh=70.0,
        mode="CV_REACQ",
    )
    assert rejected_box is None

    # Clean 3x14 smooth-ground sliver should now win without interference
    frame[230:244, 240:243] = (14, 16, 20)
    clean_box, clean_contrast = find_dark_tire_blob(
        frame,
        pred_cx=None,
        pred_cy=None,
        roi_box=None,
        top_cut_px=int(0.15 * 320),
        min_area=28,
        max_area=int(0.05 * 480 * 320),
        local_delta=20.0,
        min_contrast=38.0,
        last_bh=70.0,
        mode="CV_REACQ",
    )
    assert clean_box is not None
    assert clean_contrast >= 38.0
    assert clean_box[0] <= 241 <= clean_box[2]


def test_split_yoloe_ignores_tiny_person_false_positives_and_keeps_real_people() -> None:
    class _FakeBoxes:
        def __init__(self, xyxy, conf, cls):
            self.xyxy = np.array(xyxy, dtype=np.float32)
            self.conf = np.array(conf, dtype=np.float32)
            self.cls = np.array(cls, dtype=np.float32)

        def __len__(self) -> int:
            return len(self.xyxy)

    class _FakeRes:
        def __init__(self, boxes):
            self.boxes = boxes

    res = _FakeRes(
        _FakeBoxes(
            xyxy=[
                [100, 100, 107, 118],  # tiny 7x18 edge-on tire misclassified as person
                [200, 140, 214, 175],  # 14x35 low-conf 0.18 noise
                [300, 110, 330, 182],  # genuine standing person 30x72, conf=0.62
                [400, 200, 420, 230],  # genuine target class 0
            ],
            conf=[0.32, 0.18, 0.62, 0.45],
            cls=[1, 1, 1, 0],
        )
    )
    targets, persons = _split_yoloe_target_and_person(
        res, 848, 480, enable_person_exclusion=True
    )
    assert len(targets) == 1
    assert targets[0][0] == (400, 200, 420, 230)
    assert persons == [(300, 110, 330, 182)]


