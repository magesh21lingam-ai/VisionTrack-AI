import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE


def find_default_video() -> str:
    search_roots = [Path("."), Path("storage/uploads"), Path.home() / "Downloads"]
    for root in search_roots:
        if not root.exists():
            continue
        for p in root.rglob("*.mp4"):
            name = p.name.lower()
            if "12.40.12" in name and "tracked" not in name and "hybrid" not in name:
                return str(p)
    raise FileNotFoundError(
        "Could not auto-find WhatsApp Video 2026-12-22 at 12.40.12 PM.mp4. Pass --video <path>."
    )


def find_default_weights() -> str:
    for p in [Path("yoloe-26s-seg.pt"), Path("..") / "yoloe-26s-seg.pt"]:
        if p.exists():
            return str(p)
    for p in Path(".").rglob("yoloe-26s-seg.pt"):
        return str(p)
    return "yoloe-26s-seg.pt"


def parse_bbox(text: str) -> tuple[int, int, int, int]:
    parts = [int(float(v.strip())) for v in text.split(",")]
    if len(parts) != 4:
        raise ValueError("--seed-bbox must be x1,y1,x2,y2")
    return parts[0], parts[1], parts[2], parts[3]


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def box_area(box: tuple[int, int, int, int]) -> float:
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def clamp_box(box, w: int, h: int) -> tuple[int, int, int, int]:
    x1 = int(clamp(box[0], 0, w - 1))
    y1 = int(clamp(box[1], 0, h - 1))
    x2 = int(clamp(box[2], x1 + 1, w))
    y2 = int(clamp(box[3], y1 + 1, h))
    return x1, y1, x2, y2


def snap_stride(sec: float, fps: float, stride: int, total_frames: int) -> int:
    idx = (int(round(sec * fps)) // stride) * stride
    return int(clamp(idx, 0, max(0, total_frames - 1)))


def find_dark_tire_blob(
    frame_bgr: np.ndarray,
    pred_cx: float | None,
    pred_cy: float | None,
    roi_box: tuple[int, int, int, int] | None,
    top_cut_px: int,
    min_area: int,
    max_area: int,
    local_delta: float,
    min_contrast: float,
    last_bh: float | None = None,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Detect a dark hollow ring, thin vertical edge-on bar, or flat oval on sand."""
    h, w = frame_bgr.shape[:2]
    is_global = roi_box is None
    if is_global:
        x1, y1, x2, y2 = 0, top_cut_px, w, h
    else:
        x1 = max(0, roi_box[0])
        y1 = max(top_cut_px, roi_box[1])
        x2 = min(w, roi_box[2])
        y2 = min(h, roi_box[3])
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return None, 0.0

    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=25)
    diff = bg.astype(np.float32) - gray.astype(np.float32)

    dark_mask = (diff >= local_delta).astype(np.uint8) * 255
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0

    valid = []
    for c in contours:
        area = cv2.contourArea(c)
        if min_area <= area <= max_area:
            valid.append((area, c))
    if not valid:
        return None, 0.0
    valid.sort(key=lambda item: item[0], reverse=True)
    valid = valid[:40]

    pad = 10
    rh, rw = gray.shape[:2]
    pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    best_box = None
    best_contrast = 0.0
    best_score = float("inf")

    for area, c in valid:
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 2 or bh < 4 or bw > 0.35 * w or bh > 0.55 * h:
            continue
        aspect = bw / float(max(bh, 1))
        if not (0.05 <= aspect <= 5.5):
            continue
        if is_global and (y1 + by) <= top_cut_px + 2:
            continue

        sy1, sy2 = max(0, by - pad), min(rh, by + bh + pad)
        sx1, sx2 = max(0, bx - pad), min(rw, bx + bw + pad)
        sub_gray = gray[sy1:sy2, sx1:sx2]
        sub_dark = dark_mask[sy1:sy2, sx1:sx2]

        c_shift = c - np.array([[[sx1, sy1]]], dtype=c.dtype)
        c_mask = np.zeros(sub_gray.shape, dtype=np.uint8)
        cv2.drawContours(c_mask, [c_shift], -1, 255, thickness=-1)

        inside_pixels = sub_gray[(c_mask > 0) & (sub_dark > 0)]
        if inside_pixels.size == 0:
            inside_pixels = sub_gray[c_mask > 0]

        halo_mask = cv2.subtract(cv2.dilate(c_mask, pad_k), cv2.dilate(c_mask, inner_k))
        halo_pixels = sub_gray[(halo_mask > 0) & (sub_dark == 0)]
        if halo_pixels.size == 0:
            halo_pixels = sub_gray[halo_mask > 0]
        if inside_pixels.size == 0 or halo_pixels.size == 0:
            continue

        blob_dark = float(np.percentile(inside_pixels, 25))
        halo_median = float(np.median(halo_pixels))
        contrast = halo_median - blob_dark

        req_contrast = min_contrast
        if contrast < req_contrast:
            continue

        if is_global:
            score = -contrast - min(area, 600.0) * 0.015
        else:
            cx = x1 + bx + bw / 2.0
            cy = y1 + by + bh / 2.0
            dist = math.hypot(cx - pred_cx, cy - pred_cy)
            height_penalty = 0.0
            if last_bh is not None and last_bh > 0:
                ratio = bh / last_bh
                if ratio < 0.25 or ratio > 4.0:
                    height_penalty = 60.0
                else:
                    height_penalty = abs(math.log(ratio)) * 18.0
            score = dist + height_penalty - contrast * 0.35

        if score < best_score:
            best_score = score
            best_contrast = contrast
            best_box = clamp_box((x1 + bx, y1 + by, x1 + bx + bw, y1 + by + bh), w, h)

    return best_box, best_contrast


def find_best_anchor(
    cap: cv2.VideoCapture,
    model: YOLOE,
    fps: float,
    total_frames: int,
    w: int,
    h: int,
    imgsz: int,
    conf: float,
) -> tuple[int, tuple[int, int, int, int], float]:
    """Scan ~1 frame every 5s (skipping 0-5s ridge people) to pick strongest wheel anchor."""
    step = max(1, int(fps * 5))
    start = min(max(0, total_frames - 1), int(fps * 5))
    for try_conf in (conf, max(0.05, conf * 0.6)):
        best = None
        for idx in range(start, total_frames, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            res = model.predict(frame, imgsz=imgsz, conf=try_conf, iou=0.5, verbose=False)[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            for b, cf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                box = clamp_box(b, w, h)
                if box_area(box) > 0.25 * w * h:
                    continue
                if best is None or cf > best[2]:
                    best = (idx, box, float(cf))
        if best is not None:
            return best
    raise RuntimeError("No automatic YOLOE anchor found. Re-run with --pick-roi --seed-sec 155.")


def make_state(anchor_box: tuple[int, int, int, int]) -> dict:
    return {
        "last_center": box_center(anchor_box),
        "last_bh": float(anchor_box[3] - anchor_box[1]),
        "vx": 0.0,
        "vy": 0.0,
        "missed": 0,
        "cv_streak": 0,
        "pending": None,
    }


def step_tracker(
    frame: np.ndarray,
    fidx: int,
    step_num: int,
    state: dict,
    model: YOLOE,
    args: argparse.Namespace,
    fps: float,
    w: int,
    h: int,
) -> tuple[dict, dict | None]:
    t_sec = fidx / fps
    top_cut = int(0.40 * h) if t_sec < 4.0 else int(0.12 * h)
    max_v = 28.0 * args.stride
    pcx = state["last_center"][0] + state["vx"] if state["last_center"] else w / 2.0
    pcy = state["last_center"][1] + state["vy"] if state["last_center"] else h / 2.0

    if state["missed"] == 0:
        use_yoloe = (step_num % args.yoloe_every == 0) or (state["last_center"] is None)
    else:
        use_yoloe = (state["missed"] in (1, 2)) or (state["missed"] % 6 == 0)

    picked = None
    if use_yoloe:
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.5, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            max_dist = min(420.0, 210.0 + state["missed"] * 35.0)
            near, far_high = [], []
            for b, cf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                box = clamp_box(b, w, h)
                if box_area(box) > 0.25 * w * h:
                    continue
                if t_sec < 4.0 and box[3] < 0.40 * h:
                    continue
                cx, cy = box_center(box)
                d = math.hypot(cx - pcx, cy - pcy)
                if state["last_center"] is not None and state["missed"] < args.global_after_missed and d <= max_dist:
                    near.append((d, box, float(cf)))
                elif state["missed"] >= args.global_after_missed and cf >= args.reacq_conf:
                    far_high.append((float(cf), box))
            if near:
                _, box, cf = min(near, key=lambda x: x[0])
                picked = (box, cf)
            elif far_high:
                cf, box = max(far_high, key=lambda x: x[0])
                picked = (box, cf)

    if picked is not None:
        box, cf = picked
        cx, cy = box_center(box)
        if state["last_center"] is not None and state["missed"] <= 3:
            state["vx"] = clamp(cx - state["last_center"][0], -max_v, max_v)
            state["vy"] = clamp(cy - state["last_center"][1], -max_v, max_v)
        else:
            state["vx"] = state["vy"] = 0.0
        state["last_center"] = (cx, cy)
        state["last_bh"] = float(box[3] - box[1])
        state["missed"] = 0
        state["cv_streak"] = 0
        state["pending"] = None
        return (
            {"frame_idx": fidx, "t_sec": round(t_sec, 3), "box": list(box), "src": "YOLOE", "score": round(cf, 3)},
            None,
        )

    # Local OpenCV tracking while target was seen recently
    if state["last_center"] is not None and state["missed"] < args.global_after_missed:
        sr = min(240, int(95 + state["missed"] * 28))
        roi_box = (int(pcx - sr), int(pcy - sr), int(pcx + sr), int(pcy + sr))
        box, contrast = find_dark_tire_blob(
            frame,
            pcx,
            pcy,
            roi_box=roi_box,
            top_cut_px=int(0.40 * h) if t_sec < 4.0 else 0,
            min_area=args.min_area,
            max_area=int(0.06 * w * h),
            local_delta=args.local_delta,
            min_contrast=args.min_contrast,
            last_bh=state["last_bh"],
        )
        if box is not None:
            cx, cy = box_center(box)
            state["vx"] = clamp(cx - state["last_center"][0], -max_v, max_v)
            state["vy"] = clamp(cy - state["last_center"][1], -max_v, max_v)
            state["last_center"] = (cx, cy)
            state["last_bh"] = float(box[3] - box[1])
            state["missed"] = 0
            state["cv_streak"] += 1
            state["pending"] = None
            return (
                {"frame_idx": fidx, "t_sec": round(t_sec, 3), "box": list(box), "src": "CV_FALLBACK", "score": round(contrast, 1)},
                None,
            )

    # Full-frame high-contrast OpenCV re-acquisition with 2-frame confirmation
    if state["missed"] >= args.global_after_missed:
        gbox, gcontrast = find_dark_tire_blob(
            frame,
            None,
            None,
            roi_box=None,
            top_cut_px=top_cut,
            min_area=args.reacq_min_area,
            max_area=int(0.05 * w * h),
            local_delta=args.local_delta,
            min_contrast=args.reacq_contrast,
            last_bh=None,
        )
        if gbox is not None:
            pending = state["pending"]
            if pending is not None:
                c1, c2 = box_center(pending["box"]), box_center(gbox)
                if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) <= 200.0:
                    state["vx"] = clamp(c2[0] - c1[0], -max_v, max_v)
                    state["vy"] = clamp(c2[1] - c1[1], -max_v, max_v)
                    state["last_center"] = c2
                    state["last_bh"] = float(gbox[3] - gbox[1])
                    state["missed"] = 0
                    state["cv_streak"] = 2
                    state["pending"] = None
                    backfill = {
                        "frame_idx": pending["fidx"],
                        "t_sec": pending["t_sec"],
                        "box": list(pending["box"]),
                        "src": "CV_REACQ",
                        "score": round(pending["contrast"], 1),
                    }
                    cur = {
                        "frame_idx": fidx,
                        "t_sec": round(t_sec, 3),
                        "box": list(gbox),
                        "src": "CV_REACQ",
                        "score": round(gcontrast, 1),
                    }
                    return cur, backfill
            state["pending"] = {"fidx": fidx, "t_sec": round(t_sec, 3), "box": gbox, "contrast": gcontrast}
        else:
            state["pending"] = None

    state["missed"] += 1
    state["vx"] *= 0.7
    state["vy"] *= 0.7
    return {"frame_idx": fidx, "t_sec": round(t_sec, 3), "box": None, "src": "LOST", "score": 0.0}, None


def interpolate_records(records: dict[int, dict], fps: float, max_gap_s: float = 0.6, max_jump_px: float = 220.0) -> dict[int, dict]:
    filled = dict(records)
    keys = sorted(records.keys())
    max_gap = int(max_gap_s * fps)
    for i1, i2 in zip(keys, keys[1:]):
        r1, r2 = records[i1], records[i2]
        if r1["box"] is None or r2["box"] is None:
            continue
        gap = i2 - i1
        if gap <= 1 or gap > max_gap:
            continue
        c1, c2 = box_center(tuple(r1["box"])), box_center(tuple(r2["box"]))
        if math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > max_jump_px:
            continue
        for f in range(i1 + 1, i2):
            a = (f - i1) / float(gap)
            interp_box = [int(round(r1["box"][k] * (1.0 - a) + r2["box"][k] * a)) for k in range(4)]
            filled[f] = {"frame_idx": f, "t_sec": round(f / fps, 3), "box": interp_box, "src": "INTERP", "score": 0.0}
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid bidirectional tire tracker v2 (global OpenCV re-acq)")
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="storage/tire_tracking_v2")
    parser.add_argument("--prompt", type=str, default="wheel")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--reacq-conf", type=float, default=0.12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--yoloe-every", type=int, default=3)
    parser.add_argument("--seed-sec", type=float, default=None)
    parser.add_argument("--seed-bbox", type=str, default=None)
    parser.add_argument("--pick-roi", action="store_true")
    parser.add_argument("--min-area", type=int, default=10)
    parser.add_argument("--reacq-min-area", type=int, default=28)
    parser.add_argument("--local-delta", type=float, default=24.0)
    parser.add_argument("--min-contrast", type=float, default=28.0)
    parser.add_argument("--reacq-contrast", type=float, default=40.0)
    parser.add_argument("--global-after-missed", type=int, default=5)
    args = parser.parse_args()

    t0 = time.perf_counter()
    video_path = args.video or find_default_video()
    weights_path = args.weights or find_default_weights()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "tracked_tire_v2.mp4"
    out_json = out_dir / "tire_tracking_report.json"
    out_txt = out_dir / "summary.txt"

    print(f"Video  : {video_path}")
    print(f"Weights: {weights_path}")
    model = YOLOE(weights_path)
    prompt_classes = [p.strip() for p in args.prompt.split(",") if p.strip()]
    class_label = prompt_classes[0] if prompt_classes else "wheel"
    model.set_classes(prompt_classes or ["wheel"])

    cap = cv2.VideoCapture(video_path)
    writer = None
    try:
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_s = total_frames / fps if total_frames > 0 else 0.0
        print(f"Meta   : {w}x{h} @ {fps:.2f} FPS | {total_frames} frames ({duration_s:.2f}s)")

        if args.pick_roi or args.seed_bbox is not None:
            anchor_idx = int(clamp((args.seed_sec if args.seed_sec is not None else 155.0) * fps, 0, max(0, total_frames - 1)))
            if args.pick_roi:
                cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_idx)
                ok, seed_frame = cap.read()
                if not ok:
                    raise RuntimeError("Could not read frame at --seed-sec")
                x, y, bw, bh = cv2.selectROI("Select Tire (Enter=OK, Esc=Cancel)", seed_frame, showCrosshair=True)
                cv2.destroyAllWindows()
                if bw <= 0 or bh <= 0:
                    raise RuntimeError("ROI selection cancelled.")
                anchor_box = clamp_box((x, y, x + bw, y + bh), w, h)
            else:
                anchor_box = clamp_box(parse_bbox(args.seed_bbox), w, h)
            anchor_conf = 1.0
            print(f"Anchor : manual frame={anchor_idx} (t={anchor_idx/fps:.2f}s) box={anchor_box}")
        else:
            anchor_idx, anchor_box, anchor_conf = find_best_anchor(
                cap, model, fps, total_frames, w, h, args.imgsz, max(0.15, args.conf)
            )
            print(f"Anchor : auto frame={anchor_idx} (t={anchor_idx/fps:.2f}s) box={anchor_box} conf={anchor_conf:.3f}")

        records: dict[int, dict] = {
            anchor_idx: {
                "frame_idx": anchor_idx,
                "t_sec": round(anchor_idx / fps, 3),
                "box": list(anchor_box),
                "src": "YOLOE",
                "score": round(anchor_conf, 3),
            }
        }

        print("\n[Pass 1/3] Tracking forward from anchor...")
        fwd_state = make_state(anchor_box)
        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_idx + 1)
        fidx, step_num = anchor_idx + 1, 1
        while fidx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % args.stride == 0:
                rec, backfill = step_tracker(frame, fidx, step_num, fwd_state, model, args, fps, w, h)
                records[fidx] = rec
                if backfill is not None:
                    records[backfill["frame_idx"]] = backfill
                if step_num % 40 == 0:
                    print(f"  fwd t={rec['t_sec']:6.1f}s | {rec['src']:11s} | score={rec['score']}")
                step_num += 1
            fidx += 1

        print("\n[Pass 2/3] Tracking backward toward 00:00...")
        frame_bytes = max(1, w * h * 3)
        chunk_frames = max(30, min(120, int((180 * 1024 * 1024) / frame_bytes)))
        bwd_state = make_state(anchor_box)
        chunk_end, step_num = anchor_idx, 1
        while chunk_end > 0:
            chunk_start = max(0, chunk_end - chunk_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, chunk_start)
            buf, pos = [], chunk_start
            while pos < chunk_end:
                ok, frame = cap.read()
                if not ok:
                    break
                buf.append((pos, frame))
                pos += 1
            if not buf:
                break
            for idx_b, frame in reversed(buf):
                if idx_b % args.stride == 0:
                    rec, backfill = step_tracker(frame, idx_b, step_num, bwd_state, model, args, fps, w, h)
                    records[idx_b] = rec
                    if backfill is not None:
                        records[backfill["frame_idx"]] = backfill
                    if step_num % 60 == 0:
                        print(f"  bwd t={rec['t_sec']:6.1f}s | {rec['src']:11s} | score={rec['score']}")
                    step_num += 1
            chunk_end = chunk_start

        sampled_keys = sorted(records.keys())
        yoloe_hits = sum(1 for k in sampled_keys if records[k]["src"] == "YOLOE")
        cv_hits = sum(1 for k in sampled_keys if records[k]["src"] == "CV_FALLBACK")
        reacq_hits = sum(1 for k in sampled_keys if records[k]["src"] == "CV_REACQ")
        lost_hits = sum(1 for k in sampled_keys if records[k]["src"] == "LOST")
        coverage_pct = 100.0 * (yoloe_hits + cv_hits + reacq_hits) / max(1, len(sampled_keys))

        lost_segments, lost_ranges = [], []
        seg_start_s = seg_end_s = seg_start_f = seg_end_f = None
        for k in sampled_keys:
            if records[k]["src"] == "LOST":
                if seg_start_s is None:
                    seg_start_s, seg_start_f = records[k]["t_sec"], k
                seg_end_s, seg_end_f = records[k]["t_sec"], k
            elif seg_start_s is not None:
                lost_segments.append({"start_s": seg_start_s, "end_s": seg_end_s})
                lost_ranges.append((seg_start_f, seg_end_f))
                seg_start_s = seg_start_f = None
        if seg_start_s is not None:
            lost_segments.append({"start_s": seg_start_s, "end_s": seg_end_s})
            lost_ranges.append((seg_start_f, seg_end_f))

        filled = interpolate_records(records, fps, max_gap_s=0.6, max_jump_px=220.0)
        interp_count = sum(1 for r in filled.values() if r["src"] == "INTERP")
        (out_dir / "tracks_filled.json").write_text(
            json.dumps({str(k): v for k, v in sorted(filled.items())}), encoding="utf-8"
        )

        print("\n[Pass 3/3] Rendering tracked MP4...")
        check_targets = {
            snap_stride(10, fps, args.stride, total_frames): "check_10s.jpg",
            snap_stride(26, fps, args.stride, total_frames): "check_26s_overshoot.jpg",
            snap_stride(42, fps, args.stride, total_frames): "check_42s_gap2.jpg",
            snap_stride(90, fps, args.stride, total_frames): "check_90s_gap1.jpg",
            snap_stride(130, fps, args.stride, total_frames): "check_130s.jpg",
            snap_stride(155, fps, args.stride, total_frames): "check_155s_anchor.jpg",
            snap_stride(179, fps, args.stride, total_frames): "check_179s_end.jpg",
        }
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        trail = deque(maxlen=25)
        colors = {
            "YOLOE": (0, 220, 0),
            "CV_FALLBACK": (0, 165, 255),
            "CV_REACQ": (255, 0, 220),
            "INTERP": (255, 220, 0),
            "LOST": (0, 0, 255),
        }

        written, rng_i = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            while rng_i < len(lost_ranges) and written > lost_ranges[rng_i][1]:
                rng_i += 1
            in_lost_gap = rng_i < len(lost_ranges) and lost_ranges[rng_i][0] <= written <= lost_ranges[rng_i][1]

            rec = filled.get(written)
            vis = frame.copy()
            if rec is not None and rec["box"] is not None:
                bx1, by1, bx2, by2 = rec["box"]
                src = rec["src"]
                color = colors[src]
                cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                trail.append((cx, cy))
                for i in range(1, len(trail)):
                    cv2.line(vis, trail[i - 1], trail[i], color, 2)
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), color, 2)
                label = f"{class_label} {rec['score']:.2f}" if src == "YOLOE" else class_label
                (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                tx = max(4, min(bx1, w - tw - 6))
                cv2.putText(vis, label, (tx, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            elif in_lost_gap or (rec is not None and rec["src"] == "LOST"):
                trail.clear()
                cv2.putText(vis, "OFF_FRAME / LOST", (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors["LOST"], 2)

            cv2.putText(
                vis,
                f"t={written / fps:06.2f}s  frame={written}",
                (16, h - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            writer.write(vis)
            if written in check_targets:
                cv2.imwrite(str(out_dir / check_targets[written]), vis)
            written += 1

        wall_s = time.perf_counter() - t0
        report = {
            "video": str(video_path),
            "weights": str(weights_path),
            "meta": {"w": w, "h": h, "fps": fps, "total_frames": total_frames, "duration_s": round(duration_s, 2)},
            "config": vars(args),
            "anchor": {"frame_idx": anchor_idx, "t_sec": round(anchor_idx / fps, 2), "box": list(anchor_box), "conf": round(anchor_conf, 3)},
            "counts": {
                "sampled_frames": len(sampled_keys),
                "yoloe_hits": yoloe_hits,
                "cv_fallback_hits": cv_hits,
                "cv_reacq_hits": reacq_hits,
                "lost_sampled": lost_hits,
                "interpolated_frames": interp_count,
                "tracked_pct_sampled": round(coverage_pct, 1),
            },
            "lost_segments": lost_segments,
            "wall_time_s": round(wall_s, 1),
            "outputs": {"video": str(out_mp4), "json": str(out_json), "summary": str(out_txt)},
        }
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

        summary_lines = [
            f"Video: {Path(video_path).name} ({duration_s:.2f}s @ {fps:.2f} FPS, {written} frames written)",
            f"Anchor: frame {anchor_idx} (t={anchor_idx/fps:.2f}s, conf={anchor_conf:.3f})",
            f"Sampled frames ({len(sampled_keys)}): YOLOE={yoloe_hits}, CV_FALLBACK={cv_hits}, CV_REACQ={reacq_hits}, LOST={lost_hits} ({coverage_pct:.1f}% tracked)",
            f"Interpolated short-gap frames: {interp_count}",
            f"LOST segments: {lost_segments if lost_segments else 'None'}",
            f"Total wall time: {wall_s:.1f}s -> {out_mp4}",
        ]
        out_txt.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
        print("\n" + "\n".join(summary_lines))
    finally:
        cap.release()
        if writer is not None:
            writer.release()


if __name__ == "__main__":
    main()
