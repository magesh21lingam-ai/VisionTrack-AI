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


def find_dark_tire_blob(
    frame_bgr: np.ndarray,
    pred_cx: float,
    pred_cy: float,
    search_r: int,
    min_area: int,
    max_area: int,
    local_delta: float,
    abs_delta: float,
    min_contrast: float,
    last_bh: float | None = None,
) -> tuple[tuple[int, int, int, int] | None, float]:
    """Detect a dark hollow ring, thin vertical edge-on bar, or flat oval on sand."""
    h, w = frame_bgr.shape[:2]
    x1 = max(0, int(pred_cx - search_r))
    y1 = max(0, int(pred_cy - search_r))
    x2 = min(w, int(pred_cx + search_r))
    y2 = min(h, int(pred_cy + search_r))
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None, 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    sand_median = float(np.median(gray))
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=29)
    diff = bg.astype(np.float32) - gray.astype(np.float32)

    dark_mask = ((diff >= local_delta) & (gray.astype(np.float32) <= sand_median - abs_delta)).astype(np.uint8) * 255
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, open_k)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, close_k)

    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pad_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    inner_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    best_box = None
    best_contrast = 0.0
    best_score = float("inf")

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 2 or bh < 4:
            continue
        aspect = bw / float(max(bh, 1))
        if not (0.05 <= aspect <= 5.5):
            continue

        c_mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(c_mask, [c], -1, 255, thickness=-1)
        inside_pixels = gray[(c_mask > 0) & (dark_mask > 0)]
        if inside_pixels.size == 0:
            inside_pixels = gray[c_mask > 0]

        halo_mask = cv2.subtract(cv2.dilate(c_mask, pad_k), cv2.dilate(c_mask, inner_k))
        halo_pixels = gray[(halo_mask > 0) & (dark_mask == 0)]
        if halo_pixels.size == 0:
            halo_pixels = gray[halo_mask > 0]
        if inside_pixels.size == 0 or halo_pixels.size == 0:
            continue

        blob_dark = float(np.percentile(inside_pixels, 25))
        halo_median = float(np.median(halo_pixels))
        contrast = halo_median - blob_dark

        req_contrast = max(min_contrast, 42.0) if area < 50 else min_contrast
        if contrast < req_contrast:
            continue

        cx = x1 + bx + bw / 2.0
        cy = y1 + by + bh / 2.0
        dist = math.hypot(cx - pred_cx, cy - pred_cy)

        # Height tends to stay steadier than width when a rolling tire turns edge-on.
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
    raise RuntimeError(
        "No automatic YOLOE anchor found. Re-run with --pick-roi --seed-sec 158 (or --seed-bbox)."
    )


def make_state(anchor_box: tuple[int, int, int, int]) -> dict:
    return {
        "last_center": box_center(anchor_box),
        "last_bh": float(anchor_box[3] - anchor_box[1]),
        "vx": 0.0,
        "vy": 0.0,
        "missed": 0,
        "cv_streak": 0,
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
) -> dict:
    t_sec = fidx / fps
    max_v = 28.0 * args.stride
    pcx = state["last_center"][0] + state["vx"] if state["last_center"] else w / 2.0
    pcy = state["last_center"][1] + state["vy"] if state["last_center"] else h / 2.0

    use_yoloe = (
        (step_num % args.yoloe_every == 0)
        or (state["missed"] > 0)
        or (state["last_center"] is None)
    )

    picked = None
    if use_yoloe:
        res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=0.5, verbose=False)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            max_dist = min(420.0, 200.0 + state["missed"] * 35.0)
            near = []
            far_high = []
            for b, cf in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist()):
                box = clamp_box(b, w, h)
                if box_area(box) > 0.25 * w * h:
                    continue
                if t_sec < 4.0 and box[3] < 0.40 * h:
                    continue  # avoid upper-ridge people at 00:00-00:03
                cx, cy = box_center(box)
                d = math.hypot(cx - pcx, cy - pcy)
                if state["last_center"] is not None and d <= max_dist:
                    near.append((d, box, float(cf)))
                elif state["missed"] >= args.reacq_missed and cf >= args.reacq_conf:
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
        return {"frame_idx": fidx, "t_sec": round(t_sec, 3), "box": list(box), "src": "YOLOE", "score": round(cf, 3)}

    if state["last_center"] is not None and state["missed"] < args.max_cv_missed:
        search_r = min(220, int(95 + state["missed"] * 22))
        req_contrast = args.min_contrast if state["cv_streak"] <= 20 else max(38.0, args.min_contrast)
        box, contrast = find_dark_tire_blob(
            frame,
            pcx,
            pcy,
            search_r=search_r,
            min_area=args.min_area,
            max_area=int(0.06 * w * h),
            local_delta=args.local_delta,
            abs_delta=args.abs_delta,
            min_contrast=req_contrast,
            last_bh=state["last_bh"],
        )
        if box is not None and not (t_sec < 4.0 and box[3] < 0.40 * h):
            cx, cy = box_center(box)
            state["vx"] = clamp(cx - state["last_center"][0], -max_v, max_v)
            state["vy"] = clamp(cy - state["last_center"][1], -max_v, max_v)
            state["last_center"] = (cx, cy)
            state["last_bh"] = float(box[3] - box[1])
            state["missed"] = 0
            state["cv_streak"] += 1
            return {
                "frame_idx": fidx,
                "t_sec": round(t_sec, 3),
                "box": list(box),
                "src": "CV_FALLBACK",
                "score": round(contrast, 1),
            }

    state["missed"] += 1
    state["vx"] *= 0.7
    state["vy"] *= 0.7
    return {"frame_idx": fidx, "t_sec": round(t_sec, 3), "box": None, "src": "LOST", "score": 0.0}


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
            interp_box = [
                int(round(r1["box"][k] * (1.0 - a) + r2["box"][k] * a))
                for k in range(4)
            ]
            filled[f] = {
                "frame_idx": f,
                "t_sec": round(f / fps, 3),
                "box": interp_box,
                "src": "INTERP",
                "score": 0.0,
            }
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid bidirectional tire tracker (YOLOE-26s + OpenCV)")
    parser.add_argument("--video", type=str, default=None)
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="storage/tire_tracking_full")
    parser.add_argument("--prompt", type=str, default="wheel")
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--reacq-conf", type=float, default=0.12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--yoloe-every", type=int, default=3, help="Run YOLOE every N sampled steps (1 = every step)")
    parser.add_argument("--seed-sec", type=float, default=None)
    parser.add_argument("--seed-bbox", type=str, default=None)
    parser.add_argument("--pick-roi", action="store_true")
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--local-delta", type=float, default=26.0)
    parser.add_argument("--abs-delta", type=float, default=18.0)
    parser.add_argument("--min-contrast", type=float, default=30.0)
    parser.add_argument("--max-cv-missed", type=int, default=15)
    parser.add_argument("--reacq-missed", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    video_path = args.video or find_default_video()
    weights_path = args.weights or find_default_weights()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / "tracked_tire_full.mp4"
    out_json = out_dir / "tire_tracking_report.json"
    out_txt = out_dir / "summary.txt"

    print(f"Video  : {video_path}")
    print(f"Weights: {weights_path}")
    model = YOLOE(weights_path)
    model.set_classes([p.strip() for p in args.prompt.split(",") if p.strip()])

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

        # Pass 0: Lock onto a clean circular anchor frame
        if args.pick_roi or args.seed_bbox is not None:
            anchor_idx = int((args.seed_sec if args.seed_sec is not None else 158.0) * fps)
            anchor_idx = int(clamp(anchor_idx, 0, max(0, total_frames - 1)))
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
                anchor_conf = 1.0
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

        # Pass 1: Track forward from anchor -> end
        print("\n[Pass 1/3] Tracking forward from anchor...")
        fwd_state = make_state(anchor_box)
        cap.set(cv2.CAP_PROP_POS_FRAMES, anchor_idx + 1)
        fidx = anchor_idx + 1
        step_num = 1
        while fidx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if fidx % args.stride == 0:
                records[fidx] = step_tracker(frame, fidx, step_num, fwd_state, model, args, fps, w, h)
                if step_num % 40 == 0:
                    r = records[fidx]
                    print(f"  fwd t={r['t_sec']:6.1f}s | {r['src']:11s} | score={r['score']}")
                step_num += 1
            fidx += 1

        # Pass 2: Track backward from anchor -> 00:00 in bounded-RAM chunks
        print("\n[Pass 2/3] Tracking backward toward 00:00...")
        frame_bytes = max(1, w * h * 3)
        chunk_frames = max(30, min(120, int((180 * 1024 * 1024) / frame_bytes)))
        bwd_state = make_state(anchor_box)
        chunk_end = anchor_idx
        step_num = 1
        while chunk_end > 0:
            chunk_start = max(0, chunk_end - chunk_frames)
            cap.set(cv2.CAP_PROP_POS_FRAMES, chunk_start)
            buf = []
            pos = chunk_start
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
                    records[idx_b] = step_tracker(frame, idx_b, step_num, bwd_state, model, args, fps, w, h)
                    if step_num % 60 == 0:
                        r = records[idx_b]
                        print(f"  bwd t={r['t_sec']:6.1f}s | {r['src']:11s} | score={r['score']}")
                    step_num += 1
            chunk_end = chunk_start

        # Summary over raw sampled frames
        sampled_keys = sorted(records.keys())
        yoloe_hits = sum(1 for k in sampled_keys if records[k]["src"] == "YOLOE")
        cv_hits = sum(1 for k in sampled_keys if records[k]["src"] == "CV_FALLBACK")
        lost_hits = sum(1 for k in sampled_keys if records[k]["src"] == "LOST")
        coverage_pct = 100.0 * (yoloe_hits + cv_hits) / max(1, len(sampled_keys))

        lost_segments = []
        seg_start = None
        for k in sampled_keys:
            if records[k]["src"] == "LOST":
                if seg_start is None:
                    seg_start = records[k]["t_sec"]
                seg_end = records[k]["t_sec"]
            elif seg_start is not None:
                lost_segments.append({"start_s": seg_start, "end_s": seg_end})
                seg_start = None
        if seg_start is not None:
            lost_segments.append({"start_s": seg_start, "end_s": records[sampled_keys[-1]]["t_sec"]})

        # Fill only short gaps (<=0.6s) between valid boxes
        filled = interpolate_records(records, fps, max_gap_s=0.6, max_jump_px=220.0)
        interp_count = sum(1 for r in filled.values() if r["src"] == "INTERP")

        # Pass 3: Render MP4 strictly forward + save key check JPEGs
        print("\n[Pass 3/3] Rendering tracked MP4...")
        check_targets = {
            int(15 * fps): "check_15s.jpg",
            int(26 * fps): "check_26s_overshoot.jpg",
            int(90 * fps): "check_90s_mid.jpg",
            max(0, int((duration_s - 3) * fps)): "check_end.jpg",
        }
        writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        trail = deque(maxlen=25)
        colors = {
            "YOLOE": (0, 220, 0),
            "CV_FALLBACK": (0, 165, 255),
            "INTERP": (255, 220, 0),
            "LOST": (0, 0, 255),
        }

        written = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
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
                label = f"{src} {rec['score']}" if src != "INTERP" else "INTERP"
                cv2.putText(vis, label, (bx1, max(20, by1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            else:
                if rec is not None and rec["src"] == "LOST":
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
            f"Sampled frames ({len(sampled_keys)}): YOLOE={yoloe_hits}, CV_FALLBACK={cv_hits}, LOST={lost_hits} ({coverage_pct:.1f}% tracked)",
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
