# VisionTrack AI

**Intelligent Multi-Source Surveillance and Computer Vision Platform**

VisionTrack AI is a local-first, CPU-optimized computer vision web application built with **FastAPI** and **React + Vite**. It supports image analysis, frame-by-frame recorded video object detection, **ByteTrack** multi-object tracking, single-target focus tracking with appearance reacquisition, **MediaPipe** face and hand/finger analysis, scene visibility assessment, dominant colour filtering, and a **human-in-the-loop threat alert review queue**.

---

## 1. Overview & Tech Stack

Designed and verified for constrained Windows CPU hardware (**Windows 11**, **AMD Ryzen 3 CPU**, **8 GB RAM**, integrated AMD graphics, **no NVIDIA CUDA GPU**):

| Layer | Verified Stack |
|---|---|
| **Backend Runtime** | Python `3.11.9`, FastAPI `0.168.1`, Uvicorn `0.58.0`, Pydantic `2.14.4`, `pydantic-settings 2.16.4` |
| **Inference & CV** | PyTorch `2.16.0+cpu`, TorchVision `0.29.2+cpu`, Ultralytics `8.4.244`, OpenCV `5.1.0.95`, NumPy `2.4.6`, Pillow `13.0.0` |
| **Tracking & Landmarks** | `lap 0.5.14` (ByteTrack), MediaPipe `1.4.0` Tasks API (`FaceDetector`, `HandLandmarker`), optional `clip 1.0` (YOLOE-26s text prompts) |
| **Frontend** | React `18.3.1`, Vite `6.0.6`, Axios `1.7.9`, Lucide React `0.468.0`, Recharts `2.15.0` |
| **Testing** | Pytest `8.4.2`, HTTPX `0.29.0` (20 test modules under `backend/tests/`) |

### CPU & 8 GB RAM Architectural Guardrails
- **Single Active Model Policy (`MAX_ACTIVE_MODELS=1`)**: `ModelManager` loads models lazily on demand (nothing loaded at FastAPI startup) and evicts the previous model + calls `gc.collect()` whenever switching models, keeping memory footprint bounded inside 8 GB RAM.
- **Single-Worker Background Queue**: Long-running video and tracking jobs run on `ThreadPoolExecutor(max_workers=1)` with cooperative `pause`, `resume`, and `cancel` controls.
- **Streaming Video I/O**: Videos are read and written strictly frame-by-frame (`cv2.VideoCapture` / `cv2.VideoWriter`); full video frame arrays are never buffered into RAM.
- **Immutable Originals**: Uploaded files under `backend/storage/uploads/` are never modified in place; annotated outputs, reports, and alerts are written separately.
- **Browser-Safe Video Output**: Attempts H.264/AVC (`avc1` `.mp4`, using Windows MSMF fallback when FFmpeg OpenH264 prints a benign init warning) with automatic fallback to WebM (`VP80`) and MPEG-4 (`mp4v`).

---

## 2. Features by Module

### Overview (`OverviewPage`)
- Live backend health diagnostics (`GET /api/v1/health`): device (`cpu`), CPU threads, `MAX_ACTIVE_MODELS`, currently loaded models, and storage stats.
- Quick navigation across active analysis workspaces.

### Media Library (`MediaLibraryPage`)
- Drag-and-drop / file upload for images (`.jpg`, `.jpeg`, `.png`) and videos (`.mp4`, `.avi`, `.mov`, `.mkv`) with magic-byte validation and sanitized filenames.
- Automatic orphan pruning if files are manually removed from `backend/storage/uploads/`.
- Per-item preview metadata and safe deletion (`DELETE /api/v1/media/{media_id}`).

### Image Lab (`ImageLabPage`)
- **Analyze Image (All-in-One)**: Single-click sequential pipeline (`POST /api/v1/image/analyze-all`) combining:
  - **Primary Foreground Detection** (`YOLO26n`) + optional **Open-Vocabulary Prompt-Free Scan** (`YOLOE-26s Prompt-Free`, 4,585 classes)
  - **Blurred / Distant Low-Confidence Background Scan** (dashed `?` bounding boxes at low confidence thresholds, e.g., 8%–24%)
  - **People Check** via MediaPipe `FaceDetector` + `HandLandmarker` and optional **YOLOE-26s `["hand"]` fallback** for blurred/distant hands
  - **Scene Quality** (visibility blur/brightness/contrast/resolution checks) and **Dominant Colours** summary
  - Crisp **Original vs. Annotated Output** comparison with anti-overlap pill placement and deterministic synced FNV-1a class colours
- **Extra Diagnostics** (collapsible): Standalone **Object Detection** (`YOLO26n · Fast COCO`, `YOLOE-26s · Custom Prompts`, `YOLOE-26s Prompt-Free · 4,585 classes`, `Hybrid · YOLO26n + YOLOE Prompt-Free`), **Hand Landmarks** (21-point skeleton + per-finger open/folded state + optional YOLOE hand box fallback), **Visibility**, and **Colour & Filter**.

### Video & Tracking (`VideoTrackingPage`)
- **Unified `Analyze Video` Workspace**:
  - Toggleable **Track IDs & trails (`ByteTrack`)** (`POST /api/v1/video/analyze` vs `POST /api/v1/video/track`) with **Quick Presets** (`Normal Items`, `Weapon Priority`, `Colour Filter`, `Fingers (Open/Folded)`).
  - Supports `YOLO26n` (fast default) and `YOLOE-26s · Custom Prompts`, low-confidence dashed `?` detections (excluded from ByteTrack ID assignment), `Frame Stride`, `Track Buffer`, and **Video-wide synced class colours**.
  - **Danger Watchlist & Priority**: Optional `POTENTIAL DANGER` red highlights (`When weapon shows, mark ONLY weapons first`), class-agnostic deduplication + hysteresis/banner hold (`Smooth danger alerts (reduce flicker & overlap)`). All watchlist alerts explicitly require human verification.
  - **Object Colour Detection & Filtering**: Optional per-object dominant colour labels (`[white]`, `[black]`, `[red]`, etc.) across 11 standard HSV buckets, expanded shades, and custom hex colour matching.
  - **MediaPipe Video Overlays**: Sequential multi-pass Face detection (`min_conf=0.35`) and Hand Landmarks (`min_conf=0.25`, `max_hands=4`) plus optional **1–5 finger selection**, fingertip trails, **`Only track when open (skip folded)`** filter, and **`Show OPEN / FOLDED labels`**.
  - Interactive **Pause / Resume / Cancel** job controls and **What's in this video** + **People Check** summary cards.
- **Secondary `Focus 1 Object (ROI · Beta)` View**:
  - Interactive click-and-drag ROI picker (`InteractiveRoiPicker`) or existing ByteTrack `track_id` lock (`Lock Target` action in completed tracking reports) via `POST /api/v1/tracking/target`.
  - Dedicated `searching` / `active` / `lost` / `reacquired` state machine with HSV histogram appearance reacquisition.

### Alerts & Reports (`AlertsReportsPage`)
- **Threat Review Queue**: Scans image (`image_detection`), video (`video_detection`), and ByteTrack (`video_tracking`) reports against watchlists (`POST /api/v1/threats/scan/{report_id}`), supporting `yolo26n` and `yoloe26s` outputs.
- **Human Verification Decision & Visual Evidence**: Reviewers inspect the exact frame snapshot with bounding box (`Frame + Box`), zoomed ROI crop (`Zoom Crop`), and inline annotated video seeked to the alert timestamp (`Video Clip`), before recording `confirmed`, `dismissed`, or `escalated` status with reviewer notes.
- **Reports Browser**: Inspect full JSON payloads and delete individual reports (`DELETE /api/v1/reports/{report_id}`) or clear all reports (`DELETE /api/v1/reports`) without touching original uploads.
- **Enhancement Status**: Live status card confirming Super-Resolution (`Real-ESRGAN`) and Face Restoration (`GFPGAN`) remain disabled by default.

---

## 3. Models & Algorithms

| Component | Category | Weight / Config | Role |
|---|---|---|---|
| **YOLO26n** | Active ML Model | `backend/models/yolo26n.pt` | Default fast COCO (80-class) object detector for Image Lab, Video Detection, ByteTrack, and Target Tracking |
| **YOLOE-26s Prompt-Free** | Active ML Model | `backend/models/yoloe-26s-seg-pf.pt` | Built-in 4,585-class open-vocabulary detector for Image Lab (`Analyze All` & standalone) — never calls `set_classes()` |
| **YOLOE-26s Text-Prompted** | Active ML Model | `backend/models/yoloe-26s-seg.pt` + `backend/mobileclip2_b.ts` | Optional custom-prompt detector/tracker (`CLIP`) and blurred `["hand"]` fallback |
| **MediaPipe FaceDetector** | Active ML Model | `backend/models/blaze_face_short_range.tflite` | Short-range face bounding-box detection (bounding boxes only — **no face recognition**) |
| **MediaPipe HandLandmarker** | Active ML Model | `backend/models/hand_landmarker.task` | 21-point hand landmarks, handedness, per-finger state/open-fold geometry, and fingertip trails |
| **ByteTrack** | Non-ML Algorithm | `lap` + `backend/app/config/bytetrack.yaml` | Multi-object association, persistent track IDs, and bounded motion trajectories |
| **Target Reacquisition** | Non-ML Algorithm | OpenCV HSV Histograms + IoU/Motion | Single-target `active` / `lost` / `reacquired` state tracking in `target_tracking_service.py` |
| **Visibility & Colour** | Non-ML Algorithm | OpenCV Laplacian, Brightness, HSV & Hex | Blur/exposure/obstruction scoring, dominant colour extraction, and colour filtering |
| **Watchlist & Evidence** | Non-ML Logic | Rule-based Label Matching + OpenCV Crop | Threat flagging for human review and read-only evidence snapshot/crop rendering |
| **SAM 2 / Real-ESRGAN / GFPGAN** | Disabled Integrations | `.env`: `ENABLE_*=false` | Reserved enhancement/segmentation hooks; `/api/v1/enhancement/enhance` returns `501 Not Implemented` |

---

## 4. Project Structure

```text
VisionTrack-AI/
├── .gitignore
├── README.md
├── docs/
│   ├── api-design.md
│   ├── architecture.md
│   └── development-roadmap.md
├── backend/
│   ├── .env.example
│   ├── mobileclip2_b.ts                # Text encoder loaded by Ultralytics YOLOE from backend/ CWD
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py                     # FastAPI app factory, CORS, lifespan, /api/v1 router registration
│   │   ├── api/routes/                 # 14 route modules (health, media, files, image, video, tracking, ...)
│   │   ├── config/
│   │   │   └── bytetrack.yaml          # Local ByteTrack configuration template
│   │   ├── core/                       # config.py, exceptions.py, logging.py, model_manager.py
│   │   ├── schemas/                    # Pydantic v2 request/response models (9 modules)
│   │   ├── services/                   # Inference, MediaPipe, ByteTrack, Target Tracking, Threat, Storage (13 modules)
│   │   └── utils/                      # file_validation.py, image_ops.py
│   ├── models/                         # Local weights (.pt, .tflite, .task) — gitignored
│   ├── storage/                        # uploads/, outputs/, reports/, alerts/, metadata/, temp/ — gitignored
│   └── tests/                          # 20 pytest modules (test_*.py)
└── frontend/
    ├── .env.example
    ├── index.html
    ├── package.json
    ├── vite.config.js                  # Dev server on port 5173
    └── src/
        ├── App.jsx
        ├── main.jsx
        ├── api/client.js
        ├── components/                 # DetectorSelector, InteractiveRoiPicker, Layout, RoiInputs
        ├── pages/                      # Overview, MediaLibrary, ImageLab, VideoTracking, AlertsReports, Placeholder
        ├── styles/
        └── utils/
```

---

## 5. API Endpoints Summary

All backend routes are served under `/api/v1` (interactive docs at `http://127.0.0.1:8000/docs`).

| Domain | Endpoints |
|---|---|
| **Health** | `GET /api/v1/health` |
| **Media & Static Files** | `POST /api/v1/media/upload`, `GET /api/v1/media`, `GET /api/v1/media/{media_id}`, `GET /api/v1/media/{media_id}/frame`, `DELETE /api/v1/media/{media_id}`, `GET /api/v1/files/{bucket}/{filename}` |
| **Image Analysis** | `POST /api/v1/image/analyze`, `POST /api/v1/image/analyze-all` |
| **Video & Tracking** | `POST /api/v1/video/analyze`, `POST /api/v1/video/track`, `POST /api/v1/tracking/target` |
| **Background Jobs** | `GET /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `POST /api/v1/jobs/{job_id}/pause`, `POST /api/v1/jobs/{job_id}/resume`, `POST /api/v1/jobs/{job_id}/cancel` |
| **Reports** | `GET /api/v1/reports`, `GET /api/v1/reports/{report_id}`, `DELETE /api/v1/reports/{report_id}`, `DELETE /api/v1/reports` |
| **Visibility & Colour** | `POST /api/v1/visibility/analyze`, `POST /api/v1/color/analyze`, `POST /api/v1/color/filter` |
| **MediaPipe Standalone** | `POST /api/v1/face/analyze`, `POST /api/v1/hands/analyze` |
| **Threat Alerts & Evidence** | `GET /api/v1/threats/config`, `POST /api/v1/threats/scan/{report_id}`, `GET /api/v1/threats/alerts`, `GET /api/v1/threats/alerts/{alert_id}`, `PATCH /api/v1/threats/alerts/{alert_id}/review`, `GET /api/v1/threats/alerts/{alert_id}/evidence`, `GET /api/v1/threats/alerts/{alert_id}/frame` |
| **Enhancement (Stub)** | `GET /api/v1/enhancement/status`, `POST /api/v1/enhancement/enhance` (`501`) |

---

## 6. Windows 11 Local Setup & Run Commands

> **Windows Application Control Note**: On systems where `.exe` script shims inside `backend\.venv\Scripts\` are blocked, invoke Python modules directly via `.\.venv\Scripts\python.exe -m ...` (or `python -m ...` when activated).

### Backend Setup (`backend/`)
```powershell
cd backend
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 1. Core CPU dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. MediaPipe Tasks API (REQUIRED --no-deps to prevent opencv-contrib-python conflict)
.\.venv\Scripts\python.exe -m pip install --no-deps mediapipe==1.4.0

# 3. Optional open-vocabulary text-prompt support (YOLOE-26s)
.\.venv\Scripts\python.exe -m pip install ftfy==6.3.1 regex==2026.12.10 wcwidth==0.9.6 "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"

# 4. Copy environment template
Copy-Item .env.example .env
```

Key environment variables (`backend/.env.example`):
- Server & CORS: `API_HOST=127.0.0.1`, `API_PORT=8000`, `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
- Storage & Limits: `STORAGE_ROOT=./storage`, `MODELS_DIR=./models`, `MAX_IMAGE_SIZE_MB=20`, `MAX_VIDEO_SIZE_MB=250`
- CPU Guardrails: `INFERENCE_DEVICE=cpu`, `CPU_THREADS=4`, `IDLE_MODEL_UNLOAD_SECONDS=300`, `MAX_ACTIVE_MODELS=1`
- YOLO & Video Defaults: `YOLO_MODEL_NAME=yolo26n.pt`, `YOLO_IMAGE_SIZE=640`, `YOLO_CONFIDENCE_THRESHOLD=0.25`, `VIDEO_PROCESS_MAX_WIDTH=960`, `VIDEO_FRAME_STRIDE=1`
- MediaPipe Standalone Settings: `MEDIAPIPE_HAND_MODEL=hand_landmarker.task`, `MEDIAPIPE_FACE_MODEL=blaze_face_short_range.tflite`, `HAND_MAX_NUM_HANDS=2`, `FACE_MIN_DETECTION_CONFIDENCE=0.5` *(Note: Video Detection/Tracking request schemas default to `face_conf_threshold=0.35`, `hand_conf_threshold=0.25`, `max_hands=4` per job)*
- Disabled Heavy Models: `ENABLE_SAM2=false`, `ENABLE_REALESRGAN=false`, `ENABLE_GFPGAN=false`

Run the backend from `backend/` (important so `mobileclip2_b.ts` resolves cleanly):
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend Setup (`frontend/`)
```powershell
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```
Frontend environment (`frontend/.env.example`):
- `VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1`

Open `http://localhost:5173` in your browser once both servers are running.

---

## 7. Tests & Verification

### Run Backend Pytest Suite
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Run Frontend Production Build
```powershell
cd frontend
npm run build
```

### Environment Dependency Check
```powershell
cd backend
.\.venv\Scripts\python.exe -m pip check
```
*(Expected notice: `mediapipe 1.4.0 requires opencv-contrib-python, which is not installed.` — intentional because `opencv-python==5.1.0.95` is used instead.)*

### Test Modules Present (`backend/tests/`, 20 files)
- `test_health.py` — health diagnostics & settings/model manager baseline
- `test_media.py` — upload validation, magic bytes, media metadata, orphan filtering, delete
- `test_detection.py` — `YOLO26n` image detection & low-confidence/hybrid controls
- `test_analyze_all.py` — unified `POST /api/v1/image/analyze-all` sequential pipeline
- `test_yoloe.py` — `YOLOE-26s` text-prompted and prompt-free (`yoloe-26s-seg-pf.pt`) integration
- `test_mediapipe.py` — standalone MediaPipe FaceDetector, HandLandmarker, and YOLOE hand fallback
- `test_video.py` — frame-by-frame video detection, codec selection, and cancellation
- `test_tracking.py` — ByteTrack tracking, persistent IDs, trajectories, and tracker reset isolation
- `test_target_tracking.py` — selected-target tracking state machine (`active`/`lost`/`reacquired`)
- `test_video_layers.py` — two-tier low-conf video rendering, synced colours, and summary cards
- `test_video_mediapipe.py` — sequential MediaPipe face & hand multi-pass overlays in video
- `test_video_hardening.py` — video parameter validation, `Track Buffer`, and ROI hardening
- `test_video_finger_tracking.py` — single- and multi-finger selection, trails, and `only_open_fingers`
- `test_object_color.py` — per-object dominant colour detection, HSV buckets, and colour filtering
- `test_danger_watchlist.py` — watchlist highlighting (`POTENTIAL DANGER`) and threat scan coverage
- `test_danger_smoothing.py` — class-agnostic deduplication, alert hysteresis, and banner hold
- `test_final_video_modes.py` — weapon-priority mode, expanded/custom hex colours, and open/folded labels
- `test_stage7_services.py` — visibility scoring, colour filter, watchlist alerts, enhancement `501` stub
- `test_alert_evidence.py` — threat alert visual evidence metadata, frame snapshot, and zoom crop endpoints
- `test_reports.py` — report listing, inspection, single delete, and clear all

---

## 8. Hardware Baseline, Limitations & Production Roadmap

### Hardware Baseline
- Verified for local Windows 11 development on an **AMD Ryzen 3 CPU**, **8 GB RAM**, integrated AMD graphics, **CPU-only inference (`+cpu` PyTorch)**.
- `ModelManager` (`MAX_ACTIVE_MODELS=1`) prevents concurrent model residency in memory; video jobs serialize onto 1 background worker thread.

### Operational Limitations
- **Zero-Shot Open-Vocabulary Accuracy**: Prompted (`yoloe-26s-seg.pt`) and Prompt-Free (`yoloe-26s-seg-pf.pt`) zero-shot detections can struggle on severely blurred, tiny, crowded, or occluded targets and can occasionally emit noisy low-confidence labels; use **Human Verification** and confidence/area filters accordingly.
- **No Identity Recognition**: `FaceDetector` locates faces only (with optional privacy blur); **no face recognition or biometric identification** is performed.
- **Human-in-the-Loop Alerting**: All `POTENTIAL DANGER` overlays and Threat Review alerts are advisory heuristics requiring explicit human verification.

### Production Roadmap
- Optional NVIDIA CUDA GPU acceleration (`INFERENCE_DEVICE=cuda` / TensorRT / ONNX Runtime) for higher FPS multi-stream throughput.
- External database / distributed task queue if scaling beyond single-node local operator evaluation.
- Optional activation of `SAM 2` segmentation, `Real-ESRGAN` super-resolution, and `GFPGAN` face restoration on GPU-backed hosts.

---

## 9. Repository Hygiene

As configured in `.gitignore`, the following remain untracked in Git:
- Python virtual environments (`.venv/`, `backend/.venv/`), caches (`__pycache__/`, `.pytest_cache/`), and Node artifacts (`frontend/node_modules/`, `frontend/dist/`)
- Environment files (`.env`, `backend/.env`, `frontend/.env`)
- Model weights (`backend/models/*.pt`, `*.tflite`, `*.task`, and `backend/mobileclip2_b.ts`)
- Runtime storage contents under `backend/storage/` (`uploads/`, `outputs/`, `reports/`, `alerts/`, `metadata/`, `temp/` — preserving `.gitkeep`)
