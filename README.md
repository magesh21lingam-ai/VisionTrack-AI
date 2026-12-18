# VisionTrack AI

**Local CPU Surveillance & Computer Vision Platform**

VisionTrack AI is a modular, CPU-optimized computer vision and surveillance analytics web application built with **FastAPI**, **React + Vite**, **PyTorch CPU**, **Ultralytics YOLO26n / YOLOE-26s**, **ByteTrack**, **OpenCV**, and **MediaPipe Tasks API**. It is designed for deterministic image and recorded-video analysis (CCTV and drone footage) on resource-constrained hardware (**Windows 11, Python 3.11, AMD Ryzen 3 CPU, 8 GB RAM, integrated graphics, no NVIDIA CUDA GPU**).

> **Engineering Principle — Strict Grounding & Human Accountability**
> All detections, tracking IDs, trajectories, HSV colour estimates, visibility metrics, face/hand landmarks, and threat alerts come strictly from real local model inference and deterministic OpenCV/NumPy math. There are zero mock detections, zero synthetic charts, and zero unverified automated threat classifications.

---

## 1. System Architecture & Key Design Decisions

Backend and frontend are strictly decoupled. Persistence uses **local filesystem storage** (`backend/storage/`) and atomic **JSON files**—with no PostgreSQL, Redis, Celery, cloud storage, or unnecessary microservices.

```text
+------------------------------------------------------------------------+
|                        React + Vite Frontend (5173)                    |
|  Overview · Media Library · Image Lab · Video & Tracking · Reports     |
+------------------------------------+-----------------------------------+
                                     | HTTP/REST (Axios: JSON + Multipart)
+------------------------------------v-----------------------------------+
|                     FastAPI Backend (Python 3.11 · 8000)               |
|  /api/v1 Routers -> Pydantic v2 Schemas -> Structured Error Handlers   |
+------------------------------------+-----------------------------------+
                                     |
+------------------------------------v-----------------------------------+
|                        Service & Runtime Layer                         |
|  - ModelManager (Lazy load, LRU eviction MAX_ACTIVE_MODELS=1, gc)      |
|  - JobService (ThreadPoolExecutor max_workers=1, pause/resume/cancel)  |
|  - DetectorLoader (yolo26n.pt default; optional yoloe-26s-seg.pt)      |
|  - DetectionService · VideoService · TrackingService (ByteTrack)       |
|  - TargetTrackingService (Track ID / ROI + HSV histogram reacquisition)|
|  - VisibilityService · ColorService · ThreatService · MediaPipeService |
|  - EnhancementService (Disabled-by-default stub for Real-ESRGAN/GFPGAN)|
|  - StorageService & ReportService (UUID filenames, atomic os.replace)  |
+------------------------------------+-----------------------------------+
                                     |
+------------------------------------v-----------------------------------+
|                  Local Filesystem (backend/storage/)                   |
|  uploads/ (immutable) · metadata/ · outputs/ · reports/ · alerts/ · temp/|
+------------------------------------------------------------------------+
```

### Core Safeguards (8 GB RAM / Ryzen 3 CPU)
1. **Lazy Single-Model Residency (`ModelManager`)**: Models are never loaded at server startup (`loaded_models: []`). At most one active model stays in RAM (`MAX_ACTIVE_MODELS=1`); loading another evicts the LRU model (calling `.close()` on MediaPipe tasks or clearing `predictor` on YOLO models) and triggers `gc.collect()`.
2. **Single-Worker Streaming Video Pipeline (`JobService`)**: Video jobs run in `ThreadPoolExecutor(max_workers=1)` strictly frame-by-frame (`cv2.VideoCapture` -> inference -> `cv2.VideoWriter`) with `finally:` cleanup and bounded trajectory storage, never buffering full videos in RAM.
3. **Immutable Originals**: Uploaded media in `backend/storage/uploads/` is validated by extension and magic bytes, named with UUID prefixes (`{media_id}_{sanitized_stem}{ext}`), and never modified or overwritten. Outputs write to `outputs/`, reports to `reports/`, metadata to `metadata/`, and threat alerts to `alerts/`.
4. **CPU Thread Pinning**: PyTorch threads are pinned (`CPU_THREADS=4`) on lazy load to prevent CPU thrashing on Windows 11.

---

## 2. Project Structure

```text
VisionTrack-AI/
├── .gitignore                        # Excludes .venv, .env, model weights, mobileclip2_b.ts, storage artifacts
├── README.md                         # Setup runbook, API map, benchmarks, limitations, test status
├── backend/
│   ├── .env.example                  # Backend configuration template (keep .env separate from .venv)
│   ├── requirements.txt              # Pinned CPU runtime + special MediaPipe & CLIP install comments
│   ├── models/                       # Local weights: yolo26n.pt, yoloe-26s-seg.pt, .tflite, .task
│   ├── storage/                      # Local uploads/, metadata/, outputs/, reports/, alerts/, temp/
│   ├── app/
│   │   ├── main.py                   # FastAPI factory, lifespan cleanup, CORS, /api/v1 routers
│   │   ├── api/routes/               # 14 domain routers under /api/v1
│   │   ├── core/                     # config.py, logging.py, exceptions.py, model_manager.py
│   │   ├── schemas/                  # Pydantic v2 request/response contracts
│   │   ├── services/                 # Inference, tracking, visibility, colour, MediaPipe, alerts, jobs
│   │   └── utils/                    # Magic-byte validation & image helpers
│   └── tests/                        # 9 pytest test modules (uses tmp_path; never pollutes storage/)
└── frontend/
    ├── .env.example                  # VITE_API_BASE_URL=http://127.0.0.1:8000/api/v1
    ├── index.html                    # Vite HTML entry
    ├── package.json                  # React 18, Vite 6, Axios, Recharts, Lucide React
    ├── vite.config.js                # Vite config (port 5173)
    └── src/
        ├── api/client.js             # Axios API client & relative media URL resolver
        ├── components/               # Layout, DetectorSelector, RoiInputs
        ├── pages/                    # Overview, MediaLibrary, ImageLab, VideoTracking, AlertsReports, Placeholder
        ├── styles/app.css            # Dark-slate surveillance styling
        └── utils/formatters.js       # Size, duration, timestamp formatters
```

---

## 3. Windows 11 Setup & Run Instructions

> **Windows Application Control Note**
> On Windows 11 environments with Application Control / Smart App Control policies that block `.exe` shims inside `.venv\Scripts\`, invoke tools via `python -m <module>` (for example `python -m pip`, `python -m pytest`, and `python -m uvicorn`) rather than bare `pip.exe`, `pytest.exe`, or `uvicorn.exe`.

### 3.1 Backend Setup (`backend/.venv`)

1. Open PowerShell in `backend/`:
   ```powershell
   cd backend
   ```
2. Create and activate the Python 3.11 virtual environment:
   ```powershell
   python -m venv .venv
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
   .\.venv\Scripts\Activate.ps1
   ```
3. Copy the environment configuration template:
   ```powershell
   Copy-Item .env.example .env
   ```
4. Upgrade `pip` and install pinned core dependencies (CPU PyTorch + Ultralytics + FastAPI + ByteTrack `lap`):
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
   *(If Windows ever attempts to compile `lap==0.5.14` from source, install its prebuilt wheel first: `python -m pip install --only-binary=:all: lap==0.5.14`.)*
5. **Install MediaPipe (`--no-deps` required)**:
   MediaPipe pulls `opencv-contrib-python` by default, which collides with `opencv-python==5.1.0.95`. Its required runtime dependencies (`absl-py`, `flatbuffers`, `matplotlib`, `numpy`, `pillow`, `sounddevice`) are already pinned in `requirements.txt`:
   ```powershell
   python -m pip install --no-deps mediapipe==1.4.0
   ```
6. **Optional — Install Open-Vocabulary `YOLOE-26s` Support (`git` required on PATH)**:
   Required only if you want to run open-vocabulary text prompts with `yoloe-26s-seg.pt`:
   ```powershell
   python -m pip install ftfy==6.3.1 regex==2026.12.10 wcwidth==0.9.6 "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
   ```

### 3.2 Model Weights (`backend/models/` & `backend/mobileclip2_b.ts`)

Weights are not committed to Git. Place them inside `backend/models/`:
- **`yolo26n.pt`** (required default detector) -> `backend/models/yolo26n.pt`
- **`yoloe-26s-seg.pt`** (optional open-vocabulary detector) -> `backend/models/yoloe-26s-seg.pt` (requires `mobileclip2_b.ts` in `backend/`)
- **MediaPipe FaceDetector & HandLandmarker** (official Google MediaPipe model bundles):
  ```powershell
  # From backend/
  Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite" -OutFile "models\blaze_face_short_range.tflite"
  Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" -OutFile "models\hand_landmarker.task"
  ```

### 3.3 Run Backend & Frontend

Always launch `uvicorn` from inside **`backend/`** so relative paths (`./storage`, `./models`, and `mobileclip2_b.ts`) resolve cleanly:

```powershell
# Terminal 1 — Backend (inside backend/ with .venv active)
cd backend
.\.venv\Scripts\Activate.ps1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — Frontend (inside frontend/)
cd frontend
Copy-Item .env.example .env
npm install
npm run dev
```

- **Dashboard URL**: `http://localhost:5173` (or `http://127.0.0.1:5173`)
- **Backend Swagger Docs**: `http://127.0.0.1:8000/docs`

---

## 4. Implemented API Endpoints (`/api/v1`)

| Domain | Method & Path | Purpose |
| :--- | :--- | :--- |
| **System** | `GET /api/v1/health` | Runtime health, `device`, `cpu_threads`, `max_active_models`, `loaded_models`, feature flags |
| **Media** | `POST /api/v1/media/upload` | Validate extension & magic bytes; store immutable upload + metadata JSON (`201`) |
| **Media** | `GET /api/v1/media` | Paginated media list (`limit`, `offset`, optional `media_type`) |
| **Media** | `GET /api/v1/media/{media_id}` | Single `MediaRecord` with extracted dimensions/video metadata and output references |
| **Files** | `GET /api/v1/files/{bucket}/{filename}` | Safe streaming from `uploads`, `outputs`, `reports` (supports `?download=true`) |
| **Image** | `POST /api/v1/image/analyze` | `YOLO26n` (or optional `YOLOE-26s` with `custom_classes`), `use_nms`, annotated image + JSON report |
| **Video** | `POST /api/v1/video/analyze` | Queue background frame-by-frame video object detection job (`202`) |
| **Tracking** | `POST /api/v1/video/track` | Queue background ByteTrack multi-object tracking job (`202`) |
| **Target Tracking** | `POST /api/v1/tracking/target` | Queue selected-target tracking by `track_id` or `roi_bbox` with HSV reacquisition (`202`) |
| **Jobs** | `GET /api/v1/jobs` | Paginated background job history (`limit`, `offset`) |
| **Jobs** | `GET /api/v1/jobs/{job_id}` | Live progress (`processed_frames`, `progress_pct`, `fps_effective`, `target_status`, encoder info) |
| **Jobs** | `POST /api/v1/jobs/{job_id}/pause` | Pause a queued/running video job |
| **Jobs** | `POST /api/v1/jobs/{job_id}/resume` | Resume a paused video job |
| **Jobs** | `POST /api/v1/jobs/{job_id}/cancel` | Cooperatively cancel job and discard partial output video |
| **Reports** | `GET /api/v1/reports` | Paginated analysis report summaries (`limit`, `offset`, optional `report_type`) |
| **Reports** | `GET /api/v1/reports/{report_id}` | Full persisted JSON report |
| **Visibility** | `POST /api/v1/visibility/analyze` | Blur (Laplacian variance), resolution, brightness/contrast, and obstruction heuristic assessment |
| **Colour** | `POST /api/v1/color/analyze` | Approximate HSV dominant colour shares for full image or ROI crop |
| **Colour** | `POST /api/v1/color/filter` | Filter detections from an `image_detection` report by target HSV colour |
| **Threats** | `GET /api/v1/threats/config` | Default COCO watchlist (`knife`, `scissors`, `baseball bat`) and safety caveat |
| **Threats** | `POST /api/v1/threats/scan/{report_id}` | Scan detection/tracking report into `pending` human-review alert queue |
| **Threats** | `GET /api/v1/threats/alerts` | List threat alerts with optional `status` filter (`pending`, `confirmed`, `dismissed`) |
| **Threats** | `GET /api/v1/threats/alerts/{alert_id}` | Fetch individual threat alert record |
| **Threats** | `PATCH /api/v1/threats/alerts/{alert_id}/review` | Submit human review (`confirmed` / `dismissed`, `reviewer_name`, `review_note`) |
| **Enhancement** | `GET /api/v1/enhancement/status` | Report `sam2_enabled`, `realesrgan_enabled`, `gfpgan_enabled`, `available_locally` |
| **Enhancement** | `POST /api/v1/enhancement/enhance` | Enhancement boundary endpoint (`501 Not Implemented` while disabled by default) |
| **MediaPipe** | `POST /api/v1/face/analyze` | MediaPipe `FaceDetector` bounding boxes + optional `gaussian` / `pixelate` privacy blur |
| **MediaPipe** | `POST /api/v1/hands/analyze` | MediaPipe `HandLandmarker` 21 landmarks, handedness, and per-finger `extended`/`curled`/`uncertain` states |

---

## 5. Measured CPU Benchmarks

Measured locally on **Windows 11, AMD Ryzen 3 CPU, 8 GB RAM, CPU-only** (`torch==2.16.0+cpu`, `opencv-python==5.1.0.95`, `avc1` hardware/OS encoding via `MSMF`):

| Workflow | Input Clip | Configuration | Total Elapsed | Effective Throughput | Encoder / Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Video Detection** | `68878-529867110_medium.mp4` (`13.44s`, `336/336` frames) | `YOLO26n`, `imgsz=640`, `conf=0.6`, NMS-free head (`use_nms=false`) | `26.332s` | `12.76 FPS` | `avc1` via `MSMF` (inline HTML5 MP4) |
| **ByteTrack Tracking** | `1136-143407453_medium.mp4` (`8.175s`, `245/245` frames) | `YOLO26n` + `bytetrack.yaml`, `imgsz=640` | `21.663s` | `11.31 FPS` | `avc1` via `MSMF`, `13` unique tracks *(track fragmentation observed during heavy tire smoke and motion blur)* |

---

## 6. Capabilities & Honest Limitations

### Module Status Matrix

| Module | Status | Notes |
| :--- | :--- | :--- |
| **Image & Video Object Detection (`YOLO26n`)** | **Active (CPU)** | Default 80-class COCO detector with NMS-free head (`use_nms=false` default) or optional NMS |
| **Open-Vocabulary Detection & Tracking (`YOLOE-26s`)** | **Active (Optional CPU)** | Custom text prompts via `yoloe-26s-seg.pt` + MobileCLIP (`mobileclip2_b.ts`); slower than `YOLO26n` |
| **Multi-Object Tracking (`ByteTrack`)** | **Active (CPU)** | Persistent frame-level track IDs, polylines, and one-click **Lock Target** handoff in the UI |
| **Selected-Target Tracking** | **Active (CPU)** | Lock by `track_id` or ROI box, live `searching`/`active`/`lost`/`reacquired` states, pause/resume/cancel |
| **Visibility & Colour Analysis** | **Active (CPU)** | Per-region blur/contrast/resolution/obstruction metrics and HSV colour filtering |
| **MediaPipe Face Privacy & Hand Landmarks** | **Active (CPU)** | `FaceDetector` Gaussian/pixelation blur and 21-point `HandLandmarker` finger states |
| **Threat Alert Review Queue** | **Active (CPU)** | Watchlist scan over real reports with mandatory operator review (`confirmed` / `dismissed`) |
| **Live Monitoring (Webcam / RTSP)** | **Deferred** | UI clearly marked Deferred; not active in the CPU recorded-media build |
| **SAM 2 Target Segmentation** | **Disabled (`ENABLE_SAM2=false`)** | Reserved interface for mask-level tracking in a later phase |
| **Real-ESRGAN / GFPGAN Enhancement** | **Disabled (`501 Not Implemented`)** | Isolated behind config flags; refuses silent loading on 8 GB CPU |

### Known Scientific & Engineering Limitations
1. **Closed-Set 80-Class COCO Constraint (`YOLO26n`)**: Standard COCO weights do not cover specialized defence/industrial objects or small accessories (for example, `yolo26n` commonly maps wristwatches to `clock` and coins to `cup`/`donut`). Optional **YOLOE-26s** enables custom text prompts, at higher CPU latency and sensitivity to prompt phrasing.
2. **ByteTrack Motion/IoU Association**: ByteTrack relies on Kalman-filter motion + bounding-box IoU; it does not provide cross-camera ReID, and `frame_stride > 1` reduces the effective `track_buffer` duration. Selected-target reacquisition combines ByteTrack with HSV Hue-Saturation histogram correlation and does not guarantee identity through severe occlusion or sharp lighting shifts.
3. **Approximate HSV Colour & Obstruction Heuristics**: Lighting, shadows, reflections, and compression materially shift HSV hue/value bins. Visibility `obstruction_suspected` flags low-variance/low-edge patches heuristically rather than performing semantic occlusion segmentation.
4. **MediaPipe Privacy & Handedness Caveats**: `FaceDetector` performs localization for privacy blurring only—never face recognition or identity matching. `HandLandmarker` handedness reflects the subject's anatomical hand and flips on mirrored/selfie views.
5. **Threat Alerts Require Human Verification**: Default watchlist scanning inspects pretrained COCO categories (`knife`, `scissors`, `baseball bat`). Flagged alerts are **potential alerts only** (`pending`) and require human confirmation; custom dangerous-object categories require a dedicated labelled dataset and fine-tuned model.

---

## 7. Verification & Test Status

- **Backend Automated Tests (`backend/` — 9 test modules):**
  ```powershell
  cd backend
  .\.venv\Scripts\python.exe -m pytest -v
  ```
  Result: `47 passed, 2 warnings in 25.53s` (all 9 test modules passed; 2 `FutureWarning` notices from Ultralytics `torch.jit.load` in `test_yoloe.py`).

- **Frontend Production Build (`frontend/`):**
  ```powershell
  cd frontend
  npm run build
  ```
  Result: `✓ 2063 modules transformed.`, `✓ built in 8.13s` (Vite `v6.4.6` production bundle).
