import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Hand,
  Loader2,
  Radio,
  Shield,
  ShieldAlert,
  Sparkles,
  Video,
} from 'lucide-react';
import {
  createLiveSnapshotAlert,
  formatApiError,
  getLiveStatus,
  processLiveFrame,
  stopLiveMonitoring,
} from '../api/client';
import { getClassColorHex } from '../utils/formatters';

const MODE_OPTIONS = [
  {
    id: 'objects',
    label: 'Objects · YOLO26n',
    badge: 'Fast',
    desc: 'COCO 80-class detection; flags COCO danger items (knife, scissors, baseball bat).',
  },
  {
    id: 'fingers',
    label: 'Fingers · Open/Folded',
    badge: 'MediaPipe Hands',
    desc: '21-point hand landmarks with live OPEN / FOLDED finger states (hand model only).',
  },
  {
    id: 'weapons',
    label: 'Custom / Weapons · YOLOE-26s',
    badge: 'Slow on CPU',
    desc: 'Open-vocabulary text prompts; slower on Ryzen 3 CPU (a few FPS).',
  },
];

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

const FINGER_NAMES = ['thumb', 'index', 'middle', 'ring', 'pinky'];
const SNAPSHOT_COOLDOWN_MS = 10000;

function mapCameraError(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return 'Camera permission was denied by the browser. Allow webcam access in your browser site settings and retry.';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return 'No webcam device was found on this system.';
  }
  if (name === 'NotReadableError' || name === 'TrackStartError') {
    return 'Camera is currently in use by another application (such as Zoom, Teams, or Google Meet). Close it there and retry.';
  }
  if (name === 'OverconstrainedError') {
    return 'Requested camera resolution is unsupported by your webcam.';
  }
  return err?.message || 'Unable to start browser webcam capture.';
}

function drawLiveOverlay(canvas, result, { mirror }) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const w = result?.frame_width || canvas.width || 640;
  const h = result?.frame_height || canvas.height || 480;
  if (canvas.width !== w) canvas.width = w;
  if (canvas.height !== h) canvas.height = h;
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  if (!result || result.dropped) return;

  const mapX = (nx) => (mirror ? (1 - nx) * canvas.width : nx * canvas.width);
  const mapY = (ny) => ny * canvas.height;
  const mapBoxX = (nx1, nx2) => {
    if (mirror) {
      const xLeft = (1 - nx2) * canvas.width;
      const xRight = (1 - nx1) * canvas.width;
      return [Math.max(0, xLeft), Math.min(canvas.width, xRight)];
    }
    return [Math.max(0, nx1 * canvas.width), Math.min(canvas.width, nx2 * canvas.width)];
  };

  // Top warning banner when potential danger is detected
  if (result.potential_danger_detected && result.warning) {
    ctx.save();
    ctx.font = 'bold 13px Inter, Segoe UI, sans-serif';
    const text = result.warning;
    const textW = ctx.measureText(text).width;
    const bx = 10;
    const by = 10;
    const bw = Math.min(canvas.width - 20, textW + 18);
    const bh = 26;
    ctx.fillStyle = 'rgba(185, 28, 28, 0.92)';
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = '#ef4444';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(bx, by, bw, bh);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(text, bx + 9, by + 17);
    ctx.restore();
  }

  // Draw object / weapon bounding boxes
  const detections = Array.isArray(result.detections) ? result.detections : [];
  detections.forEach((det) => {
    const [nx1, ny1, nx2, ny2] = det.bbox_norm || [0, 0, 0, 0];
    const [x1, x2] = mapBoxX(nx1, nx2);
    const y1 = Math.max(0, mapY(ny1));
    const y2 = Math.min(canvas.height, mapY(ny2));
    const bw = Math.max(1, x2 - x1);
    const bh = Math.max(1, y2 - y1);

    const color = det.is_potential_danger ? '#ef4444' : getClassColorHex(det.class_name);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = det.is_potential_danger ? 3 : 2;
    ctx.strokeRect(x1, y1, bw, bh);

    const pct = `${(Number(det.confidence || 0) * 100).toFixed(0)}%`;
    const label = det.is_potential_danger
      ? `POTENTIAL DANGER: ${det.class_name} ${pct}`
      : `${det.class_name} ${pct}`;

    ctx.font = '600 12px Inter, Segoe UI, sans-serif';
    const textW = ctx.measureText(label).width;
    const pillW = Math.min(canvas.width, textW + 12);
    const pillH = 20;
    const px = Math.max(0, Math.min(canvas.width - pillW, x1));
    const py = y1 >= pillH ? y1 - pillH : Math.min(canvas.height - pillH, y1);

    ctx.fillStyle = det.is_potential_danger ? '#b91c1c' : color;
    ctx.fillRect(px, py, pillW, pillH);
    ctx.fillStyle = det.is_potential_danger ? '#ffffff' : '#0b111a';
    ctx.fillText(label, px + 6, py + 14);
    ctx.restore();
  });

  // Draw hand boxes + 21-point landmarks in Fingers mode
  const hands = Array.isArray(result.hands) ? result.hands : [];
  hands.forEach((hand, idx) => {
    const [nx1, ny1, nx2, ny2] = hand.bbox || [0, 0, 0, 0];
    const [x1, x2] = mapBoxX(nx1, nx2);
    const y1 = Math.max(0, mapY(ny1));
    const y2 = Math.min(canvas.height, mapY(ny2));
    const lms = Array.isArray(hand.landmarks) ? hand.landmarks : [];

    ctx.save();
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2;
    ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

    if (lms.length >= 21) {
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.85)';
      ctx.lineWidth = 2;
      HAND_CONNECTIONS.forEach(([a, b]) => {
        ctx.beginPath();
        ctx.moveTo(mapX(lms[a].x), mapY(lms[a].y));
        ctx.lineTo(mapX(lms[b].x), mapY(lms[b].y));
        ctx.stroke();
      });

      lms.forEach((pt, lmIdx) => {
        const isTip = lmIdx === 4 || lmIdx === 8 || lmIdx === 12 || lmIdx === 16 || lmIdx === 20;
        ctx.beginPath();
        ctx.arc(mapX(pt.x), mapY(pt.y), isTip ? 4.5 : 3, 0, Math.PI * 2);
        ctx.fillStyle = isTip ? '#22c55e' : '#fbbf24';
        ctx.fill();
      });
    }

    const handLabel = `${hand.handedness || `Hand #${idx + 1}`} · ${hand.open_count}/5 OPEN`;
    ctx.font = '600 12px Inter, Segoe UI, sans-serif';
    const textW = ctx.measureText(handLabel).width;
    const pillW = Math.min(canvas.width, textW + 12);
    const pillH = 20;
    const px = Math.max(0, Math.min(canvas.width - pillW, x1));
    const py = y1 >= pillH ? y1 - pillH : Math.min(canvas.height - pillH, y1);
    ctx.fillStyle = '#0891b2';
    ctx.fillRect(px, py, pillW, pillH);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(handLabel, px + 6, py + 14);
    ctx.restore();
  });
}

export default function LiveMonitoringPage({ onRefreshHealth, onNavigateAlerts }) {
  const [mode, setMode] = useState('objects');
  const [conf, setConf] = useState(0.25);
  const [imgsz, setImgsz] = useState(640);
  const [customClassesText, setCustomClassesText] = useState('');
  const [watchlistText, setWatchlistText] = useState('');
  const [mirrorPreview, setMirrorPreview] = useState(true);
  const [autoSaveDanger, setAutoSaveDanger] = useState(false);

  const [cameraActive, setCameraActive] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');
  const [snapshotNotice, setSnapshotNotice] = useState('');
  const [savingSnapshot, setSavingSnapshot] = useState(false);

  const [liveResult, setLiveResult] = useState(null);
  const [liveStatus, setLiveStatus] = useState(null);
  const [telemetry, setTelemetry] = useState({
    fps: 0,
    latencyMs: 0,
    activeModel: null,
    droppedCount: 0,
  });

  const videoRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const captureCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const runningRef = useRef(false);
  const loopTimerRef = useRef(null);
  const abortControllerRef = useRef(null);
  const lastSnapshotAtRef = useRef(0);
  const lastSnapshotPayloadRef = useRef(null);

  const configRef = useRef({
    mode,
    conf,
    imgsz,
    customClassesText,
    watchlistText,
    mirrorPreview,
    autoSaveDanger,
  });

  useEffect(() => {
    configRef.current = {
      mode,
      conf,
      imgsz,
      customClassesText,
      watchlistText,
      mirrorPreview,
      autoSaveDanger,
    };
    if (overlayCanvasRef.current && liveResult) {
      drawLiveOverlay(overlayCanvasRef.current, liveResult, { mirror: mirrorPreview });
    }
  }, [mode, conf, imgsz, customClassesText, watchlistText, mirrorPreview, autoSaveDanger, liveResult]);

  useEffect(() => {
    getLiveStatus()
      .then((res) => setLiveStatus(res))
      .catch(() => {});
  }, []);

  const clearOverlayCanvas = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  const stopMonitoring = useCallback(
    async ({ notifyBackend = true } = {}) => {
      runningRef.current = false;
      if (loopTimerRef.current !== null) {
        clearTimeout(loopTimerRef.current);
        loopTimerRef.current = null;
      }
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
      }
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => {
          try {
            track.stop();
          } catch {
            // Ignore already-stopped track errors
          }
        });
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      clearOverlayCanvas();
      lastSnapshotPayloadRef.current = null;
      setCameraActive(false);
      setStarting(false);
      setLiveResult(null);
      setTelemetry((prev) => ({ ...prev, fps: 0, latencyMs: 0, activeModel: null }));

      if (notifyBackend) {
        try {
          await stopLiveMonitoring();
          const st = await getLiveStatus().catch(() => null);
          if (st) setLiveStatus(st);
          if (onRefreshHealth) onRefreshHealth();
        } catch {
          // Never block hardware camera cleanup if backend is offline
        }
      }
    },
    [clearOverlayCanvas, onRefreshHealth]
  );

  const persistSnapshotAlert = useCallback(
    async ({ blob, dangerDet, frameMode, isAuto }) => {
      if (!blob || !dangerDet) return;
      if (!isAuto) setSavingSnapshot(true);
      try {
        const [x1, y1, x2, y2] = dangerDet.bbox;
        const fd = new FormData();
        fd.append('file', blob, `live_${frameMode}_${Date.now()}.jpg`);
        fd.append('mode', frameMode);
        fd.append('class_name', dangerDet.class_name);
        fd.append('confidence', String(dangerDet.confidence));
        fd.append('x1', String(x1));
        fd.append('y1', String(y1));
        fd.append('x2', String(x2));
        fd.append('y2', String(y2));
        const saved = await createLiveSnapshotAlert(fd);
        lastSnapshotAtRef.current = Date.now();
        setSnapshotNotice(
          `Saved pending alert ${saved.alert.alert_id.slice(0, 8)}… (${saved.alert.class_name} ${(saved.alert.confidence * 100).toFixed(0)}%) to Threat Review Queue.`
        );
      } catch (err) {
        if (!isAuto) setError(formatApiError(err));
      } finally {
        if (!isAuto) setSavingSnapshot(false);
      }
    },
    []
  );

  const captureLatestBlob = useCallback((targetImgsz) => {
    const videoEl = videoRef.current;
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      return Promise.resolve(null);
    }
    const srcW = videoEl.videoWidth;
    const srcH = videoEl.videoHeight;
    const scale = Math.min(1, Number(targetImgsz) / Math.max(srcW, srcH));
    const dstW = Math.max(16, Math.round(srcW * scale));
    const dstH = Math.max(16, Math.round(srcH * scale));

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement('canvas');
    }
    const cap = captureCanvasRef.current;
    if (cap.width !== dstW) cap.width = dstW;
    if (cap.height !== dstH) cap.height = dstH;

    const ctx = cap.getContext('2d');
    if (!ctx) return Promise.resolve(null);
    ctx.drawImage(videoEl, 0, 0, dstW, dstH);

    return new Promise((resolve) => {
      cap.toBlob((blob) => resolve(blob), 'image/jpeg', 0.8);
    });
  }, []);

  const scheduleNextIteration = useCallback(
    (delayMs) => {
      if (!runningRef.current) return;
      loopTimerRef.current = setTimeout(async () => {
        if (!runningRef.current) return;

        const cfg = configRef.current;
        if (cfg.mode === 'weapons' && !cfg.customClassesText.trim()) {
          setError('Enter comma-separated custom prompts (e.g., gun, rifle, glasses) for YOLOE-26s mode.');
          scheduleNextIteration(400);
          return;
        }

        const blob = await captureLatestBlob(cfg.imgsz);
        if (!runningRef.current) return;
        if (!blob) {
          scheduleNextIteration(100);
          return;
        }

        const controller = new AbortController();
        abortControllerRef.current = controller;
        const fd = new FormData();
        fd.append('file', blob, 'live_frame.jpg');
        fd.append('mode', cfg.mode);
        fd.append('conf', String(cfg.conf));
        fd.append('imgsz', String(cfg.imgsz));
        fd.append('custom_classes', cfg.customClassesText);
        fd.append('watchlist', cfg.watchlistText);
        fd.append('min_hand_conf', String(Math.max(0.1, Math.min(0.95, cfg.conf))));
        fd.append('max_hands', '2');

        const reqStart = performance.now();
        try {
          const data = await processLiveFrame(fd, { signal: controller.signal });
          if (!runningRef.current) return;

          const roundTripMs = Math.max(1, performance.now() - reqStart);
          if (data.dropped) {
            setTelemetry((prev) => ({
              ...prev,
              activeModel: data.active_model ?? prev.activeModel,
              droppedCount: prev.droppedCount + 1,
            }));
          } else {
            const fpsEstimate = Math.round((1000 / roundTripMs) * 10) / 10;
            setLiveResult(data);
            setError('');
            setTelemetry((prev) => ({
              fps: fpsEstimate,
              latencyMs: Math.round(data.inference_ms || roundTripMs),
              activeModel: data.active_model || prev.activeModel,
              droppedCount: prev.droppedCount,
            }));
            drawLiveOverlay(overlayCanvasRef.current, data, { mirror: cfg.mirrorPreview });

            const firstDanger = (data.detections || []).find((d) => d.is_potential_danger) || null;
            const fallbackDet = (data.detections || [])[0] || null;
            lastSnapshotPayloadRef.current = {
              blob,
              dangerDet: firstDanger || fallbackDet,
              firstDanger,
              frameMode: data.mode,
            };

            if (
              cfg.autoSaveDanger &&
              data.potential_danger_detected &&
              firstDanger &&
              Date.now() - lastSnapshotAtRef.current >= SNAPSHOT_COOLDOWN_MS
            ) {
              lastSnapshotAtRef.current = Date.now();
              persistSnapshotAlert({
                blob,
                dangerDet: firstDanger,
                frameMode: data.mode,
                isAuto: true,
              });
            }
          }
        } catch (err) {
          if (err?.name === 'CanceledError' || err?.name === 'AbortError' || err?.code === 'ERR_CANCELED') {
            return;
          }
          if (runningRef.current) {
            setError(formatApiError(err));
          }
        } finally {
          if (abortControllerRef.current === controller) {
            abortControllerRef.current = null;
          }
        }

        if (runningRef.current) {
          const gapMs = cfg.mode === 'weapons' ? 250 : 100;
          scheduleNextIteration(gapMs);
        }
      }, delayMs);
    },
    [captureLatestBlob, persistSnapshotAlert]
  );

  const handleStartCamera = async () => {
    setError('');
    setSnapshotNotice('');
    if (mode === 'weapons' && !customClassesText.trim()) {
      setError('Enter custom prompts (e.g., gun, rifle, glasses) before starting YOLOE-26s Live mode.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('This browser does not support webcam capture (navigator.mediaDevices.getUserMedia unavailable).');
      return;
    }

    setStarting(true);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
        audio: false,
      });

      streamRef.current = stream;
      const videoEl = videoRef.current;
      if (!videoEl) {
        stream.getTracks().forEach((t) => t.stop());
        setStarting(false);
        return;
      }

      videoEl.srcObject = stream;
      await videoEl.play();

      runningRef.current = true;
      setCameraActive(true);
      setStarting(false);
      setTelemetry({ fps: 0, latencyMs: 0, activeModel: null, droppedCount: 0 });
      scheduleNextIteration(60);
    } catch (err) {
      setError(mapCameraError(err));
      await stopMonitoring({ notifyBackend: false });
    }
  };

  // Guaranteed hardware release on tab change / unmount / window close / tab hidden
  useEffect(() => {
    const handleUnload = () => {
      if (runningRef.current || streamRef.current) {
        stopMonitoring({ notifyBackend: true });
      }
    };
    const handleVisibility = () => {
      if (document.visibilityState === 'hidden' && (runningRef.current || streamRef.current)) {
        stopMonitoring({ notifyBackend: true });
      }
    };

    window.addEventListener('beforeunload', handleUnload);
    window.addEventListener('pagehide', handleUnload);
    document.addEventListener('visibilitychange', handleVisibility);

    return () => {
      window.removeEventListener('beforeunload', handleUnload);
      window.removeEventListener('pagehide', handleUnload);
      document.removeEventListener('visibilitychange', handleVisibility);
      stopMonitoring({ notifyBackend: true });
    };
  }, [stopMonitoring]);

  const currentDangerDet = (liveResult?.detections || []).find((d) => d.is_potential_danger) || null;
  const activeModeInfo = MODE_OPTIONS.find((m) => m.id === mode);

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Live Monitoring</h1>
          <p className="page-desc">
            Browser webcam capture with single-flight latest-frame POST inference (`MAX_ACTIVE_MODELS=1` on CPU).
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
          <span className={`pill ${cameraActive ? 'pill-ok' : ''}`}>
            <Radio size={13} />
            {cameraActive ? 'Webcam Live' : 'Camera Idle'}
          </span>
          {!cameraActive ? (
            <button
              type="button"
              className="btn btn-primary"
              disabled={starting}
              onClick={handleStartCamera}
            >
              {starting ? <Loader2 size={14} className="spin" /> : <Camera size={14} />}
              {starting ? 'Starting Camera…' : 'Start Camera'}
            </button>
          ) : (
            <button
              type="button"
              className="btn"
              style={{ borderColor: '#ef4444', color: '#fca5a5' }}
              onClick={() => stopMonitoring({ notifyBackend: true })}
            >
              <CameraOff size={14} />
              Stop Camera
            </button>
          )}
        </div>
      </div>

      <div className="banner banner-info" style={{ marginBottom: '12px' }}>
        <span>
          Runs one model at a time on CPU (<span className="mono">MAX_ACTIVE_MODELS={liveStatus?.max_active_models ?? 1}</span>).
          Fingers mode uses MediaPipe Hand Landmarker only (no face model loaded concurrently). Click{' '}
          <strong>Stop Camera</strong> before opening Zoom or Google Meet.
        </span>
      </div>

      {error && <div className="banner banner-danger">{error}</div>}
      {snapshotNotice && (
        <div
          className="banner banner-info"
          style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}
        >
          <span>{snapshotNotice}</span>
          {onNavigateAlerts && (
            <button type="button" className="btn btn-sm" onClick={onNavigateAlerts}>
              <Shield size={13} />
              Open Threat Review Queue
            </button>
          )}
        </div>
      )}

      {/* Mode switcher & controls */}
      <section className="panel">
        <div className="mode-tabs" role="tablist" style={{ marginBottom: '12px' }}>
          {MODE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              role="tab"
              aria-selected={mode === opt.id}
              className={`mode-tab ${mode === opt.id ? 'active' : ''}`}
              onClick={() => {
                setError('');
                setMode(opt.id);
              }}
            >
              {opt.id === 'objects' && <Video size={14} />}
              {opt.id === 'fingers' && <Hand size={14} />}
              {opt.id === 'weapons' && <Sparkles size={14} />}
              <span>{opt.label}</span>
              <span className="tag" style={{ fontSize: '10px', marginLeft: '4px' }}>
                {opt.badge}
              </span>
            </button>
          ))}
        </div>

        <p style={{ margin: '0 0 12px', fontSize: '12px', color: 'var(--text-muted)' }}>
          {activeModeInfo?.desc}
        </p>

        <div className="controls-grid" style={{ alignItems: 'center' }}>
          <label className="field">
            <span className="field-label">
              <span>Confidence</span>
              <span className="mono">{conf.toFixed(2)}</span>
            </span>
            <input
              type="range"
              min={0.15}
              max={0.8}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(Number(e.target.value))}
            />
          </label>

          <label className="field">
            <span className="field-label">Inference Size</span>
            <select
              className="select mono"
              value={imgsz}
              onChange={(e) => setImgsz(Number(e.target.value))}
            >
              <option value={320}>320 px (Faster)</option>
              <option value={480}>480 px (Balanced)</option>
              <option value={640}>640 px (Default)</option>
            </select>
          </label>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={mirrorPreview}
              onChange={(e) => setMirrorPreview(e.target.checked)}
            />
            <span>Mirror preview (natural webcam view)</span>
          </label>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '4px' }}>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={autoSaveDanger}
                onChange={(e) => setAutoSaveDanger(e.target.checked)}
              />
              <span>Save danger snapshots to Review Queue (10s cooldown)</span>
            </label>
          </div>

          {mode === 'weapons' && (
            <>
              <label className="field" style={{ gridColumn: 'span 2' }}>
                <span className="field-label">Custom Prompts (YOLOE-26s CSV)</span>
                <input
                  className="input"
                  type="text"
                  placeholder="e.g., gun, rifle, glasses"
                  value={customClassesText}
                  onChange={(e) => setCustomClassesText(e.target.value)}
                />
              </label>

              <label className="field" style={{ gridColumn: 'span 2' }}>
                <span className="field-label">Danger Watchlist (optional CSV)</span>
                <input
                  className="input"
                  type="text"
                  placeholder="Default: knife, scissors, baseball bat — or e.g., gun, rifle"
                  value={watchlistText}
                  onChange={(e) => setWatchlistText(e.target.value)}
                />
              </label>
            </>
          )}
        </div>
      </section>

      {/* Live telemetry bar */}
      <div className="grid-4" style={{ marginBottom: '12px' }}>
        <div className="stat-card">
          <div className="stat-label">Live FPS (Inference)</div>
          <div className="stat-value mono">{cameraActive ? telemetry.fps : '—'}</div>
          <div className="stat-sub">Single-flight latest frame</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Latency</div>
          <div className="stat-value mono">{cameraActive && telemetry.latencyMs ? `${telemetry.latencyMs} ms` : '—'}</div>
          <div className="stat-sub">Per processed frame</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Active Model</div>
          <div className="stat-value mono" style={{ fontSize: '16px' }}>
            {telemetry.activeModel || 'None (unloaded)'}
          </div>
          <div className="stat-sub mono">MAX_ACTIVE_MODELS=1</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Dropped (Busy)</div>
          <div className="stat-value mono">{telemetry.droppedCount}</div>
          <div className="stat-sub">Skipped while busy</div>
        </div>
      </div>

      {/* Warning banner on danger hit */}
      {liveResult?.potential_danger_detected && (
        <div
          className="banner banner-danger"
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: '10px',
            flexWrap: 'wrap',
            marginBottom: '12px',
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldAlert size={18} />
            <div>
              <strong>{liveResult.warning || 'POTENTIAL DANGER - VERIFY'}</strong>
              <span style={{ marginLeft: '8px', fontSize: '12px' }}>
                Unconfirmed live alert — human verification required
              </span>
            </div>
          </div>
          {currentDangerDet && lastSnapshotPayloadRef.current?.blob && (
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={savingSnapshot}
              onClick={() =>
                persistSnapshotAlert({
                  blob: lastSnapshotPayloadRef.current.blob,
                  dangerDet: currentDangerDet,
                  frameMode: liveResult.mode,
                  isAuto: false,
                })
              }
            >
              {savingSnapshot ? 'Saving…' : 'Save Snapshot Alert'}
            </button>
          )}
        </div>
      )}

      {/* Main viewport + live readout */}
      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Webcam Feed &amp; Overlay</h2>
            {!liveResult?.potential_danger_detected &&
              lastSnapshotPayloadRef.current?.blob &&
              lastSnapshotPayloadRef.current?.dangerDet && (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={savingSnapshot}
                  onClick={() =>
                    persistSnapshotAlert({
                      blob: lastSnapshotPayloadRef.current.blob,
                      dangerDet: lastSnapshotPayloadRef.current.dangerDet,
                      frameMode: lastSnapshotPayloadRef.current.frameMode,
                      isAuto: false,
                    })
                  }
                >
                  {savingSnapshot ? 'Saving…' : 'Save Snapshot Alert'}
                </button>
              )}
          </div>

          <div
            className="viewer-frame"
            style={{
              position: 'relative',
              minHeight: '300px',
              background: '#090e15',
              overflow: 'hidden',
            }}
          >
            <video
              ref={videoRef}
              muted
              playsInline
              style={{
                width: '100%',
                height: 'auto',
                display: cameraActive ? 'block' : 'none',
                transform: mirrorPreview ? 'scaleX(-1)' : 'none',
              }}
            />
            <canvas
              ref={overlayCanvasRef}
              style={{
                position: 'absolute',
                inset: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
                display: cameraActive ? 'block' : 'none',
              }}
            />
            {!cameraActive && (
              <div
                style={{
                  padding: '32px',
                  textAlign: 'center',
                  color: 'var(--text-muted)',
                  fontSize: '13px',
                }}
              >
                <Camera size={28} style={{ color: 'var(--accent)', marginBottom: '8px' }} />
                <div>Click <strong>Start Camera</strong> to begin local browser webcam analysis.</div>
              </div>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              {mode === 'fingers' ? 'Live Finger States' : 'Live Detections'}
            </h2>
            <span className="tag mono">
              {mode === 'fingers'
                ? `${liveResult?.hands?.length ?? 0} hand(s)`
                : `${liveResult?.detections?.length ?? 0} item(s)`}
            </span>
          </div>

          {!cameraActive ? (
            <div className="empty-state">Start the camera to see live predictions and telemetry.</div>
          ) : mode === 'fingers' ? (
            (liveResult?.hands?.length ?? 0) === 0 ? (
              <div className="empty-state">No hands detected in the current webcam frame.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {liveResult.hands.map((hand, idx) => (
                  <div
                    key={`${hand.hand_index}-${idx}`}
                    className="panel"
                    style={{ background: 'var(--bg-inset)', padding: '12px' }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        marginBottom: '8px',
                        flexWrap: 'wrap',
                        gap: '6px',
                      }}
                    >
                      <strong>{hand.handedness || `Hand #${idx + 1}`}</strong>
                      <span className="pill pill-accent mono">
                        {hand.open_count} OPEN · {hand.folded_count} FOLDED
                      </span>
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px' }}>
                      {FINGER_NAMES.map((fname) => {
                        const state = hand.finger_states?.[fname] || 'FOLDED';
                        const isOpen = state === 'OPEN';
                        return (
                          <span
                            key={fname}
                            className={`pill mono ${isOpen ? 'pill-ok' : ''}`}
                            style={{ fontSize: '12px' }}
                          >
                            {fname.charAt(0).toUpperCase() + fname.slice(1)}: {state}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                ))}
              </div>
            )
          ) : (liveResult?.detections?.length ?? 0) === 0 ? (
            <div className="empty-state">No detections above confidence {conf.toFixed(2)} in current frame.</div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Class</th>
                    <th>Confidence</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {liveResult.detections.map((det, idx) => (
                    <tr key={`${det.class_name}-${idx}`}>
                      <td>
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px' }}>
                          <span
                            className="swatch"
                            style={{
                              background: det.is_potential_danger
                                ? '#ef4444'
                                : getClassColorHex(det.class_name),
                              borderRadius: '999px',
                            }}
                          />
                          <span>{det.class_name}</span>
                        </span>
                      </td>
                      <td className="mono">{(det.confidence * 100).toFixed(1)}%</td>
                      <td>
                        {det.is_potential_danger ? (
                          <span className="pill pill-danger">POTENTIAL DANGER</span>
                        ) : (
                          <span className="pill pill-accent">Detected</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </>
  );
}
