import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Crosshair,
  Download,
  Film,
  GitBranch,
  Loader2,
  Pause,
  Play,
  RefreshCw,
  Shield,
  Square,
  Upload,
} from 'lucide-react';
import {
  analyzeVideo,
  cancelJob,
  formatApiError,
  getJob,
  getReport,
  listJobs,
  listMedia,
  pauseJob,
  resolveFileUrl,
  resumeJob,
  trackSelectedTarget,
  trackVideo,
  uploadMedia,
} from '../api/client';
import DetectorSelector, { parseCustomClassesInput } from '../components/DetectorSelector';
import RoiInputs from '../components/RoiInputs';
import { formatTimestamp } from '../utils/formatters';

const VIDEO_MODES = [
  { id: 'video_detection', label: 'Video Detection', icon: Film },
  { id: 'video_tracking', label: 'ByteTrack Tracking', icon: GitBranch },
  { id: 'target_tracking', label: 'Selected-Target Tracking', icon: Crosshair },
];

const TERMINAL_STATUSES = new Set(['completed', 'cancelled', 'failed']);

function jobStatusPillClass(status) {
  if (status === 'completed') return 'pill-ok';
  if (status === 'failed') return 'pill-danger';
  if (status === 'paused' || status === 'cancelled') return 'pill-warn';
  return 'pill-accent';
}

function targetStatusPillClass(targetStatus) {
  if (targetStatus === 'active') return 'pill-ok';
  if (targetStatus === 'reacquired') return 'pill-accent';
  if (targetStatus === 'lost') return 'pill-danger';
  return 'pill-warn';
}

export default function VideoTrackingPage({
  selectedMediaId,
  onSelectMediaId,
  onRefreshHealth,
  onInspectReport,
}) {
  const [videos, setVideos] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [activeJobId, setActiveJobId] = useState('');
  const [activeJob, setActiveJob] = useState(null);
  const [activeReport, setActiveReport] = useState(null);
  const [mode, setMode] = useState('video_detection');

  const [loadingMedia, setLoadingMedia] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  // Shared video params
  const [detectorModel, setDetectorModel] = useState('yolo26n');
  const [customClassesText, setCustomClassesText] = useState('person, hand, gold coin, wristwatch');
  const [confTouched, setConfTouched] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [imgsz, setImgsz] = useState(640);
  const [useNms, setUseNms] = useState(false);
  const [frameStride, setFrameStride] = useState(1);
  const [maxFrames, setMaxFrames] = useState('');
  const [preferredCodec, setPreferredCodec] = useState('');

  // ByteTrack params
  const [drawTrajectories, setDrawTrajectories] = useState(true);
  const [trajectoryLength, setTrajectoryLength] = useState(30);
  const [classFilterText, setClassFilterText] = useState('');

  // Target tracking params
  const [selectorType, setSelectorType] = useState('roi_bbox');
  const [targetTrackId, setTargetTrackId] = useState(1);
  const [targetRoi, setTargetRoi] = useState({ x1: 20, y1: 20, x2: 140, y2: 140 });
  const [selectionFrame, setSelectionFrame] = useState(0);
  const [minSelectionIou, setMinSelectionIou] = useState(0.2);
  const [colorSimilarity, setColorSimilarity] = useState(0.65);
  const [reacqMaxFrames, setReacqMaxFrames] = useState(90);
  const [showOtherTracks, setShowOtherTracks] = useState(true);

  const fileInputRef = useRef(null);
  const formSectionRef = useRef(null);

  const loadVideosAndJobs = useCallback(async () => {
    setLoadingMedia(true);
    try {
      const [mediaRes, jobsRes] = await Promise.all([
        listMedia({ limit: 100, offset: 0, mediaType: 'video' }),
        listJobs({ limit: 20, offset: 0 }),
      ]);
      const videoItems = mediaRes.items ?? [];
      setVideos(videoItems);
      const jobItems = jobsRes.items ?? [];
      setJobs(jobItems);

      if (!selectedMediaId && videoItems.length > 0) {
        onSelectMediaId(videoItems[0].media_id);
      }
      if (!activeJobId && jobItems.length > 0) {
        setActiveJobId(jobItems[0].job_id);
        setActiveJob(jobItems[0]);
      }
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoadingMedia(false);
    }
  }, [selectedMediaId, onSelectMediaId, activeJobId]);

  useEffect(() => {
    loadVideosAndJobs();
  }, [loadVideosAndJobs]);

  const selectedMedia = useMemo(
    () => videos.find((item) => item.media_id === selectedMediaId) || null,
    [videos, selectedMediaId]
  );

  // Poll active job while non-terminal
  useEffect(() => {
    if (!activeJobId) return undefined;
    let cancelled = false;

    const fetchActive = async () => {
      try {
        const latest = await getJob(activeJobId);
        if (cancelled) return;
        setActiveJob(latest);
        setJobs((prev) => {
          const exists = prev.some((j) => j.job_id === latest.job_id);
          if (!exists) return [latest, ...prev];
          return prev.map((j) => (j.job_id === latest.job_id ? latest : j));
        });
        if (TERMINAL_STATUSES.has(latest.status) && onRefreshHealth) {
          onRefreshHealth();
        }
      } catch (err) {
        if (!cancelled) setError(formatApiError(err));
      }
    };

    fetchActive();
    if (activeJob && TERMINAL_STATUSES.has(activeJob.status)) {
      return undefined;
    }

    const interval = setInterval(fetchActive, 800);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [activeJobId, activeJob?.status, onRefreshHealth]);

  // Fetch completed report details when activeJob completes
  useEffect(() => {
    if (!activeJob?.report_id) {
      setActiveReport(null);
      return;
    }
    let cancelled = false;
    getReport(activeJob.report_id)
      .then((rep) => {
        if (!cancelled) setActiveReport(rep);
      })
      .catch((err) => {
        if (!cancelled) setError(formatApiError(err));
      });
    return () => {
      cancelled = true;
    };
  }, [activeJob?.report_id]);

  const handleLockTarget = (track) => {
    setError('');
    setMode('target_tracking');
    setSelectorType('track_id');
    const reportMediaId = activeReport?.media_id || activeJob?.media_id;
    if (reportMediaId) {
      onSelectMediaId(reportMediaId);
    }
    setTargetTrackId(Number(track.track_id));
    setSelectionFrame(Number(track.first_frame ?? 0));
    setFrameStride((prev) => Math.min(10, Math.max(1, prev)));
    formSectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const handleInlineUpload = async (file) => {
    if (!file) return;
    setUploading(true);
    setError('');
    try {
      const uploaded = await uploadMedia(file);
      if (uploaded.media_type !== 'video') {
        setError('Video & Tracking accepts video files only (.mp4, .avi, .mov, .mkv).');
        return;
      }
      await loadVideosAndJobs();
      onSelectMediaId(uploaded.media_id);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleStartJob = async () => {
    if (!selectedMediaId) return;
    const parsedClasses = parseCustomClassesInput(customClassesText);
    if (detectorModel === 'yoloe26s' && parsedClasses.length === 0) {
      setError('Enter at least 1 comma-separated custom class prompt for YOLOE-26s.');
      return;
    }

    setSubmitting(true);
    setError('');
    setActiveReport(null);
    try {
      const basePayload = {
        media_id: selectedMediaId,
        conf_threshold: Number(confThreshold),
        imgsz: Number(imgsz),
        use_nms: useNms,
        frame_stride: Number(frameStride),
        max_frames: maxFrames === '' ? null : Number(maxFrames),
        preferred_codec: preferredCodec || null,
        detector_model: detectorModel,
      };
      if (detectorModel === 'yoloe26s') {
        basePayload.custom_classes = parsedClasses;
      }

      let queuedJob;
      if (mode === 'video_detection') {
        queuedJob = await analyzeVideo(basePayload);
      } else if (mode === 'video_tracking') {
        const classFilter = classFilterText
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        queuedJob = await trackVideo({
          ...basePayload,
          draw_trajectories: drawTrajectories,
          trajectory_length: Number(trajectoryLength),
          class_filter: classFilter.length > 0 ? classFilter : null,
        });
      } else {
        const targetPayload = {
          ...basePayload,
          selection_frame: Number(selectionFrame),
          draw_trajectory: drawTrajectories,
          min_selection_iou: Number(minSelectionIou),
          color_similarity_threshold: Number(colorSimilarity),
          reacquisition_max_frames: Number(reacqMaxFrames),
          show_other_tracks: showOtherTracks,
        };
        if (selectorType === 'track_id') {
          targetPayload.track_id = Number(targetTrackId);
        } else {
          targetPayload.roi_bbox = {
            x1: Number(targetRoi.x1),
            y1: Number(targetRoi.y1),
            x2: Number(targetRoi.x2),
            y2: Number(targetRoi.y2),
          };
        }
        queuedJob = await trackSelectedTarget(targetPayload);
      }

      setActiveJobId(queuedJob.job_id);
      setActiveJob(queuedJob);
      setJobs((prev) => [queuedJob, ...prev]);
      if (onRefreshHealth) await onRefreshHealth();
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setSubmitting(false);
    }
  };

  const handleJobControl = async (action) => {
    if (!activeJob) return;
    setError('');
    try {
      let updated;
      if (action === 'pause') updated = await pauseJob(activeJob.job_id);
      else if (action === 'resume') updated = await resumeJob(activeJob.job_id);
      else updated = await cancelJob(activeJob.job_id);

      setActiveJob(updated);
      setJobs((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
    } catch (err) {
      setError(formatApiError(err));
    }
  };

  const detectionClassChartData = useMemo(() => {
    if (!activeReport?.class_counts_total) return [];
    return Object.entries(activeReport.class_counts_total).map(([name, count]) => ({
      name,
      count,
    }));
  }, [activeReport]);

  const activeMediaForPreview = useMemo(() => {
    if (activeJob?.media_id) {
      return videos.find((v) => v.media_id === activeJob.media_id) || selectedMedia;
    }
    return selectedMedia;
  }, [activeJob, videos, selectedMedia]);

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Video &amp; Tracking Lab</h1>
          <p className="page-desc">
            Single-worker frame-by-frame CPU video pipeline (Detection, ByteTrack, and Selected-Target Tracking).
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <input
            ref={fileInputRef}
            type="file"
            accept=".mp4,.avi,.mov,.mkv"
            style={{ display: 'none' }}
            onChange={(e) => handleInlineUpload(e.target.files?.[0])}
          />
          <button
            type="button"
            className="btn"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading || submitting}
          >
            <Upload size={14} />
            {uploading ? 'Uploading…' : 'Upload Video'}
          </button>
          <button type="button" className="btn" onClick={loadVideosAndJobs} disabled={loadingMedia}>
            <RefreshCw size={14} className={loadingMedia ? 'spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      {error && <div className="banner banner-danger">{error}</div>}

      <section ref={formSectionRef} className="panel">
        <div className="panel-header">
          <div className="mode-tabs" role="tablist" aria-label="Video processing mode">
            {VIDEO_MODES.map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={mode === item.id}
                  className={`mode-tab ${mode === item.id ? 'active' : ''}`}
                  onClick={() => {
                    setError('');
                    setMode(item.id);
                    if (item.id === 'video_detection') {
                      setFrameStride((prev) => Math.min(30, Math.max(1, prev)));
                    } else {
                      setFrameStride((prev) => Math.min(10, Math.max(1, prev)));
                    }
                  }}
                >
                  <Icon size={14} />
                  {item.label}
                </button>
              );
            })}
          </div>
        </div>

        <div style={{ marginBottom: '12px' }}>
          <DetectorSelector
            detectorModel={detectorModel}
            onChangeModel={(nextModel) => {
              setDetectorModel(nextModel);
              if (!confTouched) {
                setConfThreshold(nextModel === 'yoloe26s' ? 0.3 : 0.25);
              }
            }}
            customClassesText={customClassesText}
            onChangeCustomClasses={setCustomClassesText}
            isVideo
          />
        </div>

        <div className="controls-grid" style={{ marginBottom: '12px' }}>
          <label className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">Target Uploaded Video</span>
            <select
              className="select"
              value={selectedMediaId || ''}
              onChange={(e) => onSelectMediaId(e.target.value)}
              disabled={loadingMedia || videos.length === 0}
            >
              {videos.length === 0 ? (
                <option value="">No uploaded videos yet</option>
              ) : (
                videos.map((vid) => (
                  <option key={vid.media_id} value={vid.media_id}>
                    {vid.original_filename} · {vid.media_id.slice(0, 8)}
                    {vid.metadata?.duration_seconds ? ` (${vid.metadata.duration_seconds}s)` : ''}
                  </option>
                ))
              )}
            </select>
          </label>

          <label className="field">
            <span className="field-label">
              <span>Confidence</span>
              <span className="mono">{confThreshold}</span>
            </span>
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={confThreshold}
              onChange={(e) => {
                setConfTouched(true);
                setConfThreshold(Number(e.target.value));
              }}
            />
          </label>

          <label className="field">
            <span className="field-label">Input Size (imgsz)</span>
            <select
              className="select mono"
              value={imgsz}
              onChange={(e) => setImgsz(Number(e.target.value))}
            >
              {[320, 480, 640, 960].map((size) => (
                <option key={size} value={size}>
                  {size} px
                </option>
              ))}
            </select>
          </label>

          <label className="field">
            <span className="field-label">
              <span>Frame Stride (1–{mode === 'video_detection' ? 30 : 10})</span>
              <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                {mode === 'video_detection' ? 'max 30 (detection)' : 'max 10 (tracking)'}
              </span>
            </span>
            <input
              className="input mono"
              type="number"
              min={1}
              max={mode === 'video_detection' ? 30 : 10}
              value={frameStride}
              onChange={(e) => setFrameStride(Number(e.target.value))}
            />
            <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
              {mode === 'video_detection'
                ? 'Detection allows up to 30; tracking caps at 10 to preserve ByteTrack motion.'
                : 'Capped at 10 on tracking tabs to preserve ByteTrack motion association.'}
            </span>
          </label>

          <label className="field">
            <span className="field-label">Max Frames (optional)</span>
            <input
              className="input mono"
              type="number"
              min={1}
              placeholder="All frames"
              value={maxFrames}
              onChange={(e) => setMaxFrames(e.target.value)}
            />
          </label>

          <label className="field">
            <span className="field-label">Preferred Codec</span>
            <select
              className="select mono"
              value={preferredCodec}
              onChange={(e) => setPreferredCodec(e.target.value)}
            >
              <option value="">Auto (avc1)</option>
              <option value="VP80">VP80 (.webm)</option>
              <option value="H264">H264 (.mp4)</option>
              <option value="mp4v">mp4v fallback</option>
            </select>
          </label>

          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={useNms}
              onChange={(e) => setUseNms(e.target.checked)}
            />
            <span>Use NMS ({useNms ? 'one-to-many + NMS' : 'OFF = NMS-free head'})</span>
          </label>
        </div>

        {mode === 'video_tracking' && (
          <div className="controls-grid" style={{ marginBottom: '12px' }}>
            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={drawTrajectories}
                onChange={(e) => setDrawTrajectories(e.target.checked)}
              />
              <span>Draw Trajectory Polylines</span>
            </label>

            <label className="field">
              <span className="field-label">Trajectory Length (2–200)</span>
              <input
                className="input mono"
                type="number"
                min={2}
                max={200}
                value={trajectoryLength}
                onChange={(e) => setTrajectoryLength(Number(e.target.value))}
              />
            </label>

            <label className="field" style={{ gridColumn: 'span 2' }}>
              <span className="field-label">Class Filter (optional CSV)</span>
              <input
                className="input"
                type="text"
                placeholder="e.g. person, car"
                value={classFilterText}
                onChange={(e) => setClassFilterText(e.target.value)}
              />
            </label>
          </div>
        )}

        {mode === 'target_tracking' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '12px' }}>
            <div className="controls-grid">
              <label className="field">
                <span className="field-label">Target Selector</span>
                <select
                  className="select"
                  value={selectorType}
                  onChange={(e) => setSelectorType(e.target.value)}
                >
                  <option value="roi_bbox">ROI Box (x1, y1, x2, y2)</option>
                  <option value="track_id">Existing ByteTrack Track ID</option>
                </select>
              </label>

              {selectorType === 'track_id' && (
                <label className="field">
                  <span className="field-label">Track ID (&ge; 0)</span>
                  <input
                    className="input mono"
                    type="number"
                    min={0}
                    value={targetTrackId}
                    onChange={(e) => setTargetTrackId(Number(e.target.value))}
                  />
                </label>
              )}

              <label className="field">
                <span className="field-label">Selection Frame</span>
                <input
                  className="input mono"
                  type="number"
                  min={0}
                  value={selectionFrame}
                  onChange={(e) => setSelectionFrame(Number(e.target.value))}
                />
              </label>

              <label className="field">
                <span className="field-label">Min Selection IoU</span>
                <input
                  className="input mono"
                  type="number"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={minSelectionIou}
                  onChange={(e) => setMinSelectionIou(Number(e.target.value))}
                />
              </label>

              <label className="field">
                <span className="field-label">HSV Reacq Similarity</span>
                <input
                  className="input mono"
                  type="number"
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  value={colorSimilarity}
                  onChange={(e) => setColorSimilarity(Number(e.target.value))}
                />
              </label>

              <label className="field">
                <span className="field-label">Reacq Window (frames)</span>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  max={1000}
                  value={reacqMaxFrames}
                  onChange={(e) => setReacqMaxFrames(Number(e.target.value))}
                />
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={showOtherTracks}
                  onChange={(e) => setShowOtherTracks(e.target.checked)}
                />
                <span>Dim Non-Target Tracks</span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={drawTrajectories}
                  onChange={(e) => setDrawTrajectories(e.target.checked)}
                />
                <span>Draw Target Trail</span>
              </label>
            </div>

            {selectorType === 'roi_bbox' && (
              <RoiInputs
                roi={targetRoi}
                onChange={setTargetRoi}
                imageWidth={selectedMedia?.metadata?.width}
                imageHeight={selectedMedia?.metadata?.height}
              />
            )}
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
          <button
            type="button"
            className="btn btn-primary"
            disabled={!selectedMediaId || submitting}
            onClick={handleStartJob}
          >
            {submitting && <Loader2 size={14} className="spin" />}
            Start {VIDEO_MODES.find((m) => m.id === mode)?.label} Job
          </button>
        </div>
      </section>

      {/* Active job live status + controls */}
      {activeJob && (
        <section className="panel">
          <div className="panel-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
              <h2 className="panel-title">Job Monitor</h2>
              <span className="tag mono">{activeJob.job_type}</span>
              <span className={`pill ${jobStatusPillClass(activeJob.status)}`}>
                {activeJob.status}
              </span>
              {activeJob.target_status && (
                <span className={`pill ${targetStatusPillClass(activeJob.target_status)}`}>
                  target: {activeJob.target_status}
                </span>
              )}
            </div>

            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!(activeJob.status === 'queued' || activeJob.status === 'running')}
                onClick={() => handleJobControl('pause')}
              >
                <Pause size={13} />
                Pause
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={activeJob.status !== 'paused'}
                onClick={() => handleJobControl('resume')}
              >
                <Play size={13} />
                Resume
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={TERMINAL_STATUSES.has(activeJob.status)}
                onClick={() => handleJobControl('cancel')}
              >
                <Square size={13} />
                Stop / Cancel
              </button>
              {activeJob.output_url && (
                <a
                  className="btn btn-sm btn-primary"
                  href={resolveFileUrl(activeJob.output_url, { download: true })}
                  download
                >
                  <Download size={13} />
                  Download Video
                </a>
              )}
            </div>
          </div>

          <div className="progress-track" style={{ marginBottom: '10px' }}>
            <div className="progress-fill" style={{ width: `${activeJob.progress_pct ?? 0}%` }} />
          </div>

          <div className="grid-4" style={{ marginBottom: '12px' }}>
            <div className="stat-card">
              <div className="stat-label">Progress</div>
              <div className="stat-value mono">{activeJob.progress_pct ?? 0}%</div>
              <div className="stat-sub mono">
                {activeJob.processed_frames} / {activeJob.total_frames ?? '—'} frames
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Sampled Frames</div>
              <div className="stat-value mono">{activeJob.sampled_frames}</div>
              <div className="stat-sub mono">
                Effective FPS: {activeJob.fps_effective ?? '—'}
              </div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Elapsed Time</div>
              <div className="stat-value mono">{activeJob.elapsed_seconds}s</div>
              <div className="stat-sub mono">Job ID: {activeJob.job_id.slice(0, 10)}…</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Encoder</div>
              <div className="stat-value mono" style={{ fontSize: '16px' }}>
                {activeJob.codec_used ?? '—'}
              </div>
              <div className="stat-sub mono">Backend: {activeJob.backend_used ?? '—'}</div>
            </div>
          </div>

          {activeJob.playback_warning && (
            <div className="banner banner-warn" style={{ marginBottom: '12px' }}>
              {activeJob.playback_warning}
            </div>
          )}
          {activeJob.error && (
            <div className="banner banner-danger" style={{ marginBottom: '12px' }}>
              {activeJob.error}
            </div>
          )}

          {/* Side-by-side original vs output video */}
          <div className="grid-2">
            <div>
              <div className="field-label" style={{ marginBottom: '6px' }}>
                <span>Original Video (Immutable)</span>
                <span className="mono">{activeMediaForPreview?.original_filename ?? '—'}</span>
              </div>
              <div className="viewer-frame">
                {activeMediaForPreview?.original_url ? (
                  <video src={resolveFileUrl(activeMediaForPreview.original_url)} controls preload="metadata" />
                ) : (
                  <span style={{ color: 'var(--text-muted)' }}>No source video selected</span>
                )}
              </div>
            </div>

            <div>
              <div className="field-label" style={{ marginBottom: '6px' }}>
                <span>Annotated Output Video</span>
                <span className="mono">{activeJob.output_url ? activeJob.codec_used : activeJob.status}</span>
              </div>
              <div className="viewer-frame">
                {activeJob.output_url ? (
                  <video src={resolveFileUrl(activeJob.output_url)} controls preload="metadata" />
                ) : (
                  <span style={{ color: 'var(--text-muted)', padding: '16px', textAlign: 'center' }}>
                    {activeJob.status === 'cancelled'
                      ? 'Job cancelled — partial output discarded.'
                      : activeJob.status === 'failed'
                        ? 'Job failed — no output video produced.'
                        : 'Output video appears once frame-by-frame encoding completes.'}
                  </span>
                )}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Report breakdown for completed video job */}
      {activeReport && (
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Video Report Summary ({activeReport.report_type})</h2>
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {onInspectReport && (
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => onInspectReport(activeReport.report_id)}
                >
                  <Shield size={13} />
                  Open in Alerts &amp; Reports
                </button>
              )}
            </div>
          </div>

          {Array.isArray(activeReport.notes) &&
            activeReport.notes.map((note, idx) => (
              <div key={idx} className="banner banner-warn" style={{ marginBottom: '12px' }}>
                {note}
              </div>
            ))}

          {activeReport.report_type === 'video_detection' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">Frames Processed</div>
                  <div className="stat-value mono">{activeReport.frames_processed}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Frames Analyzed</div>
                  <div className="stat-value mono">{activeReport.frames_analyzed}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Total Detections</div>
                  <div className="stat-value mono">{activeReport.total_detections}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Peak / Frame</div>
                  <div className="stat-value mono">{activeReport.max_detections_per_frame}</div>
                </div>
              </div>

              {detectionClassChartData.length === 0 ? (
                <div className="empty-state">0 objects detected across analyzed frames.</div>
              ) : (
                <div className="panel" style={{ background: 'var(--bg-inset)', height: 220 }}>
                  <ResponsiveContainer>
                    <BarChart data={detectionClassChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#233142" />
                      <XAxis dataKey="name" stroke="#92a4b8" fontSize={12} />
                      <YAxis allowDecimals={false} stroke="#92a4b8" fontSize={12} />
                      <Tooltip
                        contentStyle={{
                          background: '#111821',
                          border: '1px solid #32465e',
                          color: '#e6edf5',
                        }}
                      />
                      <Bar dataKey="count" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              )}
            </div>
          )}

          {activeReport.report_type === 'video_tracking' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">Tracker</div>
                  <div className="stat-value mono">{activeReport.tracker_name}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Unique Tracks</div>
                  <div className="stat-value mono">{activeReport.unique_track_count}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Frames Processed</div>
                  <div className="stat-value mono">{activeReport.frames_processed}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Frames Analyzed</div>
                  <div className="stat-value mono">{activeReport.frames_analyzed}</div>
                </div>
              </div>

              {(activeReport.tracks?.length ?? 0) === 0 ? (
                <div className="empty-state">0 tracked objects recorded in this video.</div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Track ID</th>
                        <th>Class</th>
                        <th>Frames</th>
                        <th>Observations</th>
                        <th>Avg Conf</th>
                        <th>Trajectory Points</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeReport.tracks.map((tr) => (
                        <tr key={tr.track_id}>
                          <td className="mono">#{tr.track_id}</td>
                          <td>{tr.class_name}</td>
                          <td className="mono">
                            {tr.first_frame}–{tr.last_frame}
                          </td>
                          <td className="mono">{tr.observation_count}</td>
                          <td className="mono">{(tr.avg_confidence * 100).toFixed(1)}%</td>
                          <td className="mono">{tr.trajectory?.length ?? 0}</td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => handleLockTarget(tr)}
                            >
                              <Crosshair size={13} />
                              Lock Target
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {activeReport.report_type === 'target_tracking' && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div className="grid-4">
                <div className="stat-card">
                  <div className="stat-label">Final Target State</div>
                  <div className="stat-value mono">{activeReport.final_state}</div>
                  <div className="stat-sub mono">
                    Mode: {activeReport.selection_mode} · Class: {activeReport.locked_class_name ?? '—'}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Track IDs</div>
                  <div className="stat-value mono" style={{ fontSize: '17px' }}>
                    {activeReport.initial_track_id ?? '—'} → {activeReport.final_track_id ?? '—'}
                  </div>
                  <div className="stat-sub mono">Active frames: {activeReport.active_frames}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Reacquired Events</div>
                  <div className="stat-value mono">{activeReport.reacquired_events}</div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Lost Events</div>
                  <div className="stat-value mono">{activeReport.lost_events}</div>
                </div>
              </div>

              {(activeReport.events?.length ?? 0) === 0 ? (
                <div className="empty-state">No target lock/loss/reacquisition transitions logged.</div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Frame</th>
                        <th>Time (s)</th>
                        <th>State</th>
                        <th>Track ID</th>
                        <th>Similarity</th>
                        <th>Detail</th>
                      </tr>
                    </thead>
                    <tbody>
                      {activeReport.events.map((ev, idx) => (
                        <tr key={idx}>
                          <td className="mono">{ev.frame_index}</td>
                          <td className="mono">{ev.timestamp_seconds}</td>
                          <td>
                            <span className={`pill ${targetStatusPillClass(ev.state)}`}>{ev.state}</span>
                          </td>
                          <td className="mono">
                            {ev.track_id !== null && ev.track_id !== undefined ? `#${ev.track_id}` : '—'}
                          </td>
                          <td className="mono">{ev.similarity ?? '—'}</td>
                          <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>{ev.detail}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {/* Recent jobs list */}
      <section ref={formSectionRef} className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Background Jobs History</h2>
          <span className="tag mono">{jobs.length} shown</span>
        </div>
        {jobs.length === 0 ? (
          <div className="empty-state">No video processing jobs queued in this session yet.</div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Job ID</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th>Progress</th>
                  <th>Created</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {jobs.map((job) => (
                  <tr key={job.job_id}>
                    <td className="mono" style={{ fontSize: '12px' }}>{job.job_id.slice(0, 12)}…</td>
                    <td>
                      <span className="tag mono">{job.job_type}</span>
                    </td>
                    <td>
                      <span className={`pill ${jobStatusPillClass(job.status)}`}>{job.status}</span>
                    </td>
                    <td className="mono">{job.progress_pct}% ({job.processed_frames}f)</td>
                    <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {formatTimestamp(job.created_at)}
                    </td>
                    <td>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setActiveJobId(job.job_id);
                          setActiveJob(job);
                        }}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
