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
  ArrowLeft,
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
  X,
} from 'lucide-react';
import {
  analyzeVideo,
  cancelJob,
  fetchVideoFramePreview,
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
import InteractiveRoiPicker from '../components/InteractiveRoiPicker';
import RoiInputs from '../components/RoiInputs';
import {
  formatAssociationMethod,
  formatObjectCountLabel,
  formatTimestamp,
  resolveLegendColorHex,
} from '../utils/formatters';

const FINGER_OPTIONS = [
  { id: 'thumb', label: 'Thumb', color: '#ff7a1a' },
  { id: 'index', label: 'Index', color: '#00d4ff' },
  { id: 'middle', label: 'Middle', color: '#22c55e' },
  { id: 'ring', label: 'Ring', color: '#a855f7' },
  { id: 'pinky', label: 'Pinky', color: '#ff3b5c' },
];
const FINGER_COLOR_MAP = Object.fromEntries(FINGER_OPTIONS.map((f) => [f.id, f.color]));

const COLOR_FILTER_OPTIONS = [
  { id: 'black', label: 'black', hex: '#1e293b' },
  { id: 'white', label: 'white', hex: '#f8fafc' },
  { id: 'gray', label: 'gray', hex: '#94a3b8' },
  { id: 'red', label: 'red', hex: '#ef4444' },
  { id: 'orange', label: 'orange', hex: '#f97316' },
  { id: 'yellow', label: 'yellow', hex: '#eab308' },
  { id: 'green', label: 'green', hex: '#22c55e' },
  { id: 'blue', label: 'blue', hex: '#3b82f6' },
  { id: 'purple', label: 'purple', hex: '#a855f7' },
  { id: 'pink', label: 'pink', hex: '#ec4899' },
  { id: 'brown', label: 'brown', hex: '#92400e' },
];

const EXTRA_SHADE_OPTIONS = [
  { hex: '#c0c0c0', label: 'silver' },
  { hex: '#d4af37', label: 'gold' },
  { hex: '#1b2a4a', label: 'navy' },
  { hex: '#800020', label: 'maroon' },
  { hex: '#008080', label: 'teal' },
  { hex: '#d8c7a3', label: 'beige' },
  { hex: '#00bcd4', label: 'cyan' },
  { hex: '#6b7a30', label: 'olive' },
  { hex: '#ff6f61', label: 'coral' },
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
  const [trackEnabled, setTrackEnabled] = useState(true);
  const [focusMode, setFocusMode] = useState(false);
  const mode = focusMode ? 'target_tracking' : trackEnabled ? 'video_tracking' : 'video_detection';

  const [loadingMedia, setLoadingMedia] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  // Shared video params
  const [detectorModel, setDetectorModel] = useState('yolo26n');
  const [customClassesText, setCustomClassesText] = useState('');
  const [customClassesError, setCustomClassesError] = useState('');
  const [confTouched, setConfTouched] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [imgsz, setImgsz] = useState(640);
  const [useNms, setUseNms] = useState(false);
  const [frameStride, setFrameStride] = useState(1);
  const [maxFrames, setMaxFrames] = useState('');
  const [preferredCodec, setPreferredCodec] = useState('');
  const [includeLowConf, setIncludeLowConf] = useState(true);
  const [lowConfThreshold, setLowConfThreshold] = useState(0.08);
  const [showLowConfSummary, setShowLowConfSummary] = useState(true);
  const [includeFaces, setIncludeFaces] = useState(false);
  const [includeHands, setIncludeHands] = useState(false);
  const [selectedFingers, setSelectedFingers] = useState([]);
  const [selectedHand, setSelectedHand] = useState('any');
  const [drawFingerTrail, setDrawFingerTrail] = useState(true);
  const [onlyOpenFingers, setOnlyOpenFingers] = useState(true);
  const [showFoldedLabels, setShowFoldedLabels] = useState(false);
  const [dangerHighlightEnabled, setDangerHighlightEnabled] = useState(false);
  const [dangerWatchlistText, setDangerWatchlistText] = useState('');
  const [dangerPriorityOnly, setDangerPriorityOnly] = useState(false);
  const [smoothDangerAlerts, setSmoothDangerAlerts] = useState(true);
  const [associatePersonWeapon, setAssociatePersonWeapon] = useState(false);
  const [hybridContrastMode, setHybridContrastMode] = useState(false);
  const [hybridLocalDelta, setHybridLocalDelta] = useState(20);
  const [hybridMinContrast, setHybridMinContrast] = useState(28);
  const [hybridReacqContrast, setHybridReacqContrast] = useState(38);
  const [hybridYoloeEvery, setHybridYoloeEvery] = useState(3);
  const [hybridReacqMinArea, setHybridReacqMinArea] = useState(28);
  const [hybridSeedSec, setHybridSeedSec] = useState('');
  const [hybridSeedBoxText, setHybridSeedBoxText] = useState('');
  const [objectColorEnabled, setObjectColorEnabled] = useState(false);
  const [colorFilterList, setColorFilterList] = useState([]);
  const [customHexColors, setCustomHexColors] = useState([]);
  const [customColorLabels, setCustomColorLabels] = useState({});
  const [customPickerHex, setCustomPickerHex] = useState('#008080');
  const [customPickerLabel, setCustomPickerLabel] = useState('');

  // ByteTrack params
  const [drawTrajectories, setDrawTrajectories] = useState(true);
  const [trajectoryLength, setTrajectoryLength] = useState(30);
  const [trackBuffer, setTrackBuffer] = useState(45);
  const [classFilterText, setClassFilterText] = useState('');

  // Target tracking params
  const [selectorType, setSelectorType] = useState('roi_bbox');
  const [targetTrackId, setTargetTrackId] = useState(1);
  const [targetRoi, setTargetRoi] = useState({ x1: '', y1: '', x2: '', y2: '' });
  const [selectionFrame, setSelectionFrame] = useState(0);
  const [minSelectionIou, setMinSelectionIou] = useState(0.2);
  const [colorSimilarity, setColorSimilarity] = useState(0.65);
  const [reacqMaxFrames, setReacqMaxFrames] = useState(90);
  const [showOtherTracks, setShowOtherTracks] = useState(true);

  const [framePreviewUrl, setFramePreviewUrl] = useState('');
  const [framePreviewInfo, setFramePreviewInfo] = useState({
    width: null,
    height: null,
    frameCount: null,
    frameIndex: 0,
  });
  const [framePreviewLoading, setFramePreviewLoading] = useState(false);
  const [framePreviewError, setFramePreviewError] = useState('');
  const framePreviewUrlRef = useRef('');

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

      if (selectedMediaId && !videoItems.some((item) => item.media_id === selectedMediaId)) {
        onSelectMediaId('');
      }
      if (!activeJobId) {
        const runningOrQueued = jobItems.find(
          (j) => j.status === 'running' || j.status === 'queued'
        );
        if (runningOrQueued) {
          setActiveJobId(runningOrQueued.job_id);
          setActiveJob(runningOrQueued);
        }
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

  // Load debounced preview frame for Selected-Target Tracking
  useEffect(() => {
    const clearPreview = () => {
      if (framePreviewUrlRef.current) {
        URL.revokeObjectURL(framePreviewUrlRef.current);
        framePreviewUrlRef.current = '';
      }
      setFramePreviewUrl('');
      setFramePreviewInfo({ width: null, height: null, frameCount: null, frameIndex: 0 });
      setFramePreviewError('');
      setFramePreviewLoading(false);
    };

    if (mode !== 'target_tracking' || !selectedMediaId) {
      clearPreview();
      return undefined;
    }

    const controller = new AbortController();
    const normalizedFrame = Math.max(0, Math.floor(Number(selectionFrame) || 0));
    setFramePreviewLoading(true);
    setFramePreviewError('');

    const timer = setTimeout(async () => {
      try {
        const preview = await fetchVideoFramePreview(selectedMediaId, normalizedFrame, {
          signal: controller.signal,
        });
        if (controller.signal.aborted) {
          URL.revokeObjectURL(preview.blobUrl);
          return;
        }
        if (framePreviewUrlRef.current) {
          URL.revokeObjectURL(framePreviewUrlRef.current);
        }
        framePreviewUrlRef.current = preview.blobUrl;
        setFramePreviewUrl(preview.blobUrl);
        setFramePreviewInfo({
          width: preview.width,
          height: preview.height,
          frameCount: preview.frameCount,
          frameIndex: preview.frameIndex,
        });
        setFramePreviewError('');
      } catch (err) {
        if (controller.signal.aborted || err?.name === 'CanceledError' || err?.code === 'ERR_CANCELED') {
          return;
        }
        setFramePreviewError(formatApiError(err));
      } finally {
        if (!controller.signal.aborted) {
          setFramePreviewLoading(false);
        }
      }
    }, 180);

    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [mode, selectedMediaId, selectionFrame]);

  // Revoke object URL on unmount
  useEffect(() => {
    return () => {
      if (framePreviewUrlRef.current) {
        URL.revokeObjectURL(framePreviewUrlRef.current);
        framePreviewUrlRef.current = '';
      }
    };
  }, []);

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
    setFocusMode(true);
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

  const handleClearWorkspace = () => {
    onSelectMediaId('');
    setActiveJobId('');
    setActiveJob(null);
    setActiveReport(null);
    setTargetRoi({ x1: '', y1: '', x2: '', y2: '' });
    setSelectionFrame(0);
    setAssociatePersonWeapon(false);
    setHybridContrastMode(false);
    setHybridSeedSec('');
    setHybridSeedBoxText('');
    setCustomClassesError('');
    setError('');
  };

  const applyPreset = (presetId) => {
    setError('');
    setCustomClassesError('');
    if (presetId === 'normal_items') {
      setDetectorModel('yolo26n');
      setCustomClassesText('');
      setClassFilterText('');
      setColorFilterList([]);
      setCustomHexColors([]);
      setCustomColorLabels({});
      setObjectColorEnabled(false);
      setDangerHighlightEnabled(false);
      setDangerPriorityOnly(false);
      setAssociatePersonWeapon(false);
      setHybridContrastMode(false);
      setHybridSeedSec('');
      setHybridSeedBoxText('');
      setIncludeHands(false);
      setUseNms(false);
      setConfThreshold(0.25);
      setConfTouched(false);
    } else if (presetId === 'weapon_priority') {
      setDetectorModel('yoloe26s');
      setCustomClassesText('handgun, pistol, gun, rifle, knife, weapon');
      setDangerWatchlistText('handgun, pistol, gun, rifle, knife, weapon');
      setUseNms(true);
      setConfThreshold(0.2);
      setConfTouched(true);
      setDangerHighlightEnabled(true);
      setDangerPriorityOnly(true);
      setSmoothDangerAlerts(true);
      setAssociatePersonWeapon(true);
      setClassFilterText('');
      setColorFilterList([]);
      setCustomHexColors([]);
      setCustomColorLabels({});
      setObjectColorEnabled(false);
    } else if (presetId === 'colour_filter') {
      setDetectorModel('yolo26n');
      setCustomClassesText('');
      setClassFilterText('');
      setObjectColorEnabled(true);
      setColorFilterList([]);
      setCustomHexColors([]);
      setCustomColorLabels({});
      setDangerPriorityOnly(false);
    } else if (presetId === 'fingers_open_folded') {
      setDetectorModel('yolo26n');
      setCustomClassesText('');
      setClassFilterText('');
      setIncludeHands(true);
      setSelectedFingers(FINGER_OPTIONS.map((f) => f.id));
      setDrawFingerTrail(true);
      setOnlyOpenFingers(true);
      setShowFoldedLabels(true);
      setFrameStride(1);
    }
  };

  const toggleExtraShade = (hexCode, label) => {
    const normHex = hexCode.toLowerCase();
    setCustomHexColors((prev) => {
      if (prev.includes(normHex)) {
        setCustomColorLabels((lbls) => {
          const copy = { ...lbls };
          delete copy[normHex];
          return copy;
        });
        return prev.filter((item) => item !== normHex);
      }
      if (prev.length >= 10) return prev;
      setCustomColorLabels((lbls) => ({ ...lbls, [normHex]: label }));
      return [...prev, normHex];
    });
  };

  const handleAddCustomHex = () => {
    const normHex = (customPickerHex || '').trim().toLowerCase();
    if (!/^#[0-9a-f]{6}$/.test(normHex)) return;
    const cleanLabel = customPickerLabel.trim().slice(0, 24);
    setCustomHexColors((prev) => {
      if (prev.includes(normHex)) return prev;
      if (prev.length >= 10) return prev;
      return [...prev, normHex];
    });
    if (cleanLabel) {
      setCustomColorLabels((prev) => ({ ...prev, [normHex]: cleanLabel }));
    }
    setCustomPickerLabel('');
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
      setTargetRoi({ x1: '', y1: '', x2: '', y2: '' });
      setSelectionFrame(0);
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
      setCustomClassesError(
        'Enter at least one class word (comma-separated) for YOLOE-26s Custom Prompts.'
      );
      return;
    }
    setCustomClassesError('');
    if (
      (mode === 'video_detection' || mode === 'video_tracking') &&
      !hybridContrastMode &&
      includeLowConf &&
      Number(lowConfThreshold) >= Number(confThreshold)
    ) {
      setError('Low-Conf Floor must be strictly lower than Confidence.');
      return;
    }

    let parsedSeedBox = null;
    if (hybridContrastMode && (mode === 'video_detection' || mode === 'video_tracking')) {
      const boxTrimmed = hybridSeedBoxText.trim();
      const secTrimmed = String(hybridSeedSec).trim();
      if (secTrimmed !== '' && boxTrimmed === '') {
        setError('Enter Start Seed Box (x1,y1,x2,y2) when Seed Sec is specified.');
        return;
      }
      if (boxTrimmed !== '') {
        const parts = boxTrimmed.split(',').map((s) => Number(s.trim()));
        if (
          parts.length !== 4 ||
          parts.some((n) => !Number.isFinite(n)) ||
          parts[2] <= parts[0] ||
          parts[3] <= parts[1]
        ) {
          setError('Start Seed Box must be 4 numbers x1,y1,x2,y2 with x2 > x1 and y2 > y1.');
          return;
        }
        parsedSeedBox = parts;
      }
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

      const parsedWatchlist = dangerWatchlistText
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .filter(Boolean);

      let queuedJob;
      if (mode === 'video_detection') {
        const videoPayload = {
          ...basePayload,
          include_low_conf: hybridContrastMode ? false : includeLowConf,
          include_faces: hybridContrastMode ? false : includeFaces,
          include_hands: hybridContrastMode ? false : includeHands,
          danger_highlight_enabled: hybridContrastMode ? false : dangerHighlightEnabled,
          danger_priority_only:
            !hybridContrastMode && dangerHighlightEnabled ? dangerPriorityOnly : false,
          smooth_danger_alerts:
            !hybridContrastMode && dangerHighlightEnabled ? smoothDangerAlerts : false,
          associate_person_weapon: hybridContrastMode ? false : associatePersonWeapon,
          object_color_enabled:
            !hybridContrastMode &&
            (objectColorEnabled || colorFilterList.length > 0 || customHexColors.length > 0),
          hybrid_contrast_mode: hybridContrastMode,
        };
        if (hybridContrastMode) {
          videoPayload.hybrid_local_delta = Number(hybridLocalDelta);
          videoPayload.hybrid_min_contrast = Number(hybridMinContrast);
          videoPayload.hybrid_reacq_contrast = Number(hybridReacqContrast);
          videoPayload.hybrid_yoloe_every = Number(hybridYoloeEvery);
          videoPayload.hybrid_reacq_min_area = Number(hybridReacqMinArea);
          if (parsedSeedBox !== null) {
            videoPayload.seed_bbox = parsedSeedBox;
            videoPayload.seed_sec =
              String(hybridSeedSec).trim() !== '' ? Number(hybridSeedSec) : 0;
          }
        }
        if (!hybridContrastMode && colorFilterList.length > 0) {
          videoPayload.color_filter = colorFilterList;
        }
        if (!hybridContrastMode && customHexColors.length > 0) {
          videoPayload.custom_hex_colors = customHexColors;
          if (Object.keys(customColorLabels).length > 0) {
            videoPayload.custom_color_labels = customColorLabels;
          }
        }
        if (!hybridContrastMode && dangerHighlightEnabled && parsedWatchlist.length > 0) {
          videoPayload.danger_watchlist = parsedWatchlist;
        }
        if (!hybridContrastMode && includeHands && selectedFingers.length > 0) {
          videoPayload.selected_fingers = selectedFingers;
          videoPayload.selected_hand = selectedHand;
          videoPayload.draw_finger_trail = drawFingerTrail;
          videoPayload.only_open_fingers = onlyOpenFingers;
          videoPayload.show_folded_labels = showFoldedLabels;
        }
        if (!hybridContrastMode && includeLowConf) {
          videoPayload.low_conf_threshold = Number(lowConfThreshold);
        }
        queuedJob = await analyzeVideo(videoPayload);
      } else if (mode === 'video_tracking') {
        const classFilter = classFilterText
          .split(',')
          .map((s) => s.trim())
          .filter(Boolean);
        const trackPayload = {
          ...basePayload,
          include_low_conf: hybridContrastMode ? false : includeLowConf,
          include_faces: hybridContrastMode ? false : includeFaces,
          include_hands: hybridContrastMode ? false : includeHands,
          danger_highlight_enabled: hybridContrastMode ? false : dangerHighlightEnabled,
          danger_priority_only:
            !hybridContrastMode && dangerHighlightEnabled ? dangerPriorityOnly : false,
          smooth_danger_alerts:
            !hybridContrastMode && dangerHighlightEnabled ? smoothDangerAlerts : false,
          associate_person_weapon: hybridContrastMode ? false : associatePersonWeapon,
          object_color_enabled:
            !hybridContrastMode &&
            (objectColorEnabled || colorFilterList.length > 0 || customHexColors.length > 0),
          hybrid_contrast_mode: hybridContrastMode,
          draw_trajectories: drawTrajectories,
          trajectory_length: Number(trajectoryLength),
          track_buffer: Number(trackBuffer),
          class_filter: hybridContrastMode ? null : classFilter.length > 0 ? classFilter : null,
        };
        if (hybridContrastMode) {
          trackPayload.hybrid_local_delta = Number(hybridLocalDelta);
          trackPayload.hybrid_min_contrast = Number(hybridMinContrast);
          trackPayload.hybrid_reacq_contrast = Number(hybridReacqContrast);
          trackPayload.hybrid_yoloe_every = Number(hybridYoloeEvery);
          trackPayload.hybrid_reacq_min_area = Number(hybridReacqMinArea);
          if (parsedSeedBox !== null) {
            trackPayload.seed_bbox = parsedSeedBox;
            trackPayload.seed_sec =
              String(hybridSeedSec).trim() !== '' ? Number(hybridSeedSec) : 0;
          }
        }
        if (!hybridContrastMode && colorFilterList.length > 0) {
          trackPayload.color_filter = colorFilterList;
        }
        if (!hybridContrastMode && customHexColors.length > 0) {
          trackPayload.custom_hex_colors = customHexColors;
          if (Object.keys(customColorLabels).length > 0) {
            trackPayload.custom_color_labels = customColorLabels;
          }
        }
        if (!hybridContrastMode && dangerHighlightEnabled && parsedWatchlist.length > 0) {
          trackPayload.danger_watchlist = parsedWatchlist;
        }
        if (!hybridContrastMode && includeHands && selectedFingers.length > 0) {
          trackPayload.selected_fingers = selectedFingers;
          trackPayload.selected_hand = selectedHand;
          trackPayload.draw_finger_trail = drawFingerTrail;
          trackPayload.only_open_fingers = onlyOpenFingers;
          trackPayload.show_folded_labels = showFoldedLabels;
        }
        if (!hybridContrastMode && includeLowConf) {
          trackPayload.low_conf_threshold = Number(lowConfThreshold);
        }
        queuedJob = await trackVideo(trackPayload);
      } else {
        const selFrameInt = Math.max(0, Math.floor(Number(selectionFrame) || 0));
        if (
          framePreviewInfo.frameCount != null &&
          selFrameInt >= framePreviewInfo.frameCount
        ) {
          setError(
            `Selection Frame (${selFrameInt}) must be < video frame count (${framePreviewInfo.frameCount}).`
          );
          setSubmitting(false);
          return;
        }
        const targetPayload = {
          ...basePayload,
          selection_frame: selFrameInt,
          draw_trajectory: drawTrajectories,
          track_buffer: Number(trackBuffer),
          min_selection_iou: Number(minSelectionIou),
          color_similarity_threshold: Number(colorSimilarity),
          reacquisition_max_frames: Number(reacqMaxFrames),
          show_other_tracks: showOtherTracks,
        };
        if (selectorType === 'track_id') {
          targetPayload.track_id = Number(targetTrackId);
        } else {
          if (
            targetRoi.x1 === '' ||
            targetRoi.y1 === '' ||
            targetRoi.x2 === '' ||
            targetRoi.y2 === ''
          ) {
            setError('Drag an ROI box on the preview frame (or fill x1, y1, x2, y2) before starting.');
            setSubmitting(false);
            return;
          }
          const rx1 = Number(targetRoi.x1);
          const ry1 = Number(targetRoi.y1);
          const rx2 = Number(targetRoi.x2);
          const ry2 = Number(targetRoi.y2);
          if (!Number.isFinite(rx1) || !Number.isFinite(ry1) || !Number.isFinite(rx2) || !Number.isFinite(ry2) || rx2 <= rx1 || ry2 <= ry1) {
            setError('ROI Box must satisfy x2 > x1 and y2 > y1.');
            setSubmitting(false);
            return;
          }
          const maxW = framePreviewInfo.width ?? selectedMedia?.metadata?.width;
          const maxH = framePreviewInfo.height ?? selectedMedia?.metadata?.height;
          const cx1 = maxW ? Math.max(0, Math.min(maxW, rx1)) : Math.max(0, rx1);
          const cy1 = maxH ? Math.max(0, Math.min(maxH, ry1)) : Math.max(0, ry1);
          const cx2 = maxW ? Math.max(0, Math.min(maxW, rx2)) : Math.max(0, rx2);
          const cy2 = maxH ? Math.max(0, Math.min(maxH, ry2)) : Math.max(0, ry2);
          if (cx2 <= cx1 || cy2 <= cy1) {
            setError('ROI Box lies outside the video frame bounds.');
            setSubmitting(false);
            return;
          }
          targetPayload.roi_bbox = { x1: cx1, y1: cy1, x2: cx2, y2: cy2 };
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
        <div className="panel-header" style={{ justifyContent: 'space-between', alignItems: 'center', gap: '12px', flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            {focusMode ? <Crosshair size={16} /> : trackEnabled ? <GitBranch size={16} /> : <Film size={16} />}
            <h2 className="panel-title" style={{ margin: 0 }}>
              {focusMode ? 'Focus 1 Object (ROI · Beta)' : 'Analyze Video'}
            </h2>
          </div>

          {focusMode ? (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setError('');
                setFocusMode(false);
              }}
            >
              <ArrowLeft size={13} />
              Back to Analyze Video
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-sm"
              style={{
                color: 'var(--text-secondary)',
                borderColor: 'var(--border-subtle)',
                background: 'transparent',
              }}
              onClick={() => {
                setError('');
                setFocusMode(true);
                setFrameStride((prev) => Math.min(10, Math.max(1, prev)));
              }}
            >
              <Crosshair size={13} />
              Focus 1 Object (ROI · Beta)
            </button>
          )}
        </div>

        {focusMode && (
          <p style={{ margin: '0 0 12px', fontSize: '12px', color: 'var(--text-muted)' }}>
            Best for one steady, unoccluded person or car. Does not include colour filter, finger tracking, or Danger Watchlist.
          </p>
        )}

        {!focusMode && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', marginBottom: '14px' }}>
            {/* 1. Model & What to Find */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
              <div className="field-label" style={{ color: 'var(--text-primary)', fontSize: '12px', letterSpacing: '0.03em', textTransform: 'uppercase' }}>
                1. Model &amp; What to Find
              </div>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '8px',
                  padding: '8px 12px',
                  borderRadius: '6px',
                  background: 'var(--bg-inset)',
                  border: '1px solid var(--border-subtle)',
                }}
              >
                <span className="field-label" style={{ marginBottom: 0, marginRight: '4px' }}>
                  Quick Presets:
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => applyPreset('normal_items')}
                >
                  Normal Items
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => applyPreset('weapon_priority')}
                >
                  Weapon Priority
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => applyPreset('colour_filter')}
                >
                  Colour Filter
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => applyPreset('fingers_open_folded')}
                >
                  Fingers (Open/Folded)
                </button>
              </div>

              <DetectorSelector
                detectorModel={detectorModel}
                onChangeModel={(nextModel) => {
                  setDetectorModel(nextModel);
                  setCustomClassesError('');
                  if (!confTouched) {
                    setConfThreshold(nextModel === 'yoloe26s' ? 0.3 : 0.25);
                  }
                }}
                customClassesText={customClassesText}
                onChangeCustomClasses={(val) => {
                  setCustomClassesText(val);
                  if (parseCustomClassesInput(val).length > 0) {
                    setCustomClassesError('');
                  }
                }}
                customClassesPlaceholder="e.g., person, knife, handgun, gold coin"
                customClassesError={customClassesError}
                isVideo
              />

              <div className="controls-grid">
                <label className="field" style={{ gridColumn: 'span 2' }}>
                  <span className="field-label">Target Uploaded Video</span>
                  <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                    <select
                      className="select"
                      value={selectedMediaId || ''}
                      onChange={(e) => {
                        setTargetRoi({ x1: '', y1: '', x2: '', y2: '' });
                        setSelectionFrame(0);
                        onSelectMediaId(e.target.value);
                      }}
                      disabled={loadingMedia || videos.length === 0}
                      style={{ flex: 1 }}
                    >
                      {videos.length === 0 ? (
                        <option value="">No uploaded videos yet</option>
                      ) : (
                        <>
                          <option value="">Select an uploaded video...</option>
                          {videos.map((vid) => (
                            <option key={vid.media_id} value={vid.media_id}>
                              {vid.original_filename} · {vid.media_id.slice(0, 8)}
                              {vid.metadata?.duration_seconds ? ` (${vid.metadata.duration_seconds}s)` : ''}
                            </option>
                          ))}
                        </>
                      )}
                    </select>
                    {(selectedMediaId || activeJob || activeReport) && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={submitting}
                        onClick={handleClearWorkspace}
                      >
                        <X size={13} />
                        Clear
                      </button>
                    )}
                  </div>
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
              </div>
            </div>

            {/* 2. Accuracy & Speed */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                paddingTop: '12px',
                borderTop: '1px solid var(--border-subtle)',
              }}
            >
              <div className="field-label" style={{ color: 'var(--text-primary)', fontSize: '12px', letterSpacing: '0.03em', textTransform: 'uppercase' }}>
                2. Accuracy &amp; Speed
              </div>
              <div className="controls-grid" style={{ alignItems: 'center' }}>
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
                    <span>Frame Stride (1–{trackEnabled ? 10 : 30})</span>
                    <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      {trackEnabled ? 'max 10 (tracking)' : 'max 30 (detection)'}
                    </span>
                  </span>
                  <input
                    className="input mono"
                    type="number"
                    min={1}
                    max={trackEnabled ? 10 : 30}
                    value={frameStride}
                    onChange={(e) => setFrameStride(Number(e.target.value))}
                  />
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    {trackEnabled
                      ? 'Capped at 10 with ByteTrack ON to preserve motion association.'
                      : 'Allows up to 30 when ByteTrack tracking is OFF.'}
                  </span>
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

                <label className="checkbox-row" style={{ gridColumn: 'span 2' }}>
                  <input
                    type="checkbox"
                    checked={includeLowConf}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setIncludeLowConf(next);
                      if (next && confThreshold <= lowConfThreshold) {
                        setConfThreshold(Number(Math.min(0.95, lowConfThreshold + 0.05).toFixed(2)));
                      }
                    }}
                  />
                  <span>Detect blurred / distant background objects (dashed ?)</span>
                </label>

                <label className="field">
                  <span className="field-label">
                    <span>Low-Conf Floor</span>
                    <span className="mono">{lowConfThreshold.toFixed(2)}</span>
                  </span>
                  <input
                    type="range"
                    min={0.05}
                    max={0.4}
                    step={0.01}
                    disabled={!includeLowConf}
                    value={lowConfThreshold}
                    onChange={(e) => setLowConfThreshold(Number(e.target.value))}
                  />
                </label>
              </div>
            </div>

            {/* 3. Tracking */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                paddingTop: '12px',
                borderTop: '1px solid var(--border-subtle)',
              }}
            >
              <div className="field-label" style={{ color: 'var(--text-primary)', fontSize: '12px', letterSpacing: '0.03em', textTransform: 'uppercase' }}>
                3. Tracking
              </div>
              <div className="controls-grid">
                <label className="checkbox-row" style={{ gridColumn: '1 / -1' }}>
                  <input
                    type="checkbox"
                    checked={trackEnabled}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setTrackEnabled(checked);
                      if (checked) {
                        setFrameStride((prev) => Math.min(10, Math.max(1, prev)));
                      } else {
                        setFrameStride((prev) => Math.min(30, Math.max(1, prev)));
                      }
                    }}
                  />
                  <span style={{ fontWeight: 600 }}>Track IDs &amp; trails (ByteTrack)</span>
                </label>

                {trackEnabled && (
                  <>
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

                    <label className="field">
                      <span className="field-label">Track Buffer (5–300 frames)</span>
                      <input
                        className="input mono"
                        type="number"
                        min={5}
                        max={300}
                        value={trackBuffer}
                        onChange={(e) => setTrackBuffer(Number(e.target.value))}
                      />
                      <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                        Analyzed steps to keep lost tracks alive; higher tolerates occlusions, increases ID-switch risk.
                      </span>
                    </label>

                    <label className="field">
                      <span className="field-label">Class Filter (optional CSV)</span>
                      <input
                        className="input"
                        type="text"
                        placeholder="e.g. person, car"
                        value={classFilterText}
                        onChange={(e) => setClassFilterText(e.target.value)}
                      />
                    </label>
                  </>
                )}
              </div>
            </div>

            {/* 4. Special Modes */}
            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '10px',
                paddingTop: '12px',
                borderTop: '1px solid var(--border-subtle)',
              }}
            >
              <div className="field-label" style={{ color: 'var(--text-primary)', fontSize: '12px', letterSpacing: '0.03em', textTransform: 'uppercase' }}>
                4. Special Modes
              </div>
              <div className="controls-grid" style={{ alignItems: 'center' }}>
                <div style={{ gridColumn: '1 / -1', display: 'flex', flexDirection: 'column', gap: '8px', padding: '10px 12px', borderRadius: '6px', background: 'var(--bg-inset)', border: hybridContrastMode ? '1px solid #22d3ee' : '1px solid var(--border-subtle)' }}>
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={hybridContrastMode}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        setHybridContrastMode(checked);
                        if (checked) {
                          setDetectorModel('yoloe26s');
                          setCustomClassesError('');
                          if (!customClassesText.trim()) {
                            setCustomClassesText('wheel');
                          }
                          if (!confTouched) {
                            setConfThreshold(0.1);
                          }
                          if (frameStride === 1) {
                            setFrameStride(3);
                          }
                          setIncludeFaces(false);
                          setIncludeHands(false);
                          setObjectColorEnabled(false);
                          setColorFilterList([]);
                          setCustomHexColors([]);
                          setCustomColorLabels({});
                          setDangerHighlightEnabled(false);
                          setDangerPriorityOnly(false);
                          setAssociatePersonWeapon(false);
                        }
                      }}
                    />
                    <span style={{ fontWeight: 600 }}>Hybrid Dark-Object Tracking (Beta)</span>
                  </label>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)', paddingLeft: '24px' }}>
                    Runs bidirectional YOLOE-26s + OpenCV local-contrast fallback for thin/edge-on rolling objects on light backgrounds.
                  </span>

                  {hybridContrastMode && (
                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(auto-fit, minmax(135px, 1fr))',
                        gap: '8px',
                        marginTop: '4px',
                        paddingLeft: '24px',
                      }}
                    >
                      <label className="field">
                        <span className="field-label">Local Delta</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={100}
                          value={hybridLocalDelta}
                          onChange={(e) => setHybridLocalDelta(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">Min Contrast</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={150}
                          value={hybridMinContrast}
                          onChange={(e) => setHybridMinContrast(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">Re-acq Contrast</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={150}
                          value={hybridReacqContrast}
                          onChange={(e) => setHybridReacqContrast(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">YOLOE Every N Steps</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={30}
                          value={hybridYoloeEvery}
                          onChange={(e) => setHybridYoloeEvery(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">Re-acq Min Area</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={10000}
                          value={hybridReacqMinArea}
                          onChange={(e) => setHybridReacqMinArea(Number(e.target.value))}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">Start Seed Sec (optional)</span>
                        <input
                          className="input mono"
                          type="number"
                          min={0}
                          step={0.05}
                          placeholder="Auto anchor"
                          value={hybridSeedSec}
                          onChange={(e) => setHybridSeedSec(e.target.value)}
                        />
                      </label>
                      <label className="field" style={{ gridColumn: 'span 2' }}>
                        <span className="field-label">Start Seed Box (optional x1,y1,x2,y2)</span>
                        <input
                          className="input mono"
                          type="text"
                          placeholder="Auto anchor or e.g. 120,40,185,115"
                          value={hybridSeedBoxText}
                          onChange={(e) => setHybridSeedBoxText(e.target.value)}
                        />
                      </label>
                    </div>
                  )}
                </div>

                <label className="checkbox-row" style={{ gridColumn: dangerHighlightEnabled ? 'span 1' : '1 / -1', opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <input
                    type="checkbox"
                    disabled={hybridContrastMode}
                    checked={dangerHighlightEnabled}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setDangerHighlightEnabled(checked);
                      if (!checked) setDangerPriorityOnly(false);
                    }}
                  />
                  <span>Mark watchlist items as Potential Danger (red)</span>
                </label>

                <label className="checkbox-row" style={{ gridColumn: '1 / -1', opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <input
                    type="checkbox"
                    disabled={hybridContrastMode}
                    checked={dangerPriorityOnly}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setDangerPriorityOnly(checked);
                      if (checked && !dangerHighlightEnabled) {
                        setDangerHighlightEnabled(true);
                      }
                    }}
                  />
                  <span>When weapon shows, mark ONLY weapons first</span>
                </label>

                {dangerHighlightEnabled && (
                  <>
                    <label className="checkbox-row" style={{ gridColumn: '1 / -1' }}>
                      <input
                        type="checkbox"
                        checked={smoothDangerAlerts}
                        onChange={(e) => setSmoothDangerAlerts(e.target.checked)}
                      />
                      <span>Smooth danger alerts (reduce flicker &amp; overlap)</span>
                    </label>

                    <label className="field" style={{ gridColumn: 'span 2' }}>
                      <span className="field-label">Danger words (comma-separated)</span>
                      <input
                        className="input"
                        type="text"
                        placeholder="knife, scissors, baseball bat, handgun, pistol, rifle"
                        value={dangerWatchlistText}
                        onChange={(e) => setDangerWatchlistText(e.target.value)}
                      />
                      <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                        Leave blank to check defaults only: knife, scissors, baseball bat.
                      </span>
                    </label>
                  </>
                )}

                <div style={{ gridColumn: '1 / -1', display: 'flex', flexDirection: 'column', gap: '4px', opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      disabled={hybridContrastMode}
                      checked={associatePersonWeapon}
                      onChange={(e) => setAssociatePersonWeapon(e.target.checked)}
                    />
                    <span>Link weapons to person (possible holder)</span>
                  </label>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)', paddingLeft: '24px' }}>
                    Uses hand proximity (when MediaPipe hands enabled) or spatial overlap. Runs a sequential YOLO26n person pass if custom prompts exclude person (MAX_ACTIVE_MODELS=1).
                  </span>
                </div>

                <label className="checkbox-row" style={{ gridColumn: '1 / -1', opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <input
                    type="checkbox"
                    disabled={hybridContrastMode}
                    checked={objectColorEnabled}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setObjectColorEnabled(checked);
                      if (!checked) {
                        setColorFilterList([]);
                        setCustomHexColors([]);
                        setCustomColorLabels({});
                      }
                    }}
                  />
                  <span>Detect item colour</span>
                </label>

                {objectColorEnabled && (
                  <div className="field" style={{ gridColumn: '1 / -1' }}>
                    <span className="field-label">
                      Only keep these colours (optional — empty = show all)
                    </span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '4px' }}>
                      {COLOR_FILTER_OPTIONS.map((c) => {
                        const active = colorFilterList.includes(c.id);
                        return (
                          <button
                            key={c.id}
                            type="button"
                            onClick={() => {
                              setColorFilterList((prev) =>
                                prev.includes(c.id)
                                  ? prev.filter((item) => item !== c.id)
                                  : [...prev, c.id]
                              );
                            }}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '6px',
                              padding: '4px 10px',
                              borderRadius: '999px',
                              border: active ? '1px solid #38bdf8' : '1px solid var(--border)',
                              background: active ? 'rgba(56, 189, 248, 0.16)' : 'rgba(15, 23, 42, 0.6)',
                              color: active ? '#f8fafc' : 'var(--text-secondary)',
                              fontSize: '12px',
                              cursor: 'pointer',
                            }}
                          >
                            <span
                              style={{
                                width: '10px',
                                height: '10px',
                                borderRadius: '50%',
                                backgroundColor: c.hex,
                                border: '1px solid rgba(255,255,255,0.35)',
                                display: 'inline-block',
                              }}
                            />
                            <span>{c.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '8px', alignItems: 'center' }}>
                      <span style={{ fontSize: '11px', color: 'var(--text-muted)', marginRight: '4px' }}>
                        Extra shades:
                      </span>
                      {EXTRA_SHADE_OPTIONS.map((s) => {
                        const active = customHexColors.includes(s.hex);
                        return (
                          <button
                            key={s.hex}
                            type="button"
                            onClick={() => toggleExtraShade(s.hex, s.label)}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '6px',
                              padding: '4px 10px',
                              borderRadius: '999px',
                              border: active ? '1px solid #38bdf8' : '1px solid var(--border)',
                              background: active ? 'rgba(56, 189, 248, 0.16)' : 'rgba(15, 23, 42, 0.6)',
                              color: active ? '#f8fafc' : 'var(--text-secondary)',
                              fontSize: '12px',
                              cursor: 'pointer',
                            }}
                          >
                            <span
                              style={{
                                width: '10px',
                                height: '10px',
                                borderRadius: '50%',
                                backgroundColor: s.hex,
                                border: '1px solid rgba(255,255,255,0.35)',
                                display: 'inline-block',
                              }}
                            />
                            <span>{s.label}</span>
                          </button>
                        );
                      })}
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        gap: '8px',
                        marginTop: '8px',
                        alignItems: 'center',
                      }}
                    >
                      <span style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                        Custom Colour:
                      </span>
                      <input
                        type="color"
                        value={customPickerHex}
                        onChange={(e) => setCustomPickerHex(e.target.value)}
                        aria-label="Pick custom colour"
                        style={{
                          width: '34px',
                          height: '28px',
                          padding: '2px',
                          borderRadius: '4px',
                          border: '1px solid var(--border)',
                          background: 'var(--bg-inset)',
                          cursor: 'pointer',
                        }}
                      />
                      <input
                        className="input"
                        type="text"
                        placeholder="e.g., sky blue"
                        maxLength={24}
                        value={customPickerLabel}
                        onChange={(e) => setCustomPickerLabel(e.target.value)}
                        style={{ width: '160px', padding: '5px 8px', fontSize: '12px' }}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={customHexColors.length >= 10}
                        onClick={handleAddCustomHex}
                      >
                        Add colour
                      </button>
                      {(colorFilterList.length > 0 || customHexColors.length > 0) && (
                        <button
                          type="button"
                          className="btn btn-secondary"
                          style={{ padding: '4px 10px', fontSize: '12px' }}
                          onClick={() => {
                            setColorFilterList([]);
                            setCustomHexColors([]);
                            setCustomColorLabels({});
                          }}
                        >
                          Clear colours
                        </button>
                      )}
                    </div>

                    {customHexColors.length > 0 && (
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginTop: '8px' }}>
                        {customHexColors.map((hx) => {
                          const friendly = customColorLabels[hx];
                          return (
                            <button
                              key={hx}
                              type="button"
                              onClick={() => {
                                setCustomHexColors((prev) => prev.filter((item) => item !== hx));
                                setCustomColorLabels((lbls) => {
                                  const copy = { ...lbls };
                                  delete copy[hx];
                                  return copy;
                                });
                              }}
                              title="Remove custom colour"
                              style={{
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '6px',
                                padding: '4px 10px',
                                borderRadius: '999px',
                                border: '1px solid #38bdf8',
                                background: 'rgba(56, 189, 248, 0.16)',
                                color: '#f8fafc',
                                fontSize: '12px',
                                cursor: 'pointer',
                              }}
                            >
                              <span
                                style={{
                                  width: '10px',
                                  height: '10px',
                                  borderRadius: '50%',
                                  backgroundColor: hx,
                                  border: '1px solid rgba(255,255,255,0.35)',
                                }}
                              />
                              <span>{friendly ? `${friendly} (${hx})` : hx}</span>
                              <X size={11} />
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}

                <label className="checkbox-row" style={{ opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <input
                    type="checkbox"
                    disabled={hybridContrastMode}
                    checked={includeFaces}
                    onChange={(e) => setIncludeFaces(e.target.checked)}
                  />
                  <span>Detect faces (MediaPipe)</span>
                </label>

                <label className="checkbox-row" style={{ opacity: hybridContrastMode ? 0.5 : 1 }}>
                  <input
                    type="checkbox"
                    disabled={hybridContrastMode}
                    checked={includeHands}
                    onChange={(e) => setIncludeHands(e.target.checked)}
                  />
                  <span>Detect hands &amp; landmarks (MediaPipe)</span>
                </label>

                {includeHands && (
                  <div
                    style={{
                      gridColumn: '1 / -1',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '10px',
                      padding: '10px 12px',
                      borderRadius: '6px',
                      background: 'var(--bg-inset)',
                      border: '1px solid var(--border-subtle)',
                    }}
                  >
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <span className="field-label" style={{ marginBottom: 0 }}>
                        Pick Fingers to Highlight (empty = whole hand)
                      </span>
                      <div style={{ display: 'flex', gap: '6px' }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() => {
                            setSelectedFingers(FINGER_OPTIONS.map((f) => f.id));
                            setDrawFingerTrail(true);
                          }}
                        >
                          All 5
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={selectedFingers.length === 0}
                          onClick={() => setSelectedFingers([])}
                        >
                          Clear
                        </button>
                      </div>
                    </div>

                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                      {FINGER_OPTIONS.map((finger) => {
                        const active = selectedFingers.includes(finger.id);
                        return (
                          <button
                            key={finger.id}
                            type="button"
                            aria-pressed={active}
                            className={`btn btn-sm ${active ? 'btn-primary' : ''}`}
                            style={
                              active
                                ? {
                                    background: 'rgba(34, 211, 238, 0.14)',
                                    borderColor: finger.color,
                                    color: '#e6edf5',
                                  }
                                : undefined
                            }
                            onClick={() => {
                              setSelectedFingers((prev) => {
                                const exists = prev.includes(finger.id);
                                const nextSet = new Set(prev);
                                if (exists) nextSet.delete(finger.id);
                                else nextSet.add(finger.id);
                                const ordered = FINGER_OPTIONS.map((f) => f.id).filter((id) =>
                                  nextSet.has(id)
                                );
                                if (prev.length === 0 && ordered.length > 0) {
                                  setDrawFingerTrail(true);
                                }
                                return ordered;
                              });
                            }}
                          >
                            <span
                              className="swatch"
                              style={{
                                width: '9px',
                                height: '9px',
                                borderRadius: '999px',
                                background: finger.color,
                              }}
                            />
                            {finger.label}
                          </button>
                        );
                      })}
                    </div>

                    <div
                      style={{
                        display: 'grid',
                        gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
                        gap: '10px',
                        alignItems: 'center',
                      }}
                    >
                      <label className="field">
                        <span className="field-label">Which Hand</span>
                        <select
                          className="select"
                          disabled={selectedFingers.length === 0}
                          value={selectedHand}
                          onChange={(e) => setSelectedHand(e.target.value)}
                        >
                          <option value="any">Any (best hand)</option>
                          <option value="left">Left</option>
                          <option value="right">Right</option>
                        </select>
                        <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          Mirrored videos can swap Left/Right.
                        </span>
                      </label>

                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          disabled={selectedFingers.length === 0}
                          checked={drawFingerTrail}
                          onChange={(e) => setDrawFingerTrail(e.target.checked)}
                        />
                        <span>Draw Finger Trail</span>
                      </label>

                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          disabled={selectedFingers.length === 0}
                          checked={onlyOpenFingers}
                          onChange={(e) => setOnlyOpenFingers(e.target.checked)}
                        />
                        <span>Only track when open (skip folded)</span>
                      </label>

                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          disabled={selectedFingers.length === 0}
                          checked={showFoldedLabels}
                          onChange={(e) => setShowFoldedLabels(e.target.checked)}
                        />
                        <span>Show OPEN / FOLDED labels</span>
                      </label>
                    </div>
                  </div>
                )}

                {(includeFaces || includeHands) && (
                  <div
                    style={{
                      gridColumn: '1 / -1',
                      fontSize: '12px',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    Runs sequentially in extra CPU passes (MAX_ACTIVE_MODELS=1) &mdash; overlays faces and 21-point hand skeletons without altering ByteTrack IDs.
                  </div>
                )}
              </div>
            </div>
          </div>
        )}

        {focusMode && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '12px' }}>
            <DetectorSelector
              detectorModel={detectorModel}
              onChangeModel={(nextModel) => {
                setDetectorModel(nextModel);
                setCustomClassesError('');
                if (!confTouched) {
                  setConfThreshold(nextModel === 'yoloe26s' ? 0.3 : 0.25);
                }
              }}
              customClassesText={customClassesText}
              onChangeCustomClasses={(val) => {
                setCustomClassesText(val);
                if (parseCustomClassesInput(val).length > 0) {
                  setCustomClassesError('');
                }
              }}
              customClassesPlaceholder="e.g., person, knife, handgun, gold coin"
              customClassesError={customClassesError}
              isVideo
            />

            <div className="controls-grid">
              <label className="field" style={{ gridColumn: 'span 2' }}>
                <span className="field-label">Target Uploaded Video</span>
                <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
                  <select
                    className="select"
                    value={selectedMediaId || ''}
                    onChange={(e) => {
                      setTargetRoi({ x1: '', y1: '', x2: '', y2: '' });
                      setSelectionFrame(0);
                      onSelectMediaId(e.target.value);
                    }}
                    disabled={loadingMedia || videos.length === 0}
                    style={{ flex: 1 }}
                  >
                    {videos.length === 0 ? (
                      <option value="">No uploaded videos yet</option>
                    ) : (
                      <>
                        <option value="">Select an uploaded video...</option>
                        {videos.map((vid) => (
                          <option key={vid.media_id} value={vid.media_id}>
                            {vid.original_filename} · {vid.media_id.slice(0, 8)}
                            {vid.metadata?.duration_seconds ? ` (${vid.metadata.duration_seconds}s)` : ''}
                          </option>
                        ))}
                      </>
                    )}
                  </select>
                  {(selectedMediaId || activeJob || activeReport) && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={submitting}
                      onClick={handleClearWorkspace}
                    >
                      <X size={13} />
                      Clear
                    </button>
                  )}
                </div>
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
                  <span>Frame Stride (1–10)</span>
                  <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                    max 10 (tracking)
                  </span>
                </span>
                <input
                  className="input mono"
                  type="number"
                  min={1}
                  max={10}
                  value={frameStride}
                  onChange={(e) => setFrameStride(Number(e.target.value))}
                />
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
                <span className="field-label">
                  <span>Selection Frame</span>
                  {framePreviewInfo.frameCount != null && (
                    <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      0–{framePreviewInfo.frameCount - 1}
                    </span>
                  )}
                </span>
                <input
                  className="input mono"
                  type="number"
                  min={0}
                  max={framePreviewInfo.frameCount != null ? Math.max(0, framePreviewInfo.frameCount - 1) : undefined}
                  value={selectionFrame}
                  onChange={(e) => setSelectionFrame(Math.max(0, Number(e.target.value) || 0))}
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
              <>
                <InteractiveRoiPicker
                  previewUrl={framePreviewUrl}
                  loading={framePreviewLoading}
                  frameError={framePreviewError}
                  frameInfo={framePreviewInfo}
                  roi={targetRoi}
                  onChangeRoi={setTargetRoi}
                  onResetRoi={() => setTargetRoi({ x1: '', y1: '', x2: '', y2: '' })}
                  selectionFrame={selectionFrame}
                />
                <RoiInputs
                  roi={targetRoi}
                  onChange={setTargetRoi}
                  imageWidth={framePreviewInfo.width ?? selectedMedia?.metadata?.width}
                  imageHeight={framePreviewInfo.height ?? selectedMedia?.metadata?.height}
                />
              </>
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
            {focusMode
              ? 'Start Focus 1 Object (ROI) Job'
              : trackEnabled
                ? 'Analyze & Track Video'
                : 'Detect Objects in Video'}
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

          {(activeReport?.diagnostics || activeJob.diagnostics) && (
            <div className="banner banner-warn" style={{ marginBottom: '12px' }}>
              <strong>Target Lock Diagnostics:</strong>{' '}
              {activeReport?.diagnostics || activeJob.diagnostics}
            </div>
          )}

          {((activeReport?.danger_summary?.frames_with_hits ??
            activeJob.danger_summary?.frames_with_hits ??
            0) > 0) && (() => {
            const ds = activeReport?.danger_summary || activeJob.danger_summary;
            return (
              <div className="banner banner-danger" style={{ marginBottom: '12px' }}>
                <strong>
                  Potential danger hits: {ds.frames_with_hits} frames (
                  {(ds.hit_classes || []).join(', ')})
                </strong>{' '}
                &mdash; review in Threat Review Queue (unconfirmed alert, human verification required).
              </div>
            );
          })()}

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

          {(activeReport.report_type === 'video_detection' ||
            activeReport.report_type === 'video_tracking') && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px', marginBottom: '14px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
                <strong style={{ fontSize: '14px' }}>What&apos;s in this video</strong>
                <span className="tag mono">
                  {activeReport.frames_analyzed ?? 0} sampled frames · conf &ge; {activeReport.conf_threshold}
                </span>
              </div>

              <div className="grid-2">
                <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                  <div className="panel-header" style={{ marginBottom: '8px' }}>
                    <h3 className="panel-title">Detected Objects</h3>
                    <span className="tag mono">
                      {(activeReport.detected_summary?.length ?? 0)} classes
                    </span>
                  </div>
                  {(activeReport.detected_summary?.length ?? 0) === 0 ? (
                    <div style={{ color: 'var(--text-secondary)', fontSize: '13px' }}>
                      0 confident objects passed &ge; {activeReport.conf_threshold} across sampled frames.
                    </div>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '7px' }}>
                      {activeReport.detected_summary.map((item) => {
                        const displayCount =
                          item.unique_track_ids != null ? item.unique_track_ids : item.peak_per_frame;
                        return (
                          <div
                            key={item.class_name}
                            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <span
                                className="swatch"
                                style={{
                                  background: resolveLegendColorHex(activeReport.class_colors, item.class_name),
                                  borderRadius: '999px',
                                }}
                              />
                              <span>{formatObjectCountLabel(item.class_name, displayCount)}</span>
                              <span className="tag mono" style={{ fontSize: '10px' }}>
                                {item.source || 'COCO'}
                              </span>
                              <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                                {item.unique_track_ids != null
                                  ? `${item.unique_track_ids} unique ${item.unique_track_ids === 1 ? 'track' : 'tracks'} · peak ${item.peak_per_frame}/frame · ${item.frames_present} frames`
                                  : `peak ${item.peak_per_frame}/frame · ${item.frames_present} frames`}
                              </span>
                            </span>
                            <span className="pill pill-accent mono" style={{ fontSize: '11px' }}>
                              max {(item.max_confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                  <div className="panel-header" style={{ marginBottom: '8px' }}>
                    <h3 className="panel-title">
                      Possible / Low-Confidence Background Objects ({activeReport.low_conf_summary?.length ?? 0})
                    </h3>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => setShowLowConfSummary((prev) => !prev)}
                    >
                      {showLowConfSummary ? 'Hide list' : 'Show list'}
                    </button>
                  </div>
                  <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '8px' }}>
                    Lower-certainty guesses (dashed &ldquo;?&rdquo; boxes, excluded from ByteTrack IDs) &mdash; may include false positives.
                  </div>
                  {showLowConfSummary && (
                    (activeReport.low_conf_summary?.length ?? 0) === 0 ? (
                      <div style={{ color: 'var(--text-secondary)', fontSize: '13px' }}>
                        0 low-confidence background classes flagged.
                      </div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', opacity: 0.92 }}>
                        {activeReport.low_conf_summary.map((item) => (
                          <div
                            key={`low-${item.class_name}`}
                            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', flexWrap: 'wrap', fontSize: '13px' }}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <span
                                className="swatch"
                                style={{
                                  background: 'transparent',
                                  border: `1.5px dashed ${resolveLegendColorHex(activeReport.class_colors, item.class_name)}`,
                                  borderRadius: '999px',
                                }}
                              />
                              <span style={{ color: 'var(--text-secondary)' }}>
                                {formatObjectCountLabel(item.class_name, item.peak_per_frame)}
                              </span>
                              <span className="tag mono" style={{ fontSize: '10px' }}>
                                {item.source || 'COCO'}
                              </span>
                              <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                                peak {item.peak_per_frame}/frame · {item.frames_present} frames
                              </span>
                            </span>
                            <span className="pill mono" style={{ fontSize: '11px' }}>
                              max {(item.max_confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )
                  )}
                </div>
              </div>

              {(activeReport.people_summary?.faces_enabled ||
                activeReport.people_summary?.hands_enabled) && (
                <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                  <div className="panel-header" style={{ marginBottom: '8px' }}>
                    <h3 className="panel-title">People Check (MediaPipe Sequential Pass)</h3>
                    <span className="tag mono">Overlays excluded from ByteTrack</span>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '13px' }}>
                    {activeReport.people_summary?.faces_enabled && (
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: '8px',
                          flexWrap: 'wrap',
                        }}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                          <span
                            className="swatch"
                            style={{
                              background: resolveLegendColorHex(activeReport.class_colors, 'face'),
                              borderRadius: '999px',
                            }}
                          />
                          <span>
                            Faces ({formatObjectCountLabel('face', activeReport.people_summary.face_peak_per_frame)} peak)
                          </span>
                          <span className="tag mono" style={{ fontSize: '10px' }}>MediaPipe</span>
                          <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                            peak {activeReport.people_summary.face_peak_per_frame}/frame ·{' '}
                            {activeReport.people_summary.face_frames_present} frames
                          </span>
                        </span>
                        <span className="pill pill-accent mono" style={{ fontSize: '11px' }}>
                          {activeReport.people_summary.face_max_confidence != null
                            ? `max ${(activeReport.people_summary.face_max_confidence * 100).toFixed(1)}%`
                            : '0 faces detected'}
                        </span>
                      </div>
                    )}

                    {activeReport.people_summary?.hands_enabled && (
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: '8px',
                          flexWrap: 'wrap',
                        }}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                          <span
                            className="swatch"
                            style={{
                              background: resolveLegendColorHex(activeReport.class_colors, 'hand'),
                              borderRadius: '999px',
                            }}
                          />
                          <span>
                            Hands ({formatObjectCountLabel('hand', activeReport.people_summary.hand_peak_per_frame)} peak)
                          </span>
                          <span className="tag mono" style={{ fontSize: '10px' }}>MediaPipe</span>
                          <span className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                            peak {activeReport.people_summary.hand_peak_per_frame}/frame ·{' '}
                            {activeReport.people_summary.hand_frames_present} frames ·{' '}
                            {activeReport.people_summary.hand_zero_frames} zero-hand frames
                          </span>
                        </span>
                        <span className="pill mono" style={{ fontSize: '11px' }}>
                          landmark-detected
                        </span>
                      </div>
                    )}

                    {activeReport.people_summary?.finger_summary?.fingers && (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', marginTop: '4px' }}>
                        <div className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                          Tracked Fingers (hand: {activeReport.people_summary.finger_summary.hand_filter})
                        </div>
                        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                          {Object.entries(activeReport.people_summary.finger_summary.fingers).map(
                            ([fingerName, stats]) => {
                              const swatchColor =
                                FINGER_COLOR_MAP[fingerName] ||
                                resolveLegendColorHex(activeReport.class_colors, fingerName);
                              const confText =
                                stats.max_confidence != null
                                  ? `max ${(stats.max_confidence * 100).toFixed(1)}%`
                                  : 'landmark-tracked';
                              return (
                                <span
                                  key={fingerName}
                                  className="tag mono"
                                  style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: '6px',
                                    fontSize: '11px',
                                    padding: '4px 8px',
                                  }}
                                >
                                  <span
                                    className="swatch"
                                    style={{
                                      width: '9px',
                                      height: '9px',
                                      borderRadius: '999px',
                                      background: swatchColor,
                                    }}
                                  />
                                  <span>
                                    {activeReport.people_summary.finger_summary.only_open_fingers
                                      ? `${fingerName} · ${stats.open_frames} open · ${stats.folded_skipped_frames} folded skipped`
                                      : `${fingerName} · ${stats.frames_present} frames`}{' '}
                                    · {confText}
                                  </span>
                                </span>
                              );
                            }
                          )}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {(activeReport.hybrid_tracking || activeJob?.hybrid_tracking) && (() => {
                const ht = activeReport.hybrid_tracking || activeJob.hybrid_tracking;
                const segText =
                  Array.isArray(ht.lost_segments) && ht.lost_segments.length > 0
                    ? ht.lost_segments.map((s) => `${s.start_s}s–${s.end_s}s`).join(', ')
                    : 'None';
                return (
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px', flexWrap: 'wrap', gap: '8px' }}>
                      <h3 className="panel-title">Hybrid Dark-Object Tracking (Beta)</h3>
                      <span className="tag mono">
                        prompt: {ht.prompt} · anchor f{ht.anchor?.frame_idx} ({ht.anchor?.t_sec}s)
                      </span>
                    </div>
                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginBottom: '8px' }}>
                      <span className="pill pill-ok mono">YOLOE: {ht.yoloe_hits}</span>
                      <span className="pill pill-warn mono">CV Fallback: {ht.cv_fallback_hits}</span>
                      <span className="pill pill-accent mono">CV Re-acq: {ht.cv_reacq_hits}</span>
                      <span className="pill pill-danger mono">Lost: {ht.lost_sampled}</span>
                      <span className="pill pill-accent mono">% Tracked: {ht.tracked_pct_sampled}%</span>
                      <span className="tag mono">Lost Segments: {segText}</span>
                    </div>
                    <div className="mono" style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                      Box legend: green = YOLOE · orange = CV_FALLBACK · magenta = CV_REACQ · cyan = INTERP ({ht.interpolated_frames}f) · red = OFF_FRAME / LOST
                    </div>
                  </div>
                );
              })()}

              {Array.isArray(activeReport.person_weapon_associations) &&
                activeReport.person_weapon_associations.length > 0 && (
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px', flexWrap: 'wrap', gap: '8px' }}>
                      <h3 className="panel-title">Person-to-Weapon Links</h3>
                      <span className="tag mono">
                        {activeReport.person_source === 'yolo26n_sequential_pass'
                          ? 'YOLO26n sequential pass'
                          : activeReport.person_source === 'primary_detector'
                            ? 'Primary detector'
                            : 'No person source'}
                      </span>
                    </div>
                    <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '8px' }}>
                      Links are unconfirmed proximity indicators requiring human verification.
                    </div>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Weapon</th>
                            <th>Possible Holder</th>
                            <th>Method</th>
                            <th>Frames</th>
                            <th>Peak Score</th>
                          </tr>
                        </thead>
                        <tbody>
                          {activeReport.person_weapon_associations.map((link, idx) => (
                            <tr key={`${link.weapon_track_id ?? 'det'}-${link.person_track_id ?? link.status}-${idx}`}>
                              <td className="mono">
                                {link.weapon_track_id != null
                                  ? `#${link.weapon_track_id} ${link.weapon_class}`
                                  : link.weapon_class}
                              </td>
                              <td>
                                {link.status === 'linked' && link.person_track_id != null ? (
                                  <span className="pill pill-accent mono">P#{link.person_track_id}</span>
                                ) : link.status === 'ambiguous' ? (
                                  <span className="pill pill-warn">Ambiguous</span>
                                ) : (
                                  <span className="pill">Unassigned</span>
                                )}
                              </td>
                              <td className="mono" style={{ fontSize: '12px' }}>
                                {formatAssociationMethod(link.primary_method)}
                              </td>
                              <td className="mono" style={{ fontSize: '12px' }}>
                                {link.frames_linked} (f{link.first_frame}–f{link.last_frame})
                              </td>
                              <td className="mono">
                                {link.peak_score > 0 ? Number(link.peak_score).toFixed(2) : '—'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

              {activeReport.object_color_summary?.enabled && (
                <div
                  style={{
                    marginTop: '12px',
                    padding: '12px 14px',
                    borderRadius: '10px',
                    border: '1px solid var(--border)',
                    background: 'rgba(15, 23, 42, 0.45)',
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      flexWrap: 'wrap',
                      gap: '8px',
                      marginBottom: '8px',
                    }}
                  >
                    <strong style={{ fontSize: '13px', color: 'var(--text-primary)' }}>
                      Detected Item Colours
                    </strong>
                    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                      {Array.isArray(activeReport.object_color_summary.filter_colors) &&
                        activeReport.object_color_summary.filter_colors.length > 0 && (
                          <span className="badge badge-info">
                            Filter: {activeReport.object_color_summary.filter_colors.join(', ')}
                          </span>
                        )}
                      {Array.isArray(activeReport.object_color_summary.custom_hex_colors) &&
                        activeReport.object_color_summary.custom_hex_colors.length > 0 && (
                          <span className="badge badge-info">
                            Custom shades: {activeReport.object_color_summary.custom_hex_colors.join(', ')}
                          </span>
                        )}
                    </div>
                  </div>

                  {Object.keys(activeReport.object_color_summary.by_class_color || {}).length > 0 ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                      {Object.entries(activeReport.object_color_summary.by_class_color).map(
                        ([clsName, colorCounts]) => (
                          <div
                            key={clsName}
                            style={{
                              display: 'flex',
                              alignItems: 'center',
                              flexWrap: 'wrap',
                              gap: '6px',
                              fontSize: '12px',
                            }}
                          >
                            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
                              {clsName}:
                            </span>
                            {Object.entries(colorCounts).map(([colName, count]) => {
                              const opt = COLOR_FILTER_OPTIONS.find((c) => c.id === colName);
                              const shadeOpt = EXTRA_SHADE_OPTIONS.find((s) => s.label === colName);
                              const matchedHexEntry = Object.entries(
                                activeReport.custom_color_labels || {}
                              ).find(([, lbl]) => lbl === colName);
                              const swatchHex =
                                (opt && opt.hex) ||
                                (shadeOpt && shadeOpt.hex) ||
                                (matchedHexEntry && matchedHexEntry[0]) ||
                                (/^#[0-9a-f]{6}$/i.test(colName) ? colName : '#94a3b8');
                              return (
                                <span
                                  key={`${clsName}-${colName}`}
                                  className="badge"
                                  style={{
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: '5px',
                                  }}
                                >
                                  <span
                                    style={{
                                      width: '8px',
                                      height: '8px',
                                      borderRadius: '50%',
                                      backgroundColor: swatchHex,
                                      border: '1px solid rgba(255,255,255,0.35)',
                                    }}
                                  />
                                  {colName} ({count})
                                </span>
                              );
                            })}
                          </div>
                        )
                      )}
                    </div>
                  ) : (
                    <p style={{ margin: 0, fontSize: '12px', color: 'var(--text-muted)' }}>
                      No primary items matched the selected colour criteria.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}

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

              {activeReport.tracker_config && (
                <div className="panel" style={{ background: 'var(--bg-inset)', padding: '10px 12px' }}>
                  <div className="field-label" style={{ marginBottom: '6px' }}>
                    <span>Effective ByteTrack Config (local template)</span>
                    <span className="mono">fuse_score: {String(activeReport.tracker_config.fuse_score)}</span>
                  </div>
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    <span className="tag mono">track_high: {activeReport.tracker_config.track_high_thresh}</span>
                    <span className="tag mono">new_track: {activeReport.tracker_config.new_track_thresh}</span>
                    <span className="tag mono">track_low: {activeReport.tracker_config.track_low_thresh}</span>
                    <span className="tag mono">track_buffer: {activeReport.tracker_config.track_buffer}</span>
                    <span className="tag mono">match_thresh: {activeReport.tracker_config.match_thresh}</span>
                  </div>
                </div>
              )}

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

              {activeReport.diagnostics && (
                <div className="banner banner-warn">
                  <strong>Lock Diagnostics:</strong> {activeReport.diagnostics}
                </div>
              )}

              {activeReport.tracker_config && (
                <div className="panel" style={{ background: 'var(--bg-inset)', padding: '10px 12px' }}>
                  <div className="field-label" style={{ marginBottom: '6px' }}>
                    <span>Selection &amp; ByteTrack Settings</span>
                    <span className="mono">selection_frame: {activeReport.selection_frame ?? 0}</span>
                  </div>
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                    {activeReport.roi_bbox && (
                      <span className="tag mono">
                        ROI: [{activeReport.roi_bbox.x1}, {activeReport.roi_bbox.y1}, {activeReport.roi_bbox.x2}, {activeReport.roi_bbox.y2}]
                      </span>
                    )}
                    <span className="tag mono">min_iou: {activeReport.min_selection_iou}</span>
                    <span className="tag mono">hsv_sim: {activeReport.hsv_reacq_similarity}</span>
                    <span className="tag mono">reacq_window: {activeReport.reacq_window}</span>
                    <span className="tag mono">track_high: {activeReport.tracker_config.track_high_thresh}</span>
                    <span className="tag mono">track_buffer: {activeReport.tracker_config.track_buffer}</span>
                  </div>
                </div>
              )}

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
      <section className="panel">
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
