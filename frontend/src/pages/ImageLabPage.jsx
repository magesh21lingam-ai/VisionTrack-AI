import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Box,
  Download,
  Eye,
  Hand,
  Loader2,
  Maximize2,
  Minimize2,
  Palette,
  ScanSearch,
  Upload,
  X,
} from 'lucide-react';
import {
  analyzeColor,
  analyzeFaces,
  analyzeHands,
  analyzeImage,
  analyzeImageAll,
  analyzeVisibility,
  filterReportByColor,
  formatApiError,
  listMedia,
  listReports,
  resolveFileUrl,
  uploadMedia,
} from '../api/client';
import DetectorSelector, { parseCustomClassesInput } from '../components/DetectorSelector';
import RoiInputs from '../components/RoiInputs';
import {
  COLOR_SWATCHES,
  SUPPORTED_COLORS,
  formatDimensions,
  getClassColorHex,
} from '../utils/formatters';

const MODES = [
  { id: 'detection', label: 'Object Detection', icon: Box },
  { id: 'hands', label: 'Hand Landmarks', icon: Hand },
  { id: 'visibility', label: 'Visibility', icon: Eye },
  { id: 'color', label: 'Colour & Filter', icon: Palette },
];

function formatObjectCountLabel(name, count) {
  if (count === 1) return `1 ${name}`;
  const raw = String(name || '');
  const lower = raw.toLowerCase();
  if (
    lower.endsWith('s') ||
    lower.endsWith('sh') ||
    lower.endsWith('ch') ||
    lower.endsWith('x') ||
    lower.endsWith('z')
  ) {
    return `${count} ${raw}`;
  }
  if (raw.length >= 2 && /[^aeiou]y$/.test(lower)) {
    return `${count} ${raw.slice(0, -1)}ies`;
  }
  return `${count} ${raw}s`;
}

function groupDetectionsByClass(detections) {
  const grouped = new Map();
  for (const det of detections || []) {
    const hasConf = typeof det.confidence === 'number' && Number.isFinite(det.confidence);
    const existing = grouped.get(det.class_name);
    if (!existing) {
      grouped.set(det.class_name, {
        className: det.class_name,
        count: 1,
        maxConfidence: hasConf ? det.confidence : null,
        sources: new Set(det.source ? [det.source] : []),
      });
    } else {
      existing.count += 1;
      if (hasConf && (existing.maxConfidence == null || det.confidence > existing.maxConfidence)) {
        existing.maxConfidence = det.confidence;
      }
      if (det.source) {
        existing.sources.add(det.source);
      }
    }
  }
  return Array.from(grouped.values())
    .map((item) => ({
      ...item,
      sources: Array.from(item.sources),
    }))
    .sort(
      (a, b) =>
        b.count - a.count ||
        (b.maxConfidence ?? -1) - (a.maxConfidence ?? -1) ||
        a.className.localeCompare(b.className)
    );
}

function formatSourceTag(sources) {
  if (!sources || sources.length === 0) return null;
  const labels = new Set();
  for (const s of sources) {
    if (s === 'yolo26n') labels.add('COCO');
    else if (s === 'yoloe26s_pf') labels.add('Open-Vocab');
    else if (s === 'yoloe26s') labels.add('Prompted');
    else if (s === 'yoloe26s_hand') labels.add('YOLOE Hand');
    else if (s === 'mediapipe_face' || s === 'mediapipe_hand') labels.add('MediaPipe');
    else labels.add(s);
  }
  return Array.from(labels).join(' + ');
}

function resolveLegendColorHex(classColorsMap, className) {
  const norm = String(className || '').trim().toLowerCase();
  if (classColorsMap && typeof classColorsMap === 'object' && classColorsMap[norm]) {
    return classColorsMap[norm];
  }
  return getClassColorHex(className);
}

function detectorDisplayLabel(modelKey) {
  if (modelKey === 'all_in_one') return 'All-in-One (Clear + Blurred + Faces + Hands)';
  if (modelKey === 'hybrid') return 'Hybrid Smart Merge (YOLO26n + YOLOE-26s PF)';
  if (modelKey === 'yoloe26s_pf') return 'YOLOE-26s Prompt-Free (4,585 classes)';
  if (modelKey === 'yoloe26s') return 'YOLOE-26s (Custom Prompts)';
  return 'YOLO26n (Fast COCO)';
}

function detectorShortLabel(modelKey) {
  if (modelKey === 'all_in_one') return 'All-in-One';
  if (modelKey === 'hybrid') return 'Hybrid Smart Merge';
  if (modelKey === 'yoloe26s_pf') return 'YOLOE-26s Prompt-Free';
  if (modelKey === 'yoloe26s') return 'YOLOE-26s';
  return 'YOLO26n';
}

export default function ImageLabPage({ selectedMediaId, onSelectMediaId, onRefreshHealth }) {
  const [images, setImages] = useState([]);
  const [detectionReports, setDetectionReports] = useState([]);
  const [activeMode, setActiveMode] = useState('detection');
  const [fullSize, setFullSize] = useState(false);

  const [loadingMedia, setLoadingMedia] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [running, setRunning] = useState(false);
  const [quickRunning, setQuickRunning] = useState(false);
  const [quickStepLabel, setQuickStepLabel] = useState('');
  const [includePeopleCheck, setIncludePeopleCheck] = useState(true);
  const [includeOpenVocab, setIncludeOpenVocab] = useState(true);
  const [includeFaces, setIncludeFaces] = useState(true);
  const [includeHands, setIncludeHands] = useState(true);
  const [quickSummary, setQuickSummary] = useState(null);
  const [annotatedNonce, setAnnotatedNonce] = useState(0);
  const [annotatedLoadError, setAnnotatedLoadError] = useState('');
  const [error, setError] = useState('');

  // Mode results
  const [detectionResult, setDetectionResult] = useState(null);
  const [handResult, setHandResult] = useState(null);
  const [visibilityResult, setVisibilityResult] = useState(null);
  const [colorResult, setColorResult] = useState(null);
  const [colorFilterResult, setColorFilterResult] = useState(null);

  // Detection params (default Analyze Image to All-in-One sequential composite scan)
  const [detectorModel, setDetectorModel] = useState('all_in_one');
  const [customClassesText, setCustomClassesText] = useState('person, hand, gold coin, wristwatch');
  const [confTouched, setConfTouched] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [imgsz, setImgsz] = useState(640);
  const [useNms, setUseNms] = useState(true);
  const [iouThreshold, setIouThreshold] = useState(0.5);
  const [pfMinConf, setPfMinConf] = useState(0.35);
  const [includeLowConf, setIncludeLowConf] = useState(true);
  const [lowConfThreshold, setLowConfThreshold] = useState(0.08);
  const [hybridCocoPrimaryOnly, setHybridCocoPrimaryOnly] = useState(true);
  const [hybridMaxAreaRatio, setHybridMaxAreaRatio] = useState(0.55);
  const [showLowConfList, setShowLowConfList] = useState(true);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showExtraDiagnostics, setShowExtraDiagnostics] = useState(false);

  // MediaPipe & fallback hand thresholds for All-in-One & People Check
  const [faceConf, setFaceConf] = useState(0.35);
  const [handConf, setHandConf] = useState(0.25);
  const [maxHands, setMaxHands] = useState(4);
  const [drawHandSkeleton, setDrawHandSkeleton] = useState(false);
  const [includeHandTextFallback, setIncludeHandTextFallback] = useState(true);
  const [handTextConf, setHandTextConf] = useState(0.08);

  // Hand params (Extra Diagnostics sub-tab)
  const [numHands, setNumHands] = useState(2);
  const [handDetConf, setHandDetConf] = useState(0.5);
  const [handPresConf, setHandPresConf] = useState(0.5);
  const [includeYoloeHandFallback, setIncludeYoloeHandFallback] = useState(true);
  const [handTabFallbackConf, setHandTabFallbackConf] = useState(0.08);

  // Visibility params
  const [visScope, setVisScope] = useState('full_image');
  const [visRoi, setVisRoi] = useState({ x1: 0, y1: 0, x2: 128, y2: 128 });
  const [visReportId, setVisReportId] = useState('');

  // Colour params
  const [colorSubMode, setColorSubMode] = useState('analyze');
  const [colorUseRoi, setColorUseRoi] = useState(false);
  const [colorRoi, setColorRoi] = useState({ x1: 0, y1: 0, x2: 128, y2: 128 });
  const [colorTopK, setColorTopK] = useState(3);
  const [filterReportId, setFilterReportId] = useState('');
  const [targetColor, setTargetColor] = useState('red');
  const [classFilterText, setClassFilterText] = useState('');
  const [minColorFraction, setMinColorFraction] = useState(0.2);

  const fileInputRef = useRef(null);

  const loadLabOptions = useCallback(async () => {
    setLoadingMedia(true);
    try {
      const [mediaData, reportData] = await Promise.all([
        listMedia({ limit: 100, offset: 0, mediaType: 'image' }),
        listReports({ limit: 50, offset: 0, reportType: 'image_detection' }),
      ]);
      const imageItems = mediaData.items ?? [];
      setImages(imageItems);
      const reportItems = reportData.items ?? [];
      setDetectionReports(reportItems);

      if (selectedMediaId && !imageItems.some((item) => item.media_id === selectedMediaId)) {
        onSelectMediaId('');
      }
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoadingMedia(false);
    }
  }, [selectedMediaId, onSelectMediaId]);

  useEffect(() => {
    loadLabOptions();
  }, [loadLabOptions]);

  const selectedMedia = useMemo(
    () => images.find((item) => item.media_id === selectedMediaId) || null,
    [images, selectedMediaId]
  );

  // Clear stale mode outputs ONLY when switching to a different selectedMediaId
  useEffect(() => {
    setQuickSummary(null);
    setQuickStepLabel('');
    setAnnotatedNonce(0);
    setAnnotatedLoadError('');
    setDetectionResult(null);
    setHandResult(null);
    setVisibilityResult(null);
    setColorResult(null);
    setColorFilterResult(null);
    setError('');
  }, [selectedMediaId]);

  const selectedWidth = selectedMedia?.metadata?.width;
  const selectedHeight = selectedMedia?.metadata?.height;

  useEffect(() => {
    if (selectedWidth && selectedHeight) {
      const defaultBox = {
        x1: 0,
        y1: 0,
        x2: Math.min(200, selectedWidth),
        y2: Math.min(200, selectedHeight),
      };
      setVisRoi(defaultBox);
      setColorRoi(defaultBox);
    }
  }, [selectedMediaId, selectedWidth, selectedHeight]);

  const reportsForSelectedMedia = useMemo(
    () => detectionReports.filter((rep) => rep.media_id === selectedMediaId),
    [detectionReports, selectedMediaId]
  );

  useEffect(() => {
    if (reportsForSelectedMedia.length > 0) {
      const latestId = reportsForSelectedMedia[0].report_id;
      setVisReportId((prev) =>
        reportsForSelectedMedia.some((r) => r.report_id === prev) ? prev : latestId
      );
      setFilterReportId((prev) =>
        reportsForSelectedMedia.some((r) => r.report_id === prev) ? prev : latestId
      );
    } else {
      setVisReportId('');
      setFilterReportId('');
    }
  }, [reportsForSelectedMedia]);

  const handleClearWorkspace = () => {
    onSelectMediaId('');
    setQuickSummary(null);
    setQuickStepLabel('');
    setAnnotatedNonce(0);
    setAnnotatedLoadError('');
    setDetectionResult(null);
    setHandResult(null);
    setVisibilityResult(null);
    setColorResult(null);
    setColorFilterResult(null);
    setError('');
  };

  const handleInlineUpload = async (file) => {
    if (!file) return;
    setUploading(true);
    setError('');
    try {
      const uploaded = await uploadMedia(file);
      if (uploaded.media_type !== 'image') {
        setError('Image Lab accepts image files only (.jpg, .jpeg, .png).');
        return;
      }
      await loadLabOptions();
      onSelectMediaId(uploaded.media_id);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const runAnalysis = async (fn) => {
    setRunning(true);
    setError('');
    try {
      await fn();
      if (onRefreshHealth) await onRefreshHealth();
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setRunning(false);
    }
  };

  const handleModelSelection = (nextModel) => {
    setDetectorModel(nextModel);
    if (!confTouched) {
      setConfThreshold(nextModel === 'yoloe26s' ? 0.3 : 0.25);
    }
  };

  const handleQuickAnalyze = async () => {
    if (!selectedMediaId) return;
    const parsedClasses = parseCustomClassesInput(customClassesText);
    if (detectorModel === 'yoloe26s' && parsedClasses.length === 0) {
      setError('Enter at least 1 comma-separated custom class prompt for YOLOE-26s.');
      return;
    }
    if (includeLowConf && Number(lowConfThreshold) >= Number(confThreshold)) {
      setError('Low-Confidence Floor must be strictly lower than the main Confidence Threshold.');
      return;
    }

    setQuickRunning(true);
    setError('');
    setQuickSummary(null);

    if (detectorModel === 'all_in_one') {
      const scanPeople = includeFaces || includeHands;
      const summary = {
        detectorModel: 'all_in_one',
        confThreshold: Number(confThreshold),
        includePeopleCheck: scanPeople,
        includeFaces,
        includeHands,
        detection: null,
        detectionError: '',
        visibility: null,
        visibilityError: '',
        color: null,
        colorError: '',
        faces: null,
        facesError: '',
        hands: null,
        handsError: '',
      };

      try {
        setQuickStepLabel(
          'Running All-in-One CPU pipeline (objects → open-vocab → faces → hands → visibility & colour)…'
        );
        const res = await analyzeImageAll({
          media_id: selectedMediaId,
          confidence: Number(confThreshold),
          include_low_conf: includeLowConf,
          low_conf_threshold: Number(lowConfThreshold),
          imgsz: Number(imgsz),
          use_nms: useNms,
          iou_threshold: Number(iouThreshold),
          include_open_vocab: includeOpenVocab,
          open_vocab_min_conf: Number(pfMinConf),
          hybrid_coco_primary_only: hybridCocoPrimaryOnly,
          hybrid_max_open_vocab_area_ratio: Number(hybridMaxAreaRatio),
          include_faces: includeFaces,
          face_conf: Number(faceConf),
          include_hands: includeHands,
          hand_conf: Number(handConf),
          max_hands: Number(maxHands),
          draw_hand_skeleton: drawHandSkeleton,
          include_hand_text_fallback: includeHandTextFallback,
          hand_text_conf: Number(handTextConf),
        });

        const enriched = { ...res, detector_model: 'all_in_one' };
        summary.detection = enriched;
        summary.visibility = res.visibility || null;
        summary.color = res.color || null;
        if (includeFaces) {
          summary.faces = { face_count: res.face_count ?? 0 };
        }
        if (includeHands) {
          summary.hands = {
            hand_count: res.hand_count ?? 0,
            mediapipe_hand_count: res.mediapipe_hand_count ?? 0,
            fallback_hand_count: res.fallback_hand_count ?? 0,
          };
        }

        setDetectionResult(enriched);
        setVisibilityResult(res.visibility || null);
        setColorResult(res.color || null);
        setAnnotatedNonce((prev) => prev + 1);
        setActiveMode('detection');
        setVisReportId(res.report_id);
        setFilterReportId(res.report_id);
        setQuickSummary(summary);
        await loadLabOptions();
        if (onRefreshHealth) await onRefreshHealth();
      } catch (err) {
        summary.detectionError = formatApiError(err);
        setQuickSummary(summary);
        setError(summary.detectionError);
      } finally {
        setQuickRunning(false);
        setQuickStepLabel('');
      }
      return;
    }

    const summary = {
      detectorModel,
      confThreshold: Number(confThreshold),
      includePeopleCheck,
      includeFaces: includePeopleCheck,
      includeHands: includePeopleCheck,
      detection: null,
      detectionError: '',
      visibility: null,
      visibilityError: '',
      color: null,
      colorError: '',
      faces: null,
      facesError: '',
      hands: null,
      handsError: '',
    };

    try {
      setQuickStepLabel('Step 1/4: Running object detection…');
      try {
        const detPayload = {
          media_id: selectedMediaId,
          conf_threshold: Number(confThreshold),
          imgsz: Number(imgsz),
          use_nms: useNms,
          iou_threshold: Number(iouThreshold),
          pf_min_conf: Number(pfMinConf),
          include_low_conf: includeLowConf,
          hybrid_coco_primary_only: hybridCocoPrimaryOnly,
          hybrid_max_open_vocab_area_ratio: Number(hybridMaxAreaRatio),
          detector_model: detectorModel,
        };
        if (includeLowConf) {
          detPayload.low_conf_threshold = Number(lowConfThreshold);
        }
        if (detectorModel === 'yoloe26s') {
          detPayload.custom_classes = parsedClasses;
        }
        const detRes = await analyzeImage(detPayload);
        summary.detection = detRes;
        setDetectionResult(detRes);
        setAnnotatedNonce((prev) => prev + 1);
        setActiveMode('detection');
        setVisReportId(detRes.report_id);
        setFilterReportId(detRes.report_id);
        await loadLabOptions();
      } catch (err) {
        summary.detectionError = formatApiError(err);
      }

      setQuickStepLabel('Step 2/4: Checking visibility…');
      try {
        const visRes = await analyzeVisibility({ media_id: selectedMediaId });
        summary.visibility = visRes;
        setVisibilityResult(visRes);
      } catch (err) {
        summary.visibilityError = formatApiError(err);
      }

      setQuickStepLabel('Step 3/4: Checking dominant colours…');
      try {
        const colRes = await analyzeColor({ media_id: selectedMediaId, top_k: 3 });
        summary.color = colRes;
        setColorResult(colRes);
      } catch (err) {
        summary.colorError = formatApiError(err);
      }

      if (includePeopleCheck) {
        setQuickStepLabel('Step 4/4: Checking human faces & hands (MediaPipe)…');
        try {
          const faceRes = await analyzeFaces({
            media_id: selectedMediaId,
            min_detection_confidence: Number(faceConf),
            blur_faces: false,
            save_annotated: false,
          });
          summary.faces = faceRes;
        } catch (err) {
          summary.facesError = formatApiError(err);
        }

        try {
          const handRes = await analyzeHands({
            media_id: selectedMediaId,
            num_hands: Number(maxHands),
            min_hand_detection_confidence: Number(handConf),
            min_hand_presence_confidence: Number(handConf),
            save_annotated: false,
          });
          summary.hands = handRes;
        } catch (err) {
          summary.handsError = formatApiError(err);
        }
      }

      setQuickSummary(summary);
      if (onRefreshHealth) await onRefreshHealth();
    } finally {
      setQuickRunning(false);
      setQuickStepLabel('');
    }
  };

  const handleRunDetection = () => {
    const parsedClasses = parseCustomClassesInput(customClassesText);
    if (detectorModel === 'yoloe26s' && parsedClasses.length === 0) {
      setError('Enter at least 1 comma-separated custom class prompt for YOLOE-26s.');
      return;
    }
    if (includeLowConf && Number(lowConfThreshold) >= Number(confThreshold)) {
      setError('Low-Confidence Floor must be strictly lower than the main Confidence Threshold.');
      return;
    }
    runAnalysis(async () => {
      const targetDetector = detectorModel === 'all_in_one' ? 'hybrid' : detectorModel;
      const payload = {
        media_id: selectedMediaId,
        conf_threshold: Number(confThreshold),
        imgsz: Number(imgsz),
        use_nms: useNms,
        iou_threshold: Number(iouThreshold),
        pf_min_conf: Number(pfMinConf),
        include_low_conf: includeLowConf,
        hybrid_coco_primary_only: hybridCocoPrimaryOnly,
        hybrid_max_open_vocab_area_ratio: Number(hybridMaxAreaRatio),
        detector_model: targetDetector,
      };
      if (includeLowConf) {
        payload.low_conf_threshold = Number(lowConfThreshold);
      }
      if (detectorModel === 'yoloe26s') {
        payload.custom_classes = parsedClasses;
      }
      const res = await analyzeImage(payload);
      setDetectionResult(res);
      setAnnotatedNonce((prev) => prev + 1);
      await loadLabOptions();
      setVisReportId(res.report_id);
      setFilterReportId(res.report_id);
    });
  };

  const handleRunHands = () =>
    runAnalysis(async () => {
      const res = await analyzeHands({
        media_id: selectedMediaId,
        num_hands: Number(numHands),
        min_hand_detection_confidence: Number(handDetConf),
        min_hand_presence_confidence: Number(handPresConf),
        save_annotated: true,
        include_yoloe_hand_fallback: includeYoloeHandFallback,
        fallback_conf: Number(handTabFallbackConf),
      });
      setHandResult(res);
      setAnnotatedNonce((prev) => prev + 1);
    });

  const handleRunVisibility = () =>
    runAnalysis(async () => {
      const payload = { media_id: selectedMediaId };
      if (visScope === 'roi_bbox') {
        payload.roi_bbox = {
          x1: Number(visRoi.x1),
          y1: Number(visRoi.y1),
          x2: Number(visRoi.x2),
          y2: Number(visRoi.y2),
        };
      } else if (visScope === 'report_id') {
        payload.report_id = visReportId;
      }
      const res = await analyzeVisibility(payload);
      setVisibilityResult(res);
    });

  const handleRunColorAnalyze = () =>
    runAnalysis(async () => {
      const payload = {
        media_id: selectedMediaId,
        top_k: Number(colorTopK),
      };
      if (colorUseRoi) {
        payload.roi_bbox = {
          x1: Number(colorRoi.x1),
          y1: Number(colorRoi.y1),
          x2: Number(colorRoi.x2),
          y2: Number(colorRoi.y2),
        };
      }
      const res = await analyzeColor(payload);
      setColorResult(res);
    });

  const handleRunColorFilter = () =>
    runAnalysis(async () => {
      const classFilter = classFilterText
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await filterReportByColor({
        report_id: filterReportId,
        target_color: targetColor,
        class_filter: classFilter.length > 0 ? classFilter : null,
        min_color_fraction: Number(minColorFraction),
        save_annotated: true,
      });
      setColorFilterResult(res);
    });

  const activeAnnotatedUrl = useMemo(() => {
    if (activeMode === 'detection') return detectionResult?.annotated_url || null;
    if (activeMode === 'hands') return handResult?.annotated_url || null;
    if (activeMode === 'color' && colorSubMode === 'filter') {
      return colorFilterResult?.annotated_url || null;
    }
    return null;
  }, [activeMode, colorSubMode, detectionResult, handResult, colorFilterResult]);

  useEffect(() => {
    setAnnotatedLoadError('');
  }, [activeAnnotatedUrl, annotatedNonce]);

  const annotatedHeaderLabel = useMemo(() => {
    if (activeMode === 'detection' && detectionResult) {
      if (detectionResult.detector_model === 'all_in_one') {
        const objCount = detectionResult.object_count ?? 0;
        const faceCount = detectionResult.face_count ?? 0;
        const handCount = detectionResult.hand_count ?? 0;
        const mpHands = detectionResult.mediapipe_hand_count ?? handCount;
        const fbHands = detectionResult.fallback_hand_count ?? 0;
        const handPart =
          fbHands > 0
            ? `${handCount} ${handCount === 1 ? 'hand' : 'hands'} (${mpHands} MP + ${fbHands} YOLOE)`
            : `${handCount} ${handCount === 1 ? 'hand' : 'hands'}`;
        const baseLabel = `All-in-One · ${objCount} obj + ${faceCount} ${faceCount === 1 ? 'face' : 'faces'} + ${handPart}`;
        if (detectionResult.include_low_conf) {
          return `${baseLabel} + ${detectionResult.low_conf_count ?? 0} low-conf`;
        }
        return baseLabel;
      }
      const count = detectionResult.detection_count ?? 0;
      const base = detectorShortLabel(detectionResult.detector_model);
      if (detectionResult.include_low_conf) {
        const lowCount = detectionResult.low_conf_count ?? 0;
        return `${base} · ${count} confident + ${lowCount} low-conf`;
      }
      return `${base} · ${count} ${count === 1 ? 'detection' : 'detections'}`;
    }
    if (activeMode === 'hands' && handResult) {
      const count = handResult.hand_count ?? 0;
      const fbCount = handResult.fallback_hand_count ?? 0;
      if (fbCount > 0) {
        return `HandLandmarker · ${count} ${count === 1 ? 'skeleton' : 'skeletons'} + ${fbCount} fallback ${fbCount === 1 ? 'box' : 'boxes'}`;
      }
      return `HandLandmarker · ${count} ${count === 1 ? 'hand' : 'hands'}`;
    }
    if (activeMode === 'color' && colorSubMode === 'filter' && colorFilterResult) {
      const count = colorFilterResult.match_count ?? 0;
      return `Colour Filter (${colorFilterResult.target_color}) · ${count} ${count === 1 ? 'match' : 'matches'}`;
    }
    return activeAnnotatedUrl ? 'Generated' : 'Run a visual mode';
  }, [activeMode, colorSubMode, detectionResult, handResult, colorFilterResult, activeAnnotatedUrl]);

  const detectionChartData = useMemo(() => {
    if (!detectionResult?.class_counts) return [];
    return Object.entries(detectionResult.class_counts).map(([name, count]) => ({
      name,
      count,
    }));
  }, [detectionResult]);

  const colorChartData = useMemo(() => {
    if (!colorResult?.color_shares) return [];
    return colorResult.color_shares.map((item) => ({
      color: item.color,
      pct: Number((item.fraction * 100).toFixed(1)),
    }));
  }, [colorResult]);

  const quickGroupedObjects = useMemo(
    () => groupDetectionsByClass(quickSummary?.detection?.detections),
    [quickSummary]
  );

  const quickGroupedLowConf = useMemo(
    () => groupDetectionsByClass(quickSummary?.detection?.low_conf_detections),
    [quickSummary]
  );

  const quickVisRegion = quickSummary?.visibility?.results?.[0] || null;

  const isBusy = running || quickRunning;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Image Lab</h1>
          <p className="page-desc">
            Run real CPU computer vision inference on immutable uploaded images. Originals are never modified.
          </p>
        </div>

        <div style={{ display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap' }}>
          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png"
            style={{ display: 'none' }}
            onChange={(e) => handleInlineUpload(e.target.files?.[0])}
          />
          <button
            type="button"
            className="btn"
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading || isBusy}
          >
            <Upload size={14} />
            {uploading ? 'Uploading…' : 'Upload Image'}
          </button>
        </div>
      </div>

      <section className="panel">
        <div className="controls-grid" style={{ alignItems: 'center' }}>
          <label className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">Selected Uploaded Image</span>
            <select
              className="select"
              value={selectedMediaId || ''}
              onChange={(e) => onSelectMediaId(e.target.value)}
              disabled={loadingMedia || images.length === 0}
            >
              {images.length === 0 ? (
                <option value="">No uploaded images yet</option>
              ) : (
                <>
                  <option value="">Select an uploaded image...</option>
                  {images.map((img) => (
                    <option key={img.media_id} value={img.media_id}>
                      {img.original_filename} ({formatDimensions(img.metadata)}) · {img.media_id.slice(0, 8)}
                    </option>
                  ))}
                </>
              )}
            </select>
          </label>

          <div className="field">
            <span className="field-label">Source Info</span>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '8px', flexWrap: 'wrap' }}>
              <div className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                {selectedMedia
                  ? `${formatDimensions(selectedMedia.metadata)} · ${selectedMedia.media_id.slice(0, 12)}…`
                  : 'Select or upload an image'}
              </div>
              {selectedMedia && (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={isBusy}
                  onClick={handleClearWorkspace}
                >
                  <X size={13} />
                  Clear
                </button>
              )}
            </div>
          </div>
        </div>
      </section>

      {error && <div className="banner banner-danger">{error}</div>}

      {running && (
        <div className="banner banner-info">
          <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Loader2 size={16} className="spin" />
            Running CPU inference… First model load can take a few seconds and evicts the previous active model (
            <span className="mono">MAX_ACTIVE_MODELS=1</span>).
          </span>
        </div>
      )}

      {!selectedMedia ? (
        <div className="empty-state">
          Upload a JPG or PNG image above (or open one from Media Library) to run Image Lab tools.
        </div>
      ) : (
        <>
          {/* 2. Side-by-side Original vs. Annotated Output viewer */}
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Original vs. Annotated Output</h2>
              <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setFullSize((prev) => !prev)}
                >
                  {fullSize ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                  {fullSize ? 'Fit Viewer' : 'Full Size'}
                </button>
                {activeAnnotatedUrl && (
                  <a
                    className="btn btn-sm btn-primary"
                    href={resolveFileUrl(activeAnnotatedUrl, { download: true })}
                    download
                  >
                    <Download size={13} />
                    Download Output
                  </a>
                )}
              </div>
            </div>

            <div className="grid-2">
              <div>
                <div className="field-label" style={{ marginBottom: '6px' }}>
                  <span>Original (Immutable Upload)</span>
                  <span className="mono">{formatDimensions(selectedMedia.metadata)}</span>
                </div>
                <div className={`viewer-frame ${fullSize ? 'full-height' : ''}`}>
                  <img
                    src={resolveFileUrl(selectedMedia.original_url)}
                    alt={selectedMedia.original_filename}
                  />
                </div>
              </div>

              <div>
                <div className="field-label" style={{ marginBottom: '6px' }}>
                  <span>Annotated Output</span>
                  <span className="mono">{annotatedHeaderLabel}</span>
                </div>
                <div
                  className={`viewer-frame ${fullSize ? 'full-height' : ''}`}
                  style={
                    activeMode === 'visibility' && !activeAnnotatedUrl
                      ? { background: 'var(--bg-inset)', borderStyle: 'dashed' }
                      : undefined
                  }
                >
                  {activeAnnotatedUrl ? (
                    annotatedLoadError ? (
                      <div className="banner banner-danger" style={{ margin: '12px' }}>
                        {annotatedLoadError}
                      </div>
                    ) : (
                      <img
                        key={`${activeAnnotatedUrl}-${annotatedNonce}`}
                        src={(() => {
                          const resolved = resolveFileUrl(activeAnnotatedUrl);
                          if (activeMode !== 'detection') return resolved;
                          const cacheTag = detectionResult?.report_id || annotatedNonce;
                          if (!cacheTag) return resolved;
                          return `${resolved}${resolved.includes('?') ? '&' : '?'}t=${encodeURIComponent(cacheTag)}`;
                        })()}
                        alt="Annotated analysis output"
                        onLoad={() => setAnnotatedLoadError('')}
                        onError={() =>
                          setAnnotatedLoadError(
                            `Failed to load annotated output image (${activeAnnotatedUrl}).`
                          )
                        }
                      />
                    )
                  ) : (
                    <span style={{ color: 'var(--text-muted)', fontSize: '13px', padding: '16px', textAlign: 'center' }}>
                      {activeMode === 'visibility'
                        ? 'Metrics only — no annotated image generated'
                        : activeMode === 'color' && colorSubMode === 'analyze'
                          ? 'Colour Analysis returns HSV colour shares below.'
                          : 'Run analysis below to generate an annotated output image.'}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* 3. Analyze Image control bar + 4. "What's in this image" summary card */}
          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  <ScanSearch size={16} />
                  Analyze Image &mdash; &ldquo;What&apos;s in this image&rdquo;
                </h2>
                <p className="page-desc">
                  Runs sequential CPU checks (detection &rarr; visibility &rarr; colours &rarr; optional MediaPipe people check) to respect <span className="mono">MAX_ACTIVE_MODELS=1</span>.
                </p>
              </div>

              <div style={{ display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!selectedMedia || isBusy || uploading}
                  onClick={handleQuickAnalyze}
                >
                  {quickRunning ? <Loader2 size={14} className="spin" /> : <ScanSearch size={14} />}
                  {quickRunning ? 'Analyzing…' : 'Analyze Image'}
                </button>
              </div>
            </div>

            <div
              style={{
                display: 'flex',
                flexDirection: 'column',
                gap: '12px',
                marginBottom: quickRunning || quickSummary ? '14px' : '0',
              }}
            >
              <DetectorSelector
                detectorModel={detectorModel}
                onChangeModel={handleModelSelection}
                customClassesText={customClassesText}
                onChangeCustomClasses={setCustomClassesText}
                includeAllInOne
                includeHybrid
              />

              <div className="controls-grid">
                <label className="field">
                  <span className="field-label">Resolution (imgsz)</span>
                  <select
                    className="select mono"
                    disabled={isBusy}
                    value={imgsz}
                    onChange={(e) => setImgsz(Number(e.target.value))}
                  >
                    <option value={640}>640 px (Fast)</option>
                    <option value={960}>960 px (Balanced)</option>
                    <option value={1280}>1280 px (High Detail)</option>
                  </select>
                </label>

                <div className="field">
                  <span className="field-label">Thresholds &amp; Filters</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={isBusy}
                    onClick={() => setShowAdvanced((prev) => !prev)}
                  >
                    {showAdvanced ? 'Hide Advanced' : `Advanced (conf ${confThreshold})`}
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={includeLowConf}
                    disabled={isBusy}
                    onChange={(e) => {
                      const next = e.target.checked;
                      setIncludeLowConf(next);
                      if (next && confThreshold <= lowConfThreshold) {
                        setConfThreshold(Number(Math.min(0.95, lowConfThreshold + 0.05).toFixed(2)));
                      }
                    }}
                  />
                  <span>Detect blurred / distant background objects (person, car, bike, etc. at low %)</span>
                </label>
                <div style={{ fontSize: '12px', color: 'var(--text-muted)', paddingLeft: '22px' }}>
                  Confident objects use solid boxes; faint/blurred guesses use dashed boxes with &ldquo;?&rdquo;.
                </div>

                {detectorModel === 'all_in_one' && (
                  <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', paddingLeft: '22px' }}>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={includeOpenVocab}
                        disabled={isBusy}
                        onChange={(e) => setIncludeOpenVocab(e.target.checked)}
                      />
                      <span>Open-Vocab non-COCO objects (YOLOE-26s PF)</span>
                    </label>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={includeFaces}
                        disabled={isBusy}
                        onChange={(e) => setIncludeFaces(e.target.checked)}
                      />
                      <span>Human Faces (MediaPipe)</span>
                    </label>
                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={includeHands}
                        disabled={isBusy}
                        onChange={(e) => setIncludeHands(e.target.checked)}
                      />
                      <span>Human Hands (MediaPipe)</span>
                    </label>
                  </div>
                )}

                {includeLowConf && imgsz === 640 && (
                  <div className="banner banner-info" style={{ marginTop: '4px', padding: '8px 12px', fontSize: '12px' }}>
                    Tip: switch Resolution to 960 px or 1280 px for distant blurred objects.
                  </div>
                )}
              </div>

              {showAdvanced && (
                <div
                  className="panel"
                  style={{ background: 'var(--bg-inset)', padding: '12px' }}
                >
                  <div className="controls-grid">
                    <label className="field">
                      <span className="field-label">
                        <span>Confidence Threshold</span>
                        <span className="mono">{confThreshold}</span>
                      </span>
                      <input
                        type="range"
                        min={0.05}
                        max={0.95}
                        step={0.05}
                        disabled={isBusy}
                        value={confThreshold}
                        onChange={(e) => {
                          setConfTouched(true);
                          setConfThreshold(Number(e.target.value));
                        }}
                      />
                    </label>

                    <label className="field">
                      <span className="field-label">
                        <span>Low-Confidence Floor</span>
                        <span className="mono">{lowConfThreshold.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.05}
                        max={0.24}
                        step={0.01}
                        disabled={isBusy || !includeLowConf}
                        value={lowConfThreshold}
                        onChange={(e) => setLowConfThreshold(Number(e.target.value))}
                      />
                    </label>

                    <label className="field">
                      <span className="field-label">
                        <span>Face Confidence</span>
                        <span className="mono">{faceConf.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.1}
                        max={0.95}
                        step={0.05}
                        disabled={isBusy}
                        value={faceConf}
                        onChange={(e) => setFaceConf(Number(e.target.value))}
                      />
                    </label>

                    <label className="field">
                      <span className="field-label">
                        <span>MediaPipe Hand Confidence</span>
                        <span className="mono">{handConf.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.1}
                        max={0.95}
                        step={0.05}
                        disabled={isBusy}
                        value={handConf}
                        onChange={(e) => setHandConf(Number(e.target.value))}
                      />
                    </label>

                    <label className="field">
                      <span className="field-label">
                        <span>Max Hands</span>
                        <span className="mono">{maxHands}</span>
                      </span>
                      <input
                        type="range"
                        min={1}
                        max={4}
                        step={1}
                        disabled={isBusy}
                        value={maxHands}
                        onChange={(e) => setMaxHands(Number(e.target.value))}
                      />
                    </label>

                    <label className="field">
                      <span className="field-label">
                        <span>IoU Threshold</span>
                        <span className="mono">{iouThreshold.toFixed(2)}</span>
                      </span>
                      <input
                        type="range"
                        min={0.2}
                        max={0.8}
                        step={0.05}
                        disabled={isBusy}
                        value={iouThreshold}
                        onChange={(e) => setIouThreshold(Number(e.target.value))}
                      />
                    </label>

                    {(detectorModel === 'all_in_one' || detectorModel === 'hybrid') && (
                      <label className="field">
                        <span className="field-label">
                          <span>Open-Vocab Min Confidence</span>
                          <span className="mono">{pfMinConf.toFixed(2)}</span>
                        </span>
                        <input
                          type="range"
                          min={0.1}
                          max={0.9}
                          step={0.05}
                          disabled={isBusy}
                          value={pfMinConf}
                          onChange={(e) => setPfMinConf(Number(e.target.value))}
                        />
                      </label>
                    )}

                    {detectorModel === 'all_in_one' && (
                      <label className="field">
                        <span className="field-label">
                          <span>Hand Fallback Min Conf</span>
                          <span className="mono">{handTextConf.toFixed(2)}</span>
                        </span>
                        <input
                          type="range"
                          min={0.05}
                          max={0.5}
                          step={0.01}
                          disabled={isBusy || !includeHands || !includeHandTextFallback}
                          value={handTextConf}
                          onChange={(e) => setHandTextConf(Number(e.target.value))}
                        />
                      </label>
                    )}

                    <label className="checkbox-row">
                      <input
                        type="checkbox"
                        checked={useNms}
                        disabled={isBusy}
                        onChange={(e) => setUseNms(e.target.checked)}
                      />
                      <span>Use NMS ({useNms ? 'one-to-many + NMS' : 'OFF = NMS-free head'})</span>
                    </label>

                    {detectorModel === 'all_in_one' ? (
                      <>
                        <label className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={includeHandTextFallback}
                            disabled={isBusy || !includeHands}
                            onChange={(e) => setIncludeHandTextFallback(e.target.checked)}
                          />
                          <span>Text-prompt hand fallback (YOLOE-26s &ldquo;hand&rdquo;)</span>
                        </label>
                        <label className="checkbox-row">
                          <input
                            type="checkbox"
                            checked={drawHandSkeleton}
                            disabled={isBusy}
                            onChange={(e) => setDrawHandSkeleton(e.target.checked)}
                          />
                          <span>Draw MediaPipe 21-point hand skeleton</span>
                        </label>
                      </>
                    ) : (
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={includePeopleCheck}
                          disabled={isBusy}
                          onChange={(e) => setIncludePeopleCheck(e.target.checked)}
                        />
                        <span>Include human face &amp; hand counts (MediaPipe)</span>
                      </label>
                    )}

                    {(detectorModel === 'all_in_one' || detectorModel === 'hybrid') && (
                      <>
                        <label className="checkbox-row" style={{ gridColumn: 'span 2' }}>
                          <input
                            type="checkbox"
                            checked={hybridCocoPrimaryOnly}
                            disabled={isBusy}
                            onChange={(e) => setHybridCocoPrimaryOnly(e.target.checked)}
                          />
                          <span>
                            Let YOLO26n handle all 80 COCO classes (prevents duplicate person/car counts)
                          </span>
                        </label>

                        <label className="field">
                          <span className="field-label">
                            <span>Max Open-Vocab Box Size (% of frame)</span>
                            <span className="mono">{Math.round(hybridMaxAreaRatio * 100)}%</span>
                          </span>
                          <input
                            type="range"
                            min={0.3}
                            max={1.0}
                            step={0.05}
                            disabled={isBusy}
                            value={hybridMaxAreaRatio}
                            onChange={(e) => setHybridMaxAreaRatio(Number(e.target.value))}
                          />
                          <span style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                            Filters full-frame scene/event tags from open-vocab (100% = off)
                          </span>
                        </label>
                      </>
                    )}
                  </div>
                </div>
              )}
            </div>

            {quickRunning && (
              <div className="banner banner-info" style={{ marginBottom: quickSummary ? '14px' : '0' }}>
                <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <Loader2 size={16} className="spin" />
                  <span>
                    {quickStepLabel || 'Running sequential CPU pipeline…'} Active models swap one at a time (<span className="mono">MAX_ACTIVE_MODELS=1</span>).
                  </span>
                </span>
              </div>
            )}

            {quickSummary && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '8px' }}>
                  <strong style={{ fontSize: '14px' }}>What&apos;s in this image</strong>
                  <span className="tag mono">
                    {detectorDisplayLabel(quickSummary.detectorModel)} · conf &ge; {quickSummary.confThreshold}
                  </span>
                </div>

                <div className="grid-2">
                  {/* 1. Detected Objects */}
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px' }}>
                      <h3 className="panel-title">Detected Objects</h3>
                      {quickSummary.detection && (
                        <span className="tag mono">
                          {quickSummary.detection.detection_count} total · {quickSummary.detection.inference_ms} ms
                        </span>
                      )}
                    </div>
                    {Array.isArray(quickSummary.detection?.warnings) &&
                      quickSummary.detection.warnings.map((warnMsg, idx) => (
                        <div key={idx} className="banner banner-warn" style={{ marginBottom: '8px' }}>
                          {warnMsg}
                        </div>
                      ))}
                    {quickSummary.detectionError ? (
                      <div className="banner banner-danger">{quickSummary.detectionError}</div>
                    ) : quickGroupedObjects.length === 0 ? (
                      <div style={{ color: 'var(--text-secondary)', fontSize: '13px' }}>
                        0 objects passed confidence &ge; {quickSummary.confThreshold}. Try lowering the confidence threshold or switching the detector model above.
                      </div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                        {quickGroupedObjects.map((item) => {
                          const showSourceBadge =
                            quickSummary.detection?.detector_model === 'hybrid' ||
                            quickSummary.detection?.detector_model === 'all_in_one';
                          const sourceTag = showSourceBadge
                            ? formatSourceTag(item.sources)
                            : null;
                          return (
                            <div
                              key={item.className}
                              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}
                            >
                              <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                                <span
                                  className="swatch"
                                  style={{
                                    background: resolveLegendColorHex(
                                      quickSummary.detection?.class_colors,
                                      item.className
                                    ),
                                    borderRadius: '999px',
                                  }}
                                />
                                <span>{formatObjectCountLabel(item.className, item.count)}</span>
                                {sourceTag && (
                                  <span className="tag mono" style={{ fontSize: '10px' }}>
                                    {sourceTag}
                                  </span>
                                )}
                              </span>
                              <span className="pill pill-accent mono" style={{ fontSize: '11px' }}>
                                {item.maxConfidence == null
                                  ? 'landmark-detected'
                                  : `max ${(item.maxConfidence * 100).toFixed(1)}%`}
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {(() => {
                      const fc =
                        quickSummary.detection?.filtered_stats ||
                        quickSummary.detection?.hybrid_filtered_counts;
                      if (!fc) return null;
                      const parts = [];
                      const cocoDupes = fc.coco_primary_duplicates ?? fc.coco_duplicates ?? 0;
                      const oversized = fc.oversized_open_vocab ?? fc.oversized_boxes ?? 0;
                      const iouDupes = fc.iou_duplicates ?? 0;
                      if (cocoDupes > 0) {
                        parts.push(`${cocoDupes} COCO ${cocoDupes === 1 ? 'duplicate' : 'duplicates'}`);
                      }
                      if (oversized > 0) {
                        parts.push(`${oversized} oversized open-vocab ${oversized === 1 ? 'box' : 'boxes'}`);
                      }
                      if (iouDupes > 0) {
                        parts.push(`${iouDupes} IoU ${iouDupes === 1 ? 'duplicate' : 'duplicates'}`);
                      }
                      if (parts.length === 0) return null;
                      return (
                        <div style={{ marginTop: '8px', fontSize: '11px', color: 'var(--text-muted)' }}>
                          Filtered: {parts.join(', ')}
                        </div>
                      );
                    })()}

                    {quickSummary.detection?.include_low_conf && (
                      <div
                        style={{
                          marginTop: '12px',
                          paddingTop: '10px',
                          borderTop: '1px dashed var(--border-subtle)',
                          display: 'flex',
                          flexDirection: 'column',
                          gap: '8px',
                        }}
                      >
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                          <span style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-secondary)' }}>
                            Possible / Low-Confidence Background Objects ({quickSummary.detection.low_conf_count ?? 0})
                          </span>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => setShowLowConfList((prev) => !prev)}
                          >
                            {showLowConfList ? 'Hide list' : 'Show list'}
                          </button>
                        </div>

                        {showLowConfList && (
                          <>
                            <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
                              Lower-certainty detections for review &mdash; may include false guesses
                            </div>
                            {quickGroupedLowConf.length === 0 ? (
                              <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                                0 extra background objects in this low-confidence range.
                              </div>
                            ) : (
                              <div style={{ display: 'flex', flexDirection: 'column', gap: '5px', opacity: 0.9 }}>
                                {quickGroupedLowConf.map((item) => {
                                  const showSourceBadge =
                                    quickSummary.detection?.detector_model === 'hybrid' ||
                                    quickSummary.detection?.detector_model === 'all_in_one';
                                  const sourceTag = showSourceBadge
                                    ? formatSourceTag(item.sources)
                                    : null;
                                  return (
                                    <div
                                      key={`low-${item.className}`}
                                      style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', fontSize: '13px' }}
                                    >
                                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                                        <span
                                          className="swatch"
                                          style={{
                                            background: 'transparent',
                                            border: `1.5px dashed ${resolveLegendColorHex(
                                              quickSummary.detection?.class_colors,
                                              item.className
                                            )}`,
                                            borderRadius: '999px',
                                          }}
                                        />
                                        <span style={{ color: 'var(--text-secondary)' }}>
                                          {formatObjectCountLabel(item.className, item.count)}
                                        </span>
                                        {sourceTag && (
                                          <span className="tag mono" style={{ fontSize: '10px' }}>
                                            {sourceTag}
                                          </span>
                                        )}
                                      </span>
                                      <span className="pill mono" style={{ fontSize: '11px' }}>
                                        {item.maxConfidence == null
                                          ? 'landmark-detected'
                                          : `max ${(item.maxConfidence * 100).toFixed(1)}%`}
                                      </span>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </>
                        )}
                      </div>
                    )}
                  </div>

                  {/* 2. People Check */}
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px' }}>
                      <h3 className="panel-title">People Check</h3>
                      <span className="tag">human faces/hands only</span>
                    </div>
                    {!quickSummary.includePeopleCheck ? (
                      <div style={{ color: 'var(--text-secondary)', fontSize: '13px' }}>
                        Skipped &mdash; enable Human Faces / Human Hands above (or MediaPipe people check in Advanced Options) to scan faces and hands.
                      </div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                        <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
                          {quickSummary.faces && (
                            <span className="pill pill-accent mono">
                              {quickSummary.faces.face_count} {quickSummary.faces.face_count === 1 ? 'human face' : 'human faces'}
                            </span>
                          )}
                          {quickSummary.hands && (
                            <span className="pill pill-accent mono">
                              {quickSummary.hands.hand_count}{' '}
                              {quickSummary.hands.hand_count === 1 ? 'human hand' : 'human hands'}
                              {(quickSummary.hands.fallback_hand_count ?? 0) > 0
                                ? ` (${quickSummary.hands.mediapipe_hand_count ?? 0} MediaPipe + ${quickSummary.hands.fallback_hand_count} YOLOE)`
                                : ''}
                            </span>
                          )}
                        </div>
                        {quickSummary.facesError && (
                          <div className="banner banner-danger">Face check: {quickSummary.facesError}</div>
                        )}
                        {quickSummary.handsError && (
                          <div className="banner banner-danger">Hand check: {quickSummary.handsError}</div>
                        )}
                        <div style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                          {quickSummary.detectorModel === 'all_in_one'
                            ? 'Human faces and 21-point hand bounding boxes are marked directly onto the Annotated Output image.'
                            : 'Human faces/hands only (counted without modifying or blurring the annotated detection image).'}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 3. Scene Quality */}
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px' }}>
                      <h3 className="panel-title">Scene Quality</h3>
                      {quickVisRegion && (
                        <span
                          className={`pill ${
                            quickVisRegion.overall_status === 'clear'
                              ? 'pill-ok'
                              : quickVisRegion.overall_status === 'degraded'
                                ? 'pill-warn'
                                : 'pill-danger'
                          }`}
                        >
                          {quickVisRegion.overall_status}
                        </span>
                      )}
                    </div>
                    {quickSummary.visibilityError ? (
                      <div className="banner banner-danger">{quickSummary.visibilityError}</div>
                    ) : quickVisRegion ? (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', fontSize: '13px' }}>
                        <div className="mono" style={{ color: 'var(--text-secondary)' }}>
                          Sharpness (Laplacian): {quickVisRegion.laplacian_variance} · Brightness: {quickVisRegion.mean_brightness}
                        </div>
                        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                          {(quickVisRegion.issues?.length ?? 0) === 0 ? (
                            <span className="tag">No visibility issues flagged</span>
                          ) : (
                            quickVisRegion.issues.map((issue) => (
                              <span key={issue} className="tag mono">
                                {issue}
                              </span>
                            ))
                          )}
                        </div>
                      </div>
                    ) : (
                      <div style={{ color: 'var(--text-muted)', fontSize: '13px' }}>No visibility summary available.</div>
                    )}
                  </div>

                  {/* 4. Dominant Colours */}
                  <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                    <div className="panel-header" style={{ marginBottom: '8px' }}>
                      <h3 className="panel-title">Dominant Colours</h3>
                      <span className="tag">HSV top 3</span>
                    </div>
                    {quickSummary.colorError ? (
                      <div className="banner banner-danger">{quickSummary.colorError}</div>
                    ) : (quickSummary.color?.color_shares?.length ?? 0) === 0 ? (
                      <div style={{ color: 'var(--text-muted)', fontSize: '13px' }}>No colour breakdown available.</div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                        {quickSummary.color.color_shares.slice(0, 3).map((share) => (
                          <div
                            key={share.color}
                            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                          >
                            <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                              <span
                                className="swatch"
                                style={{ background: COLOR_SWATCHES[share.color] || '#94a3b8' }}
                              />
                              {share.color}
                            </span>
                            <span className="mono">{(share.fraction * 100).toFixed(1)}%</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}
          </section>

          {/* 5. Extra diagnostics (collapsed by default) */}
          <section className="panel">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px' }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setShowExtraDiagnostics((prev) => !prev)}
              >
                {showExtraDiagnostics
                  ? 'Hide Extra Diagnostics (Hand Landmarks, Visibility, Colour Filter)'
                  : 'Show Extra Diagnostics (Hand Landmarks, Visibility, Colour Filter)'}
              </button>
              {!showExtraDiagnostics && (
                <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>
                  Optional detailed tools collapsed to keep Image Lab focused.
                </span>
              )}
            </div>

            {showExtraDiagnostics && (
              <div style={{ marginTop: '14px' }}>
                <div className="panel-header">
                  <div className="mode-tabs" role="tablist" aria-label="Image Lab analysis modes">
                    {MODES.map((mode) => {
                      const Icon = mode.icon;
                      return (
                        <button
                          key={mode.id}
                          type="button"
                          role="tab"
                          aria-selected={activeMode === mode.id}
                          className={`mode-tab ${activeMode === mode.id ? 'active' : ''}`}
                          onClick={() => {
                            setError('');
                            setActiveMode(mode.id);
                          }}
                        >
                          <Icon size={14} />
                          {mode.label}
                        </button>
                      );
                    })}
                  </div>
                </div>

            {/* 1. Object Detection */}
            {activeMode === 'detection' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <DetectorSelector
                  detectorModel={detectorModel}
                  onChangeModel={handleModelSelection}
                  customClassesText={customClassesText}
                  onChangeCustomClasses={setCustomClassesText}
                  includeHybrid
                />

                <div className="controls-grid">
                  <label className="field">
                    <span className="field-label">
                      <span>Confidence Threshold</span>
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
                      {[320, 480, 640, 960, 1280].map((size) => (
                        <option key={size} value={size}>
                          {size} px
                        </option>
                      ))}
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

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isBusy}
                    onClick={handleRunDetection}
                  >
                    Run {detectorShortLabel(detectorModel)} Detection
                  </button>
                </div>

                {detectionResult && (
                  <>
                    <div className="grid-4">
                      <div className="stat-card">
                        <div className="stat-label">Detections</div>
                        <div className="stat-value mono">{detectionResult.detection_count}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Inference Time</div>
                        <div className="stat-value mono">{detectionResult.inference_ms} ms</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Model / Head</div>
                        <div className="stat-value mono" style={{ fontSize: '15px' }}>
                          {detectionResult.detector_model} · {detectionResult.used_nms ? 'NMS' : 'NMS-free'}
                        </div>
                        <div className="stat-sub mono">{detectionResult.device}</div>
                      </div>
                      <div className="stat-card" style={{ minWidth: 0 }}>
                        <div className="stat-label">Report ID</div>
                        <div
                          className="mono"
                          title={detectionResult.report_id}
                          style={{
                            fontSize: '12px',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {detectionResult.report_id}
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', alignItems: 'center' }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setVisScope('report_id');
                          setVisReportId(detectionResult.report_id);
                          setActiveMode('visibility');
                        }}
                      >
                        <Eye size={13} />
                        Inspect Detections in Visibility
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setColorSubMode('filter');
                          setFilterReportId(detectionResult.report_id);
                          setActiveMode('color');
                        }}
                      >
                        <Palette size={13} />
                        Filter Detections by Colour
                      </button>
                    </div>

                    {detectionResult.detection_count === 0 ? (
                      <div className="empty-state">
                        0 objects detected at confidence &ge; {confThreshold}.
                      </div>
                    ) : (
                      <div className="grid-2">
                        <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                          <div className="panel-header">
                            <h3 className="panel-title">Class Counts</h3>
                          </div>
                          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginBottom: '12px' }}>
                            {detectionChartData.map((entry) => (
                              <span key={entry.name} className="pill pill-accent mono">
                                {entry.name}: {entry.count}
                              </span>
                            ))}
                          </div>
                          <div style={{ width: '100%', height: 220 }}>
                            <ResponsiveContainer>
                              <BarChart data={detectionChartData}>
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
                        </div>

                        <div className="table-wrap">
                          <table className="data-table">
                            <thead>
                              <tr>
                                <th>#</th>
                                <th>Class</th>
                                <th>Confidence</th>
                                <th>Bounding Box (px)</th>
                              </tr>
                            </thead>
                            <tbody>
                              {detectionResult.detections.map((det, idx) => (
                                <tr key={`${det.class_id}-${idx}`}>
                                  <td className="mono">{idx + 1}</td>
                                  <td>{det.class_name}</td>
                                  <td className="mono">{(det.confidence * 100).toFixed(1)}%</td>
                                  <td className="mono" style={{ fontSize: '12px' }}>
                                    [{det.bbox.x1}, {det.bbox.y1}, {det.bbox.x2}, {det.bbox.y2}]
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {/* 2. Hand Landmarks */}
            {activeMode === 'hands' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div className="controls-grid">
                  <label className="field">
                    <span className="field-label">Max Hands (1–4)</span>
                    <input
                      className="input mono"
                      type="number"
                      min={1}
                      max={4}
                      value={numHands}
                      onChange={(e) => setNumHands(Number(e.target.value))}
                    />
                  </label>

                  <label className="field">
                    <span className="field-label">
                      <span>Hand Detection Conf</span>
                      <span className="mono">{handDetConf}</span>
                    </span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={handDetConf}
                      onChange={(e) => setHandDetConf(Number(e.target.value))}
                    />
                  </label>

                  <label className="field">
                    <span className="field-label">
                      <span>Hand Presence Conf</span>
                      <span className="mono">{handPresConf}</span>
                    </span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={handPresConf}
                      onChange={(e) => setHandPresConf(Number(e.target.value))}
                    />
                  </label>

                  <label className="field">
                    <span className="field-label">
                      <span>Fallback Conf (YOLOE box)</span>
                      <span className="mono">{handTabFallbackConf.toFixed(2)}</span>
                    </span>
                    <input
                      type="range"
                      min={0.05}
                      max={0.5}
                      step={0.01}
                      disabled={!includeYoloeHandFallback}
                      value={handTabFallbackConf}
                      onChange={(e) => setHandTabFallbackConf(Number(e.target.value))}
                    />
                  </label>

                  <label className="checkbox-row" style={{ gridColumn: 'span 2' }}>
                    <input
                      type="checkbox"
                      checked={includeYoloeHandFallback}
                      onChange={(e) => setIncludeYoloeHandFallback(e.target.checked)}
                    />
                    <span>Include blurred-hand box fallback (YOLOE-26s, no landmarks)</span>
                  </label>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isBusy}
                    onClick={handleRunHands}
                  >
                    Run Hand Landmarker
                  </button>
                </div>

                {handResult && (
                  <>
                    <div className="banner banner-warn">{handResult.caveat}</div>
                    {Array.isArray(handResult.warnings) &&
                      handResult.warnings.map((warnMsg, idx) => (
                        <div key={idx} className="banner banner-warn">
                          {warnMsg}
                        </div>
                      ))}
                    <div className="grid-4">
                      <div className="stat-card">
                        <div className="stat-label">MediaPipe (21-point landmarks)</div>
                        <div className="stat-value mono">{handResult.hand_count}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">YOLOE box-only</div>
                        <div className="stat-value mono">{handResult.fallback_hand_count ?? 0}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Inference Time</div>
                        <div className="stat-value mono">{handResult.inference_ms} ms</div>
                      </div>
                      <div className="stat-card" style={{ minWidth: 0 }}>
                        <div className="stat-label">Report ID</div>
                        <div
                          className="mono"
                          title={handResult.report_id}
                          style={{
                            fontSize: '12px',
                            overflow: 'hidden',
                            textOverflow: 'ellipsis',
                            whiteSpace: 'nowrap',
                          }}
                        >
                          {handResult.report_id}
                        </div>
                      </div>
                    </div>

                    {handResult.hand_count === 0 && (handResult.fallback_hand_count ?? 0) === 0 ? (
                      <div className="empty-state">No hands detected at current confidence settings.</div>
                    ) : (
                      <>
                        {handResult.hands.length > 0 && (
                          <div className="grid-2">
                            {handResult.hands.map((hand) => (
                              <div key={hand.hand_index} className="panel" style={{ background: 'var(--bg-inset)' }}>
                                <div className="panel-header">
                                  <strong>
                                    Hand #{hand.hand_index + 1} — {hand.handedness ?? 'Unknown'}{' '}
                                    {hand.handedness_score !== null
                                      ? `(${(hand.handedness_score * 100).toFixed(1)}%)`
                                      : ''}
                                  </strong>
                                  <span className="pill pill-accent mono">{hand.extended_count}/5 extended</span>
                                </div>
                                <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                                  {hand.fingers.map((f) => (
                                    <span
                                      key={f.finger}
                                      className={`pill mono ${
                                        f.status === 'extended'
                                          ? 'pill-ok'
                                          : f.status === 'curled'
                                            ? ''
                                            : 'pill-warn'
                                      }`}
                                    >
                                      {f.finger}: {f.status}
                                    </span>
                                  ))}
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        {(handResult.fallback_hand_boxes?.length ?? 0) > 0 && (
                          <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                            <div className="panel-header" style={{ marginBottom: '8px' }}>
                              <strong style={{ fontSize: '13px' }}>
                                YOLOE box-only fallback ({handResult.fallback_hand_boxes.length})
                              </strong>
                              <span className="tag">dashed boxes · no 21-point landmarks</span>
                            </div>
                            <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                              {handResult.fallback_hand_boxes.map((box, idx) => (
                                <div
                                  key={`fb-hand-${idx}`}
                                  style={{
                                    display: 'flex',
                                    justifyContent: 'space-between',
                                    alignItems: 'center',
                                    gap: '8px',
                                    fontSize: '12px',
                                  }}
                                >
                                  <span className="mono">
                                    hand {(box.confidence * 100).toFixed(1)}% ? · [{box.bbox.x1}, {box.bbox.y1}, {box.bbox.x2}, {box.bbox.y2}]
                                  </span>
                                  <span className="tag mono">box-only</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}
                      </>
                    )}
                  </>
                )}
              </div>
            )}

            {/* 4. Visibility Assessment */}
            {activeMode === 'visibility' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div className="controls-grid">
                  <label className="field">
                    <span className="field-label">Target Scope</span>
                    <select
                      className="select"
                      value={visScope}
                      onChange={(e) => setVisScope(e.target.value)}
                    >
                      <option value="full_image">Full Image</option>
                      <option value="roi_bbox">Custom ROI Box</option>
                      <option value="report_id">Saved Image Detection Report</option>
                    </select>
                  </label>

                  {visScope === 'report_id' && (
                    <label className="field" style={{ gridColumn: 'span 2' }}>
                      <span className="field-label">Source image_detection Report</span>
                      <select
                        className="select mono"
                        value={visReportId}
                        onChange={(e) => setVisReportId(e.target.value)}
                        disabled={reportsForSelectedMedia.length === 0}
                      >
                        {reportsForSelectedMedia.length === 0 ? (
                          <option value="">No image_detection report for this image yet</option>
                        ) : (
                          reportsForSelectedMedia.map((rep) => (
                            <option key={rep.report_id} value={rep.report_id}>
                              {rep.report_id.slice(0, 12)}… ({rep.summary?.detection_count ?? 0} detections)
                            </option>
                          ))
                        )}
                      </select>
                    </label>
                  )}

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={isBusy || (visScope === 'report_id' && !visReportId)}
                    onClick={handleRunVisibility}
                  >
                    Run Visibility Assessment
                  </button>
                </div>

                {visScope === 'roi_bbox' && (
                  <RoiInputs
                    roi={visRoi}
                    onChange={setVisRoi}
                    imageWidth={selectedMedia.metadata?.width}
                    imageHeight={selectedMedia.metadata?.height}
                  />
                )}

                {visibilityResult && (
                  <>
                    {visibilityResult.notes?.map((note, idx) => (
                      <div key={idx} className="banner banner-warn">
                        {note}
                      </div>
                    ))}
                    {visibilityResult.results.length === 0 ? (
                      <div className="empty-state">No regions evaluated in this report.</div>
                    ) : (
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Region</th>
                              <th>Status</th>
                              <th>Size (px)</th>
                              <th>Laplacian Var</th>
                              <th>Brightness</th>
                              <th>Contrast Std</th>
                              <th>Edge Density</th>
                              <th>Uniform Ratio</th>
                              <th>Obstruction</th>
                              <th>Issues</th>
                            </tr>
                          </thead>
                          <tbody>
                            {visibilityResult.results.map((r, idx) => (
                              <tr key={`${r.label}-${idx}`}>
                                <td>{r.label}</td>
                                <td>
                                  <span
                                    className={`pill ${
                                      r.overall_status === 'clear'
                                        ? 'pill-ok'
                                        : r.overall_status === 'degraded'
                                          ? 'pill-warn'
                                          : 'pill-danger'
                                    }`}
                                  >
                                    {r.overall_status}
                                  </span>
                                </td>
                                <td className="mono">{r.width_px} × {r.height_px}</td>
                                <td className="mono">{r.laplacian_variance}</td>
                                <td className="mono">{r.mean_brightness}</td>
                                <td className="mono">{r.contrast_std}</td>
                                <td className="mono">{r.edge_density}</td>
                                <td className="mono">{r.uniform_patch_ratio}</td>
                                <td className="mono">{r.obstruction_suspected ? 'Suspected' : 'No'}</td>
                                <td>
                                  {r.issues.length === 0 ? (
                                    <span className="tag">none</span>
                                  ) : (
                                    <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                                      {r.issues.map((issue) => (
                                        <span key={issue} className="tag mono">
                                          {issue}
                                        </span>
                                      ))}
                                    </div>
                                  )}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}

            {/* 5. Colour Analysis & Filter */}
            {activeMode === 'color' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div className="mode-tabs">
                  <button
                    type="button"
                    className={`mode-tab ${colorSubMode === 'analyze' ? 'active' : ''}`}
                    onClick={() => setColorSubMode('analyze')}
                  >
                    Analyze Image / ROI Colour
                  </button>
                  <button
                    type="button"
                    className={`mode-tab ${colorSubMode === 'filter' ? 'active' : ''}`}
                    onClick={() => setColorSubMode('filter')}
                  >
                    Filter Detection Report by Colour
                  </button>
                </div>

                {colorSubMode === 'analyze' ? (
                  <>
                    <div className="controls-grid">
                      <label className="checkbox-row">
                        <input
                          type="checkbox"
                          checked={colorUseRoi}
                          onChange={(e) => setColorUseRoi(e.target.checked)}
                        />
                        <span>Use Custom ROI Box</span>
                      </label>

                      <label className="field">
                        <span className="field-label">Top-K Colours (1–5)</span>
                        <input
                          className="input mono"
                          type="number"
                          min={1}
                          max={5}
                          value={colorTopK}
                          onChange={(e) => setColorTopK(Number(e.target.value))}
                        />
                      </label>

                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={isBusy}
                        onClick={handleRunColorAnalyze}
                      >
                        Analyze HSV Colour
                      </button>
                    </div>

                    {colorUseRoi && (
                      <RoiInputs
                        roi={colorRoi}
                        onChange={setColorRoi}
                        imageWidth={selectedMedia.metadata?.width}
                        imageHeight={selectedMedia.metadata?.height}
                      />
                    )}

                    {colorResult && (
                      <>
                        <div className="banner banner-warn">{colorResult.approximate_note}</div>
                        <div className="grid-2">
                          <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '12px' }}>
                              <span
                                className="swatch"
                                style={{
                                  width: '18px',
                                  height: '18px',
                                  background: COLOR_SWATCHES[colorResult.dominant_color] || '#94a3b8',
                                }}
                              />
                              <strong>Dominant Colour: {colorResult.dominant_color}</strong>
                            </div>
                            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                              {colorResult.color_shares.map((share) => (
                                <div
                                  key={share.color}
                                  style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                                >
                                  <span style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                                    <span
                                      className="swatch"
                                      style={{ background: COLOR_SWATCHES[share.color] || '#94a3b8' }}
                                    />
                                    {share.color}
                                  </span>
                                  <span className="mono">{(share.fraction * 100).toFixed(1)}%</span>
                                </div>
                              ))}
                            </div>
                          </div>

                          <div className="panel" style={{ background: 'var(--bg-inset)', height: 220 }}>
                            <ResponsiveContainer>
                              <BarChart data={colorChartData}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#233142" />
                                <XAxis dataKey="color" stroke="#92a4b8" fontSize={12} />
                                <YAxis unit="%" stroke="#92a4b8" fontSize={12} />
                                <Tooltip
                                  contentStyle={{
                                    background: '#111821',
                                    border: '1px solid #32465e',
                                    color: '#e6edf5',
                                  }}
                                />
                                <Bar dataKey="pct" radius={[4, 4, 0, 0]}>
                                  {colorChartData.map((entry) => (
                                    <Cell
                                      key={entry.color}
                                      fill={COLOR_SWATCHES[entry.color] || '#22d3ee'}
                                    />
                                  ))}
                                </Bar>
                              </BarChart>
                            </ResponsiveContainer>
                          </div>
                        </div>
                      </>
                    )}
                  </>
                ) : (
                  <>
                    <div className="controls-grid">
                      <label className="field">
                        <span className="field-label">Source image_detection Report</span>
                        <select
                          className="select mono"
                          value={filterReportId}
                          onChange={(e) => setFilterReportId(e.target.value)}
                          disabled={reportsForSelectedMedia.length === 0}
                        >
                          {reportsForSelectedMedia.length === 0 ? (
                            <option value="">Run Object Detection first</option>
                          ) : (
                            reportsForSelectedMedia.map((rep) => (
                              <option key={rep.report_id} value={rep.report_id}>
                                {rep.report_id.slice(0, 12)}… ({rep.summary?.detection_count ?? 0} detections)
                              </option>
                            ))
                          )}
                        </select>
                      </label>

                      <label className="field">
                        <span className="field-label">Target Colour</span>
                        <select
                          className="select"
                          value={targetColor}
                          onChange={(e) => setTargetColor(e.target.value)}
                        >
                          {SUPPORTED_COLORS.map((c) => (
                            <option key={c} value={c}>
                              {c}
                            </option>
                          ))}
                        </select>
                      </label>

                      <label className="field">
                        <span className="field-label">Class Filter (optional CSV)</span>
                        <input
                          className="input"
                          type="text"
                          placeholder="e.g. car, truck"
                          value={classFilterText}
                          onChange={(e) => setClassFilterText(e.target.value)}
                        />
                      </label>

                      <label className="field">
                        <span className="field-label">
                          <span>Min Colour Fraction</span>
                          <span className="mono">{minColorFraction}</span>
                        </span>
                        <input
                          type="range"
                          min={0.05}
                          max={0.95}
                          step={0.05}
                          value={minColorFraction}
                          onChange={(e) => setMinColorFraction(Number(e.target.value))}
                        />
                      </label>

                      <button
                        type="button"
                        className="btn btn-primary"
                        disabled={isBusy || !filterReportId}
                        onClick={handleRunColorFilter}
                      >
                        Filter Detections
                      </button>
                    </div>

                    {colorFilterResult && (
                      <>
                        <div className="banner banner-warn">{colorFilterResult.approximate_note}</div>
                        <div className="grid-4">
                          <div className="stat-card">
                            <div className="stat-label">Inspected</div>
                            <div className="stat-value mono">{colorFilterResult.total_inspected}</div>
                          </div>
                          <div className="stat-card">
                            <div className="stat-label">Matches ({colorFilterResult.target_color})</div>
                            <div className="stat-value mono">{colorFilterResult.match_count}</div>
                          </div>
                        </div>

                        {colorFilterResult.match_count === 0 ? (
                          <div className="empty-state">
                            No inspected detections met &ge; {(minColorFraction * 100).toFixed(0)}%{' '}
                            {colorFilterResult.target_color}.
                          </div>
                        ) : (
                          <div className="table-wrap">
                            <table className="data-table">
                              <thead>
                                <tr>
                                  <th>Class</th>
                                  <th>Confidence</th>
                                  <th>Dominant</th>
                                  <th>Target Share</th>
                                  <th>BBox (px)</th>
                                </tr>
                              </thead>
                              <tbody>
                                {colorFilterResult.matches.map((m, idx) => (
                                  <tr key={idx}>
                                    <td>{m.class_name}</td>
                                    <td className="mono">{(m.confidence * 100).toFixed(1)}%</td>
                                    <td>
                                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: '6px' }}>
                                        <span
                                          className="swatch"
                                          style={{ background: COLOR_SWATCHES[m.dominant_color] || '#94a3b8' }}
                                        />
                                        {m.dominant_color}
                                      </span>
                                    </td>
                                    <td className="mono">{(m.target_color_fraction * 100).toFixed(1)}%</td>
                                    <td className="mono" style={{ fontSize: '12px' }}>
                                      [{m.bbox.x1}, {m.bbox.y1}, {m.bbox.x2}, {m.bbox.y2}]
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </>
                    )}
                  </>
                )}
              </div>
            )}
              </div>
            )}
          </section>
        </>
      )}
    </>
  );
}
