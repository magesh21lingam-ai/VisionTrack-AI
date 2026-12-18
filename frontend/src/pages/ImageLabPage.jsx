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
  ScanFace,
  Upload,
} from 'lucide-react';
import {
  analyzeColor,
  analyzeFaces,
  analyzeHands,
  analyzeImage,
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
import { COLOR_SWATCHES, SUPPORTED_COLORS, formatDimensions } from '../utils/formatters';

const MODES = [
  { id: 'detection', label: 'Object Detection', icon: Box },
  { id: 'face', label: 'Face & Privacy', icon: ScanFace },
  { id: 'hands', label: 'Hand Landmarks', icon: Hand },
  { id: 'visibility', label: 'Visibility', icon: Eye },
  { id: 'color', label: 'Colour & Filter', icon: Palette },
];

export default function ImageLabPage({ selectedMediaId, onSelectMediaId, onRefreshHealth }) {
  const [images, setImages] = useState([]);
  const [detectionReports, setDetectionReports] = useState([]);
  const [activeMode, setActiveMode] = useState('detection');
  const [fullSize, setFullSize] = useState(false);

  const [loadingMedia, setLoadingMedia] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  // Mode results
  const [detectionResult, setDetectionResult] = useState(null);
  const [faceResult, setFaceResult] = useState(null);
  const [handResult, setHandResult] = useState(null);
  const [visibilityResult, setVisibilityResult] = useState(null);
  const [colorResult, setColorResult] = useState(null);
  const [colorFilterResult, setColorFilterResult] = useState(null);

  // Detection params
  const [detectorModel, setDetectorModel] = useState('yolo26n');
  const [customClassesText, setCustomClassesText] = useState('person, hand, gold coin, wristwatch');
  const [confTouched, setConfTouched] = useState(false);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [imgsz, setImgsz] = useState(640);
  const [useNms, setUseNms] = useState(false);

  // Face params
  const [faceConf, setFaceConf] = useState(0.5);
  const [blurFaces, setBlurFaces] = useState(true);
  const [blurStyle, setBlurStyle] = useState('gaussian');
  const [blurStrength, setBlurStrength] = useState(31);

  // Hand params
  const [numHands, setNumHands] = useState(2);
  const [handDetConf, setHandDetConf] = useState(0.5);
  const [handPresConf, setHandPresConf] = useState(0.5);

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

      if (!selectedMediaId && imageItems.length > 0) {
        onSelectMediaId(imageItems[0].media_id);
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

  // Clear stale mode outputs when switching selected image
  useEffect(() => {
    setDetectionResult(null);
    setFaceResult(null);
    setHandResult(null);
    setVisibilityResult(null);
    setColorResult(null);
    setColorFilterResult(null);
    setError('');
    if (selectedMedia?.metadata?.width && selectedMedia?.metadata?.height) {
      const defaultBox = {
        x1: 0,
        y1: 0,
        x2: Math.min(200, selectedMedia.metadata.width),
        y2: Math.min(200, selectedMedia.metadata.height),
      };
      setVisRoi(defaultBox);
      setColorRoi(defaultBox);
    }
  }, [selectedMediaId, selectedMedia]);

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

  const handleRunDetection = () => {
    const parsedClasses = parseCustomClassesInput(customClassesText);
    if (detectorModel === 'yoloe26s' && parsedClasses.length === 0) {
      setError('Enter at least 1 comma-separated custom class prompt for YOLOE-26s.');
      return;
    }
    runAnalysis(async () => {
      const payload = {
        media_id: selectedMediaId,
        conf_threshold: Number(confThreshold),
        imgsz: Number(imgsz),
        use_nms: useNms,
        detector_model: detectorModel,
      };
      if (detectorModel === 'yoloe26s') {
        payload.custom_classes = parsedClasses;
      }
      const res = await analyzeImage(payload);
      setDetectionResult(res);
      await loadLabOptions();
      setVisReportId(res.report_id);
      setFilterReportId(res.report_id);
    });
  };

  const handleRunFace = () =>
    runAnalysis(async () => {
      const res = await analyzeFaces({
        media_id: selectedMediaId,
        min_detection_confidence: Number(faceConf),
        blur_faces: blurFaces,
        blur_style: blurStyle,
        blur_strength: Number(blurStrength),
        save_annotated: true,
      });
      setFaceResult(res);
    });

  const handleRunHands = () =>
    runAnalysis(async () => {
      const res = await analyzeHands({
        media_id: selectedMediaId,
        num_hands: Number(numHands),
        min_hand_detection_confidence: Number(handDetConf),
        min_hand_presence_confidence: Number(handPresConf),
        save_annotated: true,
      });
      setHandResult(res);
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
    if (activeMode === 'face') return faceResult?.annotated_url || null;
    if (activeMode === 'hands') return handResult?.annotated_url || null;
    if (activeMode === 'color' && colorSubMode === 'filter') {
      return colorFilterResult?.annotated_url || null;
    }
    return null;
  }, [activeMode, colorSubMode, detectionResult, faceResult, handResult, colorFilterResult]);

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
            disabled={uploading || running}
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
                images.map((img) => (
                  <option key={img.media_id} value={img.media_id}>
                    {img.original_filename} ({formatDimensions(img.metadata)}) · {img.media_id.slice(0, 8)}
                  </option>
                ))
              )}
            </select>
          </label>

          <div className="field">
            <span className="field-label">Source Info</span>
            <div className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              {selectedMedia
                ? `${formatDimensions(selectedMedia.metadata)} · ${selectedMedia.media_id.slice(0, 12)}…`
                : 'Select or upload an image'}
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
          {/* Side-by-side viewer */}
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
                  <span className="mono">{activeAnnotatedUrl ? 'Generated' : 'Run a visual mode'}</span>
                </div>
                <div className={`viewer-frame ${fullSize ? 'full-height' : ''}`}>
                  {activeAnnotatedUrl ? (
                    <img src={resolveFileUrl(activeAnnotatedUrl)} alt="Annotated analysis output" />
                  ) : (
                    <span style={{ color: 'var(--text-muted)', fontSize: '13px', padding: '16px', textAlign: 'center' }}>
                      {activeMode === 'visibility'
                        ? 'Visibility Assessment returns numeric quality diagnostics below.'
                        : activeMode === 'color' && colorSubMode === 'analyze'
                          ? 'Colour Analysis returns HSV colour shares below.'
                          : 'Run analysis below to generate an annotated output image.'}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* Mode selector + controls */}
          <section className="panel">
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
                  onChangeModel={(nextModel) => {
                    setDetectorModel(nextModel);
                    if (!confTouched) {
                      setConfThreshold(nextModel === 'yoloe26s' ? 0.3 : 0.25);
                    }
                  }}
                  customClassesText={customClassesText}
                  onChangeCustomClasses={setCustomClassesText}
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
                      {[320, 480, 640, 960].map((size) => (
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
                    <span>
                      Use NMS ({useNms ? 'one-to-many + NMS' : 'OFF = NMS-free one-to-one head'})
                    </span>
                  </label>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={running}
                    onClick={handleRunDetection}
                  >
                    Run {detectorModel === 'yoloe26s' ? 'YOLOE-26s' : 'YOLO26n'} Detection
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
                      <div className="stat-card">
                        <div className="stat-label">Report ID</div>
                        <div className="mono" style={{ fontSize: '12px', wordBreak: 'break-all' }}>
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
                        0 COCO objects detected at confidence &ge; {confThreshold}.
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

            {/* 2. Face Detection & Privacy Blur */}
            {activeMode === 'face' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
                <div className="controls-grid">
                  <label className="field">
                    <span className="field-label">
                      <span>Min Detection Confidence</span>
                      <span className="mono">{faceConf}</span>
                    </span>
                    <input
                      type="range"
                      min={0.1}
                      max={0.95}
                      step={0.05}
                      value={faceConf}
                      onChange={(e) => setFaceConf(Number(e.target.value))}
                    />
                  </label>

                  <label className="checkbox-row">
                    <input
                      type="checkbox"
                      checked={blurFaces}
                      onChange={(e) => setBlurFaces(e.target.checked)}
                    />
                    <span>Apply Privacy Blur</span>
                  </label>

                  <label className="field">
                    <span className="field-label">Blur Style</span>
                    <select
                      className="select"
                      value={blurStyle}
                      disabled={!blurFaces}
                      onChange={(e) => setBlurStyle(e.target.value)}
                    >
                      <option value="gaussian">Gaussian</option>
                      <option value="pixelate">Pixelate</option>
                    </select>
                  </label>

                  <label className="field">
                    <span className="field-label">
                      <span>Odd Blur Strength</span>
                      <span className="mono">{blurStrength}</span>
                    </span>
                    <input
                      type="range"
                      min={3}
                      max={151}
                      step={2}
                      disabled={!blurFaces}
                      value={blurStrength}
                      onChange={(e) => setBlurStrength(Number(e.target.value))}
                    />
                  </label>

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={running}
                    onClick={handleRunFace}
                  >
                    Run Face Analysis
                  </button>
                </div>

                {faceResult && (
                  <>
                    <div className="banner banner-warn">{faceResult.caveat}</div>
                    <div className="grid-4">
                      <div className="stat-card">
                        <div className="stat-label">Faces Detected</div>
                        <div className="stat-value mono">{faceResult.face_count}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Inference Time</div>
                        <div className="stat-value mono">{faceResult.inference_ms} ms</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Privacy Blur</div>
                        <div className="stat-value mono" style={{ fontSize: '15px' }}>
                          {faceResult.blurred ? `Yes (${faceResult.blur_style})` : 'No'}
                        </div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Report ID</div>
                        <div className="mono" style={{ fontSize: '12px', wordBreak: 'break-all' }}>
                          {faceResult.report_id}
                        </div>
                      </div>
                    </div>

                    {faceResult.face_count === 0 ? (
                      <div className="empty-state">No faces detected at current confidence threshold.</div>
                    ) : (
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>#</th>
                              <th>Confidence</th>
                              <th>Bounding Box (px)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {faceResult.faces.map((face, idx) => (
                              <tr key={idx}>
                                <td className="mono">{idx + 1}</td>
                                <td className="mono">
                                  {face.score !== null ? `${(face.score * 100).toFixed(1)}%` : '—'}
                                </td>
                                <td className="mono" style={{ fontSize: '12px' }}>
                                  [{face.bbox.x1}, {face.bbox.y1}, {face.bbox.x2}, {face.bbox.y2}]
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

            {/* 3. Hand Landmarks */}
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

                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={running}
                    onClick={handleRunHands}
                  >
                    Run Hand Landmarker
                  </button>
                </div>

                {handResult && (
                  <>
                    <div className="banner banner-warn">{handResult.caveat}</div>
                    <div className="grid-4">
                      <div className="stat-card">
                        <div className="stat-label">Hands Detected</div>
                        <div className="stat-value mono">{handResult.hand_count}</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Inference Time</div>
                        <div className="stat-value mono">{handResult.inference_ms} ms</div>
                      </div>
                      <div className="stat-card">
                        <div className="stat-label">Report ID</div>
                        <div className="mono" style={{ fontSize: '12px', wordBreak: 'break-all' }}>
                          {handResult.report_id}
                        </div>
                      </div>
                    </div>

                    {handResult.hand_count === 0 ? (
                      <div className="empty-state">No hands detected at current confidence settings.</div>
                    ) : (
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
                    disabled={running || (visScope === 'report_id' && !visReportId)}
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
                        disabled={running}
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
                        disabled={running || !filterReportId}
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
          </section>
        </>
      )}
    </>
  );
}
