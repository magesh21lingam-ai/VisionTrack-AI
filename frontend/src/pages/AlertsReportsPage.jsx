import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  Download,
  FileJson,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  XCircle,
} from 'lucide-react';
import {
  formatApiError,
  getEnhancementStatus,
  getReport,
  getThreatAlert,
  getThreatConfig,
  listMedia,
  listReports,
  listThreatAlerts,
  requestEnhancement,
  resolveFileUrl,
  reviewThreatAlert,
  scanReportForThreats,
} from '../api/client';
import { formatTimestamp } from '../utils/formatters';

const REPORT_TYPES = [
  '',
  'image_detection',
  'video_detection',
  'video_tracking',
  'target_tracking',
  'visibility_assessment',
  'color_filter',
  'face_detection',
  'hand_landmarks',
];

function alertPillClass(status) {
  if (status === 'confirmed') return 'pill-danger';
  if (status === 'dismissed') return 'pill-ok';
  return 'pill-warn';
}

export default function AlertsReportsPage({ initialReportId = '' }) {
  const [subTab, setSubTab] = useState(initialReportId ? 'reports' : 'threats');
  const [error, setError] = useState('');

  // Threat state
  const [threatConfig, setThreatConfig] = useState(null);
  const [scannableReports, setScannableReports] = useState([]);
  const [scanReportId, setScanReportId] = useState('');
  const [customWatchlist, setCustomWatchlist] = useState('');
  const [minConfidence, setMinConfidence] = useState(0.4);
  const [scanSummary, setScanSummary] = useState(null);
  const [scanning, setScanning] = useState(false);

  const [alerts, setAlerts] = useState([]);
  const [alertsTotal, setAlertsTotal] = useState(0);
  const [alertStatusFilter, setAlertStatusFilter] = useState('');
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [reviewerName, setReviewerName] = useState('');
  const [reviewNote, setReviewNote] = useState('');
  const [reviewing, setReviewing] = useState(false);

  // Reports browser state
  const [reports, setReports] = useState([]);
  const [reportsTotal, setReportsTotal] = useState(0);
  const [reportTypeFilter, setReportTypeFilter] = useState('');
  const [reportsOffset, setReportsOffset] = useState(0);
  const [activeReport, setActiveReport] = useState(null);
  const [loadingReports, setLoadingReports] = useState(false);

  // Enhancement status state
  const [enhancementStatus, setEnhancementStatus] = useState(null);
  const [enhImages, setEnhImages] = useState([]);
  const [enhMediaId, setEnhMediaId] = useState('');
  const [enhMode, setEnhMode] = useState('super_resolution');
  const [enhFeedback, setEnhFeedback] = useState('');

  const loadThreatsData = useCallback(async () => {
    setError('');
    try {
      const [cfg, imgReps, vidReps, alertsRes] = await Promise.all([
        getThreatConfig(),
        listReports({ limit: 50, offset: 0, reportType: 'image_detection' }),
        listReports({ limit: 50, offset: 0, reportType: 'video_detection' }),
        listThreatAlerts({
          limit: 50,
          offset: 0,
          status: alertStatusFilter || null,
        }),
      ]);
      setThreatConfig(cfg);
      const combined = [...(imgReps.items ?? []), ...(vidReps.items ?? [])].sort((a, b) =>
        (b.created_at || '').localeCompare(a.created_at || '')
      );
      setScannableReports(combined);
      setScanReportId((prev) =>
        combined.some((r) => r.report_id === prev) ? prev : combined[0]?.report_id || ''
      );
      setAlerts(alertsRes.items ?? []);
      setAlertsTotal(alertsRes.total ?? 0);
    } catch (err) {
      setError(formatApiError(err));
    }
  }, [alertStatusFilter]);

  const loadReportsData = useCallback(async () => {
    setLoadingReports(true);
    setError('');
    try {
      const data = await listReports({
        limit: 10,
        offset: reportsOffset,
        reportType: reportTypeFilter || null,
      });
      setReports(data.items ?? []);
      setReportsTotal(data.total ?? 0);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoadingReports(false);
    }
  }, [reportsOffset, reportTypeFilter]);

  const loadEnhancementData = useCallback(async () => {
    setError('');
    try {
      const [statusData, mediaData] = await Promise.all([
        getEnhancementStatus(),
        listMedia({ limit: 50, offset: 0, mediaType: 'image' }),
      ]);
      setEnhancementStatus(statusData);
      const imgs = mediaData.items ?? [];
      setEnhImages(imgs);
      if (!enhMediaId && imgs.length > 0) setEnhMediaId(imgs[0].media_id);
    } catch (err) {
      setError(formatApiError(err));
    }
  }, [enhMediaId]);

  useEffect(() => {
    loadThreatsData();
    loadEnhancementData();
  }, [loadThreatsData, loadEnhancementData]);

  useEffect(() => {
    loadReportsData();
  }, [loadReportsData]);

  useEffect(() => {
    if (!initialReportId) return;
    setSubTab('reports');
    getReport(initialReportId)
      .then((rep) => setActiveReport(rep))
      .catch((err) => setError(formatApiError(err)));
  }, [initialReportId]);

  const handleScanReport = async () => {
    if (!scanReportId) return;
    setScanning(true);
    setError('');
    try {
      const watchlist = customWatchlist
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await scanReportForThreats(scanReportId, {
        watchlist_classes: watchlist.length > 0 ? watchlist : null,
        min_confidence: Number(minConfidence),
      });
      setScanSummary(res);
      await loadThreatsData();
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setScanning(false);
    }
  };

  const handleInspectAlert = async (alertId) => {
    setError('');
    try {
      const detail = await getThreatAlert(alertId);
      setSelectedAlert(detail);
      setReviewNote(detail.review_note || '');
    } catch (err) {
      setError(formatApiError(err));
    }
  };

  const handleReviewDecision = async (decision) => {
    if (!selectedAlert) return;
    if (!reviewerName.trim()) {
      setError('Reviewer name is required before submitting a verification decision.');
      return;
    }
    setReviewing(true);
    setError('');
    try {
      const updated = await reviewThreatAlert(selectedAlert.alert_id, {
        decision,
        reviewer_name: reviewerName.trim(),
        review_note: reviewNote.trim() || null,
      });
      setSelectedAlert(updated);
      await loadThreatsData();
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setReviewing(false);
    }
  };

  const handleInspectReport = async (reportId) => {
    setError('');
    try {
      const full = await getReport(reportId);
      setActiveReport(full);
    } catch (err) {
      setError(formatApiError(err));
    }
  };

  const handleTestEnhancement = async () => {
    if (!enhMediaId) return;
    setEnhFeedback('');
    try {
      await requestEnhancement({ media_id: enhMediaId, mode: enhMode });
    } catch (err) {
      setEnhFeedback(formatApiError(err));
    }
  };

  const reportMediaUrl = useMemo(() => {
    if (!activeReport) return null;
    return activeReport.annotated_url || activeReport.output_url || null;
  }, [activeReport]);

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Alerts, Reports &amp; Enhancement</h1>
          <p className="page-desc">
            Human-verified potential threat alerts, persisted JSON report archive, and optional enhancement status.
          </p>
        </div>
        <button
          type="button"
          className="btn"
          onClick={() => {
            loadThreatsData();
            loadReportsData();
            loadEnhancementData();
          }}
        >
          <RefreshCw size={14} />
          Refresh All
        </button>
      </div>

      <div className="mode-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'threats'}
          className={`mode-tab ${subTab === 'threats' ? 'active' : ''}`}
          onClick={() => setSubTab('threats')}
        >
          <ShieldAlert size={14} />
          Threat Review Queue ({alertsTotal})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'reports'}
          className={`mode-tab ${subTab === 'reports' ? 'active' : ''}`}
          onClick={() => setSubTab('reports')}
        >
          <FileJson size={14} />
          Reports Browser ({reportsTotal})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subTab === 'enhancement'}
          className={`mode-tab ${subTab === 'enhancement' ? 'active' : ''}`}
          onClick={() => setSubTab('enhancement')}
        >
          <Sparkles size={14} />
          Enhancement Status
        </button>
      </div>

      {error && <div className="banner banner-danger">{error}</div>}

      {/* 1. Threat Review Queue */}
      {subTab === 'threats' && (
        <>
          {threatConfig && (
            <div className="banner banner-warn">
              <div>
                <strong>Human Verification Required:</strong> {threatConfig.caveat}
                <div className="mono" style={{ fontSize: '12px', marginTop: '4px' }}>
                  Default COCO watchlist: {threatConfig.default_watchlist_classes.join(', ')}
                </div>
              </div>
            </div>
          )}

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Scan Detection Report for Potential Alerts</h2>
            </div>
            <div className="controls-grid">
              <label className="field" style={{ gridColumn: 'span 2' }}>
                <span className="field-label">Detection Report (`image_detection` / `video_detection`)</span>
                <select
                  className="select mono"
                  value={scanReportId}
                  onChange={(e) => setScanReportId(e.target.value)}
                  disabled={scannableReports.length === 0}
                >
                  {scannableReports.length === 0 ? (
                    <option value="">Run image or video detection first</option>
                  ) : (
                    scannableReports.map((rep) => (
                      <option key={rep.report_id} value={rep.report_id}>
                        {rep.report_id.slice(0, 12)}… · {rep.report_type} · {formatTimestamp(rep.created_at)}
                      </option>
                    ))
                  )}
                </select>
              </label>

              <label className="field">
                <span className="field-label">Custom Watchlist (optional CSV)</span>
                <input
                  className="input"
                  type="text"
                  placeholder="Default: knife, scissors, baseball bat"
                  value={customWatchlist}
                  onChange={(e) => setCustomWatchlist(e.target.value)}
                />
              </label>

              <label className="field">
                <span className="field-label">Min Confidence</span>
                <input
                  className="input mono"
                  type="number"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={minConfidence}
                  onChange={(e) => setMinConfidence(Number(e.target.value))}
                />
              </label>

              <button
                type="button"
                className="btn btn-primary"
                disabled={!scanReportId || scanning}
                onClick={handleScanReport}
              >
                {scanning ? 'Scanning…' : 'Scan Report'}
              </button>
            </div>

            {scanSummary && (
              <div className="banner banner-info" style={{ marginTop: '12px' }}>
                <span>
                  Scan complete: <strong>{scanSummary.created_count}</strong> new pending alerts created,{' '}
                  <strong>{scanSummary.skipped_existing_count}</strong> existing alerts deduplicated.
                </span>
              </div>
            )}
          </section>

          <div className="grid-2">
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Persisted Alerts</h2>
                <select
                  className="select"
                  style={{ width: 'auto' }}
                  value={alertStatusFilter}
                  onChange={(e) => setAlertStatusFilter(e.target.value)}
                >
                  <option value="">All statuses</option>
                  <option value="pending">Pending</option>
                  <option value="confirmed">Confirmed</option>
                  <option value="dismissed">Dismissed</option>
                </select>
              </div>

              {alerts.length === 0 ? (
                <div className="empty-state">
                  No threat alerts found. Scan an image or video detection report above.
                </div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Class</th>
                        <th>Conf</th>
                        <th>Status</th>
                        <th>Frame</th>
                        <th>Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {alerts.map((al) => (
                        <tr key={al.alert_id}>
                          <td>{al.class_name}</td>
                          <td className="mono">{(al.confidence * 100).toFixed(1)}%</td>
                          <td>
                            <span className={`pill ${alertPillClass(al.status)}`}>{al.status}</span>
                          </td>
                          <td className="mono">{al.frame_index ?? 'image'}</td>
                          <td>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => handleInspectAlert(al.alert_id)}
                            >
                              Review
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">Human Verification Decision</h2>
              </div>
              {!selectedAlert ? (
                <div className="empty-state">Select an alert from the table to inspect and verify.</div>
              ) : (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  <div className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                    <div>Alert ID: {selectedAlert.alert_id}</div>
                    <div>Source Report: {selectedAlert.source_report_id}</div>
                    <div>
                      Detected: <strong>{selectedAlert.class_name}</strong> ({(selectedAlert.confidence * 100).toFixed(1)}%)
                    </div>
                    <div>
                      BBox: [{selectedAlert.bbox.x1}, {selectedAlert.bbox.y1}, {selectedAlert.bbox.x2},{' '}
                      {selectedAlert.bbox.y2}]
                    </div>
                    <div>Created: {formatTimestamp(selectedAlert.created_at)}</div>
                  </div>

                  <div className="banner banner-warn">{selectedAlert.caveat}</div>

                  {selectedAlert.status === 'pending' ? (
                    <>
                      <label className="field">
                        <span className="field-label">Reviewer Name (required)</span>
                        <input
                          className="input"
                          type="text"
                          placeholder="e.g. Operator Alpha"
                          value={reviewerName}
                          onChange={(e) => setReviewerName(e.target.value)}
                        />
                      </label>
                      <label className="field">
                        <span className="field-label">Review Note (optional)</span>
                        <input
                          className="input"
                          type="text"
                          placeholder="Verification observation…"
                          value={reviewNote}
                          onChange={(e) => setReviewNote(e.target.value)}
                        />
                      </label>
                      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-primary"
                          disabled={reviewing}
                          onClick={() => handleReviewDecision('confirmed')}
                        >
                          <CheckCircle2 size={14} />
                          Confirm Potential Threat
                        </button>
                        <button
                          type="button"
                          className="btn"
                          disabled={reviewing}
                          onClick={() => handleReviewDecision('dismissed')}
                        >
                          <XCircle size={14} />
                          Dismiss Alert
                        </button>
                      </div>
                    </>
                  ) : (
                    <div className="panel" style={{ background: 'var(--bg-inset)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
                        <strong>Finalized Audit Decision</strong>
                        <span className={`pill ${alertPillClass(selectedAlert.status)}`}>
                          {selectedAlert.status}
                        </span>
                      </div>
                      <div className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                        <div>Reviewer: {selectedAlert.reviewer_name}</div>
                        <div>Reviewed At: {formatTimestamp(selectedAlert.reviewed_at)}</div>
                        <div>Note: {selectedAlert.review_note || '—'}</div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </section>
          </div>
        </>
      )}

      {/* 2. Reports Browser */}
      {subTab === 'reports' && (
        <div className="grid-2">
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Persisted Reports</h2>
              <select
                className="select"
                style={{ width: 'auto' }}
                value={reportTypeFilter}
                onChange={(e) => {
                  setReportsOffset(0);
                  setReportTypeFilter(e.target.value);
                }}
              >
                {REPORT_TYPES.map((rt) => (
                  <option key={rt || 'all'} value={rt}>
                    {rt || 'All report types'}
                  </option>
                ))}
              </select>
            </div>

            {reports.length === 0 && !loadingReports ? (
              <div className="empty-state">No saved reports match this filter.</div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Report ID</th>
                      <th>Type</th>
                      <th>Created</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {reports.map((rep) => (
                      <tr key={rep.report_id}>
                        <td className="mono" style={{ fontSize: '12px' }}>{rep.report_id.slice(0, 12)}…</td>
                        <td>
                          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', alignItems: 'center' }}>
                            <span className="tag mono">{rep.report_type}</span>
                            {rep.summary?.detector_model && (
                              <span className="pill pill-accent mono" style={{ padding: '2px 7px', fontSize: '11px' }}>
                                {rep.summary.detector_model}
                              </span>
                            )}
                          </div>
                        </td>
                        <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                          {formatTimestamp(rep.created_at)}
                        </td>
                        <td>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => handleInspectReport(rep.report_id)}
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

            {reportsTotal > 10 && (
              <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '12px' }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={reportsOffset === 0}
                  onClick={() => setReportsOffset((prev) => Math.max(0, prev - 10))}
                >
                  Previous
                </button>
                <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                  {reportsOffset + 1}–{Math.min(reportsOffset + 10, reportsTotal)} of {reportsTotal}
                </span>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={reportsOffset + 10 >= reportsTotal}
                  onClick={() => setReportsOffset((prev) => prev + 10)}
                >
                  Next
                </button>
              </div>
            )}
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Report Payload Inspector</h2>
              {reportMediaUrl && (
                <a
                  className="btn btn-sm btn-primary"
                  href={resolveFileUrl(reportMediaUrl, { download: true })}
                  download
                >
                  <Download size={13} />
                  Download Artifact
                </a>
              )}
            </div>

            {!activeReport ? (
              <div className="empty-state">Select a report from the table to inspect its full JSON payload.</div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                {(activeReport.detector_model || (activeReport.custom_classes && activeReport.custom_classes.length > 0)) && (
                  <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', alignItems: 'center' }}>
                    {activeReport.detector_model && (
                      <span className="pill pill-accent mono">
                        detector: {activeReport.detector_model}
                      </span>
                    )}
                    {Array.isArray(activeReport.custom_classes) &&
                      activeReport.custom_classes.map((cls) => (
                        <span key={cls} className="tag mono">
                          {cls}
                        </span>
                      ))}
                  </div>
                )}
                {reportMediaUrl && (
                  <div className="viewer-frame">
                    {reportMediaUrl.endsWith('.mp4') || reportMediaUrl.endsWith('.webm') ? (
                      <video src={resolveFileUrl(reportMediaUrl)} controls preload="metadata" />
                    ) : (
                      <img src={resolveFileUrl(reportMediaUrl)} alt="Report output artifact" />
                    )}
                  </div>
                )}
                <pre className="json-viewer">{JSON.stringify(activeReport, null, 2)}</pre>
              </div>
            )}
          </section>
        </div>
      )}

      {/* 3. Enhancement Status */}
      {subTab === 'enhancement' && (
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Optional AI Enhancement &amp; Segmentation Status</h2>
            {enhancementStatus && (
              <span className={`pill ${enhancementStatus.available_locally ? 'pill-ok' : 'pill-warn'}`}>
                available_locally: {String(enhancementStatus.available_locally)}
              </span>
            )}
          </div>

          {enhancementStatus && (
            <>
              <div className="grid-4" style={{ marginBottom: '14px' }}>
                <div className="stat-card">
                  <div className="stat-label">SAM 2</div>
                  <div className="stat-value mono" style={{ fontSize: '16px' }}>
                    {enhancementStatus.sam2_enabled ? 'Enabled' : 'Disabled'}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Real-ESRGAN</div>
                  <div className="stat-value mono" style={{ fontSize: '16px' }}>
                    {enhancementStatus.realesrgan_enabled ? 'Enabled' : 'Disabled'}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">GFPGAN</div>
                  <div className="stat-value mono" style={{ fontSize: '16px' }}>
                    {enhancementStatus.gfpgan_enabled ? 'Enabled' : 'Disabled'}
                  </div>
                </div>
                <div className="stat-card">
                  <div className="stat-label">Available Locally</div>
                  <div className="stat-value mono" style={{ fontSize: '16px' }}>
                    {String(enhancementStatus.available_locally)}
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginBottom: '14px' }}>
                {enhancementStatus.notes.map((note, idx) => (
                  <div key={idx} className="banner banner-warn">
                    {note}
                  </div>
                ))}
              </div>
            </>
          )}

          <div className="controls-grid">
            <label className="field">
              <span className="field-label">Target Uploaded Image</span>
              <select
                className="select"
                value={enhMediaId}
                onChange={(e) => setEnhMediaId(e.target.value)}
                disabled={enhImages.length === 0}
              >
                {enhImages.length === 0 ? (
                  <option value="">No uploaded images</option>
                ) : (
                  enhImages.map((img) => (
                    <option key={img.media_id} value={img.media_id}>
                      {img.original_filename}
                    </option>
                  ))
                )}
              </select>
            </label>

            <label className="field">
              <span className="field-label">Enhancement Mode</span>
              <select
                className="select"
                value={enhMode}
                onChange={(e) => setEnhMode(e.target.value)}
              >
                <option value="super_resolution">Real-ESRGAN (super_resolution)</option>
                <option value="face_restoration">GFPGAN (face_restoration)</option>
              </select>
            </label>

            <button
              type="button"
              className="btn"
              disabled={!enhMediaId}
              onClick={handleTestEnhancement}
            >
              Verify Disabled Endpoint (501)
            </button>
          </div>

          {enhFeedback && (
            <div className="banner banner-info" style={{ marginTop: '12px' }}>
              {enhFeedback}
            </div>
          )}
        </section>
      )}
    </>
  );
}
