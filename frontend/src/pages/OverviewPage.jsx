import React, { useCallback, useEffect, useState } from 'react';
import {
  Cpu,
  FileText,
  FolderOpen,
  Image as ImageIcon,
  Layers,
  RefreshCw,
  ScanSearch,
} from 'lucide-react';
import { formatApiError, listMedia, listReports } from '../api/client';
import { formatTimestamp } from '../utils/formatters';

export default function OverviewPage({ health, onNavigate }) {
  const [stats, setStats] = useState({
    totalMedia: 0,
    imageCount: 0,
    videoCount: 0,
    totalReports: 0,
    recentReports: [],
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadOverviewData = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [allMedia, images, videos, reports] = await Promise.all([
        listMedia({ limit: 1, offset: 0 }),
        listMedia({ limit: 1, offset: 0, mediaType: 'image' }),
        listMedia({ limit: 1, offset: 0, mediaType: 'video' }),
        listReports({ limit: 8, offset: 0 }),
      ]);
      setStats({
        totalMedia: allMedia.total ?? 0,
        imageCount: images.total ?? 0,
        videoCount: videos.total ?? 0,
        totalReports: reports.total ?? 0,
        recentReports: reports.items ?? [],
      });
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadOverviewData();
  }, [loadOverviewData]);

  const loadedModels = health?.loaded_models ?? [];

  const capabilityRows = [
    { name: 'YOLO26n Image & Video Detection', status: 'Active (CPU)', active: true, note: 'NMS-free default head' },
    { name: 'ByteTrack Multi-Object Tracking', status: 'Active (CPU)', active: true, note: 'Persistent IDs & trajectories' },
    { name: 'Selected-Target Tracking', status: 'Active (CPU)', active: true, note: 'HSV reacquisition & pause/resume/stop' },
    { name: 'Visibility Assessment', status: 'Active (CPU)', active: true, note: 'Blur, resolution, contrast, uniform heuristic' },
    { name: 'HSV Colour Analysis & Filter', status: 'Active (CPU)', active: true, note: 'Approximate lighting-sensitive bins' },
    { name: 'Threat Watchlist & Human Review', status: 'Active (CPU)', active: true, note: 'COCO classes · human-verified queue' },
    { name: 'MediaPipe Face Blur & Hand Landmarks', status: 'Active (CPU)', active: true, note: 'Tasks API (no face recognition)' },
    { name: 'Live Camera / RTSP Ingestion', status: 'Deferred', active: false, note: 'Reserved for later phase' },
    {
      name: 'SAM 2 Target Segmentation',
      status: health?.sam2_enabled ? 'Enabled' : 'Disabled',
      active: Boolean(health?.sam2_enabled),
      note: 'ENABLE_SAM2=false on 8 GB CPU build',
    },
    {
      name: 'Real-ESRGAN Super-Resolution',
      status: health?.realesrgan_enabled ? 'Enabled' : 'Disabled',
      active: Boolean(health?.realesrgan_enabled),
      note: 'ENABLE_REALESRGAN=false · returns 501',
    },
    {
      name: 'GFPGAN Face Restoration',
      status: health?.gfpgan_enabled ? 'Enabled' : 'Disabled',
      active: Boolean(health?.gfpgan_enabled),
      note: 'ENABLE_GFPGAN=false · returns 501',
    },
  ];

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Operations Overview</h1>
          <p className="page-desc">
            Live backend telemetry, uploaded media inventory, recent analysis reports, and CPU module status.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <button type="button" className="btn" onClick={loadOverviewData} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            Refresh Data
          </button>
          <button type="button" className="btn" onClick={() => onNavigate('media')}>
            <FolderOpen size={14} />
            Open Media Library
          </button>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('image-lab')}>
            <ScanSearch size={14} />
            Open Image Lab
          </button>
        </div>
      </div>

      {error && <div className="banner banner-warn">{error}</div>}

      <div className="grid-4">
        <div className="stat-card">
          <div className="stat-label">Backend Status</div>
          <div className="stat-value mono">{health ? health.status.toUpperCase() : 'OFFLINE'}</div>
          <div className="stat-sub">
            {health
              ? `${health.app_env} · ${health.memory_mb != null ? `RAM: ${health.memory_mb} MB` : 'RAM: N/A'}`
              : 'Waiting for FastAPI on port 8000'}
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Uploaded Images</div>
          <div className="stat-value mono">{stats.imageCount}</div>
          <div className="stat-sub">Immutable originals in uploads/</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Uploaded Videos</div>
          <div className="stat-value mono">{stats.videoCount}</div>
          <div className="stat-sub">Total uploaded media: {stats.totalMedia}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Persisted Reports</div>
          <div className="stat-value mono">{stats.totalReports}</div>
          <div className="stat-sub">Stored as JSON in reports/</div>
        </div>
      </div>

      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              <Cpu size={16} />
              Lazy CPU Model Registry
            </h2>
            {health && (
              <span className="tag mono">
                MAX_ACTIVE_MODELS={health.max_active_models}
              </span>
            )}
          </div>
          <p className="page-desc" style={{ marginBottom: '12px' }}>
            Models load on demand per request and evict the least-recently-used model to stay within 8 GB RAM.
          </p>
          {loadedModels.length === 0 ? (
            <div className="empty-state">
              <span className="mono">None loaded (lazy CPU mode)</span>
            </div>
          ) : (
            <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
              {loadedModels.map((modelKey) => (
                <span key={modelKey} className="pill pill-accent mono">
                  {modelKey}
                </span>
              ))}
            </div>
          )}
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">
              <Layers size={16} />
              Capability &amp; Status Matrix
            </h2>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Module</th>
                  <th>Status</th>
                  <th>Operational Note</th>
                </tr>
              </thead>
              <tbody>
                {capabilityRows.map((row) => (
                  <tr key={row.name}>
                    <td>{row.name}</td>
                    <td>
                      <span className={`pill ${row.active ? 'pill-ok' : 'pill-warn'}`}>
                        {row.status}
                      </span>
                    </td>
                    <td style={{ color: 'var(--text-secondary)', fontSize: '12px' }}>{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">
            <FileText size={16} />
            Recent Analysis Reports
          </h2>
          <span className="tag mono">{stats.totalReports} total</span>
        </div>
        {stats.recentReports.length === 0 ? (
          <div className="empty-state">
            <ImageIcon size={20} style={{ marginBottom: '6px', opacity: 0.7 }} />
            <div>No analysis reports generated yet. Upload an image and run an analysis in Image Lab.</div>
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Report ID</th>
                  <th>Type</th>
                  <th>Media ID</th>
                  <th>Created</th>
                  <th>Summary</th>
                </tr>
              </thead>
              <tbody>
                {stats.recentReports.map((rep) => (
                  <tr key={rep.report_id}>
                    <td className="mono" style={{ fontSize: '12px' }}>{rep.report_id.slice(0, 12)}…</td>
                    <td>
                      <span className="tag mono">{rep.report_type}</span>
                    </td>
                    <td className="mono" style={{ fontSize: '12px' }}>
                      {rep.media_id ? `${rep.media_id.slice(0, 12)}…` : '—'}
                    </td>
                    <td style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {formatTimestamp(rep.created_at)}
                    </td>
                    <td className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
                      {rep.summary?.detection_count !== undefined
                        ? `${rep.summary.detection_count} detections · ${rep.summary.inference_ms ?? '—'} ms`
                        : Object.keys(rep.summary || {}).length > 0
                          ? JSON.stringify(rep.summary)
                          : 'Saved'}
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
