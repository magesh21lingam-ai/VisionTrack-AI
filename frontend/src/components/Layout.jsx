import React from 'react';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Film,
  FolderOpen,
  LayoutDashboard,
  Radio,
  RefreshCw,
  ScanSearch,
  Shield,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'media', label: 'Media Library', icon: FolderOpen },
  { id: 'image-lab', label: 'Image Lab', icon: ScanSearch },
  { id: 'video-tracking', label: 'Video & Tracking', icon: Film },
  { id: 'alerts-reports', label: 'Alerts & Reports', icon: Shield },
  { id: 'live', label: 'Live Monitoring', icon: Radio, badge: 'Browser Cam' },
];

export default function Layout({
  activeTab,
  onSelectTab,
  health,
  healthError,
  onRefreshHealth,
  children,
}) {
  const isOnline = Boolean(health && !healthError);
  const loadedModels = health?.loaded_models ?? [];

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon" aria-hidden="true">
            <Shield size={18} />
          </div>
          <div>
            <div className="brand-title">VisionTrack AI</div>
            <div className="brand-subtitle">Local CPU Surveillance &amp; CV Platform</div>
          </div>
        </div>

        <div className="topbar-status">
          <span className={`pill ${isOnline ? 'pill-ok' : 'pill-danger'}`}>
            <Activity size={13} />
            {isOnline ? 'Backend Online' : 'Backend Offline'}
          </span>

          {isOnline && (
            <>
              <span className="pill">
                <Cpu size={13} />
                <span className="mono">
                  {health.device.toUpperCase()} · {health.cpu_threads}T · max {health.max_active_models} model
                </span>
              </span>
              <span className={`pill ${loadedModels.length > 0 ? 'pill-accent' : ''}`}>
                Active:{' '}
                <span className="mono">
                  {loadedModels.length > 0 ? loadedModels.join(', ') : 'None (lazy)'}
                </span>
              </span>
            </>
          )}

          <button
            type="button"
            className="btn btn-sm"
            onClick={onRefreshHealth}
            title="Refresh backend health"
          >
            <RefreshCw size={13} />
            Refresh
          </button>
        </div>
      </header>

      <aside className="sidebar" aria-label="Primary navigation">
        <div className="nav-section-label">Operations</div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`nav-btn ${isActive ? 'active' : ''}`}
              onClick={() => onSelectTab(item.id)}
            >
              <span className="nav-btn-left">
                <Icon size={16} />
                <span>{item.label}</span>
              </span>
              {item.badge && <span className="tag">{item.badge}</span>}
            </button>
          );
        })}
      </aside>

      <main className="main-content">
        {healthError && (
          <div className="banner banner-danger" role="alert">
            <div style={{ display: 'flex', gap: '10px', alignItems: 'flex-start' }}>
              <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>
                <strong>Backend API Offline</strong>
                <div style={{ marginTop: '3px' }}>
                  Start FastAPI inside <span className="mono">backend\.venv</span>:{' '}
                  <code className="mono">
                    python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
                  </code>
                </div>
                <div className="mono" style={{ marginTop: '4px', fontSize: '12px', opacity: 0.9 }}>
                  {healthError}
                </div>
              </div>
            </div>
            <button type="button" className="btn btn-sm" onClick={onRefreshHealth}>
              Retry
            </button>
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
