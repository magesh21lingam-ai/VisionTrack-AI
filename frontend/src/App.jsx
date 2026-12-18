import React, { useCallback, useEffect, useState } from 'react';
import { formatApiError, getHealth } from './api/client';
import Layout from './components/Layout';
import AlertsReportsPage from './pages/AlertsReportsPage';
import ImageLabPage from './pages/ImageLabPage';
import MediaLibraryPage from './pages/MediaLibraryPage';
import OverviewPage from './pages/OverviewPage';
import PlaceholderPage from './pages/PlaceholderPage';
import VideoTrackingPage from './pages/VideoTrackingPage';

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [selectedMediaId, setSelectedMediaId] = useState('');
  const [selectedVideoId, setSelectedVideoId] = useState('');
  const [selectedReportId, setSelectedReportId] = useState('');
  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState('');

  const refreshHealth = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setHealthError('');
    } catch (err) {
      setHealth(null);
      setHealthError(formatApiError(err));
    }
  }, []);

  useEffect(() => {
    refreshHealth();
    const timer = setInterval(refreshHealth, 10000);
    return () => clearInterval(timer);
  }, [refreshHealth]);

  const handleOpenInImageLab = (mediaId) => {
    setSelectedMediaId(mediaId);
    setActiveTab('image-lab');
  };

  const handleOpenInVideoLab = (mediaId) => {
    setSelectedVideoId(mediaId);
    setActiveTab('video-tracking');
  };

  const handleInspectReport = (reportId) => {
    setSelectedReportId(reportId);
    setActiveTab('alerts-reports');
  };

  return (
    <Layout
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      health={health}
      healthError={healthError}
      onRefreshHealth={refreshHealth}
    >
      {activeTab === 'overview' && (
        <OverviewPage health={health} onNavigate={setActiveTab} />
      )}

      {activeTab === 'media' && (
        <MediaLibraryPage
          onOpenInImageLab={handleOpenInImageLab}
          onOpenInVideoLab={handleOpenInVideoLab}
          onMediaUploaded={(record) => {
            if (record?.media_type === 'image') {
              setSelectedMediaId(record.media_id);
            } else if (record?.media_type === 'video') {
              setSelectedVideoId(record.media_id);
            }
          }}
        />
      )}

      {activeTab === 'image-lab' && (
        <ImageLabPage
          selectedMediaId={selectedMediaId}
          onSelectMediaId={setSelectedMediaId}
          onRefreshHealth={refreshHealth}
        />
      )}

      {activeTab === 'video-tracking' && (
        <VideoTrackingPage
          selectedMediaId={selectedVideoId}
          onSelectMediaId={setSelectedVideoId}
          onRefreshHealth={refreshHealth}
          onInspectReport={handleInspectReport}
        />
      )}

      {activeTab === 'alerts-reports' && (
        <AlertsReportsPage initialReportId={selectedReportId} />
      )}

      {activeTab === 'live' && (
        <PlaceholderPage
          id="live"
          title="Live Monitoring"
          badge="Deferred"
          description="Deferred — Not active in this CPU build."
          details="Live webcam and RTSP camera stream ingestion is reserved for a later phase so the current 8 GB RAM CPU build remains focused on deterministic image and recorded-video analysis."
        />
      )}
    </Layout>
  );
}
