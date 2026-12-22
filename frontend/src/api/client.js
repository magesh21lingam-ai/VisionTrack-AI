import axios from 'axios';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');
export const API_ORIGIN = RAW_BASE.endsWith('/api/v1')
  ? RAW_BASE.slice(0, -'/api/v1'.length)
  : RAW_BASE;
export const API_BASE_URL = `${API_ORIGIN}/api/v1`;

export const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

export function resolveFileUrl(relativeOrAbsoluteUrl, { download = false } = {}) {
  if (!relativeOrAbsoluteUrl) return '';
  const base = relativeOrAbsoluteUrl.startsWith('http')
    ? relativeOrAbsoluteUrl
    : `${API_ORIGIN}${relativeOrAbsoluteUrl.startsWith('/') ? '' : '/'}${relativeOrAbsoluteUrl}`;
  if (!download) return base;
  return `${base}${base.includes('?') ? '&' : '?'}download=true`;
}

export function formatApiError(error) {
  if (!error) return 'An unknown error occurred.';
  if (error.response) {
    const status = error.response.status;
    const data = error.response.data;
    const structured = data?.error;
    if (structured?.message) {
      if (Array.isArray(structured.details) && structured.details.length > 0) {
        const first = structured.details[0];
        const loc = Array.isArray(first.location) ? first.location.join('.') : '';
        return `HTTP ${status}: ${structured.message}${loc ? ` (${loc}: ${first.message})` : ''}`;
      }
      return `HTTP ${status}: ${structured.message}`;
    }
    if (typeof data?.detail === 'string') {
      return `HTTP ${status}: ${data.detail}`;
    }
    return `HTTP ${status}: Request failed.`;
  }
  if (error.request) {
    return `Backend unreachable at ${API_ORIGIN}. Start FastAPI inside backend\\.venv with: python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`;
  }
  return error.message || 'Unexpected client error.';
}

export async function getHealth() {
  const { data } = await api.get('/health');
  return data;
}

export async function listMedia({ limit = 50, offset = 0, mediaType = null } = {}) {
  const params = { limit, offset };
  if (mediaType) params.media_type = mediaType;
  const { data } = await api.get('/media', { params });
  return data;
}

export async function getMedia(mediaId) {
  const { data } = await api.get(`/media/${encodeURIComponent(mediaId)}`);
  return data;
}

export async function uploadMedia(file, onUploadProgress) {
  const formData = new FormData();
  formData.append('file', file);
  const { data } = await api.post('/media/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress,
  });
  return data;
}

export async function deleteMedia(mediaId) {
  const { data } = await api.delete(`/media/${encodeURIComponent(mediaId)}`);
  return data;
}

export async function fetchVideoFramePreview(mediaId, frameIndex = 0, { signal } = {}) {
  const response = await api.get(`/media/${encodeURIComponent(mediaId)}/frame`, {
    params: { frame_index: Math.max(0, Number(frameIndex) || 0) },
    responseType: 'blob',
    signal,
  });
  const headers = response.headers || {};
  const parseHeaderInt = (val) => {
    if (val === undefined || val === null || val === 'unknown') return null;
    const parsed = Number(val);
    return Number.isFinite(parsed) ? parsed : null;
  };
  return {
    blobUrl: URL.createObjectURL(response.data),
    width: parseHeaderInt(headers['x-frame-width']),
    height: parseHeaderInt(headers['x-frame-height']),
    frameCount: parseHeaderInt(headers['x-frame-count']),
    frameIndex: parseHeaderInt(headers['x-frame-index']) ?? Math.max(0, Number(frameIndex) || 0),
  };
}

export async function listReports({ limit = 20, offset = 0, reportType = null } = {}) {
  const params = { limit, offset };
  if (reportType) params.report_type = reportType;
  const { data } = await api.get('/reports', { params });
  return data;
}

export async function getReport(reportId) {
  const { data } = await api.get(`/reports/${encodeURIComponent(reportId)}`);
  return data;
}

export async function deleteReport(reportId) {
  const { data } = await api.delete(`/reports/${encodeURIComponent(reportId)}`);
  return data;
}

export async function clearReports() {
  const { data } = await api.delete('/reports');
  return data;
}

export async function analyzeImage(payload) {
  const { data } = await api.post('/image/analyze', payload);
  return data;
}

export async function analyzeImageAll(payload) {
  const { data } = await api.post('/image/analyze-all', payload);
  return data;
}

export async function analyzeFaces(payload) {
  const { data } = await api.post('/face/analyze', payload);
  return data;
}

export async function analyzeHands(payload) {
  const { data } = await api.post('/hands/analyze', payload);
  return data;
}

export async function analyzeVisibility(payload) {
  const { data } = await api.post('/visibility/analyze', payload);
  return data;
}

export async function analyzeColor(payload) {
  const { data } = await api.post('/color/analyze', payload);
  return data;
}

export async function filterReportByColor(payload) {
  const { data } = await api.post('/color/filter', payload);
  return data;
}

export async function analyzeVideo(payload) {
  const { data } = await api.post('/video/analyze', payload);
  return data;
}

export async function trackVideo(payload) {
  const { data } = await api.post('/video/track', payload);
  return data;
}

export async function trackSelectedTarget(payload) {
  const { data } = await api.post('/tracking/target', payload);
  return data;
}

export async function listJobs({ limit = 20, offset = 0 } = {}) {
  const { data } = await api.get('/jobs', { params: { limit, offset } });
  return data;
}

export async function getJob(jobId) {
  const { data } = await api.get(`/jobs/${encodeURIComponent(jobId)}`);
  return data;
}

export async function pauseJob(jobId) {
  const { data } = await api.post(`/jobs/${encodeURIComponent(jobId)}/pause`);
  return data;
}

export async function resumeJob(jobId) {
  const { data } = await api.post(`/jobs/${encodeURIComponent(jobId)}/resume`);
  return data;
}

export async function cancelJob(jobId) {
  const { data } = await api.post(`/jobs/${encodeURIComponent(jobId)}/cancel`);
  return data;
}

export async function getThreatConfig() {
  const { data } = await api.get('/threats/config');
  return data;
}

export async function scanReportForThreats(reportId, payload = {}) {
  const { data } = await api.post(`/threats/scan/${encodeURIComponent(reportId)}`, payload);
  return data;
}

export async function listThreatAlerts({ limit = 20, offset = 0, status = null } = {}) {
  const params = { limit, offset };
  if (status) params.status = status;
  const { data } = await api.get('/threats/alerts', { params });
  return data;
}

export async function getThreatAlert(alertId) {
  const { data } = await api.get(`/threats/alerts/${encodeURIComponent(alertId)}`);
  return data;
}

export async function getThreatAlertEvidence(alertId) {
  const { data } = await api.get(`/threats/alerts/${encodeURIComponent(alertId)}/evidence`);
  return data;
}

export async function reviewThreatAlert(alertId, payload) {
  const { data } = await api.patch(`/threats/alerts/${encodeURIComponent(alertId)}/review`, payload);
  return data;
}

export async function getEnhancementStatus() {
  const { data } = await api.get('/enhancement/status');
  return data;
}

export async function requestEnhancement(payload) {
  const { data } = await api.post('/enhancement/enhance', payload);
  return data;
}

export async function getLiveStatus() {
  const { data } = await api.get('/live/status');
  return data;
}

export async function processLiveFrame(formData, { signal } = {}) {
  const { data } = await api.post('/live/frame', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
    signal,
    timeout: 45000,
  });
  return data;
}

export async function stopLiveMonitoring() {
  const { data } = await api.post('/live/stop');
  return data;
}

export async function createLiveSnapshotAlert(formData) {
  const { data } = await api.post('/live/snapshot-alert', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return data;
}
