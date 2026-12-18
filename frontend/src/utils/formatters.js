export function formatBytes(bytes) {
  if (bytes === null || bytes === undefined) return '—';
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  return `${mb.toFixed(2)} MB`;
}

export function formatTimestamp(isoString) {
  if (!isoString) return '—';
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return isoString;
  return date.toLocaleString();
}

export function formatDimensions(metadata) {
  if (!metadata || metadata.width === null || metadata.height === null) return '—';
  return `${metadata.width} × ${metadata.height}`;
}

export const COLOR_SWATCHES = {
  red: '#ef4444',
  orange: '#f97316',
  yellow: '#eab308',
  green: '#22c55e',
  blue: '#3b82f6',
  purple: '#a855f7',
  pink: '#ec4899',
  white: '#f8fafc',
  gray: '#94a3b8',
  black: '#111827',
  brown: '#92400e',
};

export const SUPPORTED_COLORS = Object.keys(COLOR_SWATCHES);
