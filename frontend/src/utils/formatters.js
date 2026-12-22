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

// Must match backend `app/utils/image_ops.py` `_DETECTION_PALETTE_BGR` & FNV-1a hash 1:1.
export const DETECTION_CLASS_PALETTE = [
  '#ff3b5c',
  '#00d4ff',
  '#ffd400',
  '#22c55e',
  '#a855f7',
  '#ff7a1a',
  '#3b82f6',
  '#ec4899',
  '#14b8a6',
  '#e11d48',
  '#84cc16',
  '#6366f1',
  '#f59e0b',
  '#06b6d4',
  '#d946ef',
  '#38bdf8',
];

export function getClassColorHex(className) {
  let h = 0x811c9dc5;
  const bytes = new TextEncoder().encode(String(className || '').trim().toLowerCase());
  for (let i = 0; i < bytes.length; i += 1) {
    h ^= bytes[i];
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return DETECTION_CLASS_PALETTE[h % DETECTION_CLASS_PALETTE.length];
}

export function resolveLegendColorHex(classColorsMap, className) {
  const norm = String(className || '').trim().toLowerCase();
  if (classColorsMap && typeof classColorsMap === 'object' && classColorsMap[norm]) {
    return classColorsMap[norm];
  }
  return getClassColorHex(className);
}

export function formatObjectCountLabel(name, count) {
  const raw = String(name || '');
  if (count === 1) return `1 ${raw}`;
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

export function formatAssociationMethod(method) {
  if (!method) return '—';
  return String(method).replace(/_/g, ' ');
}
