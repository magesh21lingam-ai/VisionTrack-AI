import React from 'react';

export function parseCustomClassesInput(rawText) {
  const seen = new Set();
  const parsed = [];
  for (const part of String(rawText || '').split(',')) {
    const trimmed = part.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    parsed.push(trimmed);
  }
  return parsed;
}

export default function DetectorSelector({
  detectorModel,
  onChangeModel,
  customClassesText,
  onChangeCustomClasses,
  isVideo = false,
}) {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
      <div className="controls-grid">
        <label className="field">
          <span className="field-label">Detector Model</span>
          <select
            className="select"
            value={detectorModel}
            onChange={(e) => onChangeModel(e.target.value)}
          >
            <option value="yolo26n">YOLO26n · Fast COCO</option>
            <option value="yoloe26s">YOLOE-26s · Custom Prompts</option>
          </select>
        </label>

        {detectorModel === 'yoloe26s' && (
          <label className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">Custom Classes (comma-separated, max 30)</span>
            <input
              className="input"
              type="text"
              placeholder="person, hand, gold coin, wristwatch"
              value={customClassesText}
              onChange={(e) => onChangeCustomClasses(e.target.value)}
            />
          </label>
        )}
      </div>

      {detectorModel === 'yoloe26s' && (
        <div className="banner banner-info">
          <span>
            <strong>YOLOE-26s (Open-Vocabulary CPU Mode):</strong> Matches text prompts via MobileCLIP embeddings; slower on CPU than <span className="mono">YOLO26n</span>
            {isVideo ? ' — consider frame_stride=2 or 3 for faster video runs' : ''}. Suggested confidence threshold is around <span className="mono">0.30</span>.
          </span>
        </div>
      )}
    </div>
  );
}
