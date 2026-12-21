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
  customClassesPlaceholder = 'person, hand, gold coin, wristwatch',
  customClassesError = '',
  isVideo = false,
  includeHybrid = false,
  includeAllInOne = false,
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
            {includeAllInOne && (
              <option value="all_in_one">
                All-in-One · Mark Everything (Clear + Blurred + Faces + Hands)
              </option>
            )}
            {includeHybrid && (
              <option value="hybrid">Hybrid · Smart Merge (YOLO26n + YOLOE-26s Prompt-Free)</option>
            )}
            <option value="yolo26n">YOLO26n · Fast COCO</option>
            <option value="yoloe26s_pf">YOLOE-26s Prompt-Free · 4,585 classes</option>
            <option value="yoloe26s">YOLOE-26s · Custom Prompts</option>
          </select>
        </label>

        {detectorModel === 'yoloe26s' && (
          <label className="field" style={{ gridColumn: 'span 2' }}>
            <span className="field-label">Custom Classes (comma-separated, max 30)</span>
            <input
              className="input"
              type="text"
              placeholder={customClassesPlaceholder}
              value={customClassesText}
              onChange={(e) => onChangeCustomClasses(e.target.value)}
            />
            {customClassesError && (
              <span style={{ fontSize: '12px', color: '#f87171' }}>{customClassesError}</span>
            )}
          </label>
        )}
      </div>

      {detectorModel === 'all_in_one' && (
        <div className="banner banner-info">
          <span>
            <strong>All-in-One Composite Scan (CPU Mode):</strong> Runs <span className="mono">YOLO26n</span>, optional <span className="mono">YOLOE-26s Prompt-Free</span>, and optional <span className="mono">MediaPipe</span> faces &amp; hands sequentially (<span className="mono">MAX_ACTIVE_MODELS=1</span>) and marks all detections onto one output image.
          </span>
        </div>
      )}

      {detectorModel === 'hybrid' && (
        <div className="banner banner-info">
          <span>
            <strong>Hybrid Smart Merge (CPU Mode):</strong> Runs <span className="mono">YOLO26n</span> first and <span className="mono">YOLOE-26s Prompt-Free</span> second (<span className="mono">MAX_ACTIVE_MODELS=1</span>), keeping all COCO boxes and adding non-overlapping open-vocab detections.
          </span>
        </div>
      )}

      {detectorModel === 'yoloe26s_pf' && (
        <div className="banner banner-info">
          <span>
            <strong>YOLOE-26s Prompt-Free (4,585 Classes · CPU Mode):</strong> Uses a built-in 4,585-class vocabulary without text prompts (slower than <span className="mono">YOLO26n</span>
            {isVideo ? ' — consider frame_stride=2 or 3 for faster video runs' : ''}; loads <span className="mono">backend/models/yoloe-26s-seg-pf.pt</span> on first use).
          </span>
        </div>
      )}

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
