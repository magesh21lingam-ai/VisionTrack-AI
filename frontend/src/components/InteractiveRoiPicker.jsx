import React, { useRef, useState } from 'react';
import { Crosshair, Loader2, RotateCcw } from 'lucide-react';

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function hasValidRoiBox(roi) {
  if (!roi) return false;
  if (roi.x1 === '' || roi.y1 === '' || roi.x2 === '' || roi.y2 === '') return false;
  const x1 = Number(roi.x1);
  const y1 = Number(roi.y1);
  const x2 = Number(roi.x2);
  const y2 = Number(roi.y2);
  return (
    Number.isFinite(x1) &&
    Number.isFinite(y1) &&
    Number.isFinite(x2) &&
    Number.isFinite(y2) &&
    x2 > x1 &&
    y2 > y1
  );
}

export default function InteractiveRoiPicker({
  previewUrl,
  loading,
  frameError,
  frameInfo,
  roi,
  onChangeRoi,
  onResetRoi,
  selectionFrame,
}) {
  const wrapperRef = useRef(null);
  const imgRef = useRef(null);
  const [dragOrigin, setDragOrigin] = useState(null);
  const [naturalSize, setNaturalSize] = useState({ width: null, height: null });

  const sourceW = frameInfo?.width || naturalSize.width || null;
  const sourceH = frameInfo?.height || naturalSize.height || null;
  const validRoi = hasValidRoiBox(roi);

  const clientPointToSourcePx = (clientX, clientY) => {
    const wrapper = wrapperRef.current;
    if (!wrapper || !sourceW || !sourceH) return null;
    const rect = wrapper.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const rx = clamp((clientX - rect.left) / rect.width, 0, 1);
    const ry = clamp((clientY - rect.top) / rect.height, 0, 1);
    return {
      x: Math.round(rx * sourceW),
      y: Math.round(ry * sourceH),
    };
  };

  const handlePointerDown = (e) => {
    if (!previewUrl || !sourceW || !sourceH) return;
    if (e.button !== 0 && e.pointerType === 'mouse') return;
    const pt = clientPointToSourcePx(e.clientX, e.clientY);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragOrigin(pt);
  };

  const handlePointerMove = (e) => {
    if (!dragOrigin) return;
    const pt = clientPointToSourcePx(e.clientX, e.clientY);
    if (!pt) return;
    const x1 = Math.min(dragOrigin.x, pt.x);
    const y1 = Math.min(dragOrigin.y, pt.y);
    const x2 = Math.max(dragOrigin.x, pt.x);
    const y2 = Math.max(dragOrigin.y, pt.y);
    if (x2 - x1 >= 2 && y2 - y1 >= 2) {
      onChangeRoi({ x1, y1, x2, y2 });
    }
  };

  const handlePointerUp = (e) => {
    if (!dragOrigin) return;
    const pt = clientPointToSourcePx(e.clientX, e.clientY);
    if (pt) {
      const x1 = Math.min(dragOrigin.x, pt.x);
      const y1 = Math.min(dragOrigin.y, pt.y);
      const x2 = Math.max(dragOrigin.x, pt.x);
      const y2 = Math.max(dragOrigin.y, pt.y);
      if (x2 - x1 >= 4 && y2 - y1 >= 4) {
        onChangeRoi({ x1, y1, x2, y2 });
      }
    }
    setDragOrigin(null);
    if (e.currentTarget.hasPointerCapture?.(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  let overlayStyle = null;
  if (validRoi && sourceW && sourceH) {
    const cx1 = clamp(Number(roi.x1), 0, sourceW);
    const cy1 = clamp(Number(roi.y1), 0, sourceH);
    const cx2 = clamp(Number(roi.x2), 0, sourceW);
    const cy2 = clamp(Number(roi.y2), 0, sourceH);
    if (cx2 > cx1 && cy2 > cy1) {
      overlayStyle = {
        left: `${(cx1 / sourceW) * 100}%`,
        top: `${(cy1 / sourceH) * 100}%`,
        width: `${((cx2 - cx1) / sourceW) * 100}%`,
        height: `${((cy2 - cy1) / sourceH) * 100}%`,
      };
    }
  }

  return (
    <div className="panel" style={{ background: 'var(--bg-inset)', padding: '12px' }}>
      <div className="panel-header" style={{ marginBottom: '8px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
          <Crosshair size={14} />
          <strong style={{ fontSize: '13px' }}>Interactive Target ROI Picker</strong>
          <span className="tag mono">
            {sourceW && sourceH ? `${sourceW} × ${sourceH} px` : 'No frame'}
          </span>
          <span className="tag mono">
            Frame #{frameInfo?.frameIndex ?? selectionFrame}
            {frameInfo?.frameCount != null ? ` / ${frameInfo.frameCount - 1}` : ''}
          </span>
        </div>

        <button
          type="button"
          className="btn btn-sm"
          onClick={onResetRoi}
          disabled={!validRoi}
        >
          <RotateCcw size={12} />
          Reset ROI
        </button>
      </div>

      {!validRoi && previewUrl && !loading && (
        <div className="banner banner-warn" style={{ marginBottom: '10px', padding: '8px 10px' }}>
          Drag a box on the target below to set ROI coordinates in true source pixels.
        </div>
      )}

      {frameError && (
        <div className="banner banner-danger" style={{ marginBottom: '10px', padding: '8px 10px' }}>
          {frameError}
        </div>
      )}

      <div
        className="viewer-frame"
        style={{
          minHeight: '220px',
          maxHeight: '400px',
          padding: '8px',
          justifyContent: 'center',
          alignItems: 'center',
        }}
      >
        {loading ? (
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', color: 'var(--text-secondary)' }}>
            <Loader2 size={16} className="spin" />
            <span>Loading video frame #{selectionFrame}…</span>
          </div>
        ) : !previewUrl ? (
          <span style={{ color: 'var(--text-muted)', fontSize: '13px' }}>
            Select an uploaded video above to load frame #{selectionFrame} for click-and-drag ROI selection.
          </span>
        ) : (
          <div
            ref={wrapperRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            style={{
              position: 'relative',
              display: 'inline-block',
              maxWidth: '100%',
              userSelect: 'none',
              touchAction: 'none',
              cursor: 'crosshair',
              lineHeight: 0,
            }}
          >
            <img
              ref={imgRef}
              src={previewUrl}
              alt={`Video preview frame ${selectionFrame}`}
              draggable={false}
              onLoad={(e) => {
                setNaturalSize({
                  width: e.currentTarget.naturalWidth || null,
                  height: e.currentTarget.naturalHeight || null,
                });
              }}
              style={{
                display: 'block',
                maxWidth: '100%',
                maxHeight: '360px',
                width: 'auto',
                height: 'auto',
                borderRadius: '4px',
              }}
            />

            {overlayStyle && (
              <div
                style={{
                  position: 'absolute',
                  ...overlayStyle,
                  border: '2px solid #22d3ee',
                  background: 'rgba(34, 211, 238, 0.16)',
                  boxShadow: '0 0 0 1px rgba(10, 15, 22, 0.75)',
                  pointerEvents: 'none',
                }}
              >
                <span
                  className="mono"
                  style={{
                    position: 'absolute',
                    top: '4px',
                    left: '4px',
                    background: 'rgba(10, 15, 22, 0.85)',
                    color: '#22d3ee',
                    fontSize: '11px',
                    lineHeight: 1.2,
                    padding: '2px 5px',
                    borderRadius: '3px',
                    whiteSpace: 'nowrap',
                  }}
                >
                  ROI {Math.round(Number(roi.x2) - Number(roi.x1))}×{Math.round(Number(roi.y2) - Number(roi.y1))} px
                </span>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
