import React from 'react';

export default function RoiInputs({ roi, onChange, imageWidth, imageHeight }) {
  const updateField = (key, rawValue) => {
    onChange({
      ...roi,
      [key]: rawValue === '' ? '' : Number(rawValue),
    });
  };

  return (
    <div className="controls-grid">
      <label className="field">
        <span className="field-label">ROI x1 (px)</span>
        <input
          className="input mono"
          type="number"
          min={0}
          max={imageWidth ?? undefined}
          value={roi.x1}
          onChange={(e) => updateField('x1', e.target.value)}
        />
      </label>
      <label className="field">
        <span className="field-label">ROI y1 (px)</span>
        <input
          className="input mono"
          type="number"
          min={0}
          max={imageHeight ?? undefined}
          value={roi.y1}
          onChange={(e) => updateField('y1', e.target.value)}
        />
      </label>
      <label className="field">
        <span className="field-label">ROI x2 (px)</span>
        <input
          className="input mono"
          type="number"
          min={1}
          max={imageWidth ?? undefined}
          value={roi.x2}
          onChange={(e) => updateField('x2', e.target.value)}
        />
      </label>
      <label className="field">
        <span className="field-label">ROI y2 (px)</span>
        <input
          className="input mono"
          type="number"
          min={1}
          max={imageHeight ?? undefined}
          value={roi.y2}
          onChange={(e) => updateField('y2', e.target.value)}
        />
      </label>
    </div>
  );
}
