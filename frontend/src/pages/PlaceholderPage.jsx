import React from 'react';
import { Film, Radio, Shield } from 'lucide-react';

const ICON_MAP = {
  'video-tracking': Film,
  'alerts-reports': Shield,
  live: Radio,
};

export default function PlaceholderPage({ id, title, badge, description, details }) {
  const Icon = ICON_MAP[id] || Shield;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">{title}</h1>
          <p className="page-desc">{description}</p>
        </div>
        <span className={`pill ${badge === 'Deferred' ? 'pill-warn' : 'pill-accent'}`}>
          {badge}
        </span>
      </div>

      <section className="panel">
        <div className="empty-state" style={{ padding: '40px 24px' }}>
          <Icon size={28} style={{ color: 'var(--accent)', marginBottom: '10px' }} />
          <div style={{ fontSize: '15px', fontWeight: 600, color: 'var(--text-primary)' }}>
            {title} — {badge}
          </div>
          <p style={{ maxWidth: '580px', margin: '8px auto 0', color: 'var(--text-secondary)' }}>
            {details}
          </p>
        </div>
      </section>
    </>
  );
}
