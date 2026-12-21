import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Copy,
  Download,
  Film,
  Image as ImageIcon,
  RefreshCw,
  ScanSearch,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import {
  deleteMedia,
  formatApiError,
  listMedia,
  resolveFileUrl,
  uploadMedia,
} from '../api/client';
import { formatBytes, formatDimensions, formatTimestamp } from '../utils/formatters';

const PAGE_SIZE = 12;
const ACCEPTED_EXTENSIONS = '.jpg,.jpeg,.png,.mp4,.avi,.mov,.mkv';

export default function MediaLibraryPage({ onOpenInImageLab, onOpenInVideoLab, onMediaUploaded }) {
  const [items, setItems] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [mediaFilter, setMediaFilter] = useState('all');
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState('');
  const [uploadError, setUploadError] = useState('');
  const [copiedId, setCopiedId] = useState('');
  const [confirmDeleteId, setConfirmDeleteId] = useState('');
  const [deletingId, setDeletingId] = useState('');
  const fileInputRef = useRef(null);

  const loadMedia = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await listMedia({
        limit: PAGE_SIZE,
        offset,
        mediaType: mediaFilter === 'all' ? null : mediaFilter,
      });
      setItems(data.items ?? []);
      setTotal(data.total ?? 0);
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setLoading(false);
    }
  }, [offset, mediaFilter]);

  useEffect(() => {
    loadMedia();
  }, [loadMedia]);

  const handleUploadFile = async (file) => {
    if (!file) return;
    setUploading(true);
    setUploadProgress(0);
    setUploadError('');
    try {
      const record = await uploadMedia(file, (evt) => {
        if (evt.total) {
          setUploadProgress(Math.round((evt.loaded / evt.total) * 100));
        }
      });
      setOffset(0);
      await loadMedia();
      if (onMediaUploaded) onMediaUploaded(record);
    } catch (err) {
      setUploadError(formatApiError(err));
    } finally {
      setUploading(false);
      setUploadProgress(0);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDrop = (evt) => {
    evt.preventDefault();
    setDragging(false);
    const file = evt.dataTransfer?.files?.[0];
    if (file) handleUploadFile(file);
  };

  const handleCopyId = async (mediaId) => {
    try {
      await navigator.clipboard.writeText(mediaId);
      setCopiedId(mediaId);
      setTimeout(() => setCopiedId((prev) => (prev === mediaId ? '' : prev)), 1500);
    } catch {
      setCopiedId('');
    }
  };

  const handleDeleteMedia = async (mediaId) => {
    setDeletingId(mediaId);
    setError('');
    try {
      await deleteMedia(mediaId);
      setConfirmDeleteId('');
      if (items.length === 1 && offset > 0) {
        setOffset((prev) => Math.max(0, prev - PAGE_SIZE));
      } else {
        await loadMedia();
      }
    } catch (err) {
      setError(formatApiError(err));
    } finally {
      setDeletingId('');
    }
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const currentPage = Math.floor(offset / PAGE_SIZE) + 1;

  return (
    <>
      <div className="page-header">
        <div>
          <h1 className="page-title">Media Library</h1>
          <p className="page-desc">
            Immutable uploaded media in <span className="mono">storage/uploads/</span>. Supported:{' '}
            <span className="mono">.jpg .jpeg .png</span> (max 20 MB) &amp;{' '}
            <span className="mono">.mp4 .avi .mov .mkv</span> (max 250 MB).
          </p>
        </div>
        <button type="button" className="btn" onClick={loadMedia} disabled={loading}>
          <RefreshCw size={14} className={loading ? 'spin' : ''} />
          Refresh
        </button>
      </div>

      <section className="panel">
        <div
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          onClick={() => !uploading && fileInputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept={ACCEPTED_EXTENSIONS}
            style={{ display: 'none' }}
            onChange={(e) => handleUploadFile(e.target.files?.[0])}
          />
          <UploadCloud size={26} style={{ color: 'var(--accent)', marginBottom: '6px' }} />
          <div style={{ fontWeight: 600 }}>
            {uploading
              ? `Uploading and validating media (${uploadProgress}%)…`
              : 'Drop an image or video here, or click to browse'}
          </div>
          <div style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '4px' }}>
            Backend validates magic bytes, size limits, and extracts image dimensions without mutating originals.
          </div>
        </div>

        {uploadError && (
          <div className="banner banner-danger" style={{ marginTop: '12px' }}>
            <span>{uploadError}</span>
          </div>
        )}
      </section>

      <section className="panel">
        <div className="panel-header">
          <div className="mode-tabs">
            {[
              { id: 'all', label: 'All Media' },
              { id: 'image', label: 'Images' },
              { id: 'video', label: 'Videos' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                className={`mode-tab ${mediaFilter === tab.id ? 'active' : ''}`}
                onClick={() => {
                  setOffset(0);
                  setMediaFilter(tab.id);
                }}
              >
                {tab.label}
              </button>
            ))}
          </div>
          <span className="tag mono">{total} total</span>
        </div>

        {error && <div className="banner banner-danger" style={{ marginBottom: '12px' }}>{error}</div>}

        {items.length === 0 && !loading ? (
          <div className="empty-state">
            No media found for this filter. Upload an image or video above to begin.
          </div>
        ) : (
          <div className="media-grid">
            {items.map((item) => {
              const originalUrl = resolveFileUrl(item.original_url);
              const downloadUrl = resolveFileUrl(item.original_url, { download: true });
              const isImage = item.media_type === 'image';
              return (
                <article key={item.media_id} className="media-card">
                  <div className="media-thumb-wrap">
                    {isImage ? (
                      <img src={originalUrl} alt={item.original_filename} loading="lazy" />
                    ) : (
                      <video src={originalUrl} controls preload="metadata" />
                    )}
                  </div>
                  <div className="media-card-body">
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                      <strong
                        title={item.original_filename}
                        style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                      >
                        {item.original_filename}
                      </strong>
                      <span className={`pill ${isImage ? 'pill-accent' : 'pill-warn'}`}>
                        {isImage ? <ImageIcon size={11} /> : <Film size={11} />}
                        {item.media_type}
                      </span>
                    </div>

                    <div className="mono" style={{ fontSize: '11px', color: 'var(--text-secondary)' }}>
                      <div>ID: {item.media_id}</div>
                      <div>
                        Size: {formatBytes(item.size_bytes)} · Dims: {formatDimensions(item.metadata)}
                      </div>
                      {!isImage && (
                        <div>
                          FPS: {item.metadata?.fps ?? '—'} · Duration:{' '}
                          {item.metadata?.duration_seconds !== null &&
                          item.metadata?.duration_seconds !== undefined
                            ? `${item.metadata.duration_seconds}s`
                            : '—'}
                        </div>
                      )}
                      <div>Uploaded: {formatTimestamp(item.created_at)}</div>
                    </div>

                    <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginTop: '4px' }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => handleCopyId(item.media_id)}
                      >
                        {copiedId === item.media_id ? <Check size={12} /> : <Copy size={12} />}
                        {copiedId === item.media_id ? 'Copied' : 'Copy ID'}
                      </button>

                      <a className="btn btn-sm" href={downloadUrl} download>
                        <Download size={12} />
                        Original
                      </a>

                      {isImage ? (
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => onOpenInImageLab(item.media_id)}
                        >
                          <ScanSearch size={12} />
                          Analyze in Image Lab
                        </button>
                      ) : (
                        onOpenInVideoLab && (
                          <button
                            type="button"
                            className="btn btn-sm btn-primary"
                            onClick={() => onOpenInVideoLab(item.media_id)}
                          >
                            <Film size={12} />
                            Analyze in Video Lab
                          </button>
                        )
                      )}

                      {confirmDeleteId === item.media_id ? (
                        <>
                          <button
                            type="button"
                            className="btn btn-sm"
                            style={{ borderColor: 'var(--danger, #ef4444)', color: '#fca5a5' }}
                            disabled={deletingId === item.media_id}
                            onClick={() => handleDeleteMedia(item.media_id)}
                          >
                            <Trash2 size={12} />
                            {deletingId === item.media_id ? 'Deleting…' : 'Confirm Delete'}
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={deletingId === item.media_id}
                            onClick={() => setConfirmDeleteId('')}
                          >
                            Cancel
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="btn btn-sm"
                          disabled={Boolean(deletingId)}
                          onClick={() => setConfirmDeleteId(item.media_id)}
                        >
                          <Trash2 size={12} />
                          Delete
                        </button>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}

        {total > PAGE_SIZE && (
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              marginTop: '16px',
            }}
          >
            <span className="mono" style={{ fontSize: '12px', color: 'var(--text-secondary)' }}>
              Page {currentPage} of {totalPages}
            </span>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset === 0 || loading}
                onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
              >
                Previous
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset + PAGE_SIZE >= total || loading}
                onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
              >
                Next
              </button>
            </div>
          </div>
        )}
      </section>
    </>
  );
}
