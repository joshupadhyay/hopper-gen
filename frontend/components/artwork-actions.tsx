"use client";

import { useState } from "react";

type ArtworkActionsProps = {
  shareUrl: string;
  downloadUrl: string;
  title: string;
};

export function ArtworkActions({ shareUrl, downloadUrl, title }: ArtworkActionsProps) {
  const [shareStatus, setShareStatus] = useState<string | null>(null);

  async function shareArtwork() {
    const absoluteUrl = new URL(shareUrl, window.location.origin).toString();

    try {
      await navigator.clipboard.writeText(absoluteUrl);
      setShareStatus("Link copied.");
    } catch {
      setShareStatus(absoluteUrl);
    }
  }

  return (
    <div className="museum-action-stack">
      <div className="museum-actions" aria-label="Artwork actions">
        <button type="button" className="share-button" onClick={shareArtwork}>
          Share
        </button>
        <a
          className="download-button"
          href={downloadUrl}
          aria-label={`Download ${title}`}
          title={`Download ${title}`}
        >
          <svg viewBox="0 0 24 24" aria-hidden="true">
            <path
              d="M12 3a1 1 0 0 1 1 1v9.59l3.3-3.3a1 1 0 1 1 1.4 1.42l-5 5a1 1 0 0 1-1.4 0l-5-5a1 1 0 1 1 1.4-1.42l3.3 3.3V4a1 1 0 0 1 1-1Zm-7 15a1 1 0 0 1 1 1v1h12v-1a1 1 0 1 1 2 0v2a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1v-2a1 1 0 0 1 1-1Z"
              fill="currentColor"
            />
          </svg>
        </a>
      </div>
      {shareStatus ? <p className="saved-note">{shareStatus}</p> : null}
    </div>
  );
}
