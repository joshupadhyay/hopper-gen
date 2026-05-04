import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { appConfig } from "@/lib/config";
import { formatDisplayDate } from "@/lib/date";
import { getArtworkById } from "@/lib/db";

export const dynamic = "force-dynamic";

type Props = {
  params: Promise<{ artworkId: string }>;
};

function xProfileUrl(attribution: string | null | undefined) {
  const handle = attribution?.trim().match(/^@([A-Za-z0-9_]{1,15})$/)?.[1];

  if (handle?.toLowerCase() === "hopbot") {
    return null;
  }

  return handle ? `https://twitter.com/${handle}` : null;
}

function ArtworkAttribution({ value }: { value: string | null | undefined }) {
  const attribution = value?.trim() || "anonymous";
  const profileUrl = xProfileUrl(attribution);

  if (!profileUrl) {
    return <>{attribution}</>;
  }

  return (
    <a href={profileUrl} target="_blank" rel="noreferrer">
      {attribution}
    </a>
  );
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { artworkId } = await params;
  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    return {
      title: "Artwork not found",
    };
  }

  const imageUrl = `${appConfig.siteUrl}/artwork/${artwork.id}/image`;

  return {
    title: `${artwork.title} | Hopper Studio`,
    description: artwork.description || `Published by ${artwork.attribution}.`,
    openGraph: {
      images: [imageUrl],
    },
  };
}

export default async function ArtworkPage({ params }: Props) {
  const { artworkId } = await params;
  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    notFound();
  }

  return (
    <main className="detail-shell">
      <div className="detail-backdrop" aria-hidden="true">
        <img src={`/artwork/${artwork.id}/image`} alt="" />
      </div>

      <section className="art-stage">
        <div className="frame">
          <img
            alt={artwork.title}
            className="art-image"
            src={`/artwork/${artwork.id}/image`}
          />
        </div>
        <div className="plaque">
          <strong>{artwork.title}</strong>
          <span>
            <ArtworkAttribution value={artwork.attribution} />
          </span>
          <span>{formatDisplayDate(artwork.publishedAt)}</span>
        </div>
      </section>

      <section className="detail-sidebar">
        <p className="eyebrow">Published Work</p>
        <h1>{artwork.title}</h1>
        <p className="lede">
          A public permalink for a Hopper-style image with a framed detail view.
        </p>

        <div className="prompt-summary">
          <strong>Description</strong>
          <p>{artwork.description}</p>
        </div>

        <div className="prompt-summary">
          <strong>Attribution</strong>
          <p>
            <ArtworkAttribution value={artwork.attribution} />
          </p>
        </div>

        <div className="prompt-summary">
          <strong>Prompt</strong>
          <p>{artwork.userPrompt}</p>
        </div>

        <div className="prompt-summary">
          <strong>Permalink</strong>
          <p>{`${appConfig.siteUrl}/artwork/${artwork.id}`}</p>
        </div>
      </section>
    </main>
  );
}
