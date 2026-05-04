import type { Metadata } from "next";
import { notFound } from "next/navigation";

import { ArtworkActions } from "@/components/artwork-actions";
import { appConfig } from "@/lib/config";
import { formatDisplayDate } from "@/lib/date";
import { getArtworkBySlug } from "@/lib/db";
import { getStaticSample } from "@/lib/static-samples";
import { cn } from "@/lib/utils";

export const dynamic = "force-dynamic";

type Props = {
  params: Promise<{ slug: string }>;
};

function framePreviewClassName(frameId: string) {
  return cn(
    "pointer-events-none absolute transition-[opacity,transform] duration-500 ease-out",
    frameId === "birch" &&
      "-inset-[15px] border-[15px] border-[#e8e0d1] shadow-[inset_0_0_0_2px_rgba(112,85,47,0.16),0_34px_76px_rgba(33,28,24,0.18)]",
    frameId === "dark-wood" &&
      "-inset-[15px] border-[15px] border-[#251912] shadow-[inset_0_0_0_2px_#6b4d31,inset_0_0_0_6px_#1a120d,0_34px_76px_rgba(33,28,24,0.24)]",
    frameId === "gold-ornate" &&
      "-inset-[17px] border-[17px] border-[#b9852c] shadow-[inset_0_0_0_4px_rgba(255,246,188,0.75),0_34px_76px_rgba(70,48,19,0.24)] [border-style:ridge]",
    frameId === "metal" &&
      "-inset-[13px] border-[13px] border-[#a9adb0] shadow-[inset_0_0_0_2px_#d7dbdc,inset_0_0_0_5px_#747a7e,0_34px_76px_rgba(33,28,24,0.18)]",
    frameId === "frameless" && "hidden",
  );
}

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
  const { slug } = await params;
  const artwork = (await getArtworkBySlug(slug)) ?? getStaticSample(slug);

  if (!artwork) {
    return {
      title: "Artwork not found",
    };
  }

  const imageUrl = `${appConfig.siteUrl}/artwork/${artwork.slug}/image`;

  return {
    title: `${artwork.title} | Hopper Studio`,
    description: artwork.description || `Published by ${artwork.attribution}.`,
    openGraph: {
      images: [imageUrl],
    },
  };
}

export default async function ArtworkPage({ params }: Props) {
  const { slug } = await params;
  const artwork = (await getArtworkBySlug(slug)) ?? getStaticSample(slug);

  if (!artwork) {
    notFound();
  }

  const imageUrl = `/artwork/${artwork.slug}/image`;
  const shareUrl = `${appConfig.siteUrl}/artwork/${artwork.slug}`;

  return (
    <main className="canvas-page artwork-permalink-page is-focused">
      <div className="permalink-backdrop" aria-hidden="true">
        <img src={imageUrl} alt="" />
      </div>

      <section className="focus-workflow is-viewing" aria-label="Artwork detail">
        <div className="focus-viewer">
          <div className="focus-stage">
            <div
              className={cn(
                "fixed-artwork-preview locked-artwork-preview",
                artwork.frameId !== "frameless" && "has-active-frame",
              )}
            >
              <img alt={artwork.title} src={imageUrl} />
              {artwork.frameId !== "frameless" ? (
                <span key={artwork.frameId} className={framePreviewClassName(artwork.frameId)} />
              ) : null}
            </div>
          </div>

          <div className="museum-detail-stack">
            <ArtworkActions
              title={artwork.title}
              shareUrl={shareUrl}
              downloadUrl={`/artwork/${artwork.slug}/download`}
            />

            <section className="museum-card viewing-card" aria-label="Artwork details">
              <div className="museum-card-head">
                <a className="museum-card-close" href="/">
                  Close
                </a>
              </div>

              <div className="museum-label-copy">
                <h1>{artwork.title}</h1>
                <p className="museum-artist">
                  <ArtworkAttribution value={artwork.attribution} />
                </p>
                <p className="museum-date">{formatDisplayDate(artwork.publishedAt)}</p>
                <p className="museum-prompt">
                  <strong>Prompt:</strong> <em>{artwork.userPrompt || artwork.description}</em>
                </p>
              </div>
            </section>
          </div>
        </div>
      </section>
    </main>
  );
}
