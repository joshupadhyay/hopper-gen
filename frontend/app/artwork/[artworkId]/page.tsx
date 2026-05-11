import type { Metadata } from "next";
import { headers } from "next/headers";
import { notFound } from "next/navigation";

import { HomepageClient } from "@/components/homepage-client";
import { appConfig } from "@/lib/config";
import { getArtworkById, listCanvasArtworks } from "@/lib/db";
import { artworkImageUrls } from "@/lib/image-url";
import { getOutputGallery, type OutputGalleryImage } from "@/lib/output-gallery";

export const dynamic = "force-dynamic";

type Props = {
  params: Promise<{ artworkId: string }>;
};

function toGalleryArtwork(artwork: Awaited<ReturnType<typeof getArtworkById>>): OutputGalleryImage {
  if (!artwork) {
    throw new Error("Artwork is required.");
  }

  return {
    id: artwork.id,
    title: artwork.title,
    description: artwork.description,
    attribution: artwork.attribution,
    frameId: artwork.frameId,
    slug: artwork.slug,
    generationId: artwork.generationId,
    date: artwork.publishedAt.toISOString(),
    relativePath: "",
    ...artworkImageUrls({
      artworkId: artwork.id,
      previewPath: artwork.previewPath,
      originalUrl: artwork.originalUrl,
      previewUrl: artwork.previewUrl,
    }),
    prompt: artwork.userPrompt,
    published: true,
    isDraft: false,
    isLocked: true,
    shareUrl: `/artwork/${artwork.id}`,
  };
}

async function siteOrigin() {
  if (process.env.NEXT_PUBLIC_SITE_URL) {
    return appConfig.siteUrl.replace(/\/$/, "");
  }

  const headersList = await headers();
  const host = headersList.get("x-forwarded-host") ?? headersList.get("host");
  const protocol = headersList.get("x-forwarded-proto") ?? "http";

  return host ? `${protocol}://${host}` : appConfig.siteUrl.replace(/\/$/, "");
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { artworkId } = await params;
  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    return {
      title: "Artwork not found",
    };
  }

  const origin = await siteOrigin();
  const imageUrl = artwork.previewUrl ?? `${origin}/artwork/${artwork.id}/preview`;

  return {
    title: `${artwork.title} | Hopper Studio`,
    description: artwork.description || `Published by ${artwork.attribution}.`,
    openGraph: {
      title: `${artwork.title} | Hopper Studio`,
      description: artwork.description || `Published by ${artwork.attribution}.`,
      images: [imageUrl],
    },
    twitter: {
      card: "summary_large_image",
      title: `${artwork.title} | Hopper Studio`,
      description: artwork.description || `Published by ${artwork.attribution}.`,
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

  const [localArtworks, publishedArtworks] = await Promise.all([
    getOutputGallery(),
    listCanvasArtworks(),
  ]);
  const selectedArtwork = toGalleryArtwork(artwork);
  const databaseArtworks = publishedArtworks
    .filter((publishedArtwork) => publishedArtwork.id !== artwork.id)
    .map(toGalleryArtwork);

  return (
    <HomepageClient
      artworks={[selectedArtwork, ...databaseArtworks, ...localArtworks]}
      initialSelectedId={selectedArtwork.id}
    />
  );
}
