import { notFound, redirect } from "next/navigation";

import { HomepageClient } from "@/components/homepage-client";
import { appConfig } from "@/lib/config";
import {
  getArtworkByGenerationId,
  getGenerationById,
  listCanvasArtworks,
} from "@/lib/db";
import { artworkImageUrls, generationImageUrls } from "@/lib/image-url";
import { getOutputGallery, type OutputGalleryImage } from "@/lib/output-gallery";

export const dynamic = "force-dynamic";

type Props = {
  params: Promise<{ generationId: string }>;
};

function titleFromPrompt(prompt: string) {
  const words = prompt
    .replace(/[^\w\s-]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean)
    .slice(0, 5);

  if (words.length === 0) return "Untitled";

  return words
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

export default async function GenerationPage({ params }: Props) {
  const { generationId } = await params;
  const [generation, publishedArtwork] = await Promise.all([
    getGenerationById(generationId),
    getArtworkByGenerationId(generationId),
  ]);

  if (publishedArtwork) {
    redirect(`/artwork/${publishedArtwork.id}`);
  }

  if (!generation || generation.status !== "generated") {
    notFound();
  }

  const [localArtworks, publishedArtworks] = await Promise.all([
    getOutputGallery(),
    listCanvasArtworks(),
  ]);
  const databaseArtworks = publishedArtworks.map((artwork) => ({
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
  }));
  const draftArtwork: OutputGalleryImage = {
    id: `draft-${generation.id}`,
    generationId: generation.id,
    slug: null,
    title: titleFromPrompt(generation.userPrompt),
    description: "",
    attribution: "",
    frameId: "frameless",
    date: generation.createdAt.toISOString(),
    relativePath: "",
    ...generationImageUrls({
      modalPath: generation.modalPath,
      previewPath: generation.previewPath,
      originalUrl: generation.originalUrl,
      previewUrl: generation.previewUrl,
    }),
    prompt: generation.userPrompt,
    published: false,
    isDraft: true,
    isLocked: false,
    shareUrl: `/generation/${generation.id}`,
  };

  return (
    <HomepageClient
      artworks={[...databaseArtworks, ...localArtworks]}
      initialGeneratedArtworks={[draftArtwork]}
      initialSelectedId={draftArtwork.id}
    />
  );
}
