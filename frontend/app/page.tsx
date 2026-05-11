import { HomepageClient } from "@/components/homepage-client";
import { appConfig } from "@/lib/config";
import { listCanvasArtworks } from "@/lib/db";
import { artworkImageUrls } from "@/lib/image-url";
import { getOutputGallery } from "@/lib/output-gallery";

export const dynamic = "force-dynamic";

export default async function HomePage() {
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
  const artworks = [...databaseArtworks, ...localArtworks];

  return <HomepageClient artworks={artworks} />;
}
