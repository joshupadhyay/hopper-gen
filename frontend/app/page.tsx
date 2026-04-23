import { HomepageClient } from "@/components/homepage-client";
import { listPublishedArtworks } from "@/lib/db";
import { staticSamples } from "@/lib/static-samples";

export const dynamic = "force-dynamic";

export default async function HomePage() {
  const dbArtworks = await listPublishedArtworks(10);
  const artworks = dbArtworks.length > 0 ? dbArtworks : staticSamples;

  return <HomepageClient artworks={artworks} />;
}
