import { HomepageClient } from "@/components/homepage-client";
import { getOutputGallery } from "@/lib/output-gallery";

export const dynamic = "force-dynamic";

export default async function HomePage() {
  const artworks = await getOutputGallery();

  return <HomepageClient artworks={artworks} />;
}
