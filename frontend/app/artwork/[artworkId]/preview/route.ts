import { getArtworkById } from "@/lib/db";
import { modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ artworkId: string }>;
};

const IMMUTABLE_IMAGE_CACHE = "public, max-age=31536000, s-maxage=31536000, immutable";

export async function GET(_request: Request, { params }: Props) {
  const { artworkId } = await params;
  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    return new Response("Not found", { status: 404 });
  }

  if (artwork.previewUrl) {
    return Response.redirect(artwork.previewUrl, 302);
  }

  if (!artwork.previewPath) {
    return Response.redirect(`/artwork/${artwork.id}/image`, 302);
  }

  const response = await fetch(modalFileUrl(artwork.previewPath), {
    next: { revalidate: 31536000 },
  });

  if (!response.ok || !response.body) {
    return Response.redirect(`/artwork/${artwork.id}/image`, 302);
  }

  return new Response(response.body, {
    headers: {
      "content-type": response.headers.get("content-type") ?? "image/webp",
      "cache-control": IMMUTABLE_IMAGE_CACHE,
    },
  });
}
