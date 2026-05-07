import { modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ path: string[] }>;
};

const IMMUTABLE_IMAGE_CACHE = "public, max-age=31536000, s-maxage=31536000, immutable";
const CONTENT_TYPES: Record<string, string> = {
  ".png": "image/png",
  ".webp": "image/webp",
};

function contentTypeForPath(path: string) {
  const extension = path.match(/\.[^.]+$/)?.[0]?.toLowerCase();
  return extension ? CONTENT_TYPES[extension] : undefined;
}

export async function GET(_request: Request, { params }: Props) {
  const { path } = await params;
  const modalPath = path.join("/");
  const response = await fetch(modalFileUrl(modalPath), {
    next: { revalidate: 31536000 },
  });

  if (!response.ok || !response.body) {
    return new Response("Not found", { status: response.status || 404 });
  }

  return new Response(response.body, {
    headers: {
      "content-type":
        response.headers.get("content-type") ??
        contentTypeForPath(modalPath) ??
        "application/octet-stream",
      "cache-control": IMMUTABLE_IMAGE_CACHE,
    },
  });
}
