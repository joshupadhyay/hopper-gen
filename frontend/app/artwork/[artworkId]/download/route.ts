import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { getArtworkById } from "@/lib/db";
import { modalFileUrl } from "@/lib/modal";
import { staticSampleFiles } from "@/lib/static-samples";

type Props = {
  params: Promise<{ artworkId: string }>;
};

const DOWNLOAD_CACHE = "private, max-age=0, must-revalidate";

function safeDownloadName(value: string) {
  const base = value
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");

  return `${base || "hopper-artwork"}.png`;
}

function attachmentHeaders(filename: string, contentType: string) {
  return {
    "content-type": contentType,
    "content-disposition": `attachment; filename="${filename}"`,
    "cache-control": DOWNLOAD_CACHE,
  };
}

function outputImageUrl(request: Request, relativePath: string) {
  const encodedPath = relativePath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");

  return new URL(`/api/output-images/${encodedPath}`, request.url).toString();
}

export async function GET(request: Request, { params }: Props) {
  const { artworkId } = await params;
  const sampleSlug = artworkId.startsWith("sample-")
    ? artworkId.replace(/^sample-/, "")
    : artworkId;

  if (sampleSlug in staticSampleFiles) {
    const sampleFile = staticSampleFiles[sampleSlug];
    const filePath = join(process.cwd(), "public", "samples", sampleFile);

    try {
      const data = await readFile(filePath);
      return new Response(data, {
        headers: attachmentHeaders(safeDownloadName(sampleSlug), "image/png"),
      });
    } catch {
      return new Response("Not found", { status: 404 });
    }
  }

  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    return new Response("Not found", { status: 404 });
  }

  const sourceUrl =
    artwork.originalUrl ??
    (artwork.modalPath.startsWith("generated/")
      ? modalFileUrl(artwork.modalPath)
      : outputImageUrl(request, artwork.modalPath));

  const response = await fetch(sourceUrl, {
    cache: "no-store",
  });

  if (!response.ok || !response.body) {
    return new Response("Not found", { status: response.status || 404 });
  }

  return new Response(response.body, {
    headers: attachmentHeaders(
      safeDownloadName(artwork.title),
      response.headers.get("content-type") ?? artwork.contentType,
    ),
  });
}
