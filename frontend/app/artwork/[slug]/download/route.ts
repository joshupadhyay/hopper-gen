import { readFile } from "node:fs/promises";
import { basename, join } from "node:path";

import { modalFileUrl } from "@/lib/modal";
import { getArtworkBySlug } from "@/lib/db";
import { getStaticSample, staticSampleFiles } from "@/lib/static-samples";

type Props = {
  params: Promise<{ slug: string }>;
};

function downloadFileName(title: string) {
  const name = title
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");

  return `${name || "hopper-artwork"}.png`;
}

function attachmentHeaders(title: string, contentType = "image/png") {
  return {
    "content-type": contentType,
    "content-disposition": `attachment; filename="${downloadFileName(title)}"`,
    "cache-control": "public, max-age=3600",
  };
}

export async function GET(_request: Request, { params }: Props) {
  const { slug } = await params;
  const artwork = (await getArtworkBySlug(slug)) ?? getStaticSample(slug);

  if (!artwork) {
    return new Response("Not found", { status: 404 });
  }

  if (slug in staticSampleFiles) {
    try {
      const filePath = join(process.cwd(), "public", "samples", basename(artwork.modalPath));
      const data = await readFile(filePath);

      return new Response(data, {
        headers: attachmentHeaders(artwork.title, artwork.contentType),
      });
    } catch {
      return new Response("Not found", { status: 404 });
    }
  }

  if (!artwork.modalPath.startsWith("generated/")) {
    return new Response("Not found", { status: 404 });
  }

  const response = await fetch(modalFileUrl(artwork.modalPath), { cache: "no-store" });

  if (!response.ok) {
    return new Response("Not found", { status: 404 });
  }

  return new Response(await response.arrayBuffer(), {
    headers: attachmentHeaders(
      artwork.title,
      response.headers.get("content-type") ?? artwork.contentType,
    ),
  });
}
