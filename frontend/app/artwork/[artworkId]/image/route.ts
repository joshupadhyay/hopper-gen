import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { appConfig } from "@/lib/config";
import { getArtworkById } from "@/lib/db";
import { modalFileUrl } from "@/lib/modal";
import { staticSampleFiles } from "@/lib/static-samples";

type Props = {
  params: Promise<{ artworkId: string }>;
};

function isLocalMode() {
  return appConfig.hopperEnv.toLowerCase() === "local";
}

function sampleUrl(fileName: string) {
  if (!appConfig.sampleImageBaseUrl) {
    return null;
  }

  return `${appConfig.sampleImageBaseUrl.replace(/\/$/, "")}/${fileName}`;
}

function outputImageUrl(relativePath: string) {
  return `/api/output-images/${relativePath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")}`;
}

export async function GET(_request: Request, { params }: Props) {
  const { artworkId } = await params;
  const sampleSlug = artworkId.startsWith("sample-")
    ? artworkId.replace(/^sample-/, "")
    : artworkId;

  if (sampleSlug in staticSampleFiles) {
    const sampleFile = staticSampleFiles[sampleSlug];

    if (!isLocalMode()) {
      const remoteUrl = sampleUrl(sampleFile);

      if (remoteUrl) {
        return Response.redirect(remoteUrl, 302);
      }
    }

    const filePath = join(process.cwd(), "public", "samples", sampleFile);
    try {
      const data = await readFile(filePath);
      return new Response(data, {
        headers: {
          "content-type": "image/png",
          "cache-control": "public, max-age=3600",
        },
      });
    } catch {
      return new Response("Not found", { status: 404 });
    }
  }

  const artwork = await getArtworkById(artworkId);

  if (!artwork) {
    return new Response("Not found", { status: 404 });
  }

  if (!artwork.modalPath.startsWith("generated/")) {
    return Response.redirect(outputImageUrl(artwork.modalPath), 302);
  }

  const response = await fetch(modalFileUrl(artwork.modalPath), { cache: "no-store" });

  if (!response.ok || !response.body) {
    return new Response("Not found", { status: response.status || 404 });
  }

  return new Response(response.body, {
    headers: {
      "content-type": response.headers.get("content-type") ?? artwork.contentType,
      "cache-control": "no-store",
    },
  });
}
