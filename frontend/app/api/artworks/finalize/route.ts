import { NextResponse } from "next/server";
import { z } from "zod";

import { finalizeArtwork } from "@/lib/db";
import { artworkImageUrls } from "@/lib/image-url";
import { ownerHashFromRequest } from "@/lib/ownership";

const allowedFrames = ["birch", "dark-wood", "gold-ornate", "metal", "frameless"];

const requestSchema = z.object({
  generationId: z.string().uuid(),
  title: z.string().trim().min(1).max(120),
  description: z.string().trim().max(100).default(""),
  attribution: z.string().trim().min(1).max(120),
  frameId: z.string().refine((value) => allowedFrames.includes(value), {
    message: "Choose a valid frame.",
  }),
});

export async function POST(request: Request) {
  try {
    const ownerTokenHash = ownerHashFromRequest(request);

    if (!ownerTokenHash) {
      return NextResponse.json(
        { error: "Missing creator token for this image." },
        { status: 403 },
      );
    }

    const payload = requestSchema.parse(await request.json());
    const artwork = await finalizeArtwork({
      generationId: payload.generationId,
      ownerTokenHash,
      title: payload.title,
      description: payload.description,
      attribution: payload.attribution,
      frameId: payload.frameId,
    });

    return NextResponse.json({
      artwork: {
        id: artwork.id,
        generationId: artwork.generationId,
        slug: artwork.slug,
        title: artwork.title,
        description: artwork.description,
        attribution: artwork.attribution,
        frameId: artwork.frameId,
        date: artwork.publishedAt.toISOString(),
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
      },
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unable to finalize artwork.";
    const isOwnershipError = message === "Only the creator can finalize this image.";

    if (isOwnershipError) {
      return NextResponse.json(
        {
          error:
            "This draft can only be published from the browser that generated it.",
        },
        { status: 403 },
      );
    }

    return NextResponse.json({ error: message }, { status: 500 });
  }
}
