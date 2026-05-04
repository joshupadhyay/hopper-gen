import { NextResponse } from "next/server";
import { z } from "zod";

import { finalizeArtwork } from "@/lib/db";
import { ownerHashFromRequest } from "@/lib/ownership";

const allowedFrames = ["birch", "dark-wood", "gold-ornate", "metal", "frameless"];

function sentenceCount(value: string) {
  const matches = value.trim().match(/[^.!?]+[.!?]+|[^.!?]+$/g);
  return matches?.filter((sentence) => sentence.trim().length > 0).length ?? 0;
}

const requestSchema = z.object({
  generationId: z.string().uuid(),
  title: z.string().trim().min(1).max(120),
  description: z
    .string()
    .trim()
    .min(1)
    .max(260)
    .refine((value) => sentenceCount(value) <= 2, {
      message: "Keep the description to two sentences.",
    }),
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
        imageUrl: `/artwork/${artwork.slug}/image`,
        prompt: artwork.userPrompt,
        isDraft: false,
        isLocked: true,
        shareUrl: `/artwork/${artwork.slug}`,
      },
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Unable to finalize artwork.";

    return NextResponse.json({ error: message }, { status: 500 });
  }
}
