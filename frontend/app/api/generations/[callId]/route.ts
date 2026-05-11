import { NextResponse } from "next/server";

import { getGenerationById } from "@/lib/db";
import { generationImageUrls } from "@/lib/image-url";
import { modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ callId: string }>;
};

export async function GET(request: Request, { params }: Props) {
  try {
    await params;
    const generationId = new URL(request.url).searchParams.get("generationId");

    if (!generationId) {
      return NextResponse.json(
        { status: "failed", error: "Missing generationId." },
        { status: 400 },
      );
    }

    const existingGeneration = await getGenerationById(generationId);

    if (existingGeneration?.status === "generated") {
      const urls = generationImageUrls({
        modalPath: existingGeneration.modalPath,
        previewPath: existingGeneration.previewPath,
        originalUrl: existingGeneration.originalUrl,
        previewUrl: existingGeneration.previewUrl,
      });

      return NextResponse.json({
        status: "complete",
        generationId: existingGeneration.id,
        imageUrl: urls.imageUrl,
        previewUrl: urls.previewUrl,
        remoteImageUrl: modalFileUrl(existingGeneration.modalPath),
        width: existingGeneration.width,
        height: existingGeneration.height,
      });
    }

    return NextResponse.json({ status: "pending" });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Status check failed.";
    return NextResponse.json({ status: "failed", error: message }, { status: 500 });
  }
}
