import { NextResponse } from "next/server";

import { completeGeneration, getGenerationById } from "@/lib/db";
import { generationImageUrls } from "@/lib/image-url";
import { fetchModalStatus, modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ callId: string }>;
};

export async function GET(request: Request, { params }: Props) {
  try {
    const { callId } = await params;
    const generationId = new URL(request.url).searchParams.get("generationId");
    const existingGeneration = generationId ? await getGenerationById(generationId) : null;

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

    const status = await fetchModalStatus(callId);

    if (status.status === "complete") {
      const modalPath = status.result.modalPath ?? status.result.modal_path;
      if (!modalPath) {
        return NextResponse.json(
          { status: "failed", error: "Missing modal path in result" },
          { status: 500 },
        );
      }
      const previewPath = status.result.previewPath ?? status.result.preview_path ?? null;
      const r2OriginalKey = status.result.r2OriginalKey ?? status.result.r2_original_key ?? null;
      const r2PreviewKey = status.result.r2PreviewKey ?? status.result.r2_preview_key ?? null;
      const originalUrl = status.result.originalUrl ?? status.result.original_url ?? null;
      const previewUrl = status.result.previewUrl ?? status.result.preview_url ?? null;
      const storageProvider =
        status.result.storageProvider ??
        status.result.storage_provider ??
        (originalUrl || previewUrl ? "r2" : "modal");
      const width = status.result.width ?? 1024;
      const height = status.result.height ?? 1024;
      const contentType =
        status.result.contentType ?? status.result.content_type ?? "image/png";
      const generation = generationId
        ? await completeGeneration({
            generationId,
            modalPath,
            previewPath,
            storageProvider,
            r2OriginalKey,
            r2PreviewKey,
            originalUrl,
            previewUrl,
            contentType,
            width,
            height,
          })
        : null;
      const urls = generationImageUrls({
        modalPath,
        previewPath,
        originalUrl,
        previewUrl,
      });

      return NextResponse.json({
        status: "complete",
        generationId: generation?.id ?? generationId ?? undefined,
        imageUrl: urls.imageUrl,
        previewUrl: urls.previewUrl,
        remoteImageUrl: modalFileUrl(modalPath),
        width,
        height,
      });
    }

    return NextResponse.json(status);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Status check failed.";
    return NextResponse.json({ status: "failed", error: message }, { status: 500 });
  }
}
