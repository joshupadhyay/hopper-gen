import { NextResponse } from "next/server";

import { completeGeneration } from "@/lib/db";
import { proxiedModalImageUrl } from "@/lib/image-url";
import { fetchModalStatus, modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ callId: string }>;
};

export async function GET(request: Request, { params }: Props) {
  try {
    const { callId } = await params;
    const generationId = new URL(request.url).searchParams.get("generationId");
    const status = await fetchModalStatus(callId);

    if (status.status === "complete") {
      const modalPath = status.result.modalPath ?? status.result.modal_path;
      if (!modalPath) {
        return NextResponse.json(
          { status: "failed", error: "Missing modal path in result" },
          { status: 500 },
        );
      }
      const localImageUrl = proxiedModalImageUrl(modalPath);
      const previewPath = status.result.previewPath ?? status.result.preview_path ?? null;
      const width = status.result.width ?? 1024;
      const height = status.result.height ?? 1024;
      const contentType =
        status.result.contentType ?? status.result.content_type ?? "image/png";
      const generation = generationId
        ? await completeGeneration({
            generationId,
            modalPath,
            previewPath,
            contentType,
            width,
            height,
          })
        : null;

      return NextResponse.json({
        status: "complete",
        generationId: generation?.id ?? generationId ?? undefined,
        imageUrl: localImageUrl,
        previewUrl: proxiedModalImageUrl(previewPath),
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
