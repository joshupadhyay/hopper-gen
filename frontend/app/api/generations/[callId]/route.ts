import { NextResponse } from "next/server";

import { completeGeneration } from "@/lib/db";
import { fetchModalStatus, modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ callId: string }>;
};

function generationIdFromModalPath(modalPath: string) {
  const match = /^generated\/([0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})\.png$/i.exec(
    modalPath,
  );

  return match?.[1] ?? null;
}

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
      const localImageUrl = `/api/generated-images/${modalPath
        .split("/")
        .map((segment) => encodeURIComponent(segment))
        .join("/")}`;
      const width = status.result.width ?? 1024;
      const height = status.result.height ?? 1024;
      const contentType =
        status.result.contentType ?? status.result.content_type ?? "image/png";
      const resolvedGenerationId = generationId ?? generationIdFromModalPath(modalPath);
      const generation = resolvedGenerationId
        ? await completeGeneration({
            generationId: resolvedGenerationId,
            modalPath,
            contentType,
            width,
            height,
          })
        : null;

      return NextResponse.json({
        status: "complete",
        generationId: generation?.id ?? resolvedGenerationId ?? undefined,
        imageUrl: localImageUrl,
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
