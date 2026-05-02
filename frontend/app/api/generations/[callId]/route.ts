import { NextResponse } from "next/server";

import { fetchModalStatus, modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ callId: string }>;
};

export async function GET(_request: Request, { params }: Props) {
  try {
    const { callId } = await params;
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

      return NextResponse.json({
        status: "complete",
        imageUrl: localImageUrl,
        remoteImageUrl: modalFileUrl(modalPath),
        width: status.result.width,
        height: status.result.height,
      });
    }

    return NextResponse.json(status);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Status check failed.";
    return NextResponse.json({ status: "failed", error: message }, { status: 500 });
  }
}
