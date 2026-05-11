import { NextResponse } from "next/server";
import * as z from "zod";

import { appConfig } from "@/lib/config";
import { completeGeneration } from "@/lib/db";
import { generationImageUrls } from "@/lib/image-url";

const WEBHOOK_SECRET_HEADER = "x-hopper-webhook-secret";

const webhookSchema = z.object({
  generationId: z.string().uuid(),
  runName: z.string().optional(),
  status: z.literal("complete"),
  modalPath: z.string().optional(),
  modal_path: z.string().optional(),
  previewPath: z.string().nullable().optional(),
  preview_path: z.string().nullable().optional(),
  contentType: z.string().optional(),
  content_type: z.string().optional(),
  width: z.number().int().positive().optional(),
  height: z.number().int().positive().optional(),
});

export async function POST(request: Request) {
  if (!appConfig.webhookSecret) {
    return NextResponse.json({ error: "Webhook secret is not configured." }, { status: 503 });
  }

  if (request.headers.get(WEBHOOK_SECRET_HEADER) !== appConfig.webhookSecret) {
    return NextResponse.json({ error: "Unauthorized." }, { status: 401 });
  }

  try {
    const payload = webhookSchema.parse(await request.json());
    const modalPath = payload.modalPath ?? payload.modal_path;

    if (!modalPath) {
      return NextResponse.json({ error: "Missing modal path." }, { status: 400 });
    }

    const previewPath = payload.previewPath ?? payload.preview_path ?? null;
    const contentType = payload.contentType ?? payload.content_type ?? "image/png";
    const generation = await completeGeneration({
      generationId: payload.generationId,
      modalPath,
      previewPath,
      contentType,
      width: payload.width ?? 1024,
      height: payload.height ?? 1024,
    });

    if (!generation) {
      return NextResponse.json({ error: "Generation not found." }, { status: 404 });
    }

    return NextResponse.json({
      status: "complete",
      generationId: generation.id,
      ...generationImageUrls({
        modalPath: generation.modalPath,
        previewPath: generation.previewPath,
        originalUrl: generation.originalUrl,
        previewUrl: generation.previewUrl,
      }),
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Generation webhook failed.";
    return NextResponse.json({ error: message }, { status: 400 });
  }
}
