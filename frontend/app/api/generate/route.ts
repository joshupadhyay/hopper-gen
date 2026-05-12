import { NextResponse } from "next/server";
import { z } from "zod";

import { appConfig } from "@/lib/config";
import { createGeneration } from "@/lib/db";
import { spawnViaModal } from "@/lib/modal";
import { ownerHashFromRequest } from "@/lib/ownership";
import { isBlankPrompt, prefixPrompt } from "@/lib/prefix";

const requestSchema = z.object({
  prompt: z.string(),
  runName: z.string().uuid(),
});

export async function POST(request: Request) {
  try {
    const payload = requestSchema.parse(await request.json());

    if (isBlankPrompt(payload.prompt)) {
      return NextResponse.json(
        { error: "Please enter a prompt before generating." },
        { status: 400 },
      );
    }

    const fullPrompt = prefixPrompt(payload.prompt);
    const modalPath = `generated/${payload.runName}.png`;
    const ownerTokenHash = ownerHashFromRequest(request);
    const generation = await createGeneration({
      clientRunId: payload.runName,
      userPrompt: payload.prompt.trim(),
      fullPrompt,
      modalPath,
      contentType: "image/png",
      width: appConfig.generationDefaults.width,
      height: appConfig.generationDefaults.height,
      creatorTokenHash: ownerTokenHash,
      status: "pending",
    });
    const spawn = await spawnViaModal({
      prompt: fullPrompt,
      runName: payload.runName,
      generationId: generation.id,
      webhookUrl: appConfig.webhookSecret
        ? `${appConfig.siteUrl.replace(/\/$/, "")}/api/generations/webhook`
        : undefined,
      webhookSecret: appConfig.webhookSecret,
      adapterName: appConfig.generationDefaults.adapterName,
      guidanceScale: appConfig.generationDefaults.guidanceScale,
      numSteps: appConfig.generationDefaults.numSteps,
      width: appConfig.generationDefaults.width,
      height: appConfig.generationDefaults.height,
    });

    return NextResponse.json({
      callId: spawn.callId,
      runName: spawn.runName,
      generationId: generation.id,
    });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Generation failed unexpectedly.";

    return NextResponse.json({ error: message }, { status: 500 });
  }
}
