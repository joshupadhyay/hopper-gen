import { NextResponse } from "next/server";
import { z } from "zod";

import { appConfig } from "@/lib/config";
import { spawnViaModal } from "@/lib/modal";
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
    const spawn = await spawnViaModal({
      prompt: fullPrompt,
      runName: payload.runName,
      adapterName: appConfig.generationDefaults.adapterName,
      guidanceScale: appConfig.generationDefaults.guidanceScale,
      numSteps: appConfig.generationDefaults.numSteps,
      width: appConfig.generationDefaults.width,
      height: appConfig.generationDefaults.height,
    });

    return NextResponse.json({ callId: spawn.callId, runName: spawn.runName });
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Generation failed unexpectedly.";

    return NextResponse.json({ error: message }, { status: 500 });
  }
}
