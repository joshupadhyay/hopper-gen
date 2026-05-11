import type { ArtworkRecord, PublishedArtworkSummary } from "@/lib/types";

type StaticSample = PublishedArtworkSummary & {
  fileName: string;
  prompt: string;
};

const sampleDate = new Date("2026-04-22T00:00:00.000Z");

export const staticSamples: StaticSample[] = [
  {
    slug: "pool-scene",
    title: "Sunny Day at the Pool",
    description: "A quiet pool scene held in bright afternoon geometry.",
    attribution: "hopper style",
    frameId: "frameless",
    publishedAt: sampleDate,
    fileName: "hopper_lora_square_0.png",
    prompt: "A sunlit swimming pool scene with quiet Hopper-style geometry.",
  },
  {
    slug: "picnic-river",
    title: "Picnic on the River",
    description: "A still riverside table set against spare light and open air.",
    attribution: "hopper style",
    frameId: "frameless",
    publishedAt: sampleDate,
    fileName: "picnic_river_0.png",
    prompt: "A still riverside picnic with dramatic Hopper-style light.",
  },
  {
    slug: "skyline-hopper",
    title: "Central Park Skyline",
    description: "A city skyline softened into a Hopper-like museum study.",
    attribution: "hopper style",
    frameId: "frameless",
    publishedAt: sampleDate,
    fileName: "skyline_hopper.png",
    prompt: "A quiet city skyline over the park in Hopper style.",
  },
  {
    slug: "west-side-highway",
    title: "West Side Highway",
    description: "A lonely roadside scene with long shadows and measured calm.",
    attribution: "hopper style",
    frameId: "frameless",
    publishedAt: sampleDate,
    fileName: "westsidehighway.png",
    prompt: "A lonely West Side Highway scene with Hopper-style atmosphere.",
  },
];

export const staticSampleFiles = Object.fromEntries(
  staticSamples.map((sample) => [sample.slug, sample.fileName]),
);

export const staticSamplePreviewFiles = Object.fromEntries(
  staticSamples.map((sample) => [
    sample.slug,
    `previews/${sample.fileName.replace(/\.png$/i, ".webp")}`,
  ]),
);

export function getStaticSample(slug: string): ArtworkRecord | null {
  const sample = staticSamples.find((item) => item.slug === slug);

  if (!sample) {
    return null;
  }

  return {
    id: `sample-${sample.slug}`,
    generationId: `sample-${sample.slug}`,
    slug: sample.slug,
    title: sample.title,
    description: sample.description,
    attribution: sample.attribution,
    frameId: sample.frameId,
    createdAt: sample.publishedAt,
    publishedAt: sample.publishedAt,
    modalPath: sample.fileName,
    previewPath: staticSamplePreviewFiles[sample.slug] ?? null,
    storageProvider: "local",
    r2OriginalKey: null,
    r2PreviewKey: null,
    originalUrl: null,
    previewUrl: null,
    contentType: "image/png",
    userPrompt: sample.prompt,
  };
}
