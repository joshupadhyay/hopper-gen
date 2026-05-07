export type GenerationRecord = {
  id: string;
  clientRunId: string;
  userPrompt: string;
  fullPrompt: string;
  modalPath: string;
  previewPath: string | null;
  contentType: string;
  width: number;
  height: number;
  status: string;
  createdAt: Date;
  finalizedAt: Date | null;
};

export type ArtworkRecord = {
  id: string;
  generationId: string;
  slug: string;
  title: string;
  description: string;
  attribution: string;
  frameId: string;
  createdAt: Date;
  publishedAt: Date;
  modalPath: string;
  previewPath: string | null;
  contentType: string;
  userPrompt: string;
};

export type PublishedArtworkSummary = {
  slug: string;
  title: string;
  description: string;
  attribution: string;
  frameId: string;
  publishedAt: Date;
};
