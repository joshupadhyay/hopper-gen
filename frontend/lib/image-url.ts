export function proxiedModalImageUrl(modalPath: string | null | undefined) {
  if (!modalPath) return null;

  return `/api/generated-images/${modalPath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")}`;
}

export function artworkImageUrls(input: {
  artworkId: string;
  previewPath?: string | null;
  originalUrl?: string | null;
  previewUrl?: string | null;
}) {
  return {
    imageUrl: input.originalUrl ?? `/artwork/${input.artworkId}/image`,
    previewUrl: input.previewUrl ?? proxiedModalImageUrl(input.previewPath),
  };
}

export function generationImageUrls(input: {
  modalPath: string;
  previewPath?: string | null;
  originalUrl?: string | null;
  previewUrl?: string | null;
}) {
  return {
    imageUrl: input.originalUrl ?? proxiedModalImageUrl(input.modalPath) ?? "",
    previewUrl: input.previewUrl ?? proxiedModalImageUrl(input.previewPath),
  };
}
