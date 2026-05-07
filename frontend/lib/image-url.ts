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
}) {
  return {
    imageUrl: `/artwork/${input.artworkId}/image`,
    previewUrl: proxiedModalImageUrl(input.previewPath),
  };
}
