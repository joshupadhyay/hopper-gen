import { readdir, stat } from "node:fs/promises";
import { basename, extname, relative, resolve, sep } from "node:path";

export type OutputGalleryRecord = {
  id: string;
  title: string;
  description: string;
  attribution: string;
  frameId: string;
  slug: string | null;
  generationId: string | null;
  date: string;
  relativePath: string;
  imageUrl: string;
  previewUrl?: string | null;
  prompt: string | null;
  published: boolean;
  isDraft: boolean;
  isLocked: boolean;
  shareUrl: string | null;
};

export type OutputGalleryImage = OutputGalleryRecord;

export function outputImagesRoot() {
  const cwd = process.cwd();

  // Next commands run from either the repo root or frontend/, so resolve both.
  if (basename(cwd) === "frontend") {
    return resolve(cwd, "..", "outputs");
  }

  return resolve(cwd, "outputs");
}

function toPosixPath(path: string) {
  return path.split(sep).join("/");
}

function titleFromPath(relativePath: string) {
  const fileName = basename(relativePath, extname(relativePath));

  return fileName
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function idFromPath(relativePath: string) {
  return relativePath
    .replace(/\.png$/i, "")
    .replace(/[^a-z0-9]+/gi, "-")
    .replace(/^-+|-+$/g, "")
    .toLowerCase();
}

function imageUrlFromPath(relativePath: string) {
  return `/api/output-images/${relativePath
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")}`;
}

function previewPathFromPath(relativePath: string) {
  return relativePath.replace(/(^|\/)([^/]+)\.png$/i, "$1previews/$2.webp");
}

function previewUrlFromPath(relativePath: string) {
  const previewPath = relativePath.replace(/(^|\/)([^/]+)\.png$/i, "$1previews/$2.webp");

  return imageUrlFromPath(previewPath);
}

async function collectPngFiles(directory: string, root = directory): Promise<OutputGalleryRecord[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const records = await Promise.all(
    entries.map(async (entry) => {
      const fullPath = resolve(directory, entry.name);

      if (entry.isDirectory()) {
        return collectPngFiles(fullPath, root);
      }

      if (!entry.isFile() || extname(entry.name).toLowerCase() !== ".png") {
        return [];
      }

      const fileStat = await stat(fullPath);
      const relativePath = toPosixPath(relative(root, fullPath));
      const previewRelativePath = previewPathFromPath(relativePath);
      const previewFullPath = resolve(root, previewRelativePath);
      const hasPreview = await stat(previewFullPath)
        .then((previewStat) => previewStat.isFile())
        .catch(() => false);

      // Keep the client contract URL-based; raw filesystem paths never cross the boundary.
      return [
        {
          id: idFromPath(relativePath),
          title: titleFromPath(relativePath),
          description: "A study from the local Hopper generation archive.",
          attribution: "hopper style",
          frameId: "frameless",
          slug: null,
          generationId: null,
          date: fileStat.mtime.toISOString(),
          relativePath,
          imageUrl: imageUrlFromPath(relativePath),
          previewUrl: hasPreview ? previewUrlFromPath(relativePath) : null,
          prompt: null,
          published: true,
          isDraft: false,
          isLocked: true,
          shareUrl: null,
        },
      ];
    }),
  );

  return records.flat();
}

export async function getOutputGallery(): Promise<OutputGalleryRecord[]> {
  try {
    const records = await collectPngFiles(outputImagesRoot());

    return records.sort(
      (first, second) => new Date(second.date).getTime() - new Date(first.date).getTime(),
    );
  } catch (error) {
    if (error && typeof error === "object" && "code" in error && error.code === "ENOENT") {
      return [];
    }

    throw error;
  }
}
