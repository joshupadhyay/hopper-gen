import { readFile, realpath } from "node:fs/promises";
import { extname, isAbsolute, relative, resolve } from "node:path";

import { outputImagesRoot } from "@/lib/output-gallery";

type Props = {
  params: Promise<{ path?: string[] }>;
};

function isInsideDirectory(root: string, filePath: string) {
  const relativePath = relative(root, filePath);

  return (
    relativePath.length > 0 &&
    !relativePath.startsWith("..") &&
    !isAbsolute(relativePath)
  );
}

export async function GET(_request: Request, { params }: Props) {
  const { path = [] } = await params;

  if (
    path.length === 0 ||
    path.some((segment) => segment.length === 0 || segment.includes("/") || segment.includes("\\"))
  ) {
    return new Response("Not found", { status: 404 });
  }

  const requestedPath = resolve(outputImagesRoot(), ...path);

  const extension = extname(requestedPath).toLowerCase();

  if (extension !== ".png" && extension !== ".webp") {
    return new Response("Not found", { status: 404 });
  }

  try {
    const root = await realpath(outputImagesRoot());
    const filePath = await realpath(requestedPath);

    // Resolve symlinks before comparing paths so encoded traversal cannot escape outputs/.
    if (!isInsideDirectory(root, filePath)) {
      return new Response("Not found", { status: 404 });
    }

    const data = await readFile(filePath);

    return new Response(data, {
      headers: {
        "content-type": extension === ".webp" ? "image/webp" : "image/png",
        "cache-control": "public, max-age=31536000, immutable",
      },
    });
  } catch {
    return new Response("Not found", { status: 404 });
  }
}
