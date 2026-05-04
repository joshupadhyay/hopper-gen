import { modalFileUrl } from "@/lib/modal";

type Props = {
  params: Promise<{ path: string[] }>;
};

export async function GET(_request: Request, { params }: Props) {
  const { path } = await params;
  const modalPath = path.join("/");
  const response = await fetch(modalFileUrl(modalPath), { cache: "no-store" });

  if (!response.ok || !response.body) {
    return new Response("Not found", { status: response.status || 404 });
  }

  return new Response(response.body, {
    headers: {
      "content-type": response.headers.get("content-type") ?? "image/png",
      "cache-control": "no-store",
    },
  });
}
