import { modalFileUrl } from "@/lib/modal";
import { getGeneration } from "@/lib/db";

type Props = {
  params: Promise<{ generationId: string }>;
};

export async function GET(_request: Request, { params }: Props) {
  const { generationId } = await params;
  const generation = await getGeneration(generationId);

  if (!generation) {
    return new Response("Not found", { status: 404 });
  }

  return Response.redirect(modalFileUrl(generation.modalPath), 302);
}
