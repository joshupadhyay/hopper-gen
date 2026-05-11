import { beforeEach, describe, expect, it, vi } from "vitest";

const completeGeneration = vi.fn();
const getGenerationById = vi.fn();
const fetchModalStatus = vi.fn();
const modalFileUrl = vi.fn((modalPath: string) => `https://modal.test/files/${modalPath}`);

vi.mock("@/lib/db", () => ({
  completeGeneration,
  getGenerationById,
}));

vi.mock("@/lib/modal", () => ({
  fetchModalStatus,
  modalFileUrl,
}));

function generation(overrides: Record<string, unknown> = {}) {
  return {
    id: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
    clientRunId: "1f806646-f5eb-468c-95d8-e2d1d276d6de",
    userPrompt: "quiet room",
    fullPrompt: "hopper style painting, quiet room",
    modalPath: "generated/1f806646-f5eb-468c-95d8-e2d1d276d6de.png",
    previewPath: "generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp",
    storageProvider: "modal",
    r2OriginalKey: null,
    r2PreviewKey: null,
    originalUrl: null,
    previewUrl: null,
    contentType: "image/png",
    width: 1024,
    height: 1024,
    status: "generated",
    createdAt: new Date("2026-05-11T00:00:00Z"),
    finalizedAt: null,
    ...overrides,
  };
}

describe("generation completion webhook and status fallback", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    process.env.WEBHOOK_SECRET = "test-secret";
    process.env.MODAL_FILE_BASE_URL = "https://modal.test/files";
  });

  it("accepts a valid webhook and completes the generation row", async () => {
    completeGeneration.mockResolvedValueOnce(generation());
    const { POST } = await import("./webhook/route");

    const response = await POST(
      new Request("https://app.test/api/generations/webhook", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-hopper-webhook-secret": "test-secret",
        },
        body: JSON.stringify({
          generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
          status: "complete",
          modal_path: "generated/1f806646-f5eb-468c-95d8-e2d1d276d6de.png",
          preview_path: "generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp",
          width: 1024,
          height: 1024,
        }),
      }),
    );

    expect(response.status).toBe(200);
    expect(completeGeneration).toHaveBeenCalledWith(
      expect.objectContaining({
        generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
        modalPath: "generated/1f806646-f5eb-468c-95d8-e2d1d276d6de.png",
        previewPath: "generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp",
      }),
    );
    await expect(response.json()).resolves.toMatchObject({
      status: "complete",
      generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
      imageUrl: "/api/generated-images/generated/1f806646-f5eb-468c-95d8-e2d1d276d6de.png",
      previewUrl:
        "/api/generated-images/generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp",
    });
  });

  it("returns webhook-completed DB state without polling Modal", async () => {
    getGenerationById.mockResolvedValueOnce(generation());
    const { GET } = await import("./[callId]/route");

    const response = await GET(
      new Request(
        "https://app.test/api/generations/modal-call?generationId=9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
      ),
      { params: Promise.resolve({ callId: "modal-call" }) },
    );

    expect(response.status).toBe(200);
    expect(fetchModalStatus).not.toHaveBeenCalled();
    await expect(response.json()).resolves.toMatchObject({
      status: "complete",
      generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
    });
  });

  it("falls back to Modal polling when the DB row is not complete yet", async () => {
    getGenerationById.mockResolvedValueOnce(generation({ status: "pending" }));
    fetchModalStatus.mockResolvedValueOnce({
      status: "complete",
      result: {
        modal_path: "generated/1f806646-f5eb-468c-95d8-e2d1d276d6de.png",
        preview_path: "generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp",
        width: 1024,
        height: 1024,
        content_type: "image/png",
      },
    });
    completeGeneration.mockResolvedValueOnce(generation());
    const { GET } = await import("./[callId]/route");

    const response = await GET(
      new Request(
        "https://app.test/api/generations/modal-call?generationId=9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
      ),
      { params: Promise.resolve({ callId: "modal-call" }) },
    );

    expect(response.status).toBe(200);
    expect(fetchModalStatus).toHaveBeenCalledWith("modal-call");
    expect(completeGeneration).toHaveBeenCalledOnce();
    await expect(response.json()).resolves.toMatchObject({
      status: "complete",
      generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
    });
  });
});
