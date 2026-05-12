import { beforeEach, describe, expect, it, vi } from "vitest";

const completeGeneration = vi.fn();
const getGenerationById = vi.fn();
const modalFileUrl = vi.fn((modalPath: string) => `https://modal.test/files/${modalPath}`);

vi.mock("@/lib/db", () => ({
  completeGeneration,
  getGenerationById,
}));

vi.mock("@/lib/modal", () => ({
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

describe("generation completion webhook and DB status", () => {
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

  it("persists R2 URLs when Modal uploads outputs before the webhook", async () => {
    completeGeneration.mockResolvedValueOnce(
      generation({
        storageProvider: "r2",
        r2OriginalKey:
          "outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
        r2PreviewKey:
          "outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
        originalUrl:
          "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
        previewUrl:
          "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
      }),
    );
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
          storage_provider: "r2",
          r2_original_key:
            "outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
          r2_preview_key:
            "outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
          original_url:
            "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
          preview_url:
            "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
          width: 1024,
          height: 1024,
        }),
      }),
    );

    expect(response.status).toBe(200);
    expect(completeGeneration).toHaveBeenCalledWith(
      expect.objectContaining({
        storageProvider: "r2",
        originalUrl:
          "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
        previewUrl:
          "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
      }),
    );
    await expect(response.json()).resolves.toMatchObject({
      imageUrl:
        "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_1024x1024.png",
      previewUrl:
        "https://images.example.com/outputs/1f806646-f5eb-468c-95d8-e2d1d276d6de/1f806646-f5eb-468c-95d8-e2d1d276d6de_512x512.webp",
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
    await expect(response.json()).resolves.toMatchObject({
      status: "complete",
      generationId: "9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
    });
  });

  it("keeps pending generations pending until the webhook completes the DB row", async () => {
    getGenerationById.mockResolvedValueOnce(generation({ status: "pending" }));
    const { GET } = await import("./[callId]/route");

    const response = await GET(
      new Request(
        "https://app.test/api/generations/modal-call?generationId=9c682f17-e1e2-4a73-8fc9-2f02d2b66b9a",
      ),
      { params: Promise.resolve({ callId: "modal-call" }) },
    );

    expect(response.status).toBe(200);
    expect(completeGeneration).not.toHaveBeenCalled();
    await expect(response.json()).resolves.toMatchObject({
      status: "pending",
    });
  });
});
