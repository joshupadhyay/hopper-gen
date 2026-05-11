import { appConfig, requireConfigValue } from "@/lib/config";

function proxyAuthHeaders(): Record<string, string> {
  const key = requireConfigValue(appConfig.modalKey, "MODAL_KEY");
  const secret = requireConfigValue(appConfig.modalSecret, "MODAL_SECRET");
  return { "Modal-Key": key, "Modal-Secret": secret };
}

function generateBaseUrl(): string {
  const url = requireConfigValue(appConfig.modalGenerateUrl, "MODAL_GENERATE_URL");
  return url.replace(/\/generate\/?$/, "");
}

type ModalGeneratePayload = {
  prompt: string;
  runName: string;
  generationId?: string;
  webhookUrl?: string;
  webhookSecret?: string;
  adapterName: string;
  guidanceScale: number;
  numSteps: number;
  width: number;
  height: number;
};

export type ModalSpawnResult = {
  callId: string;
  runName: string;
};

type ModalImageResult = {
  modal_path?: string;
  modalPath?: string;
  preview_path?: string;
  previewPath?: string;
  r2_original_key?: string;
  r2OriginalKey?: string;
  r2_preview_key?: string;
  r2PreviewKey?: string;
  original_url?: string;
  originalUrl?: string;
  preview_url?: string;
  previewUrl?: string;
  storage_provider?: string;
  storageProvider?: string;
  content_type?: string;
  contentType?: string;
  width?: number;
  height?: number;
};

export type ModalStatusResponse =
  | { status: "pending" }
  | { status: "complete"; result: ModalImageResult }
  | { status: "failed"; error?: string };

export async function spawnViaModal(
  payload: ModalGeneratePayload,
): Promise<ModalSpawnResult> {
  const response = await fetch(`${generateBaseUrl()}/generate`, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      ...proxyAuthHeaders(),
    },
    body: JSON.stringify(payload),
    cache: "no-store",
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Modal spawn failed (${response.status}): ${body}`);
  }

  return (await response.json()) as ModalSpawnResult;
}

export async function fetchModalStatus(callId: string): Promise<ModalStatusResponse> {
  const response = await fetch(
    `${generateBaseUrl()}/status/${encodeURIComponent(callId)}`,
    {
      headers: proxyAuthHeaders(),
      cache: "no-store",
    },
  );

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Modal status failed (${response.status}): ${body}`);
  }

  return (await response.json()) as ModalStatusResponse;
}

export function modalFileUrl(modalPath: string): string {
  const base = requireConfigValue(appConfig.modalFileBaseUrl, "MODAL_FILE_BASE_URL");
  const safePath = modalPath.split("/").map(encodeURIComponent).join("/");
  return `${base.replace(/\/$/, "")}/${safePath}`;
}
