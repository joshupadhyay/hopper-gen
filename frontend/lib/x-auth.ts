import { createHash } from "node:crypto";

export const X_AUTH_CALLBACK_PATH = "/api/auth/x/callback";
export const X_OAUTH_RETURN_COOKIE = "hopper_x_oauth_return";
export const X_OAUTH_STATE_COOKIE = "hopper_x_oauth_state";
export const X_OAUTH_VERIFIER_COOKIE = "hopper_x_oauth_verifier";

export function base64Url(input: Buffer) {
  return input
    .toString("base64")
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/g, "");
}

export function getXCallbackUrl(request: Request) {
  return new URL(X_AUTH_CALLBACK_PATH, request.url).toString();
}

export function createCodeChallenge(verifier: string) {
  return base64Url(createHash("sha256").update(verifier).digest());
}
