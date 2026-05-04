import { createHash } from "node:crypto";

export const OWNER_TOKEN_HEADER = "x-hopper-owner-token";

export function hashOwnerToken(token: string) {
  return createHash("sha256").update(token).digest("hex");
}

export function ownerHashFromRequest(request: Request) {
  const token = request.headers.get(OWNER_TOKEN_HEADER)?.trim();

  if (!token) {
    return null;
  }

  return hashOwnerToken(token);
}
