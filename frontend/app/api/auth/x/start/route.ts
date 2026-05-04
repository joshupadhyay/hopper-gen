import { randomBytes } from "node:crypto";

import { NextResponse } from "next/server";
import { z } from "zod";

import { appConfig } from "@/lib/config";
import {
  base64Url,
  createCodeChallenge,
  getXCallbackUrl,
  X_OAUTH_RETURN_COOKIE,
  X_OAUTH_STATE_COOKIE,
  X_OAUTH_VERIFIER_COOKIE,
} from "@/lib/x-auth";

const OAUTH_COOKIE_MAX_AGE = 10 * 60;

const requestSchema = z.object({
  returnTo: z.string().optional(),
});

function getCookieOptions(callbackUrl: string) {
  return {
    httpOnly: true,
    maxAge: OAUTH_COOKIE_MAX_AGE,
    path: "/",
    sameSite: "lax" as const,
    secure: new URL(callbackUrl).protocol === "https:",
  };
}

export async function POST(request: Request) {
  if (!appConfig.xClientId) {
    return NextResponse.json({
      authUrl: null,
      fallbackHandle: "@hopper_guest",
    });
  }

  const callbackUrl = getXCallbackUrl(request);
  const payload = requestSchema.safeParse(await request.json().catch(() => ({})));
  const returnTo = payload.success ? payload.data.returnTo : undefined;
  const state = base64Url(randomBytes(32));
  const verifier = base64Url(randomBytes(64));
  const authorizeUrl = new URL("https://x.com/i/oauth2/authorize");

  authorizeUrl.searchParams.set("response_type", "code");
  authorizeUrl.searchParams.set("client_id", appConfig.xClientId);
  authorizeUrl.searchParams.set("redirect_uri", callbackUrl);
  authorizeUrl.searchParams.set("scope", appConfig.xAuthScope);
  authorizeUrl.searchParams.set("state", state);
  authorizeUrl.searchParams.set("code_challenge", createCodeChallenge(verifier));
  authorizeUrl.searchParams.set("code_challenge_method", "S256");

  const response = NextResponse.json({
    authUrl: authorizeUrl.toString(),
    callbackUrl,
  });
  const cookieOptions = getCookieOptions(callbackUrl);

  response.cookies.set(X_OAUTH_STATE_COOKIE, state, cookieOptions);
  response.cookies.set(X_OAUTH_VERIFIER_COOKIE, verifier, cookieOptions);

  if (returnTo?.startsWith("/")) {
    response.cookies.set(X_OAUTH_RETURN_COOKIE, returnTo, cookieOptions);
  }

  return response;
}
