import { Buffer } from "node:buffer";

import { NextRequest, NextResponse } from "next/server";

import { appConfig } from "@/lib/config";
import {
  getXCallbackUrl,
  X_OAUTH_RETURN_COOKIE,
  X_OAUTH_STATE_COOKIE,
  X_OAUTH_VERIFIER_COOKIE,
} from "@/lib/x-auth";

type XTokenResponse = {
  access_token?: string;
  expires_in?: number;
  refresh_token?: string;
  scope?: string;
  token_type?: string;
};

type XProfileResponse = {
  data?: {
    id: string;
    name: string;
    username: string;
    profile_image_url?: string;
  };
};

const X_ACCESS_TOKEN_COOKIE = "hopper_x_access_token";
const X_REFRESH_TOKEN_COOKIE = "hopper_x_refresh_token";
const X_PROFILE_COOKIE = "hopper_x_profile";

function getRedirectUrl(request: NextRequest, status: string) {
  const returnTo = request.cookies.get(X_OAUTH_RETURN_COOKIE)?.value;
  const url = new URL(returnTo?.startsWith("/") ? returnTo : "/", request.url);
  url.searchParams.set("xAuth", status);
  return url;
}

function getSecureCookie(request: NextRequest) {
  return new URL(request.url).protocol === "https:";
}

function encodeCookieJson(value: unknown) {
  return Buffer.from(JSON.stringify(value), "utf8").toString("base64url");
}

async function exchangeCodeForToken(input: {
  code: string;
  codeVerifier: string;
  redirectUri: string;
}) {
  if (!appConfig.xClientId) {
    throw new Error("Missing X_CLIENT_ID.");
  }

  const body = new URLSearchParams({
    code: input.code,
    code_verifier: input.codeVerifier,
    grant_type: "authorization_code",
    redirect_uri: input.redirectUri,
  });
  const headers = new Headers({
    "content-type": "application/x-www-form-urlencoded",
  });

  if (appConfig.xClientSecret) {
    const credentials = Buffer.from(
      `${appConfig.xClientId}:${appConfig.xClientSecret}`,
      "utf8",
    ).toString("base64");
    headers.set("authorization", `Basic ${credentials}`);
  } else {
    body.set("client_id", appConfig.xClientId);
  }

  const response = await fetch("https://api.x.com/2/oauth2/token", {
    body,
    headers,
    method: "POST",
  });

  if (!response.ok) {
    throw new Error(`X token exchange failed with ${response.status}.`);
  }

  return (await response.json()) as XTokenResponse;
}

async function fetchXProfile(accessToken: string) {
  const url = new URL("https://api.x.com/2/users/me");
  url.searchParams.set("user.fields", "profile_image_url,username,name");

  const response = await fetch(url, {
    headers: {
      authorization: `Bearer ${accessToken}`,
    },
  });

  if (!response.ok) {
    throw new Error(`X profile fetch failed with ${response.status}.`);
  }

  return (await response.json()) as XProfileResponse;
}

export async function GET(request: NextRequest) {
  const error = request.nextUrl.searchParams.get("error");
  if (error) {
    return NextResponse.redirect(getRedirectUrl(request, "denied"));
  }

  const code = request.nextUrl.searchParams.get("code");
  const state = request.nextUrl.searchParams.get("state");
  const expectedState = request.cookies.get(X_OAUTH_STATE_COOKIE)?.value;
  const codeVerifier = request.cookies.get(X_OAUTH_VERIFIER_COOKIE)?.value;

  if (!code || !state || !expectedState || state !== expectedState) {
    return NextResponse.redirect(getRedirectUrl(request, "invalid_state"));
  }

  if (!codeVerifier) {
    return NextResponse.redirect(getRedirectUrl(request, "missing_verifier"));
  }

  if (!appConfig.xClientId) {
    return NextResponse.redirect(getRedirectUrl(request, "needs_config"));
  }

  try {
    const token = await exchangeCodeForToken({
      code,
      codeVerifier,
      redirectUri: getXCallbackUrl(request),
    });

    if (!token.access_token) {
      return NextResponse.redirect(getRedirectUrl(request, "missing_token"));
    }

    const profile = await fetchXProfile(token.access_token);
    const redirectUrl = getRedirectUrl(request, "connected");

    if (profile.data?.username) {
      redirectUrl.searchParams.set("xHandle", `@${profile.data.username}`);
    }

    const response = NextResponse.redirect(redirectUrl);
    const secure = getSecureCookie(request);
    const tokenMaxAge = token.expires_in ?? 2 * 60 * 60;

    response.cookies.set(X_ACCESS_TOKEN_COOKIE, token.access_token, {
      httpOnly: true,
      maxAge: tokenMaxAge,
      path: "/",
      sameSite: "lax",
      secure,
    });

    if (token.refresh_token) {
      response.cookies.set(X_REFRESH_TOKEN_COOKIE, token.refresh_token, {
        httpOnly: true,
        maxAge: 30 * 24 * 60 * 60,
        path: "/",
        sameSite: "lax",
        secure,
      });
    }

    if (profile.data) {
      response.cookies.set(X_PROFILE_COOKIE, encodeCookieJson(profile.data), {
        httpOnly: false,
        maxAge: tokenMaxAge,
        path: "/",
        sameSite: "lax",
        secure,
      });
    }

    response.cookies.delete(X_OAUTH_STATE_COOKIE);
    response.cookies.delete(X_OAUTH_VERIFIER_COOKIE);
    response.cookies.delete(X_OAUTH_RETURN_COOKIE);

    return response;
  } catch {
    return NextResponse.redirect(getRedirectUrl(request, "exchange_failed"));
  }
}
