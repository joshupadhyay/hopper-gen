import { NextResponse } from "next/server";

/**
 * OAuth stub for future X/Twitter sign-in integration.
 * TODO: replace with a generated state param and provider authorization URL.
 */
export async function POST() {
  return NextResponse.json({
    authUrl: null,
    fallbackHandle: "@hopper_guest",
  });
}
