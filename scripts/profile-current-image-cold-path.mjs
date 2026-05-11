#!/usr/bin/env bun

import { performance } from "node:perf_hooks";

const BASE_URL = "https://hopper-gen-zeta.vercel.app";
const RUNS = 5;

function normalizePayloadHtml(html) {
  return html.replaceAll('\\"', '"').replaceAll("\\/", "/");
}

function extractFirstArtwork(html) {
  const normalized = normalizePayloadHtml(html);
  const match = normalized.match(
    /"id":"([^"]+)".*?"imageUrl":"([^"]+)","previewUrl":"([^"]+)"/,
  );

  if (!match) {
    throw new Error("Could not find artwork image URLs in homepage payload.");
  }

  return {
    id: match[1],
    imageUrl: new URL(match[2], BASE_URL).toString(),
    previewUrl: new URL(match[3], BASE_URL).toString(),
  };
}

async function timedFetch(label, url, run) {
  const cacheBustedUrl = new URL(url);
  cacheBustedUrl.searchParams.set("__cold_profile", `${Date.now()}-${run}`);

  const startedAt = performance.now();
  const response = await fetch(cacheBustedUrl, {
    cache: "no-store",
    redirect: "follow",
  });
  const firstByteAt = performance.now();
  const bytes = await response.arrayBuffer();
  const finishedAt = performance.now();

  return {
    label,
    run,
    status: response.status,
    ok: response.ok,
    ttfbMs: Math.round((firstByteAt - startedAt) * 10) / 10,
    totalMs: Math.round((finishedAt - startedAt) * 10) / 10,
    downloadMs: Math.round((finishedAt - firstByteAt) * 10) / 10,
    kb: Math.round(bytes.byteLength / 102.4) / 10,
    vercelCache: response.headers.get("x-vercel-cache") ?? "n/a",
    cacheControl: response.headers.get("cache-control") ?? "n/a",
    contentType: response.headers.get("content-type") ?? "n/a",
    url: cacheBustedUrl.toString(),
  };
}

function percentile(values, fraction) {
  const sorted = [...values].sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.ceil(sorted.length * fraction) - 1);
  return sorted[index] ?? 0;
}

function summarize(label, rows) {
  const totals = rows.map((row) => row.totalMs);
  const ttfbs = rows.map((row) => row.ttfbMs);

  return {
    label,
    runs: rows.length,
    p50TotalMs: percentile(totals, 0.5),
    p95TotalMs: percentile(totals, 0.95),
    p50TtfbMs: percentile(ttfbs, 0.5),
    p95TtfbMs: percentile(ttfbs, 0.95),
    avgKB: Math.round((rows.reduce((sum, row) => sum + row.kb, 0) / rows.length) * 10) / 10,
    cacheStates: [...new Set(rows.map((row) => row.vercelCache))].join(", "),
  };
}

async function main() {
  const homepage = await (await fetch(BASE_URL, { cache: "no-store" })).text();
  const artwork = extractFirstArtwork(homepage);
  const results = [];

  for (let run = 1; run <= RUNS; run += 1) {
    results.push(await timedFetch("preview", artwork.previewUrl, run));
    results.push(await timedFetch("expanded-image", artwork.imageUrl, run));
  }

  console.log(`Artwork: ${artwork.id}`);
  console.log(`Preview URL: ${artwork.previewUrl}`);
  console.log(`Expanded URL: ${artwork.imageUrl}`);
  console.table([
    summarize(
      "preview",
      results.filter((row) => row.label === "preview"),
    ),
    summarize(
      "expanded-image",
      results.filter((row) => row.label === "expanded-image"),
    ),
  ]);
  console.table(
    results.map((row) => ({
      label: row.label,
      run: row.run,
      status: row.status,
      totalMs: row.totalMs,
      ttfbMs: row.ttfbMs,
      downloadMs: row.downloadMs,
      kb: row.kb,
      cache: row.vercelCache,
      type: row.contentType,
    })),
  );
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exit(1);
});
