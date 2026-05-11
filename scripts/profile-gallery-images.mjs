#!/usr/bin/env node

import { performance } from "node:perf_hooks";

const DEFAULT_BASE_URL = "https://hopper-gen-zeta.vercel.app";
const DEFAULT_LIMIT = 24;
const DEFAULT_CONCURRENCY = 4;

function parseArgs(argv) {
  const options = {
    baseUrl: DEFAULT_BASE_URL,
    limit: DEFAULT_LIMIT,
    concurrency: DEFAULT_CONCURRENCY,
    cold: false,
    json: false,
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];

    if (arg === "--base-url") {
      options.baseUrl = argv[index + 1] ?? options.baseUrl;
      index += 1;
    } else if (arg === "--limit") {
      options.limit = Number(argv[index + 1] ?? options.limit);
      index += 1;
    } else if (arg === "--concurrency") {
      options.concurrency = Number(argv[index + 1] ?? options.concurrency);
      index += 1;
    } else if (arg === "--cold") {
      options.cold = true;
    } else if (arg === "--json") {
      options.json = true;
    } else if (arg === "--help" || arg === "-h") {
      printHelp();
      process.exit(0);
    }
  }

  options.baseUrl = options.baseUrl.replace(/\/$/, "");
  options.limit = Number.isFinite(options.limit) && options.limit > 0 ? options.limit : DEFAULT_LIMIT;
  options.concurrency =
    Number.isFinite(options.concurrency) && options.concurrency > 0
      ? options.concurrency
      : DEFAULT_CONCURRENCY;

  return options;
}

function printHelp() {
  console.log(`Usage: bun scripts/profile-gallery-images.mjs [options]

Options:
  --base-url <url>      Site origin to profile (default: ${DEFAULT_BASE_URL})
  --limit <n>           Number of homepage image URLs to fetch (default: ${DEFAULT_LIMIT})
  --concurrency <n>     Parallel image requests (default: ${DEFAULT_CONCURRENCY})
  --cold                Append a cache-busting query param to image URLs
  --json                Print raw JSON instead of a table
`);
}

function unique(values) {
  return [...new Set(values)];
}

function percentile(values, fraction) {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((first, second) => first - second);
  const index = Math.min(sorted.length - 1, Math.ceil(sorted.length * fraction) - 1);
  return sorted[index];
}

function round(value) {
  return Math.round(value * 10) / 10;
}

function routeClass(pathname) {
  if (pathname.startsWith("/api/generated-images/")) return "modal-preview";
  if (pathname.startsWith("/artwork/") && pathname.endsWith("/image")) return "artwork-image";
  if (pathname.startsWith("/artwork/") && pathname.endsWith("/preview")) return "artwork-preview";
  if (pathname.startsWith("/api/output-images/")) return "local-output";
  return "other";
}

function extractImageUrls(html, baseUrl) {
  const normalizedHtml = html.replaceAll('\\"', '"').replaceAll("\\/", "/");
  const matches = [
    ...normalizedHtml.matchAll(
      /"(?:imageUrl|previewUrl)":"(\/[^"]+\.(?:png|webp)|\/artwork\/[^"]+\/(?:image|preview))"/g,
    ),
  ];

  const paths = matches.map((match) => match[1]);
  const previewFirst = unique(paths).sort((first, second) => {
    const firstIsPreview = first.includes("/previews/") || first.endsWith("/preview");
    const secondIsPreview = second.includes("/previews/") || second.endsWith("/preview");

    if (firstIsPreview === secondIsPreview) return 0;
    return firstIsPreview ? -1 : 1;
  });

  return previewFirst.map((path) => new URL(path, baseUrl).toString());
}

async function fetchHome(baseUrl) {
  const startedAt = performance.now();
  const response = await fetch(baseUrl, { cache: "no-store" });
  const firstByteAt = performance.now();
  const html = await response.text();
  const finishedAt = performance.now();

  return {
    html,
    home: {
      status: response.status,
      ttfbMs: round(firstByteAt - startedAt),
      totalMs: round(finishedAt - startedAt),
      bytes: Buffer.byteLength(html),
      cacheControl: response.headers.get("cache-control"),
      vercelCache: response.headers.get("x-vercel-cache"),
    },
  };
}

async function fetchImage(url, options) {
  const requestUrl = new URL(url);
  if (options.cold) {
    requestUrl.searchParams.set("__profile", `${Date.now()}-${Math.random().toString(36).slice(2)}`);
  }

  const startedAt = performance.now();
  let response;

  try {
    response = await fetch(requestUrl, { cache: "no-store", redirect: "follow" });
  } catch (error) {
    return {
      url,
      requestUrl: requestUrl.toString(),
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    };
  }

  const firstByteAt = performance.now();
  const bytes = await response.arrayBuffer();
  const finishedAt = performance.now();
  const pathname = new URL(url).pathname;

  return {
    url,
    requestUrl: requestUrl.toString(),
    routeClass: routeClass(pathname),
    status: response.status,
    ok: response.ok,
    contentType: response.headers.get("content-type"),
    cacheControl: response.headers.get("cache-control"),
    vercelCache: response.headers.get("x-vercel-cache"),
    contentLength: Number(response.headers.get("content-length")) || bytes.byteLength,
    ttfbMs: round(firstByteAt - startedAt),
    downloadMs: round(finishedAt - firstByteAt),
    totalMs: round(finishedAt - startedAt),
  };
}

async function mapConcurrent(items, concurrency, mapper) {
  const results = [];
  let nextIndex = 0;

  async function worker() {
    while (nextIndex < items.length) {
      const index = nextIndex;
      nextIndex += 1;
      results[index] = await mapper(items[index], index);
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, worker));
  return results;
}

function summarize(results) {
  const groups = new Map();

  for (const result of results) {
    const key = result.routeClass ?? "error";
    const current = groups.get(key) ?? [];
    current.push(result);
    groups.set(key, current);
  }

  return [...groups.entries()].map(([key, rows]) => {
    const successful = rows.filter((row) => row.ok);
    const totals = successful.map((row) => row.totalMs);
    const ttfbs = successful.map((row) => row.ttfbMs);
    const bytes = successful.reduce((sum, row) => sum + row.contentLength, 0);

    return {
      routeClass: key,
      count: rows.length,
      ok: successful.length,
      p50TotalMs: round(percentile(totals, 0.5)),
      p95TotalMs: round(percentile(totals, 0.95)),
      p50TtfbMs: round(percentile(ttfbs, 0.5)),
      p95TtfbMs: round(percentile(ttfbs, 0.95)),
      totalMB: round(bytes / 1024 / 1024),
      cacheStates: unique(successful.map((row) => row.vercelCache ?? "n/a")).join(", "),
    };
  });
}

function printResult(payload) {
  console.log(`Profiled ${payload.baseUrl}`);
  console.log(
    `Homepage: status=${payload.home.status} ttfb=${payload.home.ttfbMs}ms total=${payload.home.totalMs}ms bytes=${payload.home.bytes} cache=${payload.home.vercelCache ?? "n/a"}`,
  );
  console.log(`Images: ${payload.results.length} requests, concurrency=${payload.concurrency}, cold=${payload.cold}`);
  console.table(payload.summary);
  console.table(
    payload.results.map((row, index) => ({
      "#": index + 1,
      route: row.routeClass,
      status: row.status,
      totalMs: row.totalMs,
      ttfbMs: row.ttfbMs,
      downloadMs: row.downloadMs,
      kb: row.contentLength ? Math.round(row.contentLength / 1024) : 0,
      cache: row.vercelCache ?? "n/a",
      path: new URL(row.url).pathname.slice(0, 80),
    })),
  );
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const { html, home } = await fetchHome(options.baseUrl);
  const imageUrls = extractImageUrls(html, options.baseUrl).slice(0, options.limit);

  if (imageUrls.length === 0) {
    throw new Error("No image URLs found in homepage payload.");
  }

  const results = await mapConcurrent(imageUrls, options.concurrency, (url) =>
    fetchImage(url, options),
  );
  const payload = {
    baseUrl: options.baseUrl,
    cold: options.cold,
    concurrency: options.concurrency,
    home,
    summary: summarize(results),
    results,
  };

  if (options.json) {
    console.log(JSON.stringify(payload, null, 2));
  } else {
    printResult(payload);
  }
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exit(1);
});
