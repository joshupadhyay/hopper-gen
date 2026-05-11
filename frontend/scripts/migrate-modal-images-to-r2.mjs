#!/usr/bin/env bun

import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, rm, stat, writeFile } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import postgres from "postgres";

const SCRIPT_DIR = dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = resolve(SCRIPT_DIR, "..");
const REPO_ROOT = resolve(FRONTEND_DIR, "..");
const DEFAULT_NODE22_DIR =
  "/Users/joshu/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin";
const IMMUTABLE_CACHE = "public, max-age=31536000, immutable";
const PREVIEW_SIZE = 512;

function parseArgs(argv) {
  const options = {
    dryRun: false,
    limit: null,
    bucket: process.env.R2_BUCKET ?? "hopper-gen-pr",
    publicBaseUrl: process.env.R2_PUBLIC_BASE_URL,
    modalVolume: process.env.MODAL_VOLUME ?? "hopper-gallery",
    workDir: process.env.R2_MIGRATION_WORK_DIR ?? "/tmp/hopper-r2-migration",
    skipExisting: true,
    updateDb: true,
    json: false,
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];

    if (arg === "--dry-run") {
      options.dryRun = true;
    } else if (arg === "--limit") {
      options.limit = Number(argv[index + 1]);
      index += 1;
    } else if (arg === "--bucket") {
      options.bucket = argv[index + 1] ?? options.bucket;
      index += 1;
    } else if (arg === "--public-base-url") {
      options.publicBaseUrl = argv[index + 1] ?? options.publicBaseUrl;
      index += 1;
    } else if (arg === "--modal-volume") {
      options.modalVolume = argv[index + 1] ?? options.modalVolume;
      index += 1;
    } else if (arg === "--work-dir") {
      options.workDir = argv[index + 1] ?? options.workDir;
      index += 1;
    } else if (arg === "--no-skip-existing") {
      options.skipExisting = false;
    } else if (arg === "--no-db-update") {
      options.updateDb = false;
    } else if (arg === "--json") {
      options.json = true;
    } else if (arg === "--help" || arg === "-h") {
      printHelp();
      process.exit(0);
    }
  }

  if (options.limit !== null && (!Number.isFinite(options.limit) || options.limit <= 0)) {
    throw new Error("--limit must be a positive number.");
  }

  if (!options.publicBaseUrl) {
    throw new Error("Set R2_PUBLIC_BASE_URL or pass --public-base-url.");
  }

  options.publicBaseUrl = options.publicBaseUrl.replace(/\/$/, "");
  return options;
}

function printHelp() {
  console.log(`Usage: bun frontend/scripts/migrate-modal-images-to-r2.mjs [options]

Migrates DB-referenced Modal Volume images to Cloudflare R2.

Options:
  --dry-run                    Print planned objects without downloading or uploading
  --limit <n>                  Limit rows for smoke testing
  --bucket <name>              R2 bucket name (default: hopper-gen-pr)
  --public-base-url <url>      Public image base URL, e.g. https://images.example.com
  --modal-volume <name>        Modal volume name (default: hopper-gallery)
  --work-dir <path>            Local temp directory (default: /tmp/hopper-r2-migration)
  --no-skip-existing           Upload even if an object can already be fetched from R2
  --no-db-update               Upload only; do not update generation rows
  --json                       Print the final report as JSON
`);
}

function commandEnv() {
  return {
    ...process.env,
    PATH: `${DEFAULT_NODE22_DIR}:${process.env.PATH ?? ""}`,
  };
}

async function runCommand(command, args, options = {}) {
  const { allowFailure = false, cwd = REPO_ROOT } = options;

  return await new Promise((resolvePromise, reject) => {
    const child = spawn(command, args, {
      cwd,
      env: commandEnv(),
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";

    child.stdout.on("data", (chunk) => {
      stdout += chunk.toString();
    });
    child.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });
    child.on("error", reject);
    child.on("close", (code) => {
      const result = { code: code ?? 0, stdout, stderr };
      if (result.code !== 0 && !allowFailure) {
        reject(
          new Error(
            `${command} ${args.join(" ")} failed with code ${result.code}\n${stderr || stdout}`,
          ),
        );
        return;
      }

      resolvePromise(result);
    });
  });
}

function imageIdFromModalPath(modalPath) {
  return basename(modalPath).replace(/\.[^.]+$/, "");
}

function objectKeys(row) {
  const imageId = imageIdFromModalPath(row.modal_path);

  return {
    imageId,
    originalKey: `outputs/${imageId}/${imageId}_${row.width}x${row.height}.png`,
    previewKey: `outputs/${imageId}/${imageId}_${PREVIEW_SIZE}x${PREVIEW_SIZE}.webp`,
  };
}

function objectUrl(publicBaseUrl, key) {
  return `${publicBaseUrl}/${key.split("/").map(encodeURIComponent).join("/")}`;
}

async function ensureSchema(sql) {
  await sql`
    alter table generations
    add column if not exists storage_provider text not null default 'modal';
  `;
  await sql`
    alter table generations
    add column if not exists r2_original_key text;
  `;
  await sql`
    alter table generations
    add column if not exists r2_preview_key text;
  `;
  await sql`
    alter table generations
    add column if not exists original_url text;
  `;
  await sql`
    alter table generations
    add column if not exists preview_url text;
  `;
}

async function getRows(sql, limit) {
  const rows = await sql`
    select
      g.id,
      g.modal_path,
      g.preview_path,
      g.content_type,
      g.width,
      g.height,
      g.storage_provider,
      g.r2_original_key,
      g.r2_preview_key,
      g.original_url,
      g.preview_url,
      a.id as artwork_id,
      a.published_at
    from generations g
    join artworks a on a.generation_id = g.id
    where g.modal_path like 'generated/%'
    order by a.published_at desc
    ${limit ? sql`limit ${limit}` : sql``};
  `;

  return rows;
}

async function r2ObjectExists(bucket, key, workDir) {
  const destination = join(workDir, ".r2-check", createHash("sha1").update(key).digest("hex"));
  await mkdir(dirname(destination), { recursive: true });
  const result = await runCommand(
    "bunx",
    ["wrangler", "r2", "object", "get", `${bucket}/${key}`, "--file", destination, "--remote"],
    { allowFailure: true },
  );
  await rm(destination, { force: true });

  return result.code === 0;
}

async function downloadModalFile(volume, remotePath, localPath) {
  await mkdir(dirname(localPath), { recursive: true });
  await runCommand("modal", ["volume", "get", volume, remotePath, localPath, "--force"]);
}

async function generatePreview(originalPath, previewPath) {
  await mkdir(dirname(previewPath), { recursive: true });
  const code = `
from PIL import Image
from pathlib import Path
source = Path(${JSON.stringify(originalPath)})
target = Path(${JSON.stringify(previewPath)})
target.parent.mkdir(parents=True, exist_ok=True)
image = Image.open(source)
image.thumbnail((${PREVIEW_SIZE}, ${PREVIEW_SIZE}))
if image.mode not in ("RGB", "RGBA"):
    image = image.convert("RGB")
image.save(target, format="WEBP", quality=82, method=6)
`;

  await runCommand("uv", ["run", "python", "-c", code], { cwd: join(REPO_ROOT, "scripts") });
}

async function uploadR2Object(bucket, key, filePath, contentType) {
  await runCommand("bunx", [
    "wrangler",
    "r2",
    "object",
    "put",
    `${bucket}/${key}`,
    "--file",
    filePath,
    "--content-type",
    contentType,
    "--cache-control",
    IMMUTABLE_CACHE,
    "--remote",
    "--force",
  ]);
}

async function fileSize(path) {
  return (await stat(path)).size;
}

async function migrateRow(sql, row, options) {
  const { imageId, originalKey, previewKey } = objectKeys(row);
  const originalUrl = objectUrl(options.publicBaseUrl, originalKey);
  const previewUrl = objectUrl(options.publicBaseUrl, previewKey);
  const originalPath = join(options.workDir, "modal", `${imageId}.png`);
  const previewPath = join(options.workDir, "modal", `${imageId}.webp`);
  const report = {
    generationId: row.id,
    artworkId: row.artwork_id,
    modalPath: row.modal_path,
    modalPreviewPath: row.preview_path,
    originalKey,
    previewKey,
    originalUrl,
    previewUrl,
    status: "planned",
    skipped: false,
    originalBytes: 0,
    previewBytes: 0,
    error: null,
  };

  if (options.dryRun) {
    return report;
  }

  try {
    const originalExists =
      options.skipExisting && (await r2ObjectExists(options.bucket, originalKey, options.workDir));
    const previewExists =
      options.skipExisting && (await r2ObjectExists(options.bucket, previewKey, options.workDir));

    if (!originalExists) {
      await downloadModalFile(options.modalVolume, row.modal_path, originalPath);
      await uploadR2Object(options.bucket, originalKey, originalPath, "image/png");
    }

    if (!previewExists) {
      if (row.preview_path) {
        const previewDownload = await runCommand(
          "modal",
          ["volume", "get", options.modalVolume, row.preview_path, previewPath, "--force"],
          { allowFailure: true },
        );

        if (previewDownload.code !== 0) {
          if (originalExists) {
            await downloadModalFile(options.modalVolume, row.modal_path, originalPath);
          }
          await generatePreview(originalPath, previewPath);
        }
      } else {
        if (originalExists) {
          await downloadModalFile(options.modalVolume, row.modal_path, originalPath);
        }
        await generatePreview(originalPath, previewPath);
      }

      await uploadR2Object(options.bucket, previewKey, previewPath, "image/webp");
    }

    report.originalBytes = await fileSize(originalPath).catch(() => 0);
    report.previewBytes = await fileSize(previewPath).catch(() => 0);
    report.skipped = originalExists && previewExists;
    report.status = report.skipped ? "already-present" : "uploaded";

    if (options.updateDb) {
      await sql`
        update generations
        set
          storage_provider = 'r2',
          r2_original_key = ${originalKey},
          r2_preview_key = ${previewKey},
          original_url = ${originalUrl},
          preview_url = ${previewUrl}
        where id = ${row.id};
      `;
      report.status = report.skipped ? "already-present-db-updated" : "uploaded-db-updated";
    }
  } catch (error) {
    report.status = "failed";
    report.error = error instanceof Error ? error.message : String(error);
  }

  return report;
}

function printReport(report, json) {
  if (json) {
    console.log(JSON.stringify(report, null, 2));
    return;
  }

  console.log(
    `Rows=${report.rows} uploaded=${report.uploaded} skipped=${report.skipped} failed=${report.failed} dryRun=${report.dryRun}`,
  );
  console.table(
    report.items.map((item) => ({
      generationId: item.generationId,
      status: item.status,
      originalKey: item.originalKey,
      previewKey: item.previewKey,
      error: item.error,
    })),
  );
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  const databaseUrl = process.env.DATABASE_URL;

  if (!databaseUrl) {
    throw new Error("Set DATABASE_URL before running the migration.");
  }

  const sql = postgres(databaseUrl, { prepare: false, max: 2 });
  await mkdir(options.workDir, { recursive: true });

  try {
    await ensureSchema(sql);
    const rows = await getRows(sql, options.limit);
    const items = [];

    for (const row of rows) {
      items.push(await migrateRow(sql, row, options));
      await writeFile(
        join(options.workDir, "migration-report.json"),
        JSON.stringify(items, null, 2),
      );
    }

    const report = {
      bucket: options.bucket,
      publicBaseUrl: options.publicBaseUrl,
      dryRun: options.dryRun,
      rows: rows.length,
      uploaded: items.filter((item) => item.status.includes("uploaded")).length,
      skipped: items.filter((item) => item.status.includes("already-present")).length,
      failed: items.filter((item) => item.status === "failed").length,
      items,
    };
    printReport(report, options.json);
  } finally {
    await sql.end({ timeout: 5 });
  }
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exit(1);
});
