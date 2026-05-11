import postgres from "postgres";
import slugify from "slugify";

import { appConfig, requireConfigValue } from "@/lib/config";
import type { ArtworkRecord, GenerationRecord } from "@/lib/types";

let sql: postgres.Sql | null = null;

let schemaPromise: Promise<void> | null = null;

function getSql() {
  if (!sql) {
    sql = postgres(requireConfigValue(appConfig.databaseUrl, "DATABASE_URL"), {
      prepare: false,
      max: 5,
    });
  }

  return sql;
}

async function ensureSchema() {
  if (!schemaPromise) {
    schemaPromise = (async () => {
      const db = getSql();

      await db`
        create extension if not exists pgcrypto;
      `;

      await db`
        create table if not exists generations (
          id uuid primary key default gen_random_uuid(),
          client_run_id text not null unique,
          user_prompt text not null,
          full_prompt text not null,
          modal_path text not null,
          preview_path text,
          storage_provider text not null default 'modal',
          r2_original_key text,
          r2_preview_key text,
          original_url text,
          preview_url text,
          content_type text not null default 'image/png',
          width integer not null,
          height integer not null,
          status text not null default 'generated',
          creator_token_hash text,
          finalized_at timestamptz,
          created_at timestamptz not null default now()
        );
      `;

      await db`
        create table if not exists artworks (
          id uuid primary key default gen_random_uuid(),
          generation_id uuid not null unique references generations(id) on delete cascade,
          slug text not null unique,
          title text not null,
          description text not null default '',
          attribution text not null,
          frame_id text not null default 'frameless',
          created_at timestamptz not null default now(),
          published_at timestamptz not null default now()
        );
      `;

      await db`
        create index if not exists artworks_published_at_idx on artworks (published_at desc);
      `;

      await db`
        alter table generations
        add column if not exists client_run_id text;
      `;

      await db`
        update generations
        set client_run_id = id::text
        where client_run_id is null;
      `;

      await db`
        alter table generations
        alter column client_run_id set not null;
      `;

      await db`
        create unique index if not exists generations_client_run_id_idx
        on generations (client_run_id);
      `;

      await db`
        alter table generations
        add column if not exists creator_token_hash text;
      `;

      await db`
        alter table generations
        add column if not exists finalized_at timestamptz;
      `;

      await db`
        alter table generations
        add column if not exists preview_path text;
      `;

      await db`
        alter table generations
        add column if not exists storage_provider text not null default 'modal';
      `;

      await db`
        alter table generations
        add column if not exists r2_original_key text;
      `;

      await db`
        alter table generations
        add column if not exists r2_preview_key text;
      `;

      await db`
        alter table generations
        add column if not exists original_url text;
      `;

      await db`
        alter table generations
        add column if not exists preview_url text;
      `;

      await db`
        alter table artworks
        add column if not exists description text not null default '';
      `;

      await db`
        alter table artworks
        add column if not exists frame_id text not null default 'frameless';
      `;
    })();
  }

  await schemaPromise;
}

type GenerationRow = {
  id: string;
  client_run_id: string;
  user_prompt: string;
  full_prompt: string;
  modal_path: string;
  preview_path: string | null;
  storage_provider: string;
  r2_original_key: string | null;
  r2_preview_key: string | null;
  original_url: string | null;
  preview_url: string | null;
  content_type: string;
  width: number;
  height: number;
  status: string;
  creator_token_hash: string | null;
  finalized_at: Date | null;
  created_at: Date;
};

type ArtworkRow = {
  id: string;
  generation_id: string;
  slug: string;
  title: string;
  description: string;
  attribution: string;
  frame_id: string;
  created_at: Date;
  published_at: Date;
  modal_path: string;
  preview_path: string | null;
  storage_provider: string;
  r2_original_key: string | null;
  r2_preview_key: string | null;
  original_url: string | null;
  preview_url: string | null;
  content_type: string;
  user_prompt: string;
};

function isUuid(value: string) {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(
    value,
  );
}

function mapGeneration(row: GenerationRow): GenerationRecord {
  return {
    id: row.id,
    clientRunId: row.client_run_id,
    userPrompt: row.user_prompt,
    fullPrompt: row.full_prompt,
    modalPath: row.modal_path,
    previewPath: row.preview_path,
    storageProvider: row.storage_provider,
    r2OriginalKey: row.r2_original_key,
    r2PreviewKey: row.r2_preview_key,
    originalUrl: row.original_url,
    previewUrl: row.preview_url,
    contentType: row.content_type,
    width: row.width,
    height: row.height,
    status: row.status,
    createdAt: row.created_at,
    finalizedAt: row.finalized_at,
  };
}

function mapArtwork(row: ArtworkRow): ArtworkRecord {
  return {
    id: row.id,
    generationId: row.generation_id,
    slug: row.slug,
    title: row.title,
    description: row.description,
    attribution: row.attribution,
    frameId: row.frame_id,
    createdAt: row.created_at,
    publishedAt: row.published_at,
    modalPath: row.modal_path,
    previewPath: row.preview_path,
    storageProvider: row.storage_provider,
    r2OriginalKey: row.r2_original_key,
    r2PreviewKey: row.r2_preview_key,
    originalUrl: row.original_url,
    previewUrl: row.preview_url,
    contentType: row.content_type,
    userPrompt: row.user_prompt,
  };
}

export async function createGeneration(input: {
  clientRunId: string;
  userPrompt: string;
  fullPrompt: string;
  modalPath: string;
  previewPath?: string | null;
  storageProvider?: string;
  r2OriginalKey?: string | null;
  r2PreviewKey?: string | null;
  originalUrl?: string | null;
  previewUrl?: string | null;
  contentType: string;
  width: number;
  height: number;
  creatorTokenHash: string | null;
  status?: "pending" | "generated";
}) {
  await ensureSchema();
  const [row] = await getSql()<GenerationRow[]>`
    insert into generations (
      client_run_id,
      user_prompt,
      full_prompt,
      modal_path,
      preview_path,
      storage_provider,
      r2_original_key,
      r2_preview_key,
      original_url,
      preview_url,
      content_type,
      width,
      height,
      creator_token_hash,
      status
    ) values (
      ${input.clientRunId},
      ${input.userPrompt},
      ${input.fullPrompt},
      ${input.modalPath},
      ${input.previewPath ?? null},
      ${input.storageProvider ?? "modal"},
      ${input.r2OriginalKey ?? null},
      ${input.r2PreviewKey ?? null},
      ${input.originalUrl ?? null},
      ${input.previewUrl ?? null},
      ${input.contentType},
      ${input.width},
      ${input.height},
      ${input.creatorTokenHash},
      ${input.status ?? "pending"}
    )
    on conflict (client_run_id) do update set
      user_prompt = excluded.user_prompt,
      full_prompt = excluded.full_prompt,
      modal_path = excluded.modal_path,
      preview_path = excluded.preview_path,
      storage_provider = excluded.storage_provider,
      r2_original_key = excluded.r2_original_key,
      r2_preview_key = excluded.r2_preview_key,
      original_url = excluded.original_url,
      preview_url = excluded.preview_url,
      content_type = excluded.content_type,
      width = excluded.width,
      height = excluded.height,
      creator_token_hash = coalesce(generations.creator_token_hash, excluded.creator_token_hash)
    returning *;
  `;

  return mapGeneration(row);
}

export async function completeGeneration(input: {
  generationId: string;
  modalPath: string;
  previewPath?: string | null;
  storageProvider?: string;
  r2OriginalKey?: string | null;
  r2PreviewKey?: string | null;
  originalUrl?: string | null;
  previewUrl?: string | null;
  contentType: string;
  width: number;
  height: number;
}) {
  await ensureSchema();
  const [row] = await getSql()<GenerationRow[]>`
    update generations
    set
      modal_path = ${input.modalPath},
      preview_path = ${input.previewPath ?? null},
      storage_provider = ${input.storageProvider ?? "modal"},
      r2_original_key = ${input.r2OriginalKey ?? null},
      r2_preview_key = ${input.r2PreviewKey ?? null},
      original_url = ${input.originalUrl ?? null},
      preview_url = ${input.previewUrl ?? null},
      content_type = ${input.contentType},
      width = ${input.width},
      height = ${input.height},
      status = 'generated'
    where id = ${input.generationId}
    returning *;
  `;

  return row ? mapGeneration(row) : null;
}

export async function finalizeArtwork(input: {
  generationId: string;
  ownerTokenHash: string;
  title: string;
  description: string;
  attribution: string;
  frameId: string;
}) {
  await ensureSchema();

  const [generationRow] = await getSql()<GenerationRow[]>`
    select *
    from generations
    where id = ${input.generationId}
    limit 1;
  `;

  if (!generationRow) {
    throw new Error("Generation not found");
  }

  if (
    generationRow.creator_token_hash &&
    generationRow.creator_token_hash !== input.ownerTokenHash
  ) {
    throw new Error("Only the creator can finalize this image.");
  }

  const [existing] = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    where a.generation_id = ${input.generationId}
    limit 1;
  `;

  if (existing) {
    throw new Error("This image has already been finalized.");
  }

  const baseSlug = slugify(input.title, { lower: true, strict: true }) || "untitled";
  let slug = baseSlug;
  let suffix = 1;

  while (true) {
    const [taken] = await getSql()<{ slug: string }[]>`
      select slug
      from artworks
      where slug = ${slug}
      limit 1;
    `;

    if (!taken) {
      break;
    }

    suffix += 1;
    slug = `${baseSlug}-${suffix}`;
  }

  const [row] = await getSql()<{ id: string }[]>`
    insert into artworks (
      generation_id,
      slug,
      title,
      description,
      attribution,
      frame_id
    ) values (
      ${input.generationId},
      ${slug},
      ${input.title.trim()},
      ${input.description.trim()},
      ${input.attribution.trim()},
      ${input.frameId.trim()}
    )
    returning id;
  `;

  await getSql()`
    update generations
    set finalized_at = now()
    where id = ${input.generationId};
  `;

  const [joined] = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    where a.id = ${row.id}
    limit 1;
  `;

  return mapArtwork(joined);
}

export async function listCanvasArtworks(limit = 60) {
  if (!appConfig.databaseUrl) {
    return [];
  }

  await ensureSchema();
  const rows = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    order by a.published_at desc
    limit ${limit};
  `;

  return rows.map(mapArtwork);
}

export async function getGenerationById(id: string) {
  if (!appConfig.databaseUrl) {
    return null;
  }

  if (!isUuid(id)) {
    return null;
  }

  await ensureSchema();
  const [row] = await getSql()<GenerationRow[]>`
    select *
    from generations
    where id = ${id}
    limit 1;
  `;

  return row ? mapGeneration(row) : null;
}

export async function getArtworkByGenerationId(generationId: string) {
  if (!appConfig.databaseUrl) {
    return null;
  }

  if (!isUuid(generationId)) {
    return null;
  }

  await ensureSchema();
  const [row] = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    where a.generation_id = ${generationId}
    limit 1;
  `;

  return row ? mapArtwork(row) : null;
}

export async function getArtworkById(id: string) {
  if (!appConfig.databaseUrl) {
    return null;
  }

  if (!isUuid(id)) {
    return null;
  }

  await ensureSchema();
  const [row] = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    where a.id = ${id}
    limit 1;
  `;

  return row ? mapArtwork(row) : null;
}

export async function getArtworkBySlug(slug: string) {
  if (!appConfig.databaseUrl) {
    return null;
  }

  await ensureSchema();
  const [row] = await getSql()<ArtworkRow[]>`
    select a.*, g.modal_path, g.preview_path, g.storage_provider, g.r2_original_key, g.r2_preview_key, g.original_url, g.preview_url, g.content_type, g.user_prompt
    from artworks a
    join generations g on g.id = a.generation_id
    where a.slug = ${slug}
    limit 1;
  `;

  return row ? mapArtwork(row) : null;
}
