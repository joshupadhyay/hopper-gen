# Gallery storage architecture

## Current decision

Postgres is the source of truth for image metadata, publication state, users, frames, and the
`published_index` used by the chunked infinite canvas. Image bytes should live outside Postgres.

Chunks are computed by the web app backend, not persisted. The client sends a visitor layout seed and
visible chunk coordinates; the backend maps those coordinates to public artworks and returns the
metadata needed to render the chunk.

## Storage model

### Postgres

- `images`: one row per generated/imported image asset.
- `artworks`: public museum cards and display metadata for an image.
- `frames`: supported frame styles.
- `users`: app-level users.
- `auth_accounts`: OAuth/provider identities.
- `generations`: current compatibility table for the existing Modal generation flow.

`artworks.published_index` is a stable numeric ring for chunk selection. When a public artwork is
created, it receives the next sequence value. A chunk seed maps into that index space and queries a
small window of rows.

### Modal Volume

Modal Volume is useful as the generation-side working store. It is close to the GPU job, simple to
write from Modal, and good for short-term handoff.

It should not be the long-term public image serving layer. Serving gallery traffic directly from Modal
storage couples static image delivery to the compute platform and gives us fewer CDN/storage controls.

### Cloudflare R2

R2 should be the long-term object store for generated image bytes. After a generation completes, the
system should promote the image from Modal Volume to R2, then record the R2 object key, checksum, and
content type in Postgres.

R2 gives cheaper durable storage, S3-compatible tooling, and a cleaner path to CDN-backed public image
delivery.

## Generation flow

1. Frontend submits the prompt without creating an image identifier.
2. Backend creates the pending `generations` row and uses `generations.id` as the canonical image id.
3. Backend sends `generations.id` to Modal as `runName`.
4. Modal generates the image and writes `generated/<generation.id>.png` to Modal Volume.
5. Backend receives or polls the Modal result and updates that same generation row.
6. Backend promotes the image to R2.
7. Backend updates `images.storage_provider = 'r2'`, `storage_key`, `checksum_sha256`, dimensions, and
   status.
8. User may title/publish immediately or later.
9. Publishing creates/updates an `artworks` row with title, prompt-derived description, attribution,
   frame, visibility, and `published_index`.

The existing `generations.client_run_id` column is a compatibility alias for older rows and should
match `generations.id` for new normal web generations.

## Share permalink flow

Finalizing an image creates an `artworks` row with a unique human-readable slug. The public share URL is
`/artwork/<slug>`, and that page renders the artwork metadata while its image route
`/artwork/<slug>/image` looks up the artwork, reads the linked generation row, and redirects to the
actual image bytes.

## Titling model

The prompt is metadata and also the public artwork description. There is no separate visitor-written
description field.

- `generations.user_prompt`: original user prompt.
- `generations.full_prompt`: final model prompt after system/style prefixing.
- `artworks.title`: user-facing museum title.
- `artworks.description`: copy of the original user prompt for public display and sharing metadata.
- `artworks.attribution_text`: stable display attribution.

If the user does not title the work, publish as `Untitled`. Later we can add an optional generated title
suggestion, but the user title should remain canonical.

## Chunk API model

The frontend computes visible chunk coordinates from scroll position and sends only missing chunks.

```text
GET /api/gallery/chunks?seed=<visitorSeed>&chunks=0:0,1:0,0:1
```

For each chunk:

1. Compute `chunkSeed = hash(visitorSeed + chunkX + chunkY)`.
2. Compute `start = chunkSeed % publicArtworkCount`.
3. Query public artworks ordered by `published_index` starting at `start`.
4. Wrap to the beginning if needed.
5. Compute deterministic world-space `x/y` positions for each slot.
6. Return chunk items to the client.

Chunks are intentionally repeat-allowed. This keeps the infinite canvas simple and scalable.

## Client cache model

The client keeps a memory map:

```ts
Map<string, GalleryChunk> // key: `${chunkX}:${chunkY}`
```

When the viewport changes:

1. Compute visible chunks plus buffer.
2. Request chunks not already cached.
3. Render cached chunks.
4. Evict chunks far outside the buffered viewport.

The amount of metadata in memory scales with the viewport, not total gallery size.
