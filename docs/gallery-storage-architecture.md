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

1. Frontend creates a client run id before calling generation.
2. Backend records a pending/generated `images` or `generations` row with that client run id.
3. Modal generates the image and writes it to Modal Volume.
4. Backend receives or polls the Modal result.
5. Backend promotes the image to R2.
6. Backend updates `images.storage_provider = 'r2'`, `storage_key`, `checksum_sha256`, dimensions, and
   status.
7. User may title/publish immediately or later.
8. Publishing creates/updates an `artworks` row with title, attribution, frame, visibility, and
   `published_index`.

## Titling model

The prompt is metadata, not the title.

- `images.user_prompt`: original user prompt.
- `images.full_prompt`: final model prompt after system/style prefixing.
- `artworks.title`: user-facing museum title.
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
