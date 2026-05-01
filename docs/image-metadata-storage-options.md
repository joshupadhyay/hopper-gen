# Image metadata storage options

## Current state
- Rendered PNG assets are discovered from `outputs/` and metadata is mostly derived at read-time (filename/date), with per-user submission details temporarily stored in browser localStorage.
- Published records in Postgres currently track title/attribution/slug and source image path.

## Option A: Postgres-only metadata (recommended starting point)
- Keep canonical image metadata in Postgres (`artworks` + companion `artwork_metadata` table).
- Store fields like `prompt`, `frame_id`, `author_handle`, `social_provider`, `width`, `height`, `checksum`, and storage locator.
- Pros: transactional writes, easy filtering/sorting, straightforward backup story.
- Cons: binary image files still need object storage.

## Option B: Cloudflare R2 object metadata + Postgres index
- Store image binaries in R2 under deterministic keys (`artworks/{artworkId}/render.png`).
- Save lightweight metadata in object headers/tags where useful, but keep queryable metadata in Postgres.
- Pros: cheap durable blob storage, S3-compatible tooling, CDN-friendly delivery via Cloudflare.
- Cons: object metadata is not a great query surface; still need DB for app-level search and joins.

## Option C: Metadata sidecar JSON in R2
- Write `render.png` and `metadata.json` side-by-side in R2.
- App reads JSON for detail pages; Postgres stores only pointers.
- Pros: easy portability across stacks.
- Cons: eventual consistency pitfalls, harder relational queries, more read amplification.

## Suggested hybrid design
1. Keep Postgres as source-of-truth for queryable metadata and publication state.
2. Move image binaries to R2; store object key + version/etag in Postgres.
3. Optionally mirror minimal immutable metadata (prompt hash, dimensions) in R2 object metadata for debugging.
4. Add background verification job to check R2 object existence and checksum drift.
