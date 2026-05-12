# Cloudflare R2 image CDN plan

## Goal

Move generated artwork originals and previews from the current Modal Volume read path to immutable objects in Cloudflare R2, served through a Cloudflare custom domain such as `images.hoppergen.com`.

The app can stay on Vercel. Vercel should keep handling pages, metadata, DB reads, generation orchestration, and upload/finalize APIs. Public image delivery should become a direct browser-to-CDN request.

## Current measured baseline

Measured from the production app with `scripts/profile-current-image-cold-path.mjs` against a Modal-backed artwork, using 5 cache-busted requests for each URL.

Artwork: `9385a167-4fb0-42b0-b972-3cb6dbd9ce74`

Preview URL:
`https://hopper-gen-zeta.vercel.app/api/generated-images/generated/previews/1f806646-f5eb-468c-95d8-e2d1d276d6de.webp`

Expanded image URL:
`https://hopper-gen-zeta.vercel.app/artwork/9385a167-4fb0-42b0-b972-3cb6dbd9ce74/image`

| Target | Runs | p50 total | p95 total | p50 TTFB | p95 TTFB | Avg size | Cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Preview | 5 | 70.2 ms | 1544.9 ms | 70.2 ms | 1541.8 ms | 28.5 KB | MISS |
| Expanded original | 5 | 227.0 ms | 366.6 ms | 110.2 ms | 276.7 ms | 1465.6 KB | MISS |

Individual cold-ish preview runs were `1544.9`, `97.3`, `57.6`, `61.5`, and `70.2` ms. The first miss is the worrying case: a tiny preview paid about 1.5 seconds before first byte.

Individual expanded original runs were `366.6`, `155.0`, `227.0`, `134.3`, and `252.9` ms. This path is less catastrophic in this sample, but it still goes through app code before bytes stream.

Second verification run from the same script, also cache-busted:

| Target | Runs | p50 total | p95 total | p50 TTFB | p95 TTFB | Avg size | Cache |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Preview | 5 | 68.7 ms | 90.2 ms | 68.7 ms | 90.2 ms | 28.5 KB | MISS |
| Expanded original | 5 | 180.0 ms | 342.5 ms | 118.6 ms | 274.6 ms | 1465.6 KB | MISS |

This reinforces that the current path can be fast when the origin path is already responsive, but the earlier run and broader homepage sample show that the same architecture has multi-second tail risk.

Earlier homepage profiling in `docs/gallery-image-profiling.md` found Modal preview cold-ish p50 around `1210 ms` and p95 around `4217 ms`, then Vercel cache-hit p50 around `50 ms`. That suggests the largest win is removing first-reader and cache-miss dependence on Modal file reads for gallery previews.

Browser check: clicked into the same Modal-backed artwork in production and confirmed the expanded view loads through `/artwork/9385a167-4fb0-42b0-b972-3cb6dbd9ce74` with the backing image route above.

## Current architecture

```mermaid
flowchart LR
  Browser["Browser image request"] --> Vercel["Vercel Function / route"]
  Vercel --> ModalEndpoint["Modal file endpoint"]
  ModalEndpoint --> ModalVolume["Modal Volume"]
  ModalVolume --> ModalEndpoint --> Vercel --> Browser
```

The Vercel cache helps after a URL is warm. The expensive case is the first request in a region, an expired cache entry, a new image, or a cache-busted/uncached URL. That request still has to wake and traverse the application read path.

## Proposed architecture

```mermaid
flowchart LR
  Browser["Browser image request"] --> CloudflareCDN["Cloudflare CDN custom domain"]
  CloudflareCDN --> R2["R2 object"]

  ModalGen["Modal generation job"] --> Upload["Upload original + preview"]
  Upload --> R2
  Upload --> DB["Store object keys and public CDN URLs"]
  VercelApp["Vercel app"] --> DB
  VercelApp --> Browser
```

Generation remains on Modal. Modal should use R2 as the public artifact store after an image is written and previewed. The Modal Volume can remain as scratch storage and as a fallback during migration.

Public image URLs should look like:

- `https://images.hoppergen.com/generated/previews/<image-id>.webp`
- `https://images.hoppergen.com/generated/originals/<image-id>.webp`

For published artwork, homepage data should return the preview CDN URL directly. The expanded artwork page can either render the original CDN URL directly or keep `/artwork/:id/image` as a compatibility fallback for old records.

## Cloudflare setup

Cloudflare R2 supports public buckets either through a custom domain or a Cloudflare-managed `r2.dev` URL. For production, use a custom domain. Cloudflare documents that custom domains allow Cloudflare Cache, while `r2.dev` is intended for non-production and does not provide the same cache/security controls.

Required setup:

1. Create an R2 bucket, for example `hopper-generated-images`.
2. Add a custom domain, for example `images.hoppergen.com`.
3. Disable public `r2.dev` access after smoke testing.
4. Set cache headers on uploaded objects:
   - `Cache-Control: public, max-age=31536000, immutable`
   - `Content-Type: image/webp`
5. Configure Cloudflare cache behavior for the image domain. R2 custom domains cache only certain file types by default, and Cloudflare recommends explicit cache configuration when needed.
6. Add CORS if browser fetches/canvas/download tooling need cross-origin access.

## Code changes to implement

### Storage client

Add a small R2/S3-compatible uploader used by generation code.

Environment variables:

- `R2_ACCOUNT_ID`
- `R2_ACCESS_KEY_ID`
- `R2_SECRET_ACCESS_KEY`
- `R2_BUCKET`
- `R2_PUBLIC_BASE_URL`
- `R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com`

Cloudflare R2 uses the S3 API endpoint `https://<ACCOUNT_ID>.r2.cloudflarestorage.com` and the bucket region `auto`, so existing S3 SDKs should work with minimal configuration.

### Modal generation path

Update `scripts/web_api.py` after original and preview creation:

1. Write files to Modal Volume as today.
2. Upload original and preview to R2 with immutable object keys.
3. Return `originalObjectKey`, `previewObjectKey`, `originalUrl`, and `previewUrl` in the generation status payload.
4. Keep existing Modal paths in the response for rollback.

Preferred object keys:

- `generated/originals/<generation-id>.webp`
- `generated/previews/<generation-id>.webp`

### Frontend persistence

Add DB fields for generated images and published artworks:

- `storage_provider` defaulting to `modal`
- `original_object_key`
- `preview_object_key`
- `original_url`
- `preview_url`

Update these areas:

- `frontend/app/api/generations/[callId]/route.ts`: persist R2 URLs from Modal status.
- `frontend/app/api/artworks/finalize/route.ts`: copy R2 URLs onto published artwork records.
- `frontend/app/page.tsx` or gallery data mappers: prefer `preview_url`.
- `frontend/app/artwork/[id]/page.tsx`: prefer `original_url`.
- Existing image proxy routes: keep as fallback when `storage_provider = modal` or URLs are missing.
- `next.config.ts`: allow the Cloudflare image hostname if Next Image is used.

### Backfill

Add a migration script:

1. Query artworks/generations missing R2 URLs.
2. Fetch their current Modal-backed preview/original through existing local routes.
3. Upload to R2 using deterministic keys.
4. Update rows with public URLs and object keys.
5. Re-run safely by skipping rows that already have R2 URLs.

This lets new images move first, then old gallery images catch up without blocking release.

## Expected latency improvement

Expected impact:

- Gallery previews: high confidence improvement. Current cold preview p95 ranged from `1545 ms` in the targeted 5-run test to about `4217 ms` in the broader homepage sample. With R2 behind Cloudflare CDN, warmed edge hits should be in the same broad class as the current Vercel hits, around tens of milliseconds. Cold edge misses should still avoid the Vercel Function plus Modal endpoint plus Modal Volume read path, so a realistic target is low hundreds of milliseconds rather than multi-second outliers.
- Expanded originals: moderate improvement. The measured original is about `1.43 MB`; total time is partly network transfer. Removing the function/Modal hop should mostly reduce TTFB. In the 5-run sample, that means shaving roughly `50-200 ms` from misses, with smaller gains when the current route is already warm.
- New images: large perceived improvement. The first public viewer no longer becomes the person who pays the Modal Volume read penalty for previews.

Practical estimate:

| Path | Current cold-ish | R2 + Cloudflare target | Expected savings |
| --- | ---: | ---: | ---: |
| Preview p95 | 1.5-4.2 s | 50-300 ms after first CDN fill | ~70-95% on outliers |
| Preview p50 warm | ~50-70 ms | ~30-80 ms | small, mostly parity |
| Expanded original p95 | ~367 ms in sample | ~150-300 ms | ~50-200 ms |

These are estimates until an R2 bucket is live. The branch includes repeatable profiling scripts so we can measure current versus R2 with the same methodology.

## Cost estimate

Cloudflare R2 Standard pricing as of 2026-05-11:

- Storage: `$0.015 / GB-month`
- Class A operations, including writes: `$4.50 / million`
- Class B operations, including reads: `$0.36 / million`
- Monthly free tier: `10 GB-month`, `1 million` Class A operations, `10 million` Class B operations
- Internet egress from R2 is free

Approximate Hopper image math using the measured original size (`1.43 MB`) plus preview (`28.5 KB`):

| Scale | Storage | Storage cost | Write ops | Read ops notes |
| --- | ---: | ---: | ---: | --- |
| Current gallery, ~100 images | ~0.15 GB | free tier | ~200 writes | free tier |
| 10k images | ~14.6 GB | about `$0.08/mo` after free tier rounding | ~20k writes | reads free until 10M/mo |
| 100k images | ~146 GB | about `$2.04/mo` plus rounding | ~200k writes | 20M reads/mo would be about `$3.60` after free tier |

The likely cost is negligible at current scale and still low at much larger gallery sizes. Heavy traffic cost will mostly be Class B read operations after the monthly 10M free reads, not bandwidth.

## Rollout plan

1. Provision R2 bucket and image custom domain.
2. Add R2 credentials to Modal and Vercel environments.
3. Backfill existing published images with:
   `cd frontend && R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com R2_ACCESS_KEY_ID=... R2_SECRET_ACCESS_KEY=... R2_PUBLIC_BASE_URL=https://<public-bucket-endpoint> bun run migrate:modal-r2 -- --bucket hopper-gen-pr --dry-run`
4. Re-run the migration without `--dry-run` after reviewing the proposed keys.
5. Serve migrated images from CDN URLs with Modal fallback.
6. Run paired profiling:
   - current Modal route cold and warm
   - R2 custom domain cold edge and warm edge
   - click expanded artwork path in browser
7. After confidence, remove or reduce reliance on Vercel image proxy routes for public images.

## Open decisions

- Use Cloudflare-only image domain, or keep Vercel Blob as a simpler same-platform alternative.
- Whether original images should be public forever or mediated by signed URLs. The current gallery appears public, so immutable public object URLs fit.
- Whether the final object format should always be WebP or preserve PNG/JPEG originals for download.
- Whether to upload from Modal directly or have Vercel copy artifacts after generation. Direct Modal upload is faster and removes one extra hop, but Vercel-side copy may be easier to control with existing app secrets.

## Sources

- Cloudflare R2 pricing: https://developers.cloudflare.com/r2/pricing/
- Cloudflare R2 public buckets and custom domains: https://developers.cloudflare.com/r2/buckets/public-buckets/
- Cloudflare R2 S3 API compatibility: https://developers.cloudflare.com/r2/api/s3/api/
