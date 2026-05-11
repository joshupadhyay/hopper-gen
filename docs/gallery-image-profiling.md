# Gallery image profiling

Use the profiler to time the image URLs that the homepage actually ships in its
Next payload:

```sh
bun scripts/profile-gallery-images.mjs \
  --base-url https://hopper-gen-zeta.vercel.app \
  --limit 20 \
  --concurrency 4
```

For cold route checks, append `--cold`. This adds a cache-busting query param to
image requests, which is useful for seeing how much latency is hidden by Vercel
cache hits.

The script measures:

- homepage TTFB and total HTML time;
- image TTFB, download time, total time, status, size, cache headers, and
  `x-vercel-cache`;
- grouped timing summaries by route class:
  - `modal-preview`: `/api/generated-images/generated/previews/*.webp`
  - `artwork-image`: `/artwork/:id/image`
  - `artwork-preview`: `/artwork/:id/preview`
  - `local-output`: `/api/output-images/**`

## First baseline

On production, the first 20 homepage images showed:

- Modal-backed previews are mostly TTFB-bound on cold cache. Initial p50 was
  about 1.2s, with p95 around 4.2s.
- The same Modal-backed preview URLs became fast once cached by Vercel. A second
  warm pass showed p50 around 50ms and all sampled Modal preview routes were
  `x-vercel-cache: HIT`.
- Local output previews were consistently much faster on production, usually
  tens of milliseconds.
- Local dev timings are not representative of production image performance
  because the Next dev server adds route and compilation overhead.

## Likely improvements

1. Promote generated previews to durable object storage or Vercel Blob/R2 after
   generation, then serve thumbnails directly from that storage/CDN instead of
   proxying every cold preview through Modal.
2. Warm the most recent or visible preview URLs after publish/generation so first
   real visitors see Vercel cache hits.
3. Store and render explicit thumbnail dimensions plus use smaller preview files
   for canvas tiles. The current previews are small, but the route path matters
   more than byte size for cold loads.
4. Consider making published artwork preview URLs point to `/artwork/:id/preview`
   consistently, with a storage-backed implementation under that route, so the
   UI is decoupled from Modal path structure.
5. Add lightweight production observability around image routes: route class,
   upstream fetch time, response size, cache state, and status. The current
   profiler measures this externally; route logs would show it continuously.
