# Website rendering, image storage, and gallery chunks

This note describes the current website architecture for rendering generated photos, how image
metadata is stored today, how the infinite gallery chunking works for now, and where the obvious
optimization paths are.

The short version: the website treats Postgres as the source of truth for generated/published image
metadata, but the actual PNG bytes still live in a Modal Volume. The frontend renders a canvas of
artworks from metadata returned by the Next.js server, while image tags eventually resolve through a
Next route that fetches bytes from Modal.

## Current rendering path

The user-facing app is the Next.js frontend in `frontend/`. Generated images are not embedded in
Postgres and are not checked into the website bundle. Instead, a generation produces an image file in
Modal Volume and the database stores a pointer to that file.

The important production path is:

1. A visitor enters a prompt in the canvas UI.
2. `frontend/components/homepage-client.tsx` posts to `POST /api/generate`.
3. `frontend/app/api/generate/route.ts` validates the prompt, prefixes it with the Hopper style
   prompt, creates a pending `generations` row, and spawns a Modal generation call.
4. `scripts/web_api.py` receives the request at `/generate`, calls
   `HopperWebGenerator().generate_and_store.spawn(...)`, and returns a Modal `callId`.
5. The client polls `GET /api/generations/:callId?generationId=...`.
6. `frontend/app/api/generations/[callId]/route.ts` asks Modal whether the async function call is
   complete.
7. When complete, Modal returns a result containing `modal_path`, `content_type`, `width`, and
   `height`.
8. The Next route updates the matching `generations` row to `status = 'generated'`.
9. The client creates a local draft artwork using `/api/generated-images/<modal_path>` as the image
   URL.
10. If the user finalizes the draft, `POST /api/artworks/finalize` creates an `artworks` row with
    title, description, attribution, and frame choice.

For image bytes, the live path is:

```text
<img src="/api/generated-images/generated/<id>.png">
        |
        v
Next route: frontend/app/api/generated-images/[...path]/route.ts
        |
        v
Modal files endpoint from MODAL_FILE_BASE_URL
        |
        v
Modal Volume: /gallery/generated/<id>.png
```

Published artwork detail pages use a related route:

```text
<img src="/artwork/<artworkId>/image">
        |
        v
frontend/app/artwork/[artworkId]/image/route.ts
        |
        v
Postgres lookup: artworks join generations
        |
        v
Modal file URL derived from generations.modal_path
```

There is also a local development/sample path. `frontend/lib/output-gallery.ts` scans the repository
`outputs/` directory and exposes those PNGs through `/api/output-images/...`. That route reads local
files and returns cacheable PNG responses. This is useful for demos and iteration, but it is separate
from the Modal-backed generated-image path.

## Modal generation and file serving

The Modal web API lives in `scripts/web_api.py`.

The generator class is deployed as an `@app.cls` with:

- `gpu="H100"`
- `scaledown_window=60`
- `enable_memory_snapshot=True`
- `experimental_options={"enable_gpu_snapshot": True}`
- `hopper-gallery` mounted at `/gallery`
- `hopper-training-data` mounted for the LoRA adapter
- `hopper-model-cache` mounted for Hugging Face model cache

On snapshot initialization, the class loads SDXL, loads the Hopper LoRA adapter, applies the cheap
runtime optimizations, and runs a short warm-up inference before the snapshot is captured. At request
time, `generate_and_store` runs the pipeline, writes a PNG to:

```text
/gallery/generated/<runName>.png
```

Then it calls:

```python
gallery_volume.commit()
```

That commit is the handoff point between the GPU generation container and the file-serving endpoint.
The file-serving Modal app reloads the volume before reading:

```python
gallery_volume.reload()
```

That is why newly generated images are visible to the website immediately after the generation call
finishes.

## Current database schema

The current schema is intentionally small. It has a compatibility-generation table and a publication
table.

### `generations`

`generations` is one row per generated image attempt that the website knows about.

```sql
create table if not exists generations (
  id uuid primary key default gen_random_uuid(),
  client_run_id text not null unique,
  user_prompt text not null,
  full_prompt text not null,
  modal_path text not null,
  content_type text not null default 'image/png',
  width integer not null,
  height integer not null,
  status text not null default 'generated',
  creator_token_hash text,
  finalized_at timestamptz,
  created_at timestamptz not null default now()
);
```

Important fields:

- `id`: canonical database id for the generation.
- `client_run_id`: the browser-generated UUID used as Modal `runName`; currently unique.
- `user_prompt`: what the user typed.
- `full_prompt`: prompt after style prefixing.
- `modal_path`: path inside Modal Volume, usually `generated/<runName>.png`.
- `status`: currently `pending` or `generated`.
- `creator_token_hash`: lightweight ownership check for finalizing drafts.
- `finalized_at`: set once the image becomes an artwork.

### `artworks`

`artworks` is one row per public/finalized piece.

```sql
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
```

Important fields:

- `generation_id`: one finalized artwork per generated image.
- `slug`: human-readable unique slug, although routes currently use `artwork.id`.
- `title`: user-facing museum title.
- `description`: currently user-entered/empty copy, separate from the stored prompt.
- `attribution`: the display author, often an X handle or `anonymous`.
- `frame_id`: selected frame style.
- `published_at`: gallery ordering field.

This schema is good enough for a first working product because it answers the questions the app asks
today:

- What generated image belongs to this draft?
- What image path should this artwork render?
- Who can finalize it?
- What public metadata should the museum card show?

It is not yet ideal for a large, durable gallery because binary storage and metadata are still coupled
to Modal paths.

## Current gallery chunking

The infinite canvas is currently chunked in the client, not by a database API.

The relevant constants in `homepage-client.tsx` are:

```ts
const CANVAS_SIZE = 160000;
const CANVAS_ORIGIN = CANVAS_SIZE / 2;
const CHUNK_WIDTH = 1800;
const CHUNK_HEIGHT = 1400;
const CHUNK_BUFFER = 1;
const IMAGES_PER_CHUNK = 8;
const CHUNK_COLUMNS = 4;
const CHUNK_ROWS = 2;
```

The client tracks the visible scroll viewport, converts it into chunk coordinates, and renders only
the visible chunks plus one chunk of buffer. Placement is deterministic:

- the browser stores a `layoutSeed` in `localStorage`;
- each chunk key is `x:y`;
- each slot hashes `layoutSeed`, `chunk.key`, and the slot number;
- the hash chooses an artwork from the loaded artwork list;
- seeded jitter offsets the image within its chunk cell.

That means the current chunk model is not a database pagination model yet. The server sends a list of
artworks first, then the client repeats and positions that list across a large virtual canvas. This is
simple, fast for a small gallery, and visually stable per visitor. It also means:

- repeats are expected;
- chunks are not persisted;
- the amount of DOM scales with viewport size, not total canvas size;
- the amount of artwork metadata sent to the client still scales with the number of artworks returned
  by `listCanvasArtworks`.

The code already has the right future-facing comment:

```ts
// Future DB/API version: request these chunk coordinates from /api/gallery/chunk.
```

## Suggested next schema for chunks

The next step is to split image assets from public artwork metadata, then make chunks server-driven.

Recommended durable asset table:

```sql
create table images (
  id uuid primary key default gen_random_uuid(),
  generation_id uuid unique references generations(id) on delete set null,
  storage_provider text not null,
  storage_key text not null,
  source_modal_path text,
  content_type text not null default 'image/png',
  width integer not null,
  height integer not null,
  checksum_sha256 text,
  byte_size bigint,
  status text not null default 'available',
  created_at timestamptz not null default now(),
  promoted_at timestamptz
);
```

Recommended artwork additions:

```sql
alter table artworks
  add column if not exists image_id uuid references images(id),
  add column if not exists visibility text not null default 'public',
  add column if not exists published_index bigint;

create unique index if not exists artworks_published_index_idx
  on artworks (published_index)
  where visibility = 'public';
```

Then add a chunk endpoint shaped like:

```text
GET /api/gallery/chunks?seed=<visitorSeed>&chunks=0:0,1:0,0:1
```

For each requested chunk:

1. Count public artworks.
2. Compute `chunkSeed = hash(visitorSeed, chunkX, chunkY)`.
3. Compute `start = chunkSeed % publicArtworkCount`.
4. Query a small window ordered by `published_index`.
5. Wrap around if the query reaches the end.
6. Return image URL, dimensions, title, frame, attribution, and deterministic placement hints.

This keeps metadata transfer bounded by viewport size. It also gives the backend room to make smarter
choices later, like suppressing repeats near the current viewport, ranking by recency, or mixing
curated images with new work.

## Why the screenshot can show only 9s startup after an hour

In the screenshot, the rows show calls separated by real wall-clock time, but the Modal `Startup`
column is not measuring the whole idle gap between user requests. It is measuring the time Modal spent
starting or restoring the container for that invocation after work was enqueued.

The key detail is `scaledown_window=60` in `scripts/web_api.py`. After 60 seconds of inactivity, Modal
is allowed to scale the H100 worker down. If another generation arrives an hour later, the old live
container is probably gone.

So what happened during the hour?

Mostly nothing active. The app was idle. Modal had no reason to keep billing a live GPU container
after the scaledown window. What persisted was the deploy, the container image/layers, the Modal
Volumes, and the memory/GPU snapshot that Modal can restore from.

That is why a later request can still show a short startup, such as 9.42s:

- it was not a warm live container;
- it also was not a from-scratch model load;
- it was likely a snapshot restore plus scheduling, mounting, and runtime readiness;
- execution then took only 4-5s because the H100 did the actual diffusion pass quickly.

The 44.71s startup row is the interesting variance case. Plausible causes include H100 capacity
availability, snapshot/cache locality, image pull or mount variance, or snapshot rebuild/restore
variance after a deploy. The current logging separates Modal startup from Python execution, but it
does not yet break startup into queue time, image preparation, volume mount, snapshot restore, and
application readiness. That is the next measurement gap.

## Optimization ideas

### Promote generated images out of Modal Volume

Modal Volume is a good generation-side working store. It is close to the GPU, easy to write from the
generation function, and convenient for handoff. It is not the best long-term public image-serving
layer.

The likely better path:

1. Generate into Modal Volume.
2. On completion, copy the PNG to Cloudflare R2 or another object store.
3. Store `storage_provider`, `storage_key`, `checksum_sha256`, dimensions, and byte size in Postgres.
4. Serve public images through a CDN-backed URL or a thin signed/redirecting route.

Benefits:

- cacheable immutable image URLs;
- lower repeated load on Modal file-serving functions;
- cleaner durability story;
- easier image variants such as thumbnails, previews, and social cards;
- less coupling between public website traffic and GPU infrastructure.

### Add derived image sizes

The current app renders full generated PNGs for canvas thumbnails. That is simple, but wasteful. The
canvas rarely needs the full 1024x1024 PNG.

Add variants:

- thumbnail: around 320px wide for canvas tiles;
- medium: around 1024px for focused viewing;
- original: full generated file for downloads or archival use.

Store these as separate objects or as rows in an `image_variants` table:

```sql
create table image_variants (
  id uuid primary key default gen_random_uuid(),
  image_id uuid not null references images(id) on delete cascade,
  variant text not null,
  storage_key text not null,
  width integer not null,
  height integer not null,
  content_type text not null,
  byte_size bigint,
  unique (image_id, variant)
);
```

Then use `srcset` or explicit URLs so the canvas loads thumbnails and the focus view loads medium or
original images.

### Move chunk selection to the backend

Client-side chunking is fine now, but server-driven chunks become important when the gallery grows.
Backend chunks let the app:

- return only visible metadata;
- avoid sending the entire artwork list on page load;
- enforce public/private visibility;
- tune repetition and recency;
- precompute or cache hot chunks;
- include image variant URLs appropriate for the viewport.

### Cache image routes more aggressively

`/api/generated-images/...` currently returns `cache-control: no-store` because it proxies Modal
Volume bytes. Once generated images are immutable and promoted to object storage, they can be served
with long-lived immutable caching.

For finalized artwork images, the route can safely redirect to an immutable object URL if the artwork
is not expected to mutate the underlying image bytes. Metadata can change; image bytes usually should
not.

### Instrument the real latency breakdown

Right now the Modal UI gives useful high-level columns, but the website experience needs a more
product-oriented trace.

Log these timestamps with a shared request id:

- browser submit time;
- Next route received time;
- generation row created time;
- Modal spawn returned time;
- Modal function enqueued time;
- Modal method entered time;
- pipeline call started time;
- pipeline call ended time;
- PNG write started/ended;
- volume commit ended;
- status route first observed completion;
- image first loaded in browser.

Then the product question becomes answerable: not just "how fast was execution?" but "how long until
the user felt the product respond?"

### Track Modal weight and startup optimization status

The current H100 path is already using the major Modal recommendations for model startup latency:

- SDXL and the fp16-safe VAE are loaded inside `@modal.enter(snap=True)`;
- `hopper-model-cache` is mounted at the Hugging Face cache path, so model downloads are reused
  across containers after the first warmup;
- `hopper-training-data` is mounted for the LoRA adapter, and the selected adapter is loaded before
  the snapshot is captured;
- memory snapshots and GPU snapshots are enabled;
- a short warm-up inference runs before snapshot capture;
- request-time work is reduced to the diffusion pass, PNG serialization, writing to
  `/gallery/generated/<runName>.png`, and committing the gallery volume;
- the frontend gets a Modal `callId` immediately and polls status, so the browser request is not
  held open for the full GPU run.

That saves time in three places. Volumes avoid repeated network downloads once the cache is populated.
`@modal.enter` avoids rebuilding the pipeline on every request. GPU snapshots avoid transferring the
loaded model back onto the GPU after a scale-down restore. Loading the LoRA before the snapshot also
avoids dynamic adapter load and graph invalidation at request time.

Things not implemented yet:

- explicitly pre-populate the model cache volume with `snapshot_download(...)`;
- pin Hugging Face model revisions so deploys cannot silently pick up new upstream weights;
- set Hugging Face high-performance transfer envs such as `HF_XET_HIGH_PERFORMANCE=1`;
- use a separate lightweight cache-population function/image for dependency-light weight downloads;
- benchmark `scaledown_window` values longer than 60 seconds during demo or launch periods;
- loosen the H100 method timeout so occasional slow runs fail less aggressively;
- revisit `torch.compile`, quantization, distilled SDXL, lower step draft renders, or scheduler
  changes only with visual side-by-side scoring.

### Tune H100 cost and scale-down

H100 execution around 4-5s is a major improvement over the earlier A10G path around 19s warm
execution. But if the startup is 9-45s, the user experience is still dominated by scale-up variance.

Things to test:

- increase `scaledown_window` during launch/demo periods;
- keep a small scheduled warmer if cost allows;
- compare H100 against A100/L40S for latency per dollar;
- benchmark 30, 35, 40, and 50 steps with visual side-by-sides;
- test whether a lower step count is acceptable only for drafts, while final renders use 50 steps;
- measure whether H100 startup variance is capacity-related at different times of day.

The right setting is product-dependent. A personal art toy can tolerate occasional waits if the
result feels magical. A public launch flow may need a warmer pool or a progress experience that makes
waiting feel intentional.

### Use an autoresearch loop for inference optimization

The next project idea is good: run an autoresearch loop to search the optimization space instead of
manually trying one idea at a time.

The loop should vary:

- GPU type;
- steps;
- scheduler;
- precision;
- VAE choice;
- LoRA fuse/load strategy;
- attention backend;
- compile flags;
- image dimensions;
- warm-up prompt and warm-up steps;
- scaledown window;
- whether the adapter is snapshotted or loaded dynamically.

For each candidate, collect:

- cold/restore startup;
- first request after deploy;
- first request after scale-down;
- warm latency mean/p50/p95;
- execution-only latency;
- cost per successful image;
- visual quality score from a fixed prompt suite;
- failure rate.

The important guardrail is that visual quality must be part of the objective. It is easy to make the
system faster by making the images worse.

## Product design note: why "feels okay" takes so long

The code path is only half the product. The harder work is making the waiting, browsing, selecting,
framing, titling, and publishing feel like one coherent experience.

A generation product has several different clocks:

- infrastructure time: cold start, queueing, inference, file commit;
- interface time: when the user sees confirmation, progress, and a result;
- creative time: whether the generated image feels worth the wait;
- social time: whether the user understands what to do with the image after it exists.

This is why a technically successful system can still feel unfinished. A 5s execution time does not
automatically make the app feel fast if startup takes 30s, if progress copy is vague, if the image
appears in a surprising place, or if the finalization flow asks the user to make too many decisions
while they are still reacting to the image.

The current product is moving in the right direction because the canvas remains usable while Modal is
working, drafts appear directly inside the museum context, and finalization is framed as choosing a
title, attribution, and frame rather than managing a file. The remaining polish is mostly about
reducing uncertainty:

- show progress states that map to real backend phases;
- make "still generating" feel normal rather than broken;
- keep the generated draft visibly anchored after it arrives;
- make the share/finalize action obvious but not pushy;
- avoid loading full images when thumbnails would make the canvas feel lighter.

That "feel okay" threshold is expensive because it sits between systems engineering and taste. The
database can say the image exists. The GPU can say inference finished. The product still has to make
the user feel that the wait had shape, the result has a place, and the next action is obvious.

## Recommended next steps

1. Add request-level latency logging across browser, Next, Modal, and image load.
2. Promote finalized images from Modal Volume to R2 and store durable image asset rows.
3. Add thumbnail/medium/original variants and render thumbnails in canvas chunks.
4. Replace client-only chunking with `/api/gallery/chunks`.
5. Run a structured H100/A100/L40S benchmark suite with visual quality scoring.
6. Tune the product progress states using the measured backend phases.
