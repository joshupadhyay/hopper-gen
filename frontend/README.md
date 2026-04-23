# Hopper Gen Frontend

Next.js website for Hopper-style image generation.

## Local development

```bash
bun install --frozen-lockfile
bun run dev
```

## Vercel deployment

Create the Vercel project with this directory as the project root:

```text
frontend
```

Use the default Next.js framework preset. The package scripts intentionally run Next through Bun:

```bash
bun run build
```

## Backend targets

The website calls configured backend URLs. For now those can point to:

- Modal endpoints backed by code in `../scripts`
- AWS/EKS endpoints backed by `../k8s-deployment`

Required environment variables are documented in `../k8s-deployment/README.md` under the frontend section.

## Static sample images

Local development serves the starter gallery images from `public/samples`.

For deployed environments, set:

- `HOPPER_ENV=production`
- `SAMPLE_IMAGE_BASE_URL=https://your-cdn.example.com/samples`

When `SAMPLE_IMAGE_BASE_URL` is present outside local mode, static sample image routes redirect to that base URL.
