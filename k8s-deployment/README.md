# Hopper-Gen: EKS Deployment

Deploy the Hopper inference backend on AWS EKS — the same SDXL + LoRA model that runs on Modal, now on managed Kubernetes. The frontend lives at the repo root in `frontend/` and is deployed separately on Vercel.

## Architecture

```
          ┌─────────────┐
          │   Vercel    │
          │  Next.js FE │
          └──────┬──────┘
                 │ HTTPS
                 ▼
          ┌─────────────┐
          │   Ingress   │
          │     ALB     │
          └──────┬──────┘
                 │ /api
                 ▼
        ┌────────────────┐
        │  Backend Pod   │
        │  FastAPI + GPU │
        │  :8000         │
        └────────┬───────┘
                 │
                 ▼
        ┌────────────────┐
        │   S3 Bucket    │
        │ hopper-gallery │
        └────────────────┘
```

## Structure

```
k8s-deployment/
├── backend/
│   ├── Dockerfile          # CUDA + PyTorch + FastAPI
│   ├── api.py              # Inference API (POST /generate, GET /health)
│   └── requirements.txt
├── cdk/                    # AWS infra (EKS cluster, ECR, S3, IAM)
└── k8s/
    ├── namespace.yaml
    ├── backend-deployment.yaml
    ├── backend-service.yaml
    ├── secrets.yaml
    └── ingress.yaml
```

## Tooling

- **CDK** (`cdk/`) uses **bun**. `bun install --frozen-lockfile` to install, `bunx cdk <cmd>` to invoke the CLI, `bunx tsc --noEmit` to typecheck.
- **Frontend** (`../frontend/`) uses **bun** (deployed by Vercel — not part of the EKS deploy loop).
- **Backend** (`backend/`) uses **uv** / pip via its Dockerfile.

## Quick Start

### 1. Build + push backend image
```bash
cd backend
docker build -t hopper-gen-api .
aws ecr create-repository --repository-name hopper-gen-api  # first time only
# Tag + push via GHA or manually
```

### 2. Deploy CDK stack
```bash
cd cdk
bun install --frozen-lockfile
bunx cdk deploy
```

### 3. Apply k8s manifests
```bash
kubectl apply -f k8s/
```

### Teardown

Always use `bunx cdk destroy` to tear down — out-of-band console deletes leave CloudFormation stranded with stale state. If you do delete manually, expect to `--retain-resources` your way through every kubectl-backed custom resource.

## Environment Variables

### Backend

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_ID` | `stabilityai/stable-diffusion-xl-base-1.0` | Base SDXL model |
| `ADAPTER_PATH` | `/models/adapters/v1` | Path to LoRA weights |
| `S3_BUCKET` | `hopper-gallery` | S3 bucket for generated images |
| `S3_REGION` | `us-east-1` | AWS region |
| `HF_TOKEN` | — | HuggingFace token (from `hopper-gen-secrets`) |

### Frontend (set in Vercel dashboard)

| Variable | Description |
|----------|-------------|
| `DATABASE_URL` | Postgres connection string |
| `MODAL_GENERATE_URL` | Backend `/generate` URL — either the EKS ALB or Modal endpoint |
| `MODAL_FILE_BASE_URL` | Backend files URL |
| `MODAL_KEY` | Modal Proxy Auth Token ID (required when Modal endpoint has `requires_proxy_auth=True`) |
| `MODAL_SECRET` | Modal Proxy Auth Token Secret |
| `NEXT_PUBLIC_SITE_URL` | FE production URL |
| `HOPPER_ENV` | `local` for local sample files, non-local for deployed behavior |
| `SAMPLE_IMAGE_BASE_URL` | Optional public base URL for deployed static sample images |
| `HOPPER_*` | Adapter + generation parameters (see `../frontend/lib/config.ts`) |

# Trigger CDK deploy
