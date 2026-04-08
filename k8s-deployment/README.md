# Hopper-Gen: EKS Deployment

Deploy the Hopper image generator on AWS EKS (Kubernetes) — the same SDXL + LoRA model that runs on Modal, now on managed Kubernetes.

## Architecture

```
                    ┌─────────────┐
                    │   Ingress   │
                    │  (ALB/nginx)│
                    └──────┬──────┘
                     /     │    /api
              ┌──────┘     └──────┐
              ▼                   ▼
     ┌────────────────┐  ┌────────────────┐
     │  Frontend Pod   │  │  Backend Pod   │
     │  Next.js (bun)  │  │  FastAPI + GPU │
     │  :3000          │  │  :8000         │
     └────────┬───────┘  └────────┬───────┘
              │                   │
              └────────┬──────────┘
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
├── frontend/
│   ├── Dockerfile          # Bun + Next.js
│   ├── app/                # Next.js App Router pages
│   ├── components/         # React components
│   ├── lib/                # Config, API client, types
│   └── package.json
└── k8s/
    ├── namespace.yaml
    ├── backend-deployment.yaml
    ├── backend-service.yaml
    ├── frontend-deployment.yaml
    ├── frontend-service.yaml
    └── ingress.yaml
```

## Quick Start

### 1. Build containers
```bash
# Backend (GPU)
docker build -t hopper-gen-api ./backend

# Frontend
cd frontend && bun install && docker build -t hopper-gen-web .
```

### 2. Push to ECR
```bash
aws ecr create-repository --repository-name hopper-gen-api
aws ecr create-repository --repository-name hopper-gen-web
# Tag and push...
```

### 3. Deploy to EKS
```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
```

## Environment Variables

### Backend
| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_ID` | `stabilityai/stable-diffusion-xl-base-1.0` | Base SDXL model |
| `ADAPTER_PATH` | `/models/adapters/v1` | Path to LoRA weights |
| `S3_BUCKET` | `hopper-gallery` | S3 bucket for generated images |
| `S3_REGION` | `us-east-1` | AWS region |
| `HF_TOKEN` | — | HuggingFace token for model download |

### Frontend
| Variable | Default | Description |
|----------|---------|-------------|
| `MODAL_GENERATE_URL` | — | Backend API URL (e.g. `http://backend-svc:8000/generate`) |
| `MODAL_FILE_BASE_URL` | — | Backend files URL (e.g. `http://backend-svc:8000/files`) |
# Trigger CDK deploy
