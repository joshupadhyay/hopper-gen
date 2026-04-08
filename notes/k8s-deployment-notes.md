# Hopper-Gen: Modal → EKS Deployment Notes

*Session: April 7, 2026*
*Goal: Deploy Hopper image gen on EKS to learn production Kubernetes*

## Context

Hopper-Gen is a fine-tuned SDXL model (LoRA) that generates paintings in Edward Hopper's style. Currently runs entirely on Modal (serverless GPU). The goal is to deploy the same app on AWS EKS (managed Kubernetes) to get hands-on k8s experience for Modal FDE interview prep.

The idea: keep Modal as the existing deployment, add EKS as a parallel deployment. Both share S3 for generated image storage. This gives a direct comparison of serverless GPU (Modal) vs orchestrated GPU (Kubernetes) — great interview talking point.

## Current Architecture (Modal)

```
scripts/
├── collect_images.py    — scrape Hopper paintings
├── prepare_data.py      — resize + caption
├── train.py             — LoRA training on Modal A10G
├── generate.py          — CLI generation on Modal
├── web_api.py           — FastAPI on Modal (POST /generate, GET /files/{path})
├── class_generate.py    — shared inference class (SDXL pipeline setup)
└── benchmark_inference.py, evaluate.py, etc.

Modal Volumes:
  hopper-training-data  — LoRA adapters, training images
  hopper-model-cache    — SDXL base model (HuggingFace cache)
  hopper-gallery        — generated images

Key details:
  - Base model: stabilityai/stable-diffusion-xl-base-1.0
  - GPU: A10G
  - Uses memory snapshots for fast cold starts (enable_memory_snapshot=True, enable_gpu_snapshot=True)
  - LoRA adapter loaded from Modal Volume at /data/adapters/{adapter_name}
  - VAE: madebyollin/sdxl-vae-fp16-fix
  - Warm-up inference runs before snapshot to prime CUDA kernels
```

## Existing Frontend (feat/frontend-deploy branch)

There's already a Next.js frontend on the `feat/frontend-deploy` branch:
- Next.js app with pages: home, generate, artwork gallery, paper
- Uses `app/` directory (App Router)
- Has `components/`, `lib/`, `db/`, `tests/`
- Configured with bun, vitest
- This is the reference for the FE container

## Target Architecture (EKS)

```
S3 Bucket (shared storage)
  └── hopper-gallery/generated/*.png
        ↑ written by both Modal and EKS
        ↓ read by FE

EKS Cluster:
  ├── Backend Pod (GPU node)
  │   ├── FastAPI server
  │   ├── SDXL + LoRA inference (no Modal deps)
  │   ├── Writes to S3
  │   └── Container: ~15GB (PyTorch + model weights)
  │
  ├── Frontend Pod (regular node)
  │   ├── Next.js web app
  │   ├── Prompt form + gallery
  │   ├── Reads from S3
  │   └── Container: ~200MB
  │
  └── Ingress
      ├── / → Frontend Service
      └── /api → Backend Service
```

## Splitting the App

### Backend Container (hopper-gen-api)
- Extract inference logic from web_api.py + class_generate.py
- Remove all Modal dependencies (modal.App, modal.Volume, @modal.enter, etc.)
- Replace Modal Volumes with S3 (boto3)
- LoRA weights: either baked into container or pulled from S3 at startup
- FastAPI endpoints: POST /generate, GET /health, GET /files/{path}
- GPU required (A10G equivalent on EKS = g5.xlarge instance)

### Frontend Container (hopper-gen-web)
- Based on existing feat/frontend-deploy branch
- Next.js app with prompt form + image gallery
- Calls BE API for generation
- Reads generated images from S3 (pre-signed URLs or CloudFront)
- No GPU needed, runs on regular nodes

## K8s Manifests Needed
```
k8s-deployment/
├── namespace.yaml
├── backend-deployment.yaml    — 1 replica, GPU node (g5.xlarge)
├── backend-service.yaml       — ClusterIP, port 8000
├── frontend-deployment.yaml   — 2 replicas, regular nodes
├── frontend-service.yaml      — LoadBalancer or ClusterIP
├── ingress.yaml               — ALB ingress: / → FE, /api → BE
└── secrets.yaml               — AWS creds, HF token
```

## Key Decisions

1. **S3 as shared storage** — both Modal and EKS write generated images to the same S3 bucket. This means you can run both deployments simultaneously and the gallery shows images from both.

2. **Model weights strategy** — Two options:
   - Bake into Docker image (simpler, ~15GB image, slow to push/pull)
   - Pull from S3 at pod startup (smaller image, slower cold start, but easier to update weights)

3. **GPU node pool** — EKS needs a separate node group with GPU instances (g5.xlarge = 1x A10G, ~$1/hr). The BE pod gets scheduled there via nodeSelector or tolerations.

4. **No Modal dependency in k8s** — The whole point is running without Modal. Pure PyTorch + diffusers + FastAPI. This demonstrates you understand the infra Modal abstracts away.

## Interview Talking Points

- "I've deployed the same ML model on both Modal (serverless) and Kubernetes (EKS). Here's what each abstracts away..."
- Modal handles: container images, GPU scheduling, cold starts (snapshots), auto-scaling, volume mounts
- K8s you manage: Dockerfiles, node pools, GPU drivers, resource limits, health checks, ingress, scaling policies
- Modal is ~10 lines of config. K8s is ~200 lines of YAML. But k8s gives you full control.
- Cost comparison: Modal = pay-per-second GPU. EKS = g5.xlarge runs continuously (~$1/hr) or with Karpenter for spot scaling.

## Progress

- [x] Identified existing codebase structure
- [x] Found existing FE on feat/frontend-deploy branch
- [x] Create k8s-deployment/ folder with uv init
- [x] Extract BE into standalone FastAPI (no Modal deps) — api.py
- [x] Copy FE from feat/frontend-deploy branch
- [x] Write Dockerfiles for both (CUDA backend, bun frontend)
- [x] CDK stack: S3 bucket + 2 ECR repos + stubbed EKS cluster
- [x] GHA workflow: deploy-infra.yml triggers CDK from k8s-deployment/cdk/
- [ ] Populate k8s manifests (deployment, service, ingress YAMLs)
- [ ] Set up AWS OIDC role for GHA
- [ ] Run CDK deploy (creates S3 + ECR)
- [ ] Build & push containers to ECR
- [ ] Uncomment EKS in CDK, deploy cluster
- [ ] Deploy k8s manifests, test end-to-end

## Architecture Notes (for blog)

### Why ALB if Kubernetes handles scaling?
k8s scales PODS (horizontal replicas). But pods live inside the cluster's
private network. You need a load balancer as the "front door" to get internet
traffic INTO the cluster. The ALB:
- Gives you a public URL
- Terminates SSL
- Routes / → FE pods, /api → BE pods
- Created automatically by the AWS Load Balancer Controller when you define
  a k8s Ingress resource — you don't create it manually in CDK.

### ECR convention
One repository per container image:
- hopper-gen-api (backend — GPU inference, ~15GB image)
- hopper-gen-web (frontend — Next.js, ~200MB image)

### CDK structure
CDK lives inside k8s-deployment/cdk/ (not at repo root) because the repo
is primarily a Python/Modal project. GHA triggers CDK only when files in
that path change.

### What CDK creates vs what Kubernetes creates
CDK (infrastructure):
  - S3 bucket (shared image storage)
  - ECR repos (container registries)
  - EKS cluster + node groups (when uncommented)
  - IAM roles, VPC, security groups

Kubernetes (application):
  - Pod deployments (how many replicas, which container, resource limits)
  - Services (internal load balancing between pods)
  - Ingress (creates ALB via AWS LB Controller)
  - Secrets, ConfigMaps

### Copying LoRA Weights from Modal → S3
LoRA adapter weights live on Modal Volume `hopper-training-data` at `/data/adapters/v1/`.
They're small (~50-200MB) so local transfer is fine:
```bash
# Download from Modal Volume to local
modal volume get hopper-training-data adapters/v1 ./adapters-v1/

# Upload to S3
aws s3 cp ./adapters-v1/ s3://hopper-gallery-ACCOUNT_ID/models/adapters/v1/ --recursive
```
Then update backend ADAPTER_PATH env var to pull from S3 at startup, or bake weights into the container image.
