# Modal Interview Prep: K8s Inference One-Pager

*April 8, 2026*

## Core Mental Model

Kubernetes is not the inference engine. Your inference stack is still FastAPI + PyTorch + model-loading code. Kubernetes handles scheduling, networking, scaling, health checks, and rollout behavior around that server.

For ML inference, the important Kubernetes objects are:

- `Deployment`: manages the inference pods, replicas, rollout, restart behavior, and resource requests
- `Service`: gives the app a stable network endpoint and load-balances traffic to healthy pods
- `Ingress`: exposes services externally and routes paths like `/` and `/api`

## Highest-Priority Concepts To Know

### `Deployment` vs `Service`

- `Deployment` manages pods
- `Service` gives clients a stable way to reach those pods
- `Service` does not define routes like `/generate`; the FastAPI app does that

**Good interview answer:**
A `Deployment` manages the inference pods, while a `Service` gives the app a stable endpoint and routes traffic to whichever healthy pods currently match it.

### Readiness for ML workloads

- The container can be running before the model is usable
- Model download/loading can take minutes
- Without readiness probes, Kubernetes may send traffic too early

**Good interview answer:**
For inference services, process startup is not the same as application readiness. The pod should not receive traffic until the model is fully loaded and able to serve inference.

### Explicit GPU scheduling

- Request GPU in the pod spec with `nvidia.com/gpu: 1`
- This makes GPU placement a scheduler requirement
- Otherwise the pod may land on a CPU node and fail or run far too slowly

### GPU scaling cost

- Replicas usually scale GPU cost almost linearly
- Three replicas often means three copies of the model and three GPUs
- For inference, scaling is much more expensive than ordinary web backends

## Docker / Packaging Takeaways

### Why use a CUDA base image?

PyTorch needs CUDA runtime libraries to use the GPU. A plain Python image would miss those libraries, so SDXL would either fail to use the GPU or fall back to impractically slow CPU inference.

### Why copy `requirements.txt` before app code?

Docker layer caching. If dependencies do not change, Docker can reuse the install layer and avoid reinstalling packages when only application code changes.

### What does `docker buildx --load` do?

`--load` imports the built image into your local Docker image store so you can immediately run it with `docker run` or see it in `docker images`.

- Use `--load` for local testing
- Use `--push` when publishing directly to ECR
- On Apple Silicon, combine `buildx`, `--platform linux/amd64`, and `--load` when you want to locally test the same architecture you plan to deploy

### Model-weight strategy

- Bake stable base weights into the image for faster startup
- Keep LoRA adapters in S3 or another external store for flexibility

This is a strong production compromise: fast cold starts without rebuilding the whole image every time the adapter changes.

## AWS / EKS Takeaways

### How should a pod access S3?

Best practice is IRSA, not static credentials.

- Static credentials: possible, but less secure
- IRSA: pod assumes an IAM role with short-lived scoped credentials

## What Modal Abstracts Away

Compared with Kubernetes, Modal hides much more infrastructure work:

- GPU scheduling
- cold-start optimization
- service exposure
- health/readiness handling
- scaling behavior
- storage wiring

**Good interview framing:**
Modal lets you focus on inference code, while Kubernetes makes you manage the infrastructure details explicitly.

## Fast Practice Answers

### What does a Kubernetes `Service` do?

It provides a stable network identity in front of a changing set of pods and load-balances traffic to healthy ones.

### Why are readiness probes important for inference?

Because the HTTP server can start before the model is ready, and readiness prevents traffic from reaching the pod too early.

### Why is Kubernetes harder than Modal for inference?

Because you have to manage GPU placement, networking, health checks, scaling, and rollout behavior yourself.
