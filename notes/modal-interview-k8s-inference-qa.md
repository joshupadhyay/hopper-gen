# Modal Interview Prep: Kubernetes Inference Q&A

*Session: April 8, 2026*
*Focus: using Kubernetes for GPU inference, especially EKS concepts that Modal abstracts away*

## Strongest Concepts

- Docker layer caching: copy `requirements.txt` and install dependencies before copying app code so code-only changes do not invalidate the expensive dependency layer.
- CUDA base image: GPU inference needs CUDA runtime/libs that PyTorch uses under the hood. Without them, SDXL would likely fall back to CPU or fail to use the GPU effectively.
- Model packaging trade-offs: baking base weights into the image improves startup time; keeping LoRA adapters external (for example in S3) makes style updates cheaper and more flexible.
- Replica cost awareness: scaling GPU inference is expensive because each replica usually needs its own GPU.

## Weakest / Most Important To Reinforce

### 1. Kubernetes `Service`

This was the biggest gap and is very interview-relevant.

- A `Deployment` manages pod lifecycle and desired state.
- A `Service` provides a stable network identity in front of a changing set of pods.
- A `Service` does not define application routes like `/generate`; FastAPI does that.
- A `Service` load-balances traffic to healthy matching pods, even as pod IPs change.

**Interview-safe phrasing:**
`Deployment` manages the inference pods, and `Service` gives clients a stable endpoint that routes traffic to whichever healthy pods currently back that app.

### 2. Readiness vs "container is running"

- A container can be running before the model is actually ready.
- For ML workloads, the server process may accept connections while weights are still downloading or loading into GPU memory.
- Without a readiness probe, Kubernetes may send traffic too early, causing timeouts or `500`s.

**Interview-safe phrasing:**
For inference services, readiness matters more than process startup because model initialization can take minutes. The pod should not receive traffic until the model is actually loaded and able to serve requests.

### 3. Explicit GPU scheduling

- GPU need must be declared in the pod spec, typically with `nvidia.com/gpu: 1`.
- This makes GPU placement a scheduler requirement, not a hope.
- Without this, the workload may land on a CPU node and either fail or run unusably slowly.

### 4. Kubernetes as orchestration, not inference logic

- Kubernetes does not "do inference."
- Your inference server is still FastAPI + PyTorch + model loading logic.
- Kubernetes schedules, restarts, scales, and networks the containers around that server.

## Q&A Summary

### Question 1

**Why do we need an NVIDIA CUDA base image? What if we used `python:3.12` instead?**

**Your answer (summary):**
We need CUDA because PyTorch uses it to talk to the GPU, and GPUs do not execute Python directly.

**Refined answer:**
CUDA is the runtime/toolkit PyTorch relies on for GPU execution. A plain `python:3.12` base image would not include the CUDA runtime libraries needed for efficient GPU inference. SDXL might still run on CPU, but it would be far too slow to be practical.

### Question 2

**If the model uses about 6 GB of GPU memory and we set `replicas: 3`, what happens?**

**Your answer (summary):**
That would create 3 pods and is probably overkill for testing.

**Refined answer:**
Three replicas means three separate pods, and in practice usually three separate GPUs. Each replica loads its own copy of the model into GPU memory, so scaling inference replicas often scales cost almost linearly.

### Question 3

**Trade-offs of downloading weights at pod startup vs baking them into the image?**

**Your answer (summary):**
Bake fixed base weights into the image; keep LoRA in S3 for flexibility.

**Refined answer:**
- Startup download: smaller image, easier model updates, but slower cold starts and more dependence on network/external storage.
- Baked image: faster startup and more reproducible runtime, but very large images and slower image build/push/pull cycles.

**Recommended production approach:**
Bake the stable base model into the image, and keep changeable LoRA adapters in S3 or another external store.

### Question 4

**Why copy `requirements.txt` before `api.py` in the Dockerfile?**

**Your answer (summary):**
Docker layer caching. If dependencies do not change, Docker can reuse the install layer when app code changes.

**Refined answer:**
Correct. This is a build optimization, not because `api.py` functionally depends on being copied later.

### Question 5

**How can an EKS pod get access to S3? Which way is more secure?**

**Expected answer:**
- Static AWS credentials in secrets or env vars
- IAM role for the pod via IRSA

**Best practice:**
Use IRSA. It avoids long-lived credentials inside containers and provides short-lived, scoped AWS access.

### Question 6

**What goes wrong if the app starts before the model is ready and Kubernetes sends traffic immediately?**

**Your answer (summary):**
The model will not be ready yet, so requests fail even though the server may look up.

**Refined answer:**
Correct. The process can be running while inference is still unavailable. This is exactly why readiness probes are critical for ML services.

### Question 7

**Why explicitly request `nvidia.com/gpu: 1`?**

**Your answer (summary):**
Because we need a GPU, so we should explicitly request one.

**Refined answer:**
Correct. GPU access has to be declared as a schedulable resource so Kubernetes places the pod on a compatible node.

### Question 8

**What is the difference between a `Deployment` and a `Service`? Why do we need both?**

**Your answer (summary):**
Deployment defines how the pod is deployed; Service is the network layer giving access to applications running in pods.

**Refined answer:**
Mostly right, but this is the area to tighten:

- `Deployment`: manages the pods, replicas, rollout, restart behavior, container spec, and resource requests.
- `Service`: gives a stable DNS name / virtual IP and routes traffic to matching healthy pods.

**Important correction:**
The `Service` does not define app paths like `/input` or `/train`; the FastAPI app defines those routes.

## Key Interview Takeaways

- Modal abstracts away many things you must explicitly manage in Kubernetes: GPU scheduling, health/readiness, ingress, service discovery, and rollout behavior.
- For GPU inference, startup time and readiness are first-class operational concerns.
- A Kubernetes `Service` is about stable connectivity and load balancing across pods, not about application route design.
- Scaling GPU inference is expensive because replicas often map closely to GPU count.
- A good production pattern is: baked base model, external LoRA, explicit GPU resource requests, readiness checks, and eventually queue-based async execution for bursty workloads.

## Short Interview Answers To Practice

### What does a Kubernetes `Service` do?

It gives a stable network endpoint in front of a changing set of pods and load-balances traffic to healthy instances of the app.

### Why are readiness probes important for inference?

Because the HTTP server can be up before the model is loaded. Readiness prevents traffic from reaching the pod until inference is actually available.

### Why is Kubernetes harder than Modal for inference?

Because in Kubernetes you manage the infrastructure details yourself: containerization, GPU node scheduling, service discovery, health checks, ingress, and scaling behavior.
