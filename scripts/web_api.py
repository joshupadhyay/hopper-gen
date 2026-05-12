"""
Modal web endpoints for Hopper generation and image file delivery.

Deploy with:
    modal deploy scripts/web_api.py

Requires a Modal secret named `cloudflare-secrets` with:
    R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET, R2_PUBLIC_BASE_URL
"""

import io
import os
import time
from pathlib import Path

import modal

from class_generate import (
    DATA_DIR,
    ENABLE_FUSED_QKV,
    ENABLE_REGIONAL_COMPILE,
    ENABLE_VAE_SLICING,
    HF_CACHE_DIR,
    MODEL_ID,
    NEGATIVE_PROMPT,
    SNAPSHOT_ADAPTER_NAME,
    VAE_ID,
    WARMUP_PROMPT,
    WARMUP_SIZE,
    WARMUP_STEPS,
    model_cache,
    image as base_image,
)

image = base_image.pip_install("boto3", "fastapi[standard]", "requests").add_local_python_source(
    "class_generate"
)

app = modal.App("hopper-web-api")

gallery_volume = modal.Volume.from_name("hopper-gallery", create_if_missing=True)
GALLERY_DIR = "/gallery"
PREVIEW_SIZE = 512
R2_CACHE_CONTROL = "public, max-age=31536000, immutable"
R2_SECRET_KEYS = [
    "R2_ENDPOINT",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_BUCKET",
    "R2_PUBLIC_BASE_URL",
]


def derivative_path(modal_path: str, folder: str) -> str:
    path = Path(modal_path)
    return str(path.parent / folder / f"{path.stem}.webp")


def save_webp_derivative(image, output_path: Path, size: int, quality: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    derivative = image.copy()
    derivative.thumbnail((size, size))
    if derivative.mode not in ("RGB", "RGBA"):
        derivative = derivative.convert("RGB")
    derivative.save(output_path, format="WEBP", quality=quality, method=6)


def public_object_url(base_url: str, key: str) -> str:
    return f"{base_url.rstrip('/')}/{key.lstrip('/')}"


def r2_endpoint_url(endpoint: str, bucket: str) -> str:
    endpoint = endpoint.rstrip("/")
    bucket_suffix = f"/{bucket}"
    if endpoint.endswith(bucket_suffix):
        return endpoint[: -len(bucket_suffix)]
    return endpoint


def r2_object_keys(run_name: str, width: int, height: int) -> tuple[str, str]:
    base = f"outputs/{run_name}/{run_name}"
    return f"{base}_{width}x{height}.png", f"{base}_{PREVIEW_SIZE}x{PREVIEW_SIZE}.webp"


def upload_outputs_to_r2(
    run_name: str,
    original_path: Path,
    preview_path: Path,
    width: int,
    height: int,
) -> dict:
    missing = [key for key in R2_SECRET_KEYS if not os.environ.get(key)]
    if missing:
        print(f"Skipping R2 upload; missing env vars: {', '.join(missing)}")
        return {}

    import boto3

    bucket = os.environ["R2_BUCKET"]
    public_base_url = os.environ["R2_PUBLIC_BASE_URL"]
    original_key, preview_key = r2_object_keys(run_name, width, height)
    client = boto3.client(
        "s3",
        endpoint_url=r2_endpoint_url(os.environ["R2_ENDPOINT"], bucket),
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )

    started_at = time.perf_counter()
    client.upload_file(
        str(original_path),
        bucket,
        original_key,
        ExtraArgs={
            "ContentType": "image/png",
            "CacheControl": R2_CACHE_CONTROL,
        },
    )
    client.upload_file(
        str(preview_path),
        bucket,
        preview_key,
        ExtraArgs={
            "ContentType": "image/webp",
            "CacheControl": R2_CACHE_CONTROL,
        },
    )
    print(f"Uploaded generated image outputs to R2 in {time.perf_counter() - started_at:.2f}s")

    return {
        "storage_provider": "r2",
        "r2_original_key": original_key,
        "r2_preview_key": preview_key,
        "original_url": public_object_url(public_base_url, original_key),
        "preview_url": public_object_url(public_base_url, preview_key),
    }


def notify_generation_webhook(webhook_url: str | None, webhook_secret: str | None, payload: dict):
    if not webhook_url or not webhook_secret:
        return

    try:
        import requests

        response = requests.post(
            webhook_url,
            json=payload,
            headers={"x-hopper-webhook-secret": webhook_secret},
            timeout=10,
        )
        response.raise_for_status()
        print(f"Generation webhook delivered to {webhook_url}")
    except Exception as exc:
        # The Vercel status route still polls Modal as a fallback. Do not fail the
        # generation just because the completion notification could not be sent.
        print(f"Generation webhook failed: {exc}")


@app.cls(
    image=image,
    gpu="H100",
    scaledown_window=60,
    timeout=10,
    startup_timeout=5 * 60,
    volumes={
        DATA_DIR: modal.Volume.from_name("hopper-training-data", create_if_missing=True),
        HF_CACHE_DIR: model_cache,
        GALLERY_DIR: gallery_volume,
    },
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("cloudflare-secrets", required_keys=R2_SECRET_KEYS),
        modal.Secret.from_dict(
            {"HOPPER_ADAPTER_NAME": os.environ.get("HOPPER_ADAPTER_NAME", "v1")}
        ),
    ],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class HopperWebGenerator:
    @modal.enter(snap=True)
    def init(self):
        import torch
        from diffusers import AutoencoderKL
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            StableDiffusionXLPipeline,
        )

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        vae = AutoencoderKL.from_pretrained(
            VAE_ID,
            torch_dtype=torch.float16,
        )
        self.pipeline = StableDiffusionXLPipeline.from_pretrained(
            MODEL_ID,
            vae=vae,
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
        ).to("cuda")
        model_cache.commit()
        if ENABLE_FUSED_QKV:
            self.pipeline.fuse_qkv_projections(vae=False)
        self.pipeline.unet.to(memory_format=torch.channels_last)
        self.pipeline.vae.to(memory_format=torch.channels_last)
        if ENABLE_VAE_SLICING:
            self.pipeline.vae.enable_slicing()

        if ENABLE_REGIONAL_COMPILE:
            self.pipeline.unet.compile_repeated_blocks(fullgraph=True)

        adapter_path = f"{DATA_DIR}/adapters/{SNAPSHOT_ADAPTER_NAME}"
        print(f"Loading snapshot LoRA adapter from {adapter_path}...")
        self.pipeline.load_lora_weights(adapter_path)
        self.snapshot_adapter_name = SNAPSHOT_ADAPTER_NAME

        print(
            f"Running H100 warm-up inference before snapshot "
            f"({WARMUP_STEPS} steps at {WARMUP_SIZE}x{WARMUP_SIZE})..."
        )
        warmup_started_at = time.perf_counter()
        self.pipeline(
            prompt=WARMUP_PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            width=WARMUP_SIZE,
            height=WARMUP_SIZE,
            guidance_scale=7.5,
            num_inference_steps=WARMUP_STEPS,
            generator=torch.Generator("cuda").manual_seed(0),
        )
        print(f"H100 warm-up complete in {time.perf_counter() - warmup_started_at:.2f}s")

    @modal.method()
    def generate_and_store(
        self,
        prompt: str,
        run_name: str,
        adapter_name: str = "v1",
        guidance_scale: float = 7.5,
        num_steps: int = 60,
        width: int = 1024,
        height: int = 1024,
        generation_id: str | None = None,
        webhook_url: str | None = None,
        webhook_secret: str | None = None,
    ):
        import torch

        request_started_at = time.perf_counter()
        modal_path = f"generated/{run_name}.png"
        preview_path = derivative_path(modal_path, "previews")
        output_path = Path(GALLERY_DIR) / modal_path
        preview_output_path = Path(GALLERY_DIR) / preview_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if adapter_name != self.snapshot_adapter_name:
            raise ValueError(
                f"Requested adapter '{adapter_name}' does not match the snapshotted "
                f"adapter '{self.snapshot_adapter_name}'."
            )

        inference_started_at = time.perf_counter()
        result = self.pipeline(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            generator=torch.Generator("cuda"),
        ).images[0]
        inference_elapsed = time.perf_counter() - inference_started_at
        iter_per_second = num_steps / inference_elapsed if inference_elapsed > 0 else 0.0
        print(f"  H100 generated image in {inference_elapsed:.2f}s ({iter_per_second:.2f} it/s)")

        with io.BytesIO() as buffer:
            result.save(buffer, format="PNG", quality=95)
            output_path.write_bytes(buffer.getvalue())
        save_webp_derivative(result, preview_output_path, PREVIEW_SIZE, 82)

        gallery_volume.commit()
        r2_payload = {}
        try:
            r2_payload = upload_outputs_to_r2(
                run_name,
                output_path,
                preview_output_path,
                width,
                height,
            )
        except Exception as exc:
            print(f"R2 upload failed; continuing with Modal Volume paths: {exc}")

        print(
            "H100 request summary: "
            f"total={time.perf_counter() - request_started_at:.2f}s, "
            f"lora=snapshotted({self.snapshot_adapter_name}), "
            f"fused_qkv={'on' if ENABLE_FUSED_QKV else 'off'}, "
            f"vae_slicing={'on' if ENABLE_VAE_SLICING else 'off'}, "
            f"compile={'on' if ENABLE_REGIONAL_COMPILE else 'off'}"
        )

        payload = {
            "generationId": generation_id,
            "runName": run_name,
            "status": "complete",
            "modal_path": modal_path,
            "preview_path": preview_path,
            "content_type": "image/png",
            "width": width,
            "height": height,
            **r2_payload,
        }
        notify_generation_webhook(webhook_url, webhook_secret, payload)

        return payload

@app.function(
    image=image,
)
@modal.asgi_app(requires_proxy_auth=True)
def generate_app():
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel

    web_app = FastAPI()

    class GenerateRequest(BaseModel):
        prompt: str
        runName: str
        generationId: str | None = None
        webhookUrl: str | None = None
        webhookSecret: str | None = None
        adapterName: str = "v1"
        guidanceScale: float = 7.5
        numSteps: int = 60
        width: int = 1024
        height: int = 1024

    @web_app.post("/generate")
    def generate(payload: GenerateRequest):
        call = HopperWebGenerator().generate_and_store.spawn(
            prompt=payload.prompt,
            run_name=payload.runName,
            adapter_name=payload.adapterName,
            guidance_scale=payload.guidanceScale,
            num_steps=payload.numSteps,
            width=payload.width,
            height=payload.height,
            generation_id=payload.generationId,
            webhook_url=payload.webhookUrl,
            webhook_secret=payload.webhookSecret,
        )
        return {"callId": call.object_id, "runName": payload.runName}

    @web_app.get("/status/{call_id}")
    def status(call_id: str):
        try:
            call = modal.FunctionCall.from_id(call_id)
        except Exception:
            raise HTTPException(status_code=404, detail="Call not found")

        try:
            result = call.get(timeout=0)
            return {"status": "complete", "result": result}
        except TimeoutError:
            return {"status": "pending"}
        except Exception as exc:
            return {"status": "failed", "error": str(exc)}

    return web_app


@app.function(
    image=image,
    volumes={GALLERY_DIR: gallery_volume},
)
@modal.asgi_app()
def files_app():
    from fastapi import FastAPI, HTTPException, Response

    web_app = FastAPI()

    @web_app.get("/files/{path:path}")
    def files(path: str):
        # The generator commits files from a different container; reload so this
        # file-serving container sees freshly generated images immediately.
        gallery_volume.reload()
        file_path = Path(GALLERY_DIR) / path
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Not found")

        media_type = "image/webp" if file_path.suffix.lower() == ".webp" else "image/png"
        return Response(content=file_path.read_bytes(), media_type=media_type)

    return web_app
