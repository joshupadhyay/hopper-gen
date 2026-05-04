"""
Unused one-off Modal L40S smoke test for Hopper SDXL generation timing.

The product FastAPI endpoint uses H100 in scripts/web_api.py. This script is
kept only as a benchmark/smoke-test helper for comparing L40S behavior.

Run with:
    modal run scripts/l40s_smoke.py
"""

import os
import time
from pathlib import Path

import modal

from class_generate import (
    DATA_DIR,
    ENABLE_FUSED_QKV,
    ENABLE_REGIONAL_COMPILE,
    HF_CACHE_DIR,
    MODEL_ID,
    NEGATIVE_PROMPT,
    SNAPSHOT_ADAPTER_NAME,
    VAE_ID,
    WARMUP_PROMPT,
    WARMUP_SIZE,
    WARMUP_STEPS,
    image,
    model_cache,
)

app = modal.App("hopper-l40s-smoke")
gallery_volume = modal.Volume.from_name("hopper-gallery", create_if_missing=True)
GALLERY_DIR = "/gallery"


@app.cls(
    image=image.add_local_python_source("class_generate"),
    gpu="L40S",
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
        modal.Secret.from_dict(
            {"HOPPER_ADAPTER_NAME": os.environ.get("HOPPER_ADAPTER_NAME", "v1")}
        ),
    ],
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class L40SHopperSmokeGenerator:
    @modal.enter(snap=True)
    def init(self):
        import torch
        from diffusers import AutoencoderKL
        from diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl import (
            StableDiffusionXLPipeline,
        )

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16)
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

        if ENABLE_REGIONAL_COMPILE:
            self.pipeline.unet.compile_repeated_blocks(fullgraph=True)

        adapter_path = f"{DATA_DIR}/adapters/{SNAPSHOT_ADAPTER_NAME}"
        print(f"Loading snapshot LoRA adapter from {adapter_path}...")
        self.pipeline.load_lora_weights(adapter_path)
        self.snapshot_adapter_name = SNAPSHOT_ADAPTER_NAME

        print(
            f"Running L40S warm-up inference before snapshot "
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
        print(f"L40S warm-up complete in {time.perf_counter() - warmup_started_at:.2f}s")

    @modal.method()
    def generate(
        self,
        prompt: str,
        run_name: str = "l40s-smoke",
        guidance_scale: float = 7.5,
        num_steps: int = 50,
        width: int = 1024,
        height: int = 1024,
    ):
        import torch

        request_started_at = time.perf_counter()
        inference_started_at = time.perf_counter()
        image = self.pipeline(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            width=width,
            height=height,
            guidance_scale=guidance_scale,
            num_inference_steps=num_steps,
            generator=torch.Generator("cuda"),
        ).images[0]
        inference_elapsed = time.perf_counter() - inference_started_at
        total_elapsed = time.perf_counter() - request_started_at
        iter_per_second = num_steps / inference_elapsed if inference_elapsed > 0 else 0.0

        modal_path = f"generated/{run_name}.png"
        output_path = Path(GALLERY_DIR) / modal_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG", quality=95)
        gallery_volume.commit()

        print(
            "L40S request summary: "
            f"inference={inference_elapsed:.2f}s, "
            f"total={total_elapsed:.2f}s, "
            f"speed={iter_per_second:.2f} it/s, "
            f"lora=snapshotted({self.snapshot_adapter_name})"
        )
        return {
            "inference_seconds": inference_elapsed,
            "total_seconds": total_elapsed,
            "iterations_per_second": iter_per_second,
            "modal_path": modal_path,
        }


@app.local_entrypoint()
def main(
    prompt: str = "hopper style painting, a quiet city diner at dawn, long shadows, still figures by the window",
    run_name: str = "l40s-smoke",
    num_steps: int = 50,
    width: int = 1024,
    height: int = 1024,
):
    generator = L40SHopperSmokeGenerator()
    for index in range(2):
        started_at = time.perf_counter()
        result = generator.generate.remote(
            prompt=prompt,
            run_name=f"{run_name}-{index + 1}",
            guidance_scale=7.5,
            num_steps=num_steps,
            width=width,
            height=height,
        )
        wall_seconds = time.perf_counter() - started_at
        print(
            f"SMOKE {index + 1}: "
            f"wall={wall_seconds:.2f}s "
            f"inference={result['inference_seconds']:.2f}s "
            f"total={result['total_seconds']:.2f}s "
            f"speed={result['iterations_per_second']:.2f} it/s "
            f"path={result['modal_path']}"
        )
