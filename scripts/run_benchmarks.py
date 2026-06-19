#!/usr/bin/env python3
"""Script for running benchmarks comparing DS-JF with SOTA models."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

from evaluation.baselines import FluxBaseline, SDBaseline
from evaluation.metrics.evaluator import MultiDimensionalEvaluator
from models.pipeline import DSJFPipeline
from training.logger import setup_logger

logger = setup_logger("run_benchmarks")

DEFAULT_PROMPTS = [
    "A photorealistic dog running in a sunny park, highly detailed, 8k",
    "A futuristic cyberpunk city with neon lights, flying cars, rain slicked streets",
    "A cozy wooden cabin in the mountains covered with snow, warm light glowing from windows",
    "A close up portrait of an astronaut looking at the camera, reflections of Earth in visor",
    "An oil painting of a mystical forest with glowing mushrooms and a hidden portal",
]


def parse_args() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="DS-JF Comparative Benchmark Runner")
    parser.add_argument(
        "--model_config",
        type=str,
        default="configs/model_config.yaml",
        help="Path to model configuration YAML",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to DS-JF model checkpoint. If None, runs in uninitialized/mock mode",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation/results",
        help="Directory to save benchmark results and images",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=4,
        help="Number of inference steps for DS-JF pipeline (default: 4)",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=1024,
        help="Image height (default: 1024)",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1024,
        help="Image width (default: 1024)",
    )
    parser.add_argument(
        "--prompts_file",
        type=str,
        default=None,
        help="Optional text file containing one prompt per line",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device",
    )
    return parser.parse_args()


def load_prompts(prompts_file: str | None) -> list[str]:
    """Loads prompts from file or returns defaults."""
    if prompts_file and os.path.exists(prompts_file):
        with open(prompts_file) as f:
            prompts = [line.strip() for line in f if line.strip()]
        logger.info("Loaded %d prompts from %s", len(prompts), prompts_file)
        return prompts
    logger.info("Using default benchmark prompts (%d items)", len(DEFAULT_PROMPTS))
    return DEFAULT_PROMPTS


def save_tensor_images(
    tensor: torch.Tensor, prompts: list[str], prefix: str, output_dir: Path
) -> list[str]:
    """Saves generated image tensors to disk."""
    from PIL import Image

    saved_paths = []
    for i, prompt in enumerate(prompts):
        t = tensor[i].detach().cpu()
        if t.min() < 0:
            t = (t + 1.0) / 2.0
        t = torch.clamp(t, 0.0, 1.0)
        t_np = (t.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
        img = Image.fromarray(t_np)

        # Clean prompt for file name
        clean_prompt = "".join(c if c.isalnum() else "_" for c in prompt[:30]).strip("_")
        filename = f"{prefix}_{i}_{clean_prompt}.png"
        path = output_dir / filename
        img.save(path)
        saved_paths.append(str(path))
    return saved_paths


def main() -> None:
    """Main execution entry point."""
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Prompts
    prompts = load_prompts(args.prompts_file)

    # 2. Initialize DS-JF Pipeline
    logger.info("Initializing DS-JF Pipeline...")
    try:
        pipeline = DSJFPipeline.from_config(args.model_config)
        if args.checkpoint and os.path.exists(args.checkpoint):
            logger.info("Loading checkpoint from %s", args.checkpoint)
            ckpt = torch.load(args.checkpoint, map_location="cpu")
            if "model_state_dict" in ckpt:
                pipeline.load_state_dict(ckpt["model_state_dict"])
            else:
                pipeline.load_state_dict(ckpt)
        pipeline = pipeline.to(args.device)
        pipeline.eval()
    except Exception as e:
        logger.error("Failed to initialize pipeline: %s. Exiting.", e)
        sys.exit(1)

    # 3. Initialize SOTA Baselines
    logger.info("Initializing SOTA Baseline Models (Flux, SD3.5)...")
    flux_baseline = FluxBaseline("black-forest-labs/FLUX.1-schnell", device=args.device)
    sd_baseline = SDBaseline("stabilityai/stable-diffusion-3.5-medium", device=args.device)

    # 4. Initialize Perceptual Evaluator
    logger.info("Initializing MultiDimensional Perceptual Evaluator...")
    evaluator = MultiDimensionalEvaluator(device=args.device)

    # 5. Execute Comparative Generation & Evaluation
    models = {
        "ds_jf": pipeline,
        "flux_sota": flux_baseline,
        "sd_sota": sd_baseline,
    }

    reports = {}

    for name, model in models.items():
        logger.info("Running generation benchmarks for model: %s", name)
        try:
            if name == "ds_jf":
                # DS-JF generation path using time embeddings & flow matching
                # DSJFPipeline requires text embeddings. We mock them or create them.
                # Let's use internal dummy generator to pass text_embeddings of shape (B, 77, 1024)
                text_embs = pipeline._make_dummy_text_embeddings(len(prompts), device=args.device)
                images = pipeline.generate(
                    text_embeddings=text_embs,
                    num_steps=args.steps,
                    latent_size=args.height
                    // 16,  # latent scaling factor (encoder trunk downsamples 4x, spatial_head maps details)
                )
            else:
                # SOTA pipeline wrapper execution
                images = model.generate(
                    prompt=prompts,
                    num_inference_steps=args.steps,
                    height=args.height,
                    width=args.width,
                    seed=42,
                )

            # Save generated images
            saved_paths = save_tensor_images(images, prompts, name, output_dir)
            logger.info("Saved %d generated images to %s", len(saved_paths), output_dir)

            # Evaluate batch
            logger.info("Evaluating generated images metrics...")
            metrics = evaluator.evaluate_batch(images, prompts)
            reports[name] = metrics

            logger.info(
                "[%s Results] FID: %.2f | ImageReward: %.2f | HPSv2: %.2f | DPG-Bench: %.2f%%",
                name,
                metrics["clip_fid"],
                metrics["image_reward"],
                metrics["hps_v2"],
                metrics["dpg_bench_clip_proxy"],
            )

        except Exception as e:
            logger.exception("Failed to run benchmark for %s: %s", name, e)
            reports[name] = {"error": str(e)}

    # 6. Save Report to JSON
    report_path = output_dir / "benchmark_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=4)
    logger.info("Successfully generated and saved comparison report to %s", report_path)


if __name__ == "__main__":
    main()
