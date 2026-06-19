#!/usr/bin/env python3
"""Script for measuring few-step inference latency of DS-JF."""

import argparse
import time

import torch

from models.pipeline import DSJFPipeline
from training.logger import setup_logger

logger = setup_logger("benchmark_latency")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DS-JF Latency Benchmark")
    parser.add_argument("--model_config", type=str, default="configs/model_config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=4, help="Number of ODE steps (e.g. 4 or 8)")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=3, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=10, help="Measured iterations")
    parser.add_argument("--compile", action="store_true", help="Compile backbone")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Initializing DS-JF Pipeline...")
    pipeline = DSJFPipeline.from_config(args.model_config, compile_backbone=args.compile)
    if args.checkpoint:
        pipeline.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    pipeline = pipeline.to(device)
    pipeline.eval()

    latent_size = args.height // 4  # based on 4x encoder downsampling

    text_embs = pipeline._make_dummy_text_embeddings(args.batch_size, device=device)

    logger.info(f"Warming up for {args.warmup} iterations...")
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = pipeline.generate(
                text_embeddings=text_embs, num_steps=args.steps, latent_size=latent_size
            )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    logger.info(f"Running benchmark for {args.runs} iterations...")
    times = []
    with torch.no_grad():
        for _ in range(args.runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = pipeline.generate(
                text_embeddings=text_embs, num_steps=args.steps, latent_size=latent_size
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)

    logger.info("=== Latency Benchmark Results ===")
    logger.info(f"Resolution: {args.height}x{args.width}")
    logger.info(f"Steps: {args.steps}")
    logger.info(f"Batch Size: {args.batch_size}")
    logger.info(f"Average Latency: {avg_time:.2f} ms")
    logger.info(f"Min Latency: {min_time:.2f} ms")
    logger.info(f"Max Latency: {max_time:.2f} ms")

    if avg_time < 100:
        logger.info("Target met: < 100ms latency!")
    else:
        logger.warning("Target NOT met: > 100ms latency.")


if __name__ == "__main__":
    main()
