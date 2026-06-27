"""CLI tool for generating images using 4-step or 8-step ODE solvers (Euler/Heun)."""

import argparse
import sys

from training.logger import setup_logger

logger = setup_logger("sample")


def main() -> None:
    """Inference/sampling command line entry point."""
    parser = argparse.ArgumentParser(description="DS-JF Few-Step Sampling CLI")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for generation")
    parser.add_argument(
        "--output", type=str, default="output.png", help="Path to save output image"
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=4,
        choices=[4, 8, 16, 50],
        help="Number of solver steps (4-8 recommended)",
    )
    parser.add_argument(
        "--solver", type=str, default="heun", choices=["euler", "heun"], help="ODE solver type"
    )
    parser.add_argument("--model_config", type=str, default=None, help="Path to model config YAML")
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to generator model checkpoint"
    )
    parser.add_argument(
        "--resolution", type=int, default=256, help="Image resolution (e.g. 256 or 512)"
    )
    parser.add_argument(
        "--prompt_cache",
        type=str,
        default=None,
        help="Path to precomputed text embedding cache to load instead of parsing prompt",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for generation. Use 42 to reproduce overfit.",
    )

    args = parser.parse_args()

    import os

    import torch
    import yaml
    from PIL import Image
    from transformers import AutoTokenizer, CLIPTextModel

    from models.backbones.decoder import LatentDecoder
    from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone
    from models.flow.flow_matching import EulerODESolver, HeunODESolver

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using device: %s", device)

    # Initialize model dimensions from config if provided
    if args.model_config and os.path.exists(args.model_config):
        logger.info("Loading model configuration from %s...", args.model_config)
        with open(args.model_config) as f:
            model_cfg = yaml.safe_load(f)
        dim = model_cfg["model"]["dimension"]
        num_layers = model_cfg["model"]["num_layers"]
        block_size = model_cfg["model"]["block_size"]
        num_heads = model_cfg["model"]["attention"]["num_heads"]
        head_dim = model_cfg["model"]["attention"]["head_dim"]
        state_dim = model_cfg["model"]["ssm_mixer"]["state_dim"]
        scan_directions = model_cfg["model"]["ssm_mixer"]["scan_directions"]

        # Build backbone with full configs
        logger.info("Building Jamba-2D model backbone...")
        backbone = Jamba2DBackbone(
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            state_dim=state_dim,
            block_size=block_size,
            scan_directions=scan_directions,
        )
    else:
        logger.info("Building Jamba-2D model backbone...")
        backbone = Jamba2DBackbone(
            dim=1024,
            num_layers=4,
            block_size=16,
        )
    model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16)

    logger.info("Loading generator model checkpoint from %s...", args.checkpoint)
    checkpoint_state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    # Handle both raw model state dicts and training checkpoints
    if "model_state_dict" in checkpoint_state:
        # We must use model_state_dict because ema_state stores a flat list
        # of shadow params, which cannot be loaded without instantiating the full DSJFPipeline.
        checkpoint_state = checkpoint_state["model_state_dict"]

    # Map old keys to new keys for backwards compatibility
    new_state = {}
    for k, v in checkpoint_state.items():
        # Remove torch.compile prefixes
        k = k.replace("._orig_mod.", ".")

        # If the checkpoint is from DSJFPipeline, the flow model is under "backbone."
        # But DualSpaceJambaFlow state dict expects "backbone." for the Jamba2DBackbone
        # So "backbone.backbone." becomes "backbone.", and "backbone.mlp." becomes "mlp."
        if k.startswith("backbone."):
            k = k[len("backbone.") :]

        if "in_proj_weight" in k:
            k = k.replace("in_proj_weight", "in_proj.weight")
        if "in_proj_bias" in k:
            k = k.replace("in_proj_bias", "in_proj.bias")

        new_state[k] = v

    missing_keys, unexpected_keys = model.load_state_dict(new_state, strict=False)
    if missing_keys:
        logger.warning(f"Missing keys when loading checkpoint: {missing_keys[:5]}...")

    # Determine parameter precision
    first_param = next(model.parameters())
    dtype = first_param.dtype
    logger.info("Loaded model precision: %s", dtype)

    model.to(device=device, dtype=dtype)
    model.eval()

    decoder = LatentDecoder(spatial_dim=16)
    if os.path.exists("checkpoints/decoder.pt"):
        logger.info("Loading pre-trained decoder weights from checkpoints/decoder.pt...")
        decoder.load_state_dict(torch.load("checkpoints/decoder.pt", map_location="cpu"))
    decoder.to(device=device, dtype=dtype)
    decoder.eval()

    # Extract real text embeddings using the CLIP text encoder
    logger.info("Extracting text embeddings for prompt: '%s'...", args.prompt)
    model_name = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    text_encoder = CLIPTextModel.from_pretrained(model_name)
    text_encoder.to(device)  # type: ignore
    text_encoder.eval()

    inputs = tokenizer(
        args.prompt,
        padding="max_length",
        max_length=77,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = text_encoder(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
        )
        text_embeddings = outputs.last_hidden_state.to(dtype=dtype)  # Shape: (1, 77, 1024)

    # Initialize ODE solver
    if args.solver == "heun":
        solver = HeunODESolver(steps=args.steps)
    else:
        solver = EulerODESolver(steps=args.steps)

    # Generate initial noise in latent space
    # The VAE maps spatial dimensions from latent to pixel space via a 4x upscale factor
    latent_size = args.resolution // 4
    gen = torch.Generator(device=device)
    if args.seed is not None:
        gen.manual_seed(args.seed)
    else:
        gen.seed()

    z0 = torch.randn(1, 16, latent_size, latent_size, device=device, dtype=dtype, generator=gen)

    logger.info("Solving ODE trajectory using %s solver in %d steps...", args.solver, args.steps)

    # Solve trajectory to find final latent state zT
    with torch.no_grad():
        z_final = solver.solve(model, z0, cond=text_embeddings)

    logger.info("Reconstructing pixels from latent states using LatentDecoder...")
    # Reconstruct image and save to file
    with torch.no_grad():
        out = decoder(z_final)  # Shape: (1, 3, 256, 256)

        # Log stats of the raw decoder output
        logger.info(
            "Decoder output stats: mean=%.4f, std=%.4f, min=%.4f, max=%.4f",
            out.mean().item(),
            out.std().item(),
            out.min().item(),
            out.max().item(),
        )

        # Stretch contrast to [0, 1] range to make the pattern visible
        out_min = out.min()
        out_max = out.max()
        out = (out - out_min) / (out_max - out_min) if out_max > out_min else torch.zeros_like(out)

        # Convert to numpy / uint8
        out_np = out.squeeze(0).permute(1, 2, 0).cpu().float().numpy()
        out_np = (out_np * 255.0).astype("uint8")

        img = Image.fromarray(out_np)
        img.save(args.output)

    logger.info("Image generated successfully and saved to %s.", args.output)
    sys.exit(0)


if __name__ == "__main__":
    main()
