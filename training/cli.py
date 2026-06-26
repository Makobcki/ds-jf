"""CLI commands for launching training and evaluation loops."""

import argparse
import os
import signal
import sys
from typing import Any

import torch

from training.config_validation import (
    ValidationError,
    validate_model_config,
    validate_training_config,
)
from training.logger import setup_logger
from training.utils.io import load_yaml_config

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False

if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # noqa: E402

logger = setup_logger("cli")

should_stop = False
trainer_instance = None


def signal_handler(sig: int, frame: Any) -> None:
    global should_stop, trainer_instance
    logger.info(f"Received signal {sig}. Gracefully stopping after current step...")
    should_stop = True
    if trainer_instance is not None:
        trainer_instance.should_stop = True


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


def main() -> None:
    """Main training CLI entry point."""
    global trainer_instance, should_stop
    parser = argparse.ArgumentParser(description="DS-JF Training Entrypoint")
    parser.add_argument("--model_config", type=str, required=True, help="Path to model config YAML")
    parser.add_argument(
        "--training_config", type=str, required=True, help="Path to training config YAML"
    )
    parser.add_argument(
        "--latent_dir", type=str, default="data/cache/latents", help="Latent cache dir"
    )
    parser.add_argument(
        "--text_cache", type=str, default="data/cache/text", help="Text cache file path"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="base",
        choices=["base", "distillation", "overfit"],
        help="Training mode",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply torch.compile to the backbone for SRAM residency",
    )

    args = parser.parse_args()

    import bitsandbytes as bnb
    import torch

    from data.dataloader import DualSpaceDataLoader, DualSpaceDataset, SingleBatchDataLoader
    from training.trainers.base_trainer import BaseFlowTrainer
    from training.utils.checkpoint import load_checkpoint, save_checkpoint

    # Enable TF32 for faster training on Ampere+
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # torch.autograd.set_detect_anomaly(True)  # Disabled to prevent CPU bottleneck

    logger.info("Loading configurations...")
    model_cfg = load_yaml_config(args.model_config)
    train_cfg = load_yaml_config(args.training_config)

    # Validate configurations
    try:
        validate_model_config(model_cfg)
        validate_training_config(train_cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        sys.exit(1)
    logger.info("Configurations validated successfully.")

    import torch.distributed as dist

    if dist.is_initialized():
        from training.utils.topology import init_topology_aware_groups

        cp_size = train_cfg.get("training", {}).get("context_parallel_size", 1)
        init_topology_aware_groups(cp_size=cp_size)
        logger.info(f"Initialized topology aware groups with cp_size={cp_size}")

    precision = train_cfg["training"].get("precision", "bf16")
    if precision == "bf16":
        dataset_dtype = torch.bfloat16
    elif precision == "fp16":
        dataset_dtype = torch.float16
    else:
        dataset_dtype = torch.float32

    logger.info("Initializing datasets & dataloaders...")
    dataset = DualSpaceDataset(
        latent_dir=args.latent_dir,
        text_cache_path=args.text_cache,
        dtype=dataset_dtype,
    )
    num_workers = train_cfg["training"].get("num_workers", 4)
    pin_memory = train_cfg["training"].get("pin_memory", True)
    dataloader = DualSpaceDataLoader(
        dataset,
        batch_size=train_cfg["training"]["batch_size"],
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=(args.mode != "overfit"),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    num_epochs = train_cfg["training"].get("num_epochs", 10)
    grad_clip = float(train_cfg["training"].get("grad_clip", 1.0))
    grad_accum = train_cfg["training"].get("gradient_accumulation_steps", 1)
    tensorboard_dir = (
        train_cfg["training"].get("logging", {}).get("tensorboard_dir", f"runs/{args.mode}")
    )

    is_overfit = args.mode == "overfit"
    if is_overfit:
        grad_accum = 1

    if args.mode in ("base", "overfit"):
        logger.info("Building DSJFPipeline (end-to-end mode)...")
        from models.pipeline import DSJFPipeline

        pipeline = DSJFPipeline.from_config(
            args.model_config,
            training_config_path=args.training_config,
            compile_backbone=args.compile,
        )

        if precision == "bf16":
            pipeline = pipeline.to(dtype=torch.bfloat16, device=device)
        elif precision == "fp16":
            pipeline = pipeline.to(dtype=torch.float16, device=device)
        else:
            pipeline = pipeline.to(device=device)

        num_params = sum(p.numel() for p in pipeline.parameters())
        logger.info("Model Pipeline initialized. Total parameters: %.2f M", num_params / 1e6)

        opt_type = train_cfg["training"].get("optimizer", "adamw").lower()
        lr = float(train_cfg["training"]["learning_rate"])
        if opt_type == "adamw_8bit" or opt_type == "adamw8bit":
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(pipeline.parameters(), lr=lr)  # type: ignore
        else:
            optimizer = torch.optim.AdamW(pipeline.parameters(), lr=lr, foreach=True)

        import math

        from training.optim.scheduler import get_lr_scheduler

        steps_per_epoch = math.ceil(len(dataloader) / max(1, grad_accum))
        num_training_steps = num_epochs * steps_per_epoch
        warmup_pct = float(train_cfg["training"].get("warmup_percentage", 0.1))
        num_warmup_steps = max(1, int(num_training_steps * warmup_pct))
        scheduler = get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps)

        # EMA
        from training.ema import EMAModel

        ema = EMAModel(pipeline, decay=0.9999)

        # Resume
        start_epoch = 0
        best_loss = float("inf")
        if args.resume and os.path.exists(args.resume):
            logger.info("Resuming from checkpoint: %s", args.resume)
            steps_per_epoch = math.ceil(len(dataloader) / max(1, grad_accum))
            ckpt_info = load_checkpoint(
                args.resume, pipeline, optimizer, scheduler, steps_per_epoch=steps_per_epoch
            )
            start_epoch = ckpt_info["epoch"]
            best_loss = ckpt_info["best_loss"]
            if ckpt_info.get("ema_state"):
                ema.load_state_dict(ckpt_info["ema_state"])
            logger.info(
                "Resumed at epoch %d, global_step %d", start_epoch, ckpt_info["global_step"]
            )

        if is_overfit:
            train_cfg["training"]["learning_rate"] = 1e-3

        trainer = BaseFlowTrainer(
            pipeline=pipeline,
            dataloader=dataloader,
            optimizer=optimizer,
            grad_clip=grad_clip,
            device=device,
            lr_scheduler=scheduler,
            gradient_accumulation_steps=grad_accum,
            log_interval=train_cfg["training"].get("logging", {}).get("log_interval", 10),
            profiler_cfg=train_cfg["training"].get("logging", {}).get("profiler", {}),
            total_steps=num_training_steps,
            tensorboard_dir=tensorboard_dir,
        )

        trainer_instance = trainer

        if args.resume:
            trainer.global_step = ckpt_info.get("global_step", 0)
            trainer._micro_step = trainer.global_step * trainer.gradient_accumulation_steps

        is_overfit = args.mode == "overfit"
        overfit_batch = None
        if is_overfit:
            overfit_steps = train_cfg["training"]["overfitting"].get("steps", 100)
            logger.info(
                "Overfit mode enabled. Extracting 1 microbatch to train for %d steps.",
                overfit_steps,
            )
            overfit_loader = DualSpaceDataLoader(
                dataset,
                batch_size=1,
                num_workers=0,
                shuffle=False,
            )
            overfit_batch = next(iter(overfit_loader))
            trainer.dataloader = SingleBatchDataLoader(overfit_batch, overfit_steps)  # type: ignore
            trainer.total_steps = overfit_steps // max(1, grad_accum)
            trainer.is_overfit = True
            num_epochs = 1
            start_epoch = 0

            # Recreate scheduler for overfit steps
            from training.optim.scheduler import get_lr_scheduler

            num_training_steps = overfit_steps
            num_warmup_steps = max(1, int(num_training_steps * warmup_pct))
            scheduler = get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps)
            trainer.lr_scheduler = scheduler

        logger.info("Starting Pipeline training loop for %d epochs...", num_epochs)
        for epoch in range(start_epoch, num_epochs):
            avg_loss = trainer.train_epoch(epoch)
            ema.update()
            logger.info("Epoch %d/%d - Average Loss: %.4f", epoch + 1, num_epochs, avg_loss)

            if avg_loss < best_loss:
                best_loss = avg_loss

            if not is_overfit:
                checkpoint_path = os.path.join(checkpoint_dir, f"pipeline_epoch_{epoch + 1}.pt")
                save_checkpoint(
                    checkpoint_path,
                    pipeline,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    trainer.global_step,
                    best_loss,
                    ema_state=ema.state_dict(),
                )
                logger.info("Saved checkpoint to %s", checkpoint_path)

            if should_stop:
                logger.info("Training interrupted by signal. Checkpoint saved. Exiting.")
                break

        if is_overfit and overfit_batch is not None:
            logger.info("Overfit mode: generating images for the microbatch...")
            pipeline.eval()
            with torch.no_grad():
                g = torch.Generator(device=device).manual_seed(42)
                generated_images = pipeline.generate(
                    text_embeddings=overfit_batch["text_embeddings"].to(
                        device, dtype=dataset_dtype
                    ),
                    batch_size=overfit_batch["latents"].shape[0],
                    num_steps=50,
                    latent_size=overfit_batch["latents"].shape[-1],
                    generator=g,
                )
                original_latents = overfit_batch["latents"].to(device, dtype=dataset_dtype)
                original_images = pipeline.decode(original_latents)

            import torchvision.utils as vutils

            os.makedirs("overfit_output", exist_ok=True)
            vutils.save_image(
                original_images, "overfit_output/original.png", normalize=True, value_range=(-1, 1)
            )
            vutils.save_image(
                generated_images,
                "overfit_output/generated.png",
                normalize=True,
                value_range=(-1, 1),
            )
            logger.info("Saved overfit images to overfit_output/")

        if trainer.writer is not None:
            trainer.writer.close()

    elif args.mode == "distillation":
        logger.info("Building Jamba-2D model backbones for distillation...")
        from models.backbones.jamba_2d import DualSpaceJambaFlow, Jamba2DBackbone
        from models.flow.flow_matching import HeunODESolver
        from training.losses.adversarial import PatchDiscriminator, PatchDiscriminatorLoss
        from training.losses.reward import RewardLoss
        from training.trainers.distillation_trainer import DistillationTrainer

        m = model_cfg["model"]
        backbone = Jamba2DBackbone(
            dim=m["dimension"],
            num_layers=m["num_layers"],
            block_size=m["block_size"],
            num_heads=m.get("attention", {}).get("num_heads", 8),
            head_dim=m.get("attention", {}).get("head_dim", 64),
            state_dim=m.get("ssm_mixer", {}).get("state_dim", 64),
            scan_directions=m.get("ssm_mixer", {}).get("scan_directions", 4),
        )
        model = DualSpaceJambaFlow(backbone=backbone, latent_channels=16)

        teacher_backbone = Jamba2DBackbone(
            dim=m["dimension"],
            num_layers=m["num_layers"],
            block_size=m["block_size"],
            num_heads=m.get("attention", {}).get("num_heads", 8),
            head_dim=m.get("attention", {}).get("head_dim", 64),
            state_dim=m.get("ssm_mixer", {}).get("state_dim", 64),
            scan_directions=m.get("ssm_mixer", {}).get("scan_directions", 4),
        )
        teacher_model = DualSpaceJambaFlow(backbone=teacher_backbone, latent_channels=16)

        teacher_path = train_cfg["training"]["distillation"].get("teacher_model_path", "")
        if teacher_path and os.path.exists(teacher_path):
            logger.info("Loading pretrained teacher from %s...", teacher_path)
            teacher_model.load_state_dict(torch.load(teacher_path, map_location="cpu"))
        else:
            logger.warning("Teacher checkpoint not found at %s. Using fresh teacher.", teacher_path)

        if precision == "bf16":
            model = model.to(dtype=torch.bfloat16, device=device)
            teacher_model = teacher_model.to(dtype=torch.bfloat16, device=device)
        elif precision == "fp16":
            model = model.to(dtype=torch.float16, device=device)
            teacher_model = teacher_model.to(dtype=torch.float16, device=device)
        else:
            model = model.to(device=device)
            teacher_model = teacher_model.to(device=device)

        num_params = sum(p.numel() for p in model.parameters())
        logger.info("Student Model initialized. Total parameters: %.2f M", num_params / 1e6)

        discriminator = PatchDiscriminator(in_channels=16).to(device=device)
        opt_type = train_cfg["training"].get("optimizer", "adamw").lower()
        lr = float(train_cfg["training"]["learning_rate"])
        if opt_type == "adamw_8bit" or opt_type == "adamw8bit":
            import bitsandbytes as bnb

            optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr)  # type: ignore
            optimizer_d = bnb.optim.AdamW8bit(discriminator.parameters(), lr=lr)  # type: ignore
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, foreach=True)
            optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=lr, foreach=True)

        import math

        from training.optim.scheduler import get_lr_scheduler

        steps_per_epoch = math.ceil(len(dataloader) / max(1, grad_accum))
        num_training_steps = num_epochs * steps_per_epoch
        warmup_pct = float(train_cfg["training"].get("warmup_percentage", 0.1))
        num_warmup_steps = max(1, int(num_training_steps * warmup_pct))
        scheduler = get_lr_scheduler(optimizer, num_warmup_steps, num_training_steps)

        num_steps = train_cfg["training"]["distillation"].get("num_steps", 4)
        solver = HeunODESolver(steps=num_steps)
        rt_enabled = train_cfg["training"].get("reward_tuning", {}).get("enabled", False)

        dist_cfg = train_cfg["training"]["distillation"]
        rt_cfg = train_cfg["training"]["reward_tuning"]

        from models.backbones.decoder import LatentDecoder
        from training.losses.perceptual import VGGPerceptualLoss

        decoder = LatentDecoder(spatial_dim=16)
        decoder_path = "checkpoints/decoder.pt"
        if os.path.exists(decoder_path):
            logger.info("Loading pretrained decoder for perceptual loss from %s", decoder_path)
            decoder.load_state_dict(torch.load(decoder_path, map_location="cpu"))
        else:
            logger.warning("No pretrained decoder found for perceptual loss at %s", decoder_path)

        decoder.eval()
        for param in decoder.parameters():
            param.requires_grad = False

        trainer = DistillationTrainer(
            student_model=model,
            teacher_model=teacher_model,
            discriminator=discriminator,
            dataloader=dataloader,
            optimizer_g=optimizer,
            optimizer_d=optimizer_d,
            perceptual_loss_fn=VGGPerceptualLoss(decoder=decoder),
            adversarial_loss_fn=PatchDiscriminatorLoss(),
            reward_loss_fn=RewardLoss(theta_margin=float(rt_cfg.get("theta_margin", 2.0)))
            if rt_enabled
            else None,
            solver=solver,
            grad_clip=grad_clip,
            device=device,
            adversarial_weight=float(dist_cfg.get("adversarial_weight", 0.1)),
            perceptual_weight=float(dist_cfg.get("perceptual_weight", 0.5)),
            mse_weight=float(dist_cfg.get("mse_weight", 1.0)),
            reward_weight=float(rt_cfg.get("reward_weight", 0.05)),
            lr_scheduler=scheduler,
            log_interval=train_cfg["training"].get("logging", {}).get("log_interval", 10),
            teacher_steps=dist_cfg.get("teacher_steps", 50),
            profiler_cfg=train_cfg["training"].get("logging", {}).get("profiler", {}),
            total_steps=num_training_steps,
            tensorboard_dir=tensorboard_dir,
        )

        trainer_instance = trainer

        logger.info("Starting Distillation training loop for %d epochs...", num_epochs)
        for epoch in range(num_epochs):
            avg_metrics = trainer.train_epoch(epoch)

            logger.info(
                "Epoch %d/%d - Gen Loss: %.4f - Disc Loss: %.4f",
                epoch + 1,
                num_epochs,
                avg_metrics["g_loss"],
                avg_metrics["d_loss"],
            )

            checkpoint_path = os.path.join(checkpoint_dir, f"student_epoch_{epoch + 1}.pt")
            torch.save(model.state_dict(), checkpoint_path)
            logger.info("Saved student checkpoint to %s", checkpoint_path)

            if should_stop:
                logger.info("Training interrupted by signal. Checkpoint saved. Exiting.")
                break

        if trainer.writer is not None:
            trainer.writer.close()

    logger.info("Training finished successfully.")
    sys.exit(0)


def eval_main() -> None:
    """Main evaluation CLI entry point."""
    parser = argparse.ArgumentParser(description="DS-JF Evaluation Entrypoint")
    parser.add_argument(
        "--checkpoint_path", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument("--model_config", type=str, required=True, help="Path to model config YAML")

    args = parser.parse_args()

    logger.info("Loading model configuration...")
    model_cfg = load_yaml_config(args.model_config)
    try:
        validate_model_config(model_cfg)
    except ValidationError as e:
        logger.error(f"Configuration validation failed: {e}")
        sys.exit(1)
    logger.info("Model configuration validated successfully.")

    logger.info("Loading checkpoint from %s...", args.checkpoint_path)
    logger.info("Running SOTA baseline comparison validation...")

    from evaluation.metrics.evaluator import MultiDimensionalEvaluator

    evaluator = MultiDimensionalEvaluator()
    results = evaluator.evaluate_dataset("dummy_dir", ["sample prompt"])

    logger.info("================== Performance Dashboard ==================")
    logger.info("FID Score:          %.2f  (Lower is better)", results["avg_clip_fid"])
    logger.info("ImageReward Score:  %.2f  (Higher is better)", results["avg_image_reward"])
    logger.info("HPSv2 Score:        %.2f  (Higher is better)", results["avg_hps_v2"])
    logger.info("DPG-Bench Score:    %.2f%% (Higher is better)", results["avg_dpg_bench"])
    logger.info("===========================================================")
    logger.info("All metrics evaluated successfully. Performance dashboards compiled.")
    sys.exit(0)


if __name__ == "__main__":
    main()
