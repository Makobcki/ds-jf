"""Checkpointing utilities for model training."""

import re
from typing import Any

import torch


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    global_step: int,
    best_loss: float,
    ema_state: dict | None = None,
) -> None:
    """Saves a full training checkpoint.

    Args:
        path: File path for the checkpoint.
        model: The model or pipeline.
        optimizer: Optimizer.
        scheduler: LR scheduler (may be None).
        epoch: Current epoch number.
        global_step: Global training step.
        best_loss: Best loss observed so far.
        ema_state: Optional EMA state dict.
    """
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_loss": best_loss,
    }
    if scheduler is not None and hasattr(scheduler, "state_dict"):
        state["scheduler_state_dict"] = scheduler.state_dict()
    if ema_state is not None:
        state["ema_state"] = ema_state
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any = None,
    steps_per_epoch: int | None = None,
) -> dict:
    """Loads a training checkpoint.

    Args:
        path: Path to the checkpoint file.
        model: The model or pipeline to load weights into.
        optimizer: Optimizer to restore state into.
        scheduler: Optional LR scheduler to restore.
        steps_per_epoch: Number of steps per epoch to fast-forward raw checkpoints.

    Returns:
        Dictionary with 'epoch', 'global_step', 'best_loss', and optionally 'ema_state'.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
        compiled_keys = set(model.state_dict().keys())
        new_state_dict = {}
        for k, v in state_dict.items():
            if k not in compiled_keys:
                k_compiled = re.sub(r"\.blocks\.([0-9]+)\.", r".blocks.\g<1>._orig_mod.", k)
                k_compiled = k_compiled.replace(".global_attn.", ".global_attn._orig_mod.")
                if k_compiled in compiled_keys:
                    k = k_compiled
                k_uncompiled = k.replace("_orig_mod.", "")
                if k_uncompiled in compiled_keys:
                    k = k_uncompiled
            new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        return {
            "epoch": ckpt.get("epoch", 0),
            "global_step": ckpt.get("global_step", 0),
            "best_loss": ckpt.get("best_loss", float("inf")),
            "ema_state": ckpt.get("ema_state"),
        }
    else:
        # Raw checkpoint containing only model weights
        model.load_state_dict(ckpt)
        match = re.search(r"epoch_(\d+)", path)
        epoch = int(match.group(1)) if match else 0
        global_step = epoch * steps_per_epoch if steps_per_epoch is not None else 0

        if scheduler is not None and global_step > 0:
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                scheduler.last_epoch = global_step - 1
                scheduler.step()

        return {
            "epoch": epoch,
            "global_step": global_step,
            "best_loss": float("inf"),
            "ema_state": None,
        }
