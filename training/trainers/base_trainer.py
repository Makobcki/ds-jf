"""Trainer class for training the Base Continuous Flow Matching model.

Supports two modes:
1. **Pipeline mode** (preferred): Accepts a DSJFPipeline which handles encoder,
   backbone, decoder, flow matching, contrastive loss, and quantization routing
   as a single unified module.
2. **Legacy mode**: Accepts a bare nn.Module + ContinuousFlowMatching for
   backward compatibility with existing scripts and tests.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.profiler
from torch.utils.data import DataLoader

from training.logger import setup_logger

logger = setup_logger("BaseFlowTrainer")


class BaseFlowTrainer:
    """Trainer for continuous-time Flow Matching models.

    Operates in pipeline mode when initialized with a DSJFPipeline instance
    (via ``pipeline`` kwarg), using its ``compute_loss()`` method to obtain
    the full training loss (flow + quantization + semantic alignment).

    Falls back to legacy mode when initialized with a bare model + CFM,
    computing only the raw flow matching MSE loss.
    """

    def __init__(
        self,
        model: nn.Module | None = None,
        dataloader: DataLoader | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        cfm: Any | None = None,
        grad_clip: float | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr_scheduler: Any | None = None,
        pipeline: Any | None = None,
        gradient_accumulation_steps: int = 1,
        log_interval: int = 10,
        profiler_cfg: dict | None = None,
        total_steps: int | None = None,
    ) -> None:
        """Initializes the BaseFlowTrainer.

        Args:
            model: The velocity prediction model (legacy mode).
                Ignored when ``pipeline`` is provided.
            dataloader: DataLoader with cached latents.
            optimizer: Optimizer.
            cfm: CFM helper (legacy mode). Ignored when ``pipeline`` is provided.
            grad_clip: Value to clip gradients to.
            device: Training device.
            lr_scheduler: Learning rate scheduler.
            pipeline: DSJFPipeline instance for end-to-end training.
                When provided, ``model`` and ``cfm`` are ignored.
            gradient_accumulation_steps: Number of micro-batches to accumulate
                before an optimizer step.
            log_interval: Log training metrics every N steps.
            profiler_cfg: Configuration dictionary for torch.profiler.
            total_steps: Total number of training steps for ETA calculation.
        """
        self.pipeline = pipeline
        self.cfm = cfm
        self.grad_clip = grad_clip
        self.device = device
        self.lr_scheduler = lr_scheduler
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.log_interval = log_interval
        self.global_step = 0
        self.total_steps = total_steps
        self._ema_step_time = None
        self._ema_loss: float | None = None
        self.profiler_cfg = profiler_cfg or {}
        self.profiler = None

        if self.profiler_cfg.get("enabled", False):

            def trace_handler(prof: Any) -> None:
                logger.info(
                    "\n" + prof.key_averages().table(sort_by="cuda_time_total", row_limit=10)
                )
                if torch.cuda.is_available():
                    logger.info(
                        f"Max CUDA Memory Allocated: {torch.cuda.max_memory_allocated() / (1024**3):.2f} GB | "
                        f"Reserved: {torch.cuda.max_memory_reserved() / (1024**3):.2f} GB"
                    )
                    torch.cuda.reset_peak_memory_stats()

            self.profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    wait=self.profiler_cfg.get("wait", 1),
                    warmup=self.profiler_cfg.get("warmup", 1),
                    active=self.profiler_cfg.get("active", 2),
                    repeat=self.profiler_cfg.get("repeat", 1),
                ),
                on_trace_ready=trace_handler,
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
            self.profiler.start()

        # Resolve the trainable module
        if pipeline is not None:
            self.model = pipeline
        elif model is not None:
            self.model = model
        else:
            raise ValueError("Either `pipeline` or `model` must be provided.")

        import os

        import torch.distributed as dist

        if dist.is_initialized():
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            try:
                from training.utils.topology import get_dp_group

                dp_group = get_dp_group()
            except ImportError:
                dp_group = None

            if self.model.__class__.__name__ != "FullyShardedDataParallel":
                local_rank = int(os.environ.get("LOCAL_RANK", 0))
                if torch.cuda.is_available():
                    torch.cuda.set_device(local_rank)
                    self.model = self.model.to(f"cuda:{local_rank}")
                self.model = FSDP(self.model, process_group=dp_group)
                if optimizer is not None:
                    optimizer = optimizer.__class__(self.model.parameters(), **optimizer.defaults)
                    if lr_scheduler is not None:
                        lr_scheduler.optimizer = optimizer

        if dataloader is None:
            raise ValueError("`dataloader` is required.")
        self.dataloader = dataloader

        if optimizer is None:
            raise ValueError("`optimizer` is required.")
        self.optimizer = optimizer

        # FSDP manages device placement internally. If not FSDP, move to target device.
        if not dist.is_initialized():
            self.model.to(self.device)

    def _is_pipeline_mode(self) -> bool:
        """Returns True if operating in pipeline mode."""
        return self.pipeline is not None

    def _compute_step_loss(
        self,
        batch: dict[str, Any],
        model_dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Computes loss for a single micro-batch.

        Args:
            batch: Data batch from the dataloader.
            model_dtype: Dtype for casting input tensors.

        Returns:
            Dictionary containing 'total_loss' and per-component losses.
        """
        if self._is_pipeline_mode():
            assert self.pipeline is not None
            images_or_latents = batch.get("images", batch.get("latents"))
            if images_or_latents is None:
                raise KeyError("Batch must contain 'images' or 'latents' key.")

            x = images_or_latents.to(self.device, dtype=model_dtype, non_blocking=True)
            cond = batch["text_embeddings"].to(self.device, dtype=model_dtype, non_blocking=True)
            return self.pipeline.compute_loss(x, cond)
        else:
            # Legacy mode: bare model + CFM
            assert self.cfm is not None
            x1 = batch["latents"].to(self.device, dtype=model_dtype, non_blocking=True)
            cond = batch["text_embeddings"].to(self.device, dtype=model_dtype, non_blocking=True)
            x0 = torch.randn_like(x1)

            loss = self.cfm.compute_loss(self.model, x1, x0, cond)

            # Collect Load Balancing Loss from routers
            router_loss = torch.tensor(0.0, device=x1.device, dtype=x1.dtype)
            if hasattr(self.model, "backbone") and hasattr(self.model.backbone, "blocks"):
                for block in self.model.backbone.blocks:  # type: ignore
                    if hasattr(block, "router"):
                        router_loss += getattr(block.router, "load_balancing_loss", 0.0)

            # Weight for router loss could be configurable, e.g. 0.01
            router_weight = 0.01
            total_loss = loss + router_weight * router_loss

            return {
                "total_loss": total_loss,
                "flow_loss": loss,
                "router_loss": router_loss,
            }

    def train_epoch(self, epoch: int = 0) -> float:
        """Trains the model for one epoch.

        Supports gradient accumulation: the optimizer step is performed
        every ``gradient_accumulation_steps`` micro-batches.

        Args:
            epoch: Current epoch index (used for distributed sampler).

        Returns:
            The average total training loss for the epoch.
        """
        if hasattr(self.dataloader, "sampler") and hasattr(self.dataloader.sampler, "set_epoch"):
            self.dataloader.sampler.set_epoch(epoch)  # type: ignore

        self.model.train()
        total_loss = 0.0
        num_batches = 0
        accum_loss = 0.0

        model_dtype = next(self.model.parameters()).dtype

        self.optimizer.zero_grad(set_to_none=True)

        import time

        epoch_start_time = time.perf_counter()
        step_start_time = time.perf_counter()

        for step_idx, batch in enumerate(self.dataloader):
            losses = self._compute_step_loss(batch, model_dtype)
            loss = losses["total_loss"] / self.gradient_accumulation_steps
            loss.backward()

            accum_loss += losses["total_loss"].detach()

            if (step_idx + 1) % self.gradient_accumulation_steps == 0:
                try:
                    from training.utils.topology import get_cp_group
                    cp_group = get_cp_group()
                except ImportError:
                    cp_group = None

                if cp_group is not None:
                    import torch.distributed as dist
                    for param in self.model.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, group=cp_group)
                            param.grad.div_(dist.get_world_size(cp_group))

                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                self.global_step += 1

                if self.global_step % self.log_interval == 0:
                    step_time = time.perf_counter() - step_start_time

                    if self._ema_step_time is None:
                        self._ema_step_time = step_time
                    else:
                        self._ema_step_time = 0.9 * self._ema_step_time + 0.1 * step_time

                    eta_str = ""
                    total_steps_str = ""
                    if self.total_steps is not None:
                        total_steps_str = f"/{self.total_steps}"
                        remaining = max(0, self.total_steps - self.global_step)
                        eta_seconds = remaining * self._ema_step_time
                        import datetime

                        eta_str = f" | eta={datetime.timedelta(seconds=int(eta_seconds))}"

                    avg = float(accum_loss) / self.gradient_accumulation_steps

                    # EMA smoothing for stable loss display
                    if self._ema_loss is None:
                        self._ema_loss = avg
                    else:
                        self._ema_loss = 0.9 * self._ema_loss + 0.1 * avg

                    logger.info(
                        "Step %d%s | loss=%.4f | lr=%.2e | step_time=%.3fs%s",
                        self.global_step,
                        total_steps_str,
                        self._ema_loss,
                        self.optimizer.param_groups[0]["lr"],
                        step_time,
                        eta_str,
                    )

                total_loss += float(accum_loss)
                accum_loss = 0.0
                num_batches += 1

                if self.profiler is not None:
                    self.profiler.step()

                step_start_time = time.perf_counter()

        # Handle remaining accumulated gradients
        remaining = len(self.dataloader) % self.gradient_accumulation_steps
        if remaining != 0:
            try:
                from training.utils.topology import get_cp_group
                cp_group = get_cp_group()
            except ImportError:
                cp_group = None

            if cp_group is not None:
                import torch.distributed as dist
                for param in self.model.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, group=cp_group)
                        param.grad.div_(dist.get_world_size(cp_group))

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            self.global_step += 1
            total_loss += float(accum_loss)
            num_batches += 1

            if self.profiler is not None:
                self.profiler.step()

        epoch_time = time.perf_counter() - epoch_start_time
        logger.info("Epoch %d finished in %.2fs", epoch + 1, epoch_time)

        return total_loss / max(1, num_batches * self.gradient_accumulation_steps)
