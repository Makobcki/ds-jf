"""Trainer class for training the Continuous Flow Matching model.

Accepts a DSJFPipeline which handles encoder, backbone, decoder, flow matching,
contrastive loss, and quantization routing as a single unified module.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.profiler
from torch.utils.data import DataLoader

from training.logger import console, setup_logger

logger = setup_logger("BaseFlowTrainer")


class BaseFlowTrainer:
    """Trainer for continuous-time Flow Matching models.

    Operates in pipeline mode using a DSJFPipeline instance to obtain
    the full training loss (flow + quantization + semantic alignment).
    """

    def __init__(
        self,
        dataloader: DataLoader | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        grad_clip: float | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr_scheduler: Any | None = None,
        pipeline: Any | None = None,
        gradient_accumulation_steps: int = 1,
        log_interval: int = 10,
        profiler_cfg: dict | None = None,
        total_steps: int | None = None,
        tensorboard_dir: str | None = None,
        ema: Any | None = None,
        ema_update_every: int = 1,
    ) -> None:
        """Initializes the BaseFlowTrainer.

        Args:
            dataloader: DataLoader with cached latents.
            optimizer: Optimizer.

            grad_clip: Value to clip gradients to.
            device: Training device.
            lr_scheduler: Learning rate scheduler.
            pipeline: DSJFPipeline instance for end-to-end training.
            gradient_accumulation_steps: Number of micro-batches to accumulate
                before an optimizer step.
            log_interval: Log training metrics every N steps.
            profiler_cfg: Configuration dictionary for torch.profiler.
            total_steps: Total number of training steps for ETA calculation.
            tensorboard_dir: Directory to save TensorBoard logs.
            ema: EMAModel instance for exponential moving average updates.
            ema_update_every: Number of optimizer steps between EMA updates. 0 means once per epoch.
        """
        self.pipeline = pipeline
        self.grad_clip = grad_clip
        self.device = device
        self.lr_scheduler = lr_scheduler
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.log_interval = log_interval
        self.global_step = 0
        self.total_steps = total_steps
        self.should_stop = False
        self.is_overfit = False
        self._ema_step_time = None
        self._ema_loss: float | None = None
        self._ema_flow_loss: float | None = None
        self.profiler_cfg = profiler_cfg or {}
        self.profiler = None
        self.writer = None
        self.ema = ema
        self.ema_update_every = ema_update_every
        self.log_every_n_seconds = 2.0
        import time

        self._last_log_time = time.perf_counter()
        self._micro_step = 0

        if tensorboard_dir is not None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=tensorboard_dir)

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
        if pipeline is None:
            raise ValueError("`pipeline` must be provided.")
        self.model = pipeline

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
                    old_opt_state = optimizer.state_dict()
                    optimizer = optimizer.__class__(self.model.parameters(), **optimizer.defaults)
                    if len(old_opt_state.get("state", {})) > 0:
                        try:
                            fsdp_opt_state = FSDP.optim_state_dict_to_load(
                                model=self.model, optim=optimizer, optim_state_dict=old_opt_state
                            )
                            optimizer.load_state_dict(fsdp_opt_state)
                        except Exception as e:
                            import logging

                            logging.getLogger("BaseFlowTrainer").warning(
                                f"Failed to load FSDP optimizer state: {e}"
                            )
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

        self.scaler = torch.amp.GradScaler("cuda", enabled=False)  # type: ignore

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
        assert self.pipeline is not None
        images_or_latents = batch.get("images", batch.get("latents"))
        if images_or_latents is None:
            raise KeyError("Batch must contain 'images' or 'latents' key.")

        x = images_or_latents.to(self.device, dtype=model_dtype, non_blocking=True)
        cond = batch["text_embeddings"].to(self.device, dtype=model_dtype, non_blocking=True)
        seed = 42 if getattr(self, "is_overfit", False) else None
        return self.pipeline.compute_loss(x, cond, seed=seed)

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
        # Ensure unique permutation and noise per epoch even across resumes
        # Offset by _micro_step to guarantee distinct PRNG state after loading checkpoint
        torch.manual_seed(42 + epoch * 1000000 + getattr(self, "_micro_step", 0))
        total_loss = 0.0
        num_batches = 0
        accum_loss = 0.0

        model_dtype = next(iter(self.model.parameters())).dtype

        self.optimizer.zero_grad(set_to_none=True)

        import time

        epoch_start_time = time.perf_counter()
        step_start_time = time.perf_counter()

        for step_idx, batch in enumerate(self.dataloader):
            if getattr(self, "should_stop", False):
                logger.info("Graceful stop requested. Breaking epoch loop.")
                break

            if hasattr(self.optimizer, "set_micro_step"):
                import typing

                typing.cast(typing.Any, self.optimizer).set_micro_step(step_idx)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):  # type: ignore
                losses = self._compute_step_loss(batch, model_dtype)

            loss = losses["total_loss"].float() / self.gradient_accumulation_steps
            self.scaler.scale(loss).backward()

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
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip, foreach=True
                    )
                    if self.writer is not None:
                        self.writer.add_scalar("Stats/GradNorm", grad_norm.item(), self.global_step)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

                if (
                    self.ema is not None
                    and self.ema_update_every > 0
                    and self.global_step % self.ema_update_every == 0
                ):
                    self.ema.update()

                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                self.global_step += 1
                total_loss += float(accum_loss)
                accum_loss = 0.0
                num_batches += 1

                if self.profiler is not None:
                    self.profiler.step()

            self._micro_step += 1
            if not hasattr(self, "_steps_since_log"):
                self._steps_since_log = 0
            self._steps_since_log += 1

            current_time = time.perf_counter()
            if current_time - self._last_log_time >= self.log_every_n_seconds:
                step_time = (current_time - step_start_time) / max(1, self._steps_since_log)
                self._last_log_time = current_time
                step_start_time = current_time
                self._steps_since_log = 0

                if self._ema_step_time is None:
                    self._ema_step_time = step_time
                elif self._micro_step < 100 and step_time < self._ema_step_time * 0.1:
                    # Wash out compilation time or startup overhead
                    self._ema_step_time = step_time
                else:
                    self._ema_step_time = 0.9 * self._ema_step_time + 0.1 * step_time

                eta_str = ""
                percentage = 0.0
                total_microbatch = "?"
                total_steps_display = "?"

                if self.total_steps is not None:
                    total_steps_display = str(self.total_steps)
                    total_microbatch_val = self.total_steps * self.gradient_accumulation_steps
                    total_microbatch = str(total_microbatch_val)
                    remaining_micro_steps = max(0, total_microbatch_val - self._micro_step)
                    eta_seconds = remaining_micro_steps * self._ema_step_time
                    import datetime

                    eta_str = str(datetime.timedelta(seconds=int(eta_seconds)))
                    percentage = (
                        min(100.0, (self._micro_step / total_microbatch_val) * 100)
                        if total_microbatch_val > 0
                        else 0.0
                    )

                # Micro-batch loss for real-time logging
                mb_loss = losses["total_loss"].item()
                mb_flow_loss = losses.get("flow_loss", losses["total_loss"]).item()

                if self._ema_loss is None or self._ema_flow_loss is None:
                    self._ema_loss = mb_loss
                    self._ema_flow_loss = mb_flow_loss
                else:
                    self._ema_loss = 0.9 * self._ema_loss + 0.1 * mb_loss
                    self._ema_flow_loss = 0.9 * self._ema_flow_loss + 0.1 * mb_flow_loss

                lr_val = self.optimizer.param_groups[0]["lr"]

                console.print(
                    f"[bold cyan]{percentage:.1f}%[/] [dim]│[/] [bold]Step[/] [cyan]{self.global_step}[/] "
                    f"([blue]{self._micro_step}[/]/[blue]{total_microbatch}[/]) / [cyan]{total_steps_display}[/] [dim]│[/] "
                    f"[bold]Loss[/] [bold red]{self._ema_loss:.4f}[/] [dim]│[/] "
                    f"[bold]Flow[/] [bold cyan]{self._ema_flow_loss:.4f}[/] [dim]│[/] "
                    f"[bold]Lr[/] [bold yellow]{lr_val:.2e}[/] [dim]│[/] "
                    f"[bold]Step time[/] [bold green]{step_time:.3f}s[/] [dim]│[/] "
                    f"[bold]ETA[/] [bold magenta]{eta_str}[/]"
                )

                if self.writer is not None:
                    self.writer.add_scalar("Loss/micro_batch", mb_loss, self._micro_step)
                    self.writer.add_scalar(
                        "LearningRate", self.optimizer.param_groups[0]["lr"], self._micro_step
                    )
                    for k, v in losses.items():
                        if k != "total_loss":
                            self.writer.add_scalar(f"Loss/micro_{k}", v.item(), self._micro_step)

                    if torch.cuda.is_available():
                        self.writer.add_scalar(
                            "Memory/Allocated_GB",
                            torch.cuda.memory_allocated() / (1024**3),
                            self._micro_step,
                        )
                        self.writer.add_scalar(
                            "Memory/Reserved_GB",
                            torch.cuda.memory_reserved() / (1024**3),
                            self._micro_step,
                        )

                    # Calculate parameter norm
                    param_norm_sq = sum(
                        p.norm().pow(2) for p in self.model.parameters() if p.requires_grad
                    )
                    param_norm = (
                        param_norm_sq.sqrt().item()
                        if isinstance(param_norm_sq, torch.Tensor)
                        else 0.0
                    )
                    self.writer.add_scalar("Stats/ParamNorm", param_norm, self._micro_step)

        # Handle remaining accumulated gradients
        remaining = (
            (step_idx + 1) % self.gradient_accumulation_steps if "step_idx" in locals() else 0
        )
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
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)

            if (
                self.ema is not None
                and self.ema_update_every > 0
                and self.global_step % self.ema_update_every == 0
            ):
                self.ema.update()

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            self.global_step += 1
            total_loss += float(accum_loss)
            num_batches += 1

            if self.profiler is not None:
                self.profiler.step()

        epoch_time = time.perf_counter() - epoch_start_time
        logger.info("Epoch %d finished in %.2fs", epoch + 1, epoch_time)

        if self.ema is not None and self.ema_update_every == 0:
            self.ema.update()

        return total_loss / max(1, num_batches * self.gradient_accumulation_steps)
