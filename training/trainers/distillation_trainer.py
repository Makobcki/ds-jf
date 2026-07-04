"""Trainer class for adversarial distillation and reward tuning of few-step flow models."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.profiler
from torch.utils.data import DataLoader

from models.flow.flow_matching import HeunODESolver
from training.logger import console, setup_logger
from training.losses.adversarial import PatchDiscriminatorLoss
from training.losses.reward import RewardLoss

logger = setup_logger("DistillationTrainer")


class DistillationTrainer:
    """Trainer handling few-step adversarial distillation and preference reward fine-tuning.

    Supports pipeline mode (using DSJFPipeline) and legacy mode.
    Includes gradient accumulation and periodic logging.
    """

    def __init__(
        self,
        student_model: nn.Module | None = None,
        teacher_model: nn.Module | None = None,
        discriminator: nn.Module | None = None,
        dataloader: DataLoader | None = None,
        optimizer_g: torch.optim.Optimizer | None = None,
        optimizer_d: torch.optim.Optimizer | None = None,
        perceptual_loss_fn: nn.Module | None = None,
        adversarial_loss_fn: PatchDiscriminatorLoss | None = None,
        reward_loss_fn: RewardLoss | None = None,
        consistency_loss_fn: Any | None = None,
        solver: Any | None = None,
        grad_clip: float | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        adversarial_weight: float = 0.1,
        perceptual_weight: float = 0.5,
        mse_weight: float = 1.0,
        reward_weight: float = 0.05,
        lr_scheduler: Any | None = None,
        student_pipeline: Any | None = None,
        teacher_pipeline: Any | None = None,
        gradient_accumulation_steps: int = 1,
        log_interval: int = 10,
        teacher_steps: int = 50,
        profiler_cfg: dict | None = None,
        total_steps: int | None = None,
        tensorboard_dir: str | None = None,
    ) -> None:
        """Initializes the DistillationTrainer."""
        self.student_pipeline = student_pipeline
        self.teacher_pipeline = teacher_pipeline

        self.student = student_pipeline if student_pipeline is not None else student_model
        self.teacher = teacher_pipeline if teacher_pipeline is not None else teacher_model

        if self.student is None or self.teacher is None:
            raise ValueError("Both student and teacher models/pipelines must be provided.")

        self.discriminator = discriminator
        # Discriminator is optional if using Consistency Distillation
        pass

        self.dataloader = dataloader
        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d

        if self.dataloader is None or self.optimizer_g is None:
            raise ValueError("DataLoader and Optimizer_g are required.")

        self.perceptual_loss = perceptual_loss_fn
        self.adv_loss = adversarial_loss_fn
        self.reward_loss = reward_loss_fn
        self.consistency_loss_fn = consistency_loss_fn
        self.consistency_weight = 1.0
        self.grad_clip = grad_clip
        self.device = device
        self.adversarial_weight = adversarial_weight
        self.perceptual_weight = perceptual_weight
        self.mse_weight = mse_weight
        self.reward_weight = reward_weight
        self.lr_scheduler = lr_scheduler

        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.log_interval = log_interval
        self.teacher_steps = teacher_steps
        self.global_step = 0
        self.total_steps = total_steps
        self.should_stop = False
        self._ema_step_time = None
        self.profiler_cfg = profiler_cfg or {}
        self.profiler = None
        self.writer = None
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

        if solver is None:
            self.solver = HeunODESolver(steps=4)
        else:
            self.solver = solver

        import os

        import torch.distributed as dist

        if dist.is_initialized():
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank)
                self.student = self.student.to(f"cuda:{local_rank}")
                if self.discriminator is not None:
                    self.discriminator = self.discriminator.to(f"cuda:{local_rank}")
                if self.teacher is not None:
                    self.teacher = self.teacher.to(f"cuda:{local_rank}")
                if self.perceptual_loss is not None:
                    self.perceptual_loss = self.perceptual_loss.to(f"cuda:{local_rank}")
            try:
                from training.utils.topology import get_dp_group

                dp_group = get_dp_group()
            except ImportError:
                dp_group = None

            if self.student.__class__.__name__ != "FullyShardedDataParallel":
                self.student = FSDP(self.student, process_group=dp_group)
                if optimizer_g is not None:
                    old_opt_g_state = optimizer_g.state_dict()
                    optimizer_g = optimizer_g.__class__(
                        self.student.parameters(), **optimizer_g.defaults
                    )
                    if len(old_opt_g_state.get("state", {})) > 0:
                        try:
                            fsdp_opt_state = FSDP.optim_state_dict_to_load(
                                model=self.student,
                                optim=optimizer_g,
                                optim_state_dict=old_opt_g_state,
                            )
                            optimizer_g.load_state_dict(fsdp_opt_state)
                        except Exception:
                            pass
                    if lr_scheduler is not None:
                        lr_scheduler.optimizer = optimizer_g
            if (
                self.discriminator is not None
                and self.discriminator.__class__.__name__ != "FullyShardedDataParallel"
            ):
                self.discriminator = FSDP(self.discriminator, process_group=dp_group)
                if optimizer_d is not None:
                    old_opt_d_state = optimizer_d.state_dict()
                    optimizer_d = optimizer_d.__class__(
                        self.discriminator.parameters(), **optimizer_d.defaults
                    )
                    if len(old_opt_d_state.get("state", {})) > 0:
                        try:
                            fsdp_opt_state = FSDP.optim_state_dict_to_load(
                                model=self.discriminator,
                                optim=optimizer_d,
                                optim_state_dict=old_opt_d_state,
                            )
                            optimizer_d.load_state_dict(fsdp_opt_state)
                        except Exception:
                            pass
            # Reassign optimizers
            self.optimizer_g = optimizer_g
            self.optimizer_d = optimizer_d
        else:
            self.student.to(device)
            self.teacher.to(device)
            if self.discriminator is not None:
                self.discriminator.to(device)
            if self.perceptual_loss is not None:
                self.perceptual_loss.to(device)

    def _is_pipeline_mode(self) -> bool:
        return self.student_pipeline is not None

    def _get_student_backbone(self) -> nn.Module:
        if self._is_pipeline_mode():
            assert self.student_pipeline is not None
            return self.student_pipeline.backbone
        assert self.student is not None
        return self.student

    def _get_teacher_backbone(self) -> nn.Module:
        if self.teacher_pipeline is not None:
            return self.teacher_pipeline.backbone
        assert self.teacher is not None
        return self.teacher

    def _compute_step_losses(
        self,
        batch: dict[str, Any],
        model_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Computes generator and discriminator losses for a single micro-batch.

        Returns:
            Tuple of (d_loss, g_loss, metrics_dict).
        """
        assert self.adv_loss is not None
        assert self.solver is not None
        assert self.perceptual_loss is not None
        assert self.reward_loss is not None

        if self._is_pipeline_mode():
            assert self.student_pipeline is not None
            images_or_latents = batch.get("images", batch.get("latents"))
            if images_or_latents is None:
                raise KeyError("Batch must contain 'images' or 'latents' key.")

            x = images_or_latents.to(self.device, dtype=model_dtype, non_blocking=True)
            cond = batch["text_embeddings"].to(self.device, dtype=model_dtype, non_blocking=True)

            with torch.no_grad():
                enc_out = self.student_pipeline.encode(x)
                x1 = enc_out["spatial_features"]
        else:
            x1 = batch["latents"].to(self.device, dtype=model_dtype, non_blocking=True)
            cond = batch["text_embeddings"].to(self.device, dtype=model_dtype, non_blocking=True)

        student_backbone = self._get_student_backbone()
        teacher_backbone = self._get_teacher_backbone()

        noise = torch.randn_like(x1)

        # Teacher's trajectory (50-steps simulation or cached teacher output)
        with torch.no_grad():
            teacher_solver = getattr(self, "teacher_solver", None)
            if teacher_solver is None:
                teacher_steps = getattr(self, "teacher_steps", 50)
                teacher_solver = HeunODESolver(steps=teacher_steps)
                self.teacher_solver = teacher_solver

            real_outputs = teacher_solver.solve(teacher_backbone, noise, cond)

        # Student's trajectory (differentiable solver output)
        student_outputs = self.solver.solve(student_backbone, noise, cond)

        # 1. Discriminator Loss
        if self.discriminator is not None and getattr(self, "adv_loss", None) is not None:
            d_loss = self.adv_loss.compute_d_loss(
                self.discriminator, real_outputs, student_outputs.detach()
            )
        else:
            d_loss = torch.tensor(0.0, device=self.device)

        # 2. Generator Loss
        g_adv_loss = torch.tensor(0.0, device=self.device)
        if self.discriminator is not None and getattr(self, "adv_loss", None) is not None:
            g_adv_loss = self.adv_loss.compute_g_loss(self.discriminator, student_outputs)

        p_loss = torch.tensor(0.0, device=self.device)
        if self.perceptual_loss is not None:
            p_loss = self.perceptual_loss(student_outputs, real_outputs)

        mse_loss = nn.functional.mse_loss(student_outputs, real_outputs)

        r_loss = torch.tensor(0.0, device=self.device)
        if self.reward_loss is not None:
            r_loss = self.reward_loss(student_outputs, cond)

        c_loss = torch.tensor(0.0, device=self.device)
        if hasattr(self, "consistency_loss_fn") and self.consistency_loss_fn is not None:
            block_idx = torch.randint(0, self.consistency_loss_fn.num_blocks, (1,)).item()
            c_loss = self.consistency_loss_fn(student_outputs, real_outputs.detach(), block_idx)

        total_g_loss = (
            self.mse_weight * mse_loss
            + self.adversarial_weight * g_adv_loss
            + self.perceptual_weight * p_loss
            + self.reward_weight * r_loss
            + getattr(self, "consistency_weight", 1.0) * c_loss
        )

        metrics = {
            "d_loss": d_loss.detach(),
            "g_loss": total_g_loss.detach(),
            "g_adv_loss": g_adv_loss.detach(),
            "perceptual_loss": p_loss.detach(),
            "reward_loss": r_loss.detach(),
            "consistency_loss": c_loss.detach(),
        }

        return d_loss, total_g_loss, metrics

    def train_epoch(self, epoch: int = 0) -> dict[str, float]:
        """Trains the models for one epoch.

        Args:
            epoch: Current epoch index (used for distributed sampler).

        Returns:
            Dictionary with average losses for the epoch.
        """
        assert self.dataloader is not None
        assert self.optimizer_g is not None
        assert self.student is not None

        if hasattr(self.dataloader, "sampler") and hasattr(self.dataloader.sampler, "set_epoch"):
            self.dataloader.sampler.set_epoch(epoch)  # type: ignore

        self.student.train()
        # Ensure unique permutation and noise per epoch even across resumes
        torch.manual_seed(42 + epoch)
        if self.discriminator is not None:
            self.discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0
        num_batches = 0

        accum_g_loss = 0.0
        accum_d_loss = 0.0

        model_dtype = next(self.student.parameters()).dtype

        self.optimizer_g.zero_grad(set_to_none=True)
        if self.optimizer_d is not None:
            self.optimizer_d.zero_grad(set_to_none=True)

        import time

        epoch_start_time = time.perf_counter()
        step_start_time = time.perf_counter()

        for step_idx, batch in enumerate(self.dataloader):
            if getattr(self, "should_stop", False):
                logger.info("Graceful stop requested. Breaking epoch loop.")
                break

            d_loss, g_loss, metrics = self._compute_step_losses(batch, model_dtype)

            # Scale losses for accumulation
            d_loss = d_loss / self.gradient_accumulation_steps
            g_loss = g_loss / self.gradient_accumulation_steps

            # We backward D first, then G
            if self.discriminator is not None and d_loss.requires_grad:
                d_loss.backward()
            g_loss.backward()

            accum_d_loss += metrics["d_loss"]
            accum_g_loss += metrics["g_loss"]

            if (step_idx + 1) % self.gradient_accumulation_steps == 0:
                try:
                    from training.utils.topology import get_cp_group

                    cp_group = get_cp_group()
                except ImportError:
                    cp_group = None

                if cp_group is not None:
                    import torch.distributed as dist

                    for param in self.student.parameters():
                        if param.grad is not None:
                            dist.all_reduce(param.grad, group=cp_group)
                            param.grad.div_(dist.get_world_size(cp_group))
                    for param in (
                        self.discriminator.parameters() if self.discriminator is not None else []
                    ):
                        if param.grad is not None:
                            dist.all_reduce(param.grad, group=cp_group)
                            param.grad.div_(dist.get_world_size(cp_group))

                if self.grad_clip is not None:
                    grad_norm_d = torch.nn.utils.clip_grad_norm_(
                        (self.discriminator.parameters() if self.discriminator is not None else []),
                        self.grad_clip,
                    )
                    grad_norm_g = torch.nn.utils.clip_grad_norm_(
                        self.student.parameters(), self.grad_clip
                    )
                    if self.writer is not None:
                        self.writer.add_scalar(
                            "Stats/GradNorm_D", grad_norm_d.item(), self.global_step
                        )
                        self.writer.add_scalar(
                            "Stats/GradNorm_G", grad_norm_g.item(), self.global_step
                        )

                if self.optimizer_d is not None:
                    self.optimizer_d.step()
                self.optimizer_g.step()

                if self.optimizer_d is not None:
                    self.optimizer_d.zero_grad(set_to_none=True)
                self.optimizer_g.zero_grad(set_to_none=True)

                if self.lr_scheduler is not None:
                    self.lr_scheduler.step()

                self.global_step += 1
                total_g_loss += float(accum_g_loss)
                total_d_loss += float(accum_d_loss)
                accum_g_loss = 0.0
                accum_d_loss = 0.0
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

                if (
                    self._ema_step_time is None
                    or self._micro_step < 100
                    and step_time < self._ema_step_time * 0.1
                ):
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
                mb_g_loss = metrics["g_loss"].item()
                mb_d_loss = metrics["d_loss"].item()
                lr_val = self.optimizer_g.param_groups[0]["lr"]

                console.print(
                    f"[bold cyan]{percentage:.1f}%[/] [dim]│[/] [bold]Step[/] [cyan]{self.global_step}[/] "
                    f"([blue]{self._micro_step}[/]/[blue]{total_microbatch}[/]) / [cyan]{total_steps_display}[/] [dim]│[/] "
                    f"[bold]Loss[/] [bold red]{mb_g_loss:.4f} / {mb_d_loss:.4f}[/] [dim]│[/] "
                    f"[bold]Lr[/] [bold yellow]{lr_val:.2e}[/] [dim]│[/] "
                    f"[bold]Step time[/] [bold green]{step_time:.3f}s[/] [dim]│[/] "
                    f"[bold]ETA[/] [bold magenta]{eta_str}[/]"
                )

                if self.writer is not None:
                    self.writer.add_scalar("Loss/micro_G", mb_g_loss, self._micro_step)
                    self.writer.add_scalar("Loss/micro_D", mb_d_loss, self._micro_step)
                    self.writer.add_scalar(
                        "LearningRate", self.optimizer_g.param_groups[0]["lr"], self._micro_step
                    )
                    for k, v in metrics.items():
                        if k not in ("g_loss", "d_loss"):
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

                    param_norm_g_sq = sum(
                        p.norm().pow(2) for p in self.student.parameters() if p.requires_grad
                    )
                    param_norm_g = (
                        param_norm_g_sq.sqrt().item()
                        if isinstance(param_norm_g_sq, torch.Tensor)
                        else 0.0
                    )

                    param_norm_d_sq = sum(
                        p.norm().pow(2)
                        for p in (
                            self.discriminator.parameters()
                            if self.discriminator is not None
                            else []
                        )
                        if p.requires_grad
                    )
                    param_norm_d = (
                        param_norm_d_sq.sqrt().item()
                        if isinstance(param_norm_d_sq, torch.Tensor)
                        else 0.0
                    )
                    self.writer.add_scalar("Stats/ParamNorm_G", param_norm_g, self._micro_step)
                    self.writer.add_scalar("Stats/ParamNorm_D", param_norm_d, self._micro_step)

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

                for param in self.student.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, group=cp_group)
                        param.grad.div_(dist.get_world_size(cp_group))
                for param in (
                    self.discriminator.parameters() if self.discriminator is not None else []
                ):
                    if param.grad is not None:
                        dist.all_reduce(param.grad, group=cp_group)
                        param.grad.div_(dist.get_world_size(cp_group))

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    (self.discriminator.parameters() if self.discriminator is not None else []),
                    self.grad_clip,
                )
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.grad_clip)
            if self.optimizer_d is not None:
                self.optimizer_d.step()
            self.optimizer_g.step()
            if self.optimizer_d is not None:
                self.optimizer_d.zero_grad(set_to_none=True)
            self.optimizer_g.zero_grad(set_to_none=True)
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            self.global_step += 1
            total_g_loss += float(accum_g_loss)
            total_d_loss += float(accum_d_loss)
            num_batches += 1

            if self.profiler is not None:
                self.profiler.step()

        epoch_time = time.perf_counter() - epoch_start_time
        logger.info("Epoch %d finished in %.2fs", epoch + 1, epoch_time)

        avg_metrics = {
            "g_loss": total_g_loss / max(1, num_batches * self.gradient_accumulation_steps),
            "d_loss": total_d_loss / max(1, num_batches * self.gradient_accumulation_steps),
        }
        return avg_metrics
