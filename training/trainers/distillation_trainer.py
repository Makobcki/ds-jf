"""Trainer class for adversarial distillation and reward tuning of few-step flow models."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.losses.adversarial import PatchDiscriminatorLoss
from training.losses.reward import RewardLoss


class DistillationTrainer:
    """Trainer handling few-step adversarial distillation and preference reward fine-tuning."""

    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        discriminator: nn.Module,
        dataloader: DataLoader,
        optimizer_g: torch.optim.Optimizer,
        optimizer_d: torch.optim.Optimizer,
        perceptual_loss_fn: nn.Module,
        adversarial_loss_fn: PatchDiscriminatorLoss,
        reward_loss_fn: RewardLoss | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        """Initializes the DistillationTrainer.

        Args:
            student_model: Few-step student model (target 4-8 steps).
            teacher_model: Pretrained teacher flow matching model (e.g. 50 steps).
            discriminator: Patch discriminator for adversarial training.
            dataloader: DataLoader with training latents.
            optimizer_g: Optimizer for generator (student model).
            optimizer_d: Optimizer for patch discriminator.
            perceptual_loss_fn: Perceptual loss module (VGG/CLIP).
            adversarial_loss_fn: Hinge/Wasserstein patch GAN loss.
            reward_loss_fn: Human-preference reward tuning loss module (ImageReward/HPSv2).
            device: Training device.
        """
        self.student = student_model
        self.teacher = teacher_model
        self.discriminator = discriminator
        self.dataloader = dataloader
        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d
        self.perceptual_loss = perceptual_loss_fn
        self.adv_loss = adversarial_loss_fn
        self.reward_loss = reward_loss_fn
        self.device = device

        self.student.to(device)
        self.teacher.to(device)
        self.discriminator.to(device)

    def train_step(self, batch: dict) -> dict:
        """Executes a single step of adversarial distillation and reward tuning.

        Args:
            batch: Data batch dict.

        Returns:
            Dict containing losses for generator and discriminator.
        """
        # x1: target real latents, cond: text embeds
        x1 = batch["latents"].to(self.device)
        cond = batch["text_embeddings"].to(self.device)

        # 1. Update Discriminator
        self.optimizer_d.zero_grad()
        # Teacher's trajectory (50-steps simulation or cached teacher output)
        with torch.no_grad():
            real_outputs = x1  # Simulating teacher/real outputs

        # Student's trajectory (4-steps solver output)
        # In actual code, we run a solver using the student model:
        # student_outputs = self.solver.solve(self.student, noise, cond)
        noise = torch.randn_like(x1)
        student_outputs = self.student(noise, torch.zeros(x1.shape[0], device=self.device), cond)

        # Compute Discriminator Loss
        d_loss = self.adv_loss.compute_d_loss(self.discriminator, real_outputs, student_outputs)
        d_loss.backward()
        self.optimizer_d.step()

        # 2. Update Student (Generator)
        self.optimizer_g.zero_grad()

        # Adversarial loss (tries to make student look real)
        g_adv_loss = self.adv_loss.compute_g_loss(self.discriminator, student_outputs)

        # Perceptual feature matching loss
        p_loss = self.perceptual_loss(student_outputs, real_outputs)

        # Flow MSE matching (to ground truth trajectory)
        mse_loss = nn.functional.mse_loss(student_outputs, real_outputs)

        # Dynamic reward fine-tuning loss if enabled
        r_loss = torch.tensor(0.0, device=self.device)
        if self.reward_loss is not None:
            r_loss = self.reward_loss(student_outputs, cond)

        # Combined loss
        total_g_loss = mse_loss + 0.1 * g_adv_loss + 0.5 * p_loss + 0.05 * r_loss
        total_g_loss.backward()
        self.optimizer_g.step()

        return {
            "d_loss": d_loss.item(),
            "g_loss": total_g_loss.item(),
            "g_adv_loss": g_adv_loss.item(),
            "perceptual_loss": p_loss.item(),
            "reward_loss": r_loss.item(),
        }
