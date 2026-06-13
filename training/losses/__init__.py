"""Custom loss functions for adversarial distillation and preference-based reward tuning."""

from training.losses.adversarial import PatchDiscriminatorLoss
from training.losses.contrastive import ContrastiveLoss
from training.losses.reward import RewardLoss

__all__ = ["PatchDiscriminatorLoss", "RewardLoss", "ContrastiveLoss"]
