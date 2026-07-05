"""Contrastive (InfoNCE) loss for aligning image semantic features with text embeddings."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):
    """CLIP-style InfoNCE Contrastive Loss to align image semantic features with text embeddings."""

    temperature: torch.Tensor

    def __init__(self, temperature: float = 0.07) -> None:
        """Initializes the ContrastiveLoss module.

        Args:
            temperature: Softmax temperature scaling parameter.
        """
        super().__init__()
        self.register_buffer("temperature", torch.tensor(temperature))

    def forward(self, image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
        """Computes the symmetric contrastive loss.

        Args:
            image_features: Image semantic features of shape (B, D).
            text_features: Text embeddings of shape (B, D) or (B, L, D).

        Returns:
            InfoNCE loss scalar.
        """
        # If text features have sequence length dimension, average pool them
        if text_features.ndim == 3:
            text_features = text_features.mean(dim=1)

        # Normalize features to unit vectors
        image_features = F.normalize(image_features, p=2, dim=-1)
        text_features = F.normalize(text_features, p=2, dim=-1)

        # Clamp temperature to avoid numerical instability
        temp = torch.clamp(self.temperature, min=0.001, max=0.5)

        # Compute cosine similarity matrix: (B, B)
        logits = torch.matmul(image_features, text_features.t()) / temp

        # Labels: target targets are diagonal indices (matching sample indices)
        batch_size = image_features.shape[0]
        labels = torch.arange(batch_size, device=image_features.device)

        # Symmetric cross-entropy losses
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)

        return 0.5 * (loss_i2t + loss_t2i)
