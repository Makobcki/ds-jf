"""Trainer class for training the Base Continuous Flow Matching model."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from models.flow.flow_matching import ContinuousFlowMatching


class BaseFlowTrainer:
    """Trainer for continuous-time Flow Matching models."""

    def __init__(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        cfm: ContinuousFlowMatching,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ) -> None:
        """Initializes the BaseFlowTrainer.

        Args:
            model: The Jamba-2D flow prediction model.
            dataloader: DataLoader with cached latents.
            optimizer: Optimizer.
            cfm: CFM helper.
            device: Training device.
        """
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.cfm = cfm
        self.device = device
        self.model.to(self.device)

    def train_epoch(self) -> float:
        """Trains the model for one epoch.

        Returns:
            The average training loss for the epoch.
        """
        self.model.train()
        total_loss = 0.0

        for batch in self.dataloader:
            # Latents (x1) and text conditioning (cond)
            x1 = batch["latents"].to(self.device)
            cond = batch["text_embeddings"].to(self.device)

            # Sample Gaussian noise (x0) matching latent shape
            x0 = torch.randn_like(x1)

            self.optimizer.zero_grad()

            # Compute flow matching loss
            loss = self.cfm.compute_loss(self.model, x1, x0, cond)

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / len(self.dataloader)
