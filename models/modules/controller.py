"""Content-dependent routing controller for dynamic path scanning selection."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedScanRouter(nn.Module):
    """Mini-network controlling dynamic path scanning route selection.

    Uses a small convolutional/MLP block to output a path routing weight distribution
    and uses Gumbel-Softmax with Straight-Through Estimator for discrete gating.
    """

    ema_routing_stats: torch.Tensor

    def __init__(
        self,
        in_channels: int,
        num_routes: int = 4,  # e.g., Horizontal, Vertical, Diagonal, Anti-diagonal
        hidden_dim: int = 64,
        temperature: float = 1.0,
        ema_decay: float = 0.99,
    ) -> None:
        """Initializes the LearnedScanRouter.

        Args:
            in_channels: Input channels of early-stage feature maps.
            num_routes: Number of available scanning paths.
            hidden_dim: Hidden dimension of the controller network.
            temperature: Softmax/Gumbel temperature parameter.
            ema_decay: Exponential moving average decay rate for routing statistics.
        """
        super().__init__()
        self.in_channels = in_channels
        self.num_routes = num_routes
        self.temperature = temperature
        self.ema_decay = ema_decay

        # Buffer for tracking EMA of route probabilities
        self.register_buffer("ema_routing_stats", torch.ones(num_routes) / num_routes)

        # Lightweight pooling and MLP to map spatial features to route logits
        self.controller = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),  # Compress spatial dimensions
            nn.Flatten(),
            nn.Linear(in_channels * 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_routes),
        )

    def forward(self, x: torch.Tensor, hard: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass predicting the route weights.

        Args:
            x: Early feature map of shape (B, C, H, W).
            hard: Whether to use straight-through discrete one-hot estimation. Default False.

        Returns:
            Gated routing weights of shape (B, num_routes).
        """
        logits = self.controller(x)  # (B, num_routes)

        if self.training:
            # Compute Load Balancing Loss to prevent route collapse
            probs = F.softmax(logits, dim=-1)
            mean_probs = probs.mean(dim=0)

            with torch.no_grad():
                self.ema_routing_stats.copy_(
                    self.ema_decay * self.ema_routing_stats + (1.0 - self.ema_decay) * mean_probs
                )

            # Target load balancing against long-term EMA to avoid high variance at small batch sizes
            load_balancing_loss = (
                self.num_routes * torch.sum(mean_probs * self.ema_routing_stats.detach()) - 1.0
            )
        else:
            load_balancing_loss = torch.zeros(1, device=x.device, dtype=x.dtype).squeeze()

        if self.training:
            # Gumbel-Softmax sampling during training
            weights = F.gumbel_softmax(logits, tau=self.temperature, hard=hard, dim=-1)
        else:
            # Standard Softmax during inference
            weights = F.softmax(logits / self.temperature, dim=-1)

        return weights, load_balancing_loss
