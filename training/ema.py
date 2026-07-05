#!/usr/bin/env python3
"""Exponential Moving Average (EMA) shadow model for stable inference.

Standard practice for continuous flow matching models: maintaining a
shadow copy of model weights with exponential decay ensures the inference
model converges to a smoother loss surface than the raw training trajectory.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class EMAModel:
    """Maintains an exponential moving average of model parameters.

    Usage::

        ema = EMAModel(model, decay=0.9999)
        # During training loop:
        ema.update()
        # For evaluation:
        with ema.average_parameters():
            model.eval()
            output = model(input)

    Args:
        model: The model whose parameters to track.
        decay: EMA decay factor. Higher values give smoother averages.
        warmup_steps: Number of steps to linearly ramp up the decay from 0.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        warmup_steps: int = 0,
    ) -> None:
        self.model = model
        self.decay = decay
        self.warmup_steps = warmup_steps
        self.step_count = 0

        # Shadow parameters (deep copy of model state)
        self.shadow_params: list[torch.Tensor] = [
            p.clone().detach() for p in model.parameters() if p.requires_grad
        ]

    def _get_decay(self) -> float:
        """Computes the current decay factor, applying warmup if configured."""
        if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
            return min(self.decay, (1 + self.step_count) / (10 + self.step_count))
        return self.decay

    @torch.no_grad()
    def update(self) -> None:
        """Updates shadow parameters with current model parameters."""
        decay = self._get_decay()
        self.step_count += 1

        active_params = [p.data for p in self.model.parameters() if p.requires_grad]

        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(self.shadow_params, active_params, weight=1.0 - decay)  # pyright: ignore[reportPrivateImportUsage, reportAttributeAccessIssue]
        else:
            for shadow, param in zip(
                self.shadow_params,
                active_params,
                strict=False,
            ):
                shadow.lerp_(param, 1.0 - decay)

    def apply_shadow(self) -> list[torch.Tensor]:
        """Copies shadow parameters into the model, returning original params.

        Returns:
            List of original parameter tensors for later restoration.
        """
        original_params = []
        for shadow, param in zip(
            self.shadow_params,
            (p for p in self.model.parameters() if p.requires_grad),
            strict=False,
        ):
            original_params.append(param.data.clone())
            param.data.copy_(shadow)
        return original_params

    def restore(self, original_params: list[torch.Tensor]) -> None:
        """Restores original parameters after shadow application.

        Args:
            original_params: List of original parameter tensors from ``apply_shadow()``.
        """
        for orig, param in zip(
            original_params,
            (p for p in self.model.parameters() if p.requires_grad),
            strict=False,
        ):
            param.data.copy_(orig)

    class _AverageParametersContext:
        """Context manager for temporarily applying EMA parameters."""

        def __init__(self, ema: EMAModel) -> None:
            self.ema = ema
            self.original_params: list[torch.Tensor] = []

        def __enter__(self) -> EMAModel._AverageParametersContext:
            self.original_params = self.ema.apply_shadow()
            return self

        def __exit__(self, *args: Any) -> None:
            self.ema.restore(self.original_params)

    def average_parameters(self) -> _AverageParametersContext:
        """Returns a context manager that temporarily applies EMA weights.

        Example::

            with ema.average_parameters():
                output = model(input)  # uses EMA weights
            # original weights restored here
        """
        return self._AverageParametersContext(self)

    def state_dict(self) -> dict[str, Any]:
        """Returns the EMA state for checkpointing."""
        return {
            "shadow_params": [p.clone() for p in self.shadow_params],
            "step_count": self.step_count,
            "decay": self.decay,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Loads EMA state from a checkpoint.

        Args:
            state: Dictionary from ``state_dict()``.
        """
        self.shadow_params = [
            p_state.clone().to(p_orig.device)
            for p_state, p_orig in zip(state["shadow_params"], self.shadow_params, strict=True)
        ]
        self.step_count = state["step_count"]
        self.decay = state["decay"]
