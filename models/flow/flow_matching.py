"""Continuous Flow Matching (CFM) implementation and ODE Solvers."""

import contextlib
import typing
from typing import Any

import torch
import torch.nn as nn


class ContinuousFlowMatching(nn.Module):
    """Continuous Flow Matching module for training and sampling vector fields."""

    def __init__(self, sigma_min: float = 1e-4) -> None:
        """Initializes the CFM module.

        Args:
            sigma_min: Small noise factor added to interpolation path.
        """
        super().__init__()
        self.sigma_min = sigma_min

    def compute_loss(
        self,
        model: typing.Any,
        x1: torch.Tensor,
        x0: torch.Tensor,
        cond: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Computes the Flow Matching loss.

        Args:
            model: Neural network model that predicts vt(xt).
            x1: Target data tensor (real image latents) of shape (B, C, H, W).
            x0: Noise tensor of shape (B, C, H, W).
            cond: Conditioning tensor of shape (B, ...).
            kwargs: Additional arguments passed to the model.

        Returns:
            Mean squared error loss.
        """
        batch_size = x1.shape[0]
        # Sample random times t in [0, 1]
        t = torch.rand(batch_size, device=x1.device, dtype=x1.dtype)

        # Warp t for broadcasting to match x1 dimensions
        t_broadcast = t.view(batch_size, *([1] * (x1.ndim - 1)))

        # Compute straight-line interpolation path xt (Rectified Flow)
        # mathematically aligned with target velocity u_t = x1 - x0
        xt = t_broadcast * x1 + (1 - t_broadcast) * x0

        # Ground truth target velocity: u_t(x1, x0) = x1 - x0
        ut = x1 - x0

        # Predict velocity fields vt
        vt = model(xt, t, cond, **kwargs)

        # Compute Mean Squared Error (MSE) loss
        loss = nn.functional.mse_loss(vt, ut)
        return loss


class EulerODESolver:
    """Standard first-order Euler solver for ODE integration."""

    def __init__(self, steps: int = 4) -> None:
        """Initializes the Euler solver.

        Args:
            steps: Number of integration steps (4 to 8 standard few-steps).
        """
        self.steps = steps

    def solve(
        self,
        model: typing.Any,
        x0: torch.Tensor,
        cond: torch.Tensor | None = None,
        reverse: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Integrates vt from t=0 to t=1 (forward) or t=1 to t=0 (reverse).

        Args:
            model: Neural network model predicting velocity fields.
            x0: Initial states (noise for generation, or image for inversion).
            cond: Conditioning vector.
            reverse: True for ODE inversion, False for generation.
            kwargs: Additional arguments passed to the model.

        Returns:
            Final state after integration.
        """
        xt = x0.clone()
        dt = 1.0 / self.steps

        # Generate timesteps schedule
        t_seq = torch.linspace(0.0, 1.0, self.steps + 1, device=x0.device, dtype=x0.dtype)
        if reverse:
            t_seq = t_seq.flip(0)

        for i in range(self.steps):
            t = t_seq[i]
            t_tensor = torch.full((x0.shape[0],), t.item(), device=x0.device, dtype=x0.dtype)

            if torch.compiler.is_compiling() or hasattr(
                torch.compiler, "cudagraph_mark_step_begin"
            ):
                with contextlib.suppress(Exception):
                    torch.compiler.cudagraph_mark_step_begin()

            # Predict velocity
            vt = model(xt, t_tensor, cond, **kwargs)

            # Update step
            step_dir = -dt if reverse else dt
            xt = xt + step_dir * vt

        return xt


class HeunODESolver:
    """Second-order Heun solver (predictor-corrector schema) for stable ODE integration."""

    def __init__(self, steps: int = 4) -> None:
        """Initializes the Heun solver.

        Args:
            steps: Number of integration steps.
        """
        self.steps = steps

    def solve(
        self,
        model: typing.Any,
        x0: torch.Tensor,
        cond: torch.Tensor | None = None,
        reverse: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Integrates vt using predictor-corrector Heun method.

        Args:
            model: Neural network model predicting velocity fields.
            x0: Initial states.
            cond: Conditioning vector.
            reverse: True for ODE inversion, False for generation.
            kwargs: Additional arguments passed to the model.

        Returns:
            Final state after integration.
        """
        x0_orig_dtype = x0.dtype
        if reverse:
            x0 = x0.to(torch.bfloat16)
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            ctx = contextlib.nullcontext()

        with ctx:
            xt = x0.clone()
            dt = 1.0 / self.steps
            step_dir = -dt if reverse else dt

            t_seq = torch.linspace(0.0, 1.0, self.steps + 1, device=x0.device, dtype=x0.dtype)
            if reverse:
                t_seq = t_seq.flip(0)

            for i in range(self.steps):
                t_curr = t_seq[i]
                t_next = t_seq[i + 1]

                t_curr_tensor = torch.full(
                    (x0.shape[0],), t_curr.item(), device=x0.device, dtype=x0.dtype
                )
                t_next_tensor = torch.full(
                    (x0.shape[0],), t_next.item(), device=x0.device, dtype=x0.dtype
                )

                if torch.compiler.is_compiling() or hasattr(
                    torch.compiler, "cudagraph_mark_step_begin"
                ):
                    with contextlib.suppress(Exception):
                        torch.compiler.cudagraph_mark_step_begin()

                # Predictor step
                vt_curr = model(xt, t_curr_tensor, cond, **kwargs)
                x_pred = xt + step_dir * vt_curr

                if torch.compiler.is_compiling() or hasattr(
                    torch.compiler, "cudagraph_mark_step_begin"
                ):
                    with contextlib.suppress(Exception):
                        torch.compiler.cudagraph_mark_step_begin()

                # Corrector step
                vt_next = model(x_pred, t_next_tensor, cond, **kwargs)
                xt = xt + step_dir * 0.5 * (vt_curr + vt_next)

            return xt.to(x0_orig_dtype)
