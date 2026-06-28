"""Tests for Continuous Flow Matching solvers, trajectory robustness, and inversion accuracy."""

import pytest
import torch
import torch.nn as nn

from models.flow.flow_matching import ContinuousFlowMatching, EulerODESolver, HeunODESolver


class LinearVelocityModel(nn.Module):
    """Linear velocity field model: vt = A * xt.

    Allows exact analytic or high-precision numerical solutions.
    """

    def __init__(self, scale: float = 0.5) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, xt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        return self.scale * xt


@pytest.mark.parametrize("steps", [2, 4, 8, 16])
def test_euler_vs_heun_inversion_error(steps: int) -> None:
    """Verifies that ODE inversion (forward integration then reverse integration).

    reconstructs the original noise. Heun (2nd order) should yield lower reconstruction
    error than Euler (1st order) for the same number of steps.
    """
    model = LinearVelocityModel(scale=0.3)
    x0 = torch.randn(2, 4, 16, 16)

    # 1. Euler Inversion
    euler = EulerODESolver(steps=steps)
    x1_euler = euler.solve(model, x0, reverse=False)
    x0_recon_euler = euler.solve(model, x1_euler, reverse=True)
    euler_error = torch.mean(torch.abs(x0 - x0_recon_euler)).item()

    # 2. Heun Inversion
    heun = HeunODESolver(steps=steps)
    x1_heun = heun.solve(model, x0, reverse=False)
    x0_recon_heun = heun.solve(model, x1_heun, reverse=True)
    heun_error = torch.mean(torch.abs(x0 - x0_recon_heun)).item()

    # Verify both reconstruct reasonably well
    assert euler_error < 0.5
    assert heun_error < 0.2

    # Heun (second-order) should be strictly more accurate than Euler (first-order)
    # for a linear system integration (with some tolerance for floating point limits at high steps)
    assert heun_error < euler_error + 1e-4, (
        f"Expected Heun error ({heun_error}) < Euler error ({euler_error})"
    )


@pytest.mark.parametrize("time_sampling", ["uniform", "logit-normal"])
def test_flow_matching_loss_sigma(time_sampling: str) -> None:
    """Tests CFM loss calculation stability over time sampling methods."""
    cfm = ContinuousFlowMatching(time_sampling=time_sampling)
    model = LinearVelocityModel(scale=0.5)

    x1 = torch.randn(2, 4, 16, 16)
    x0 = torch.randn(2, 4, 16, 16)

    loss, r_losses = cfm.compute_loss(model, x1, x0)
    assert not torch.isnan(loss)
    assert loss.ndim == 0
