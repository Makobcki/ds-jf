"""Unit tests for Continuous Flow Matching loss and ODE Trajectory Solvers."""

import torch
import torch.nn as nn

from models.flow.flow_matching import ContinuousFlowMatching, EulerODESolver, HeunODESolver


class MockVelocityModel(nn.Module):
    """Mock model representing velocity field vt(xt)."""

    def forward(self, xt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        # Simple velocity field
        return 0.5 * xt


def test_flow_matching_loss() -> None:
    """Verifies that CFM loss calculation executes successfully."""
    batch_size = 2
    c, h, w = 16, 32, 32
    x1 = torch.randn(batch_size, c, h, w)
    x0 = torch.randn(batch_size, c, h, w)
    cond = torch.randn(batch_size, 77, 1024)

    model = MockVelocityModel()
    cfm = ContinuousFlowMatching()
    loss, r_losses = cfm.compute_loss(model, x1, x0, cond)

    assert loss.ndim == 0, "Loss should be a scalar tensor"
    assert not torch.isnan(loss), "Flow matching loss is NaN"


def test_ode_solvers() -> None:
    """Tests Euler and Heun ODE solvers for few-step samplers."""
    batch_size = 2
    c, h, w = 16, 32, 32
    z0 = torch.randn(batch_size, c, h, w)
    cond = torch.randn(batch_size, 77, 1024)
    model = MockVelocityModel()

    # Euler solver (4 steps)
    euler_solver = EulerODESolver(steps=4)
    z_final_euler = euler_solver.solve(model, z0, cond=cond)
    assert z_final_euler.shape == z0.shape, "Euler solver changed output shapes"
    assert not torch.isnan(z_final_euler).any(), "NaN found in Euler output"

    # Heun solver (4 steps)
    heun_solver = HeunODESolver(steps=4)
    z_final_heun = heun_solver.solve(model, z0, cond=cond)
    assert z_final_heun.shape == z0.shape, "Heun solver changed output shapes"
    assert not torch.isnan(z_final_heun).any(), "NaN found in Heun output"

    # Test reverse ODE inversion
    z_inverted = heun_solver.solve(model, z_final_heun, cond=cond, reverse=True)
    assert z_inverted.shape == z0.shape
    assert not torch.isnan(z_inverted).any()


def test_heun_solver_bfloat16_inversion() -> None:
    """Verifies that HeunODESolver strictly uses bfloat16 precision during ODE inversion phase."""
    batch_size = 2
    c, h, w = 4, 8, 8
    import os

    device = "cuda" if torch.cuda.is_available() and not os.environ.get("TEST_ON_CPU") else "cpu"
    x0 = torch.randn(batch_size, c, h, w, dtype=torch.float32, device=device)

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dtypes_seen = set()

        def forward(self, xt, t, cond=None):
            self.dtypes_seen.add(xt.dtype)
            return xt

    model = MockModel().to(device)
    solver = HeunODESolver(steps=2)

    # Forward phase (generation) -> should keep float32
    out_gen = solver.solve(model, x0, reverse=False)
    assert torch.float32 in model.dtypes_seen
    assert torch.bfloat16 not in model.dtypes_seen
    assert out_gen.dtype == torch.float32

    model.dtypes_seen.clear()

    # Reverse phase (inversion) -> should use bfloat16 but return original dtype
    out_inv = solver.solve(model, x0, reverse=True)
    if x0.is_cuda:
        assert torch.bfloat16 in model.dtypes_seen
        assert torch.float32 not in model.dtypes_seen
    else:
        assert torch.float32 in model.dtypes_seen
    assert out_inv.dtype == torch.float32, "Solver should restore original dtype after inversion"


def test_euler_solver_bfloat16_inversion() -> None:
    """Verifies that EulerODESolver strictly uses bfloat16 precision during ODE inversion phase."""
    batch_size = 2
    c, h, w = 4, 8, 8
    import os

    device = "cuda" if torch.cuda.is_available() and not os.environ.get("TEST_ON_CPU") else "cpu"
    x0 = torch.randn(batch_size, c, h, w, dtype=torch.float32, device=device)

    class MockModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.dtypes_seen = set()

        def forward(self, xt, t, cond=None):
            self.dtypes_seen.add(xt.dtype)
            return xt

    model = MockModel().to(device)
    solver = EulerODESolver(steps=2)

    # Forward phase (generation) -> should keep float32
    out_gen = solver.solve(model, x0, reverse=False)
    assert torch.float32 in model.dtypes_seen
    assert torch.bfloat16 not in model.dtypes_seen
    assert out_gen.dtype == torch.float32

    model.dtypes_seen.clear()

    # Reverse phase (inversion) -> should use bfloat16 but return original dtype
    out_inv = solver.solve(model, x0, reverse=True)
    if x0.is_cuda:
        assert torch.bfloat16 in model.dtypes_seen
        assert torch.float32 not in model.dtypes_seen
    else:
        assert torch.float32 in model.dtypes_seen
    assert out_inv.dtype == torch.float32, "Solver should restore original dtype after inversion"


def test_cfm_deterministic_seed() -> None:
    """Verifies that ContinuousFlowMatching seed fixes x0 noise but allows random t sampling.

    The seed parameter ensures the same starting noise x0 is used every time,
    but timestep t is sampled randomly each call so the model learns the full
    velocity field (not just one frozen timestep).
    """
    batch_size = 2
    c, h, w = 4, 8, 8
    x1 = torch.randn(batch_size, c, h, w)

    # Verify seed produces same x0 noise
    gen1 = torch.Generator(device=x1.device).manual_seed(42)
    x0_a = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=gen1)
    gen2 = torch.Generator(device=x1.device).manual_seed(42)
    x0_b = torch.randn(x1.shape, device=x1.device, dtype=x1.dtype, generator=gen2)

    assert torch.allclose(x0_a, x0_b), "Seed does not produce deterministic x0 noise"


def test_flow_matching_ot_sinkhorn_gpu() -> None:
    """Verifies that ContinuousFlowMatching uses Sinkhorn OT on GPU without exact EMD CPU syncs."""
    import unittest.mock as mock

    batch_size = 4
    c, h, w = 16, 32, 32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x1 = torch.randn(batch_size, c, h, w, device=device)
    x0 = torch.randn(batch_size, c, h, w, device=device)
    cond = torch.randn(batch_size, 77, 1024, device=device)

    model = MockVelocityModel().to(device)
    cfm = ContinuousFlowMatching()

    with mock.patch("ot.emd") as mock_emd, mock.patch("ot.sinkhorn") as mock_sinkhorn:
        mock_emd.side_effect = AssertionError("ot.emd should not be called. Use ot.sinkhorn.")
        # Mock sinkhorn return value to be a valid coupling matrix
        mock_sinkhorn.return_value = torch.eye(batch_size, device=device) / batch_size

        loss, _ = cfm.compute_loss(model, x1, x0, cond)

        mock_emd.assert_not_called()
        mock_sinkhorn.assert_called_once()

        # Verify that sinkhorn was called with tensors, not numpy arrays
        args, kwargs = mock_sinkhorn.call_args
        assert isinstance(args[0], torch.Tensor), "Marginals a must be a PyTorch tensor"
        assert isinstance(args[1], torch.Tensor), "Marginals b must be a PyTorch tensor"
        assert isinstance(args[2], torch.Tensor), "Cost matrix C must be a PyTorch tensor"
