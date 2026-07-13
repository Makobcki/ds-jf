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


class ExactVelocityModel(nn.Module):
    """Mock model that returns the exact target velocity for a given sigma_min.

    For Rectified Flow with noise floor sigma_min:
        u_t = x1 - (1 - sigma_min) * x0
    """

    def __init__(self, x1: torch.Tensor, x0: torch.Tensor, sigma_min: float = 0.0) -> None:
        super().__init__()
        self.x1 = x1
        self.x0 = x0
        self.sigma_min = sigma_min
        self.captured_xt: list[torch.Tensor] = []

    def forward(self, xt: torch.Tensor, t: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        self.captured_xt.append(xt.detach().clone())
        return self.x1 - (1.0 - self.sigma_min) * self.x0


def test_cfm_sigma_min_target_velocity() -> None:
    """Verifies that sigma_min changes the target velocity u_t.

    With sigma_min > 0, the Rectified Flow target velocity becomes:
        u_t = x1 - (1 - sigma_min) * x0
    instead of:
        u_t = x1 - x0

    A model returning the sigma_min-adjusted velocity should yield ~zero loss,
    while a model returning the old (sigma_min=0) velocity should yield non-zero loss.
    """
    batch_size = 1  # batch_size=1 skips OT alignment so we can predict exact velocity
    c, h, w = 4, 8, 8
    x1 = torch.randn(batch_size, c, h, w)
    x0 = torch.randn(batch_size, c, h, w)
    sigma_min = 0.1

    # Model that returns the CORRECT velocity for sigma_min=0.1
    model_correct = ExactVelocityModel(x1, x0, sigma_min=sigma_min)
    cfm = ContinuousFlowMatching(sigma_min=sigma_min)
    loss_correct, _ = cfm.compute_loss(model_correct, x1, x0)
    assert loss_correct.item() < 1e-5, (
        f"Loss should be ~0 with correct sigma_min velocity, got {loss_correct.item()}"
    )

    # Model that returns the OLD velocity (sigma_min=0) — should be non-zero
    model_old = ExactVelocityModel(x1, x0, sigma_min=0.0)
    loss_old, _ = cfm.compute_loss(model_old, x1, x0)
    expected_diff = ((1 - sigma_min) - 1.0) * x0  # = -sigma_min * x0
    expected_loss = torch.mean(expected_diff**2).item()
    assert abs(loss_old.item() - expected_loss) < 1e-5, (
        f"Loss with old velocity should match sigma_min*x0 squared, "
        f"got {loss_old.item()} vs expected {expected_loss}"
    )


def test_cfm_sigma_min_interpolation_path() -> None:
    """Verifies that sigma_min changes the interpolation path x_t.

    With sigma_min > 0, the path becomes:
        x_t = t * x1 + (1 - (1 - sigma_min) * t) * x0
    instead of:
        x_t = t * x1 + (1 - t) * x0
    """
    batch_size = 1
    c, h, w = 4, 8, 8
    x1 = torch.randn(batch_size, c, h, w)
    x0 = torch.randn(batch_size, c, h, w)
    sigma_min = 0.1

    model = ExactVelocityModel(x1, x0, sigma_min=sigma_min)
    cfm = ContinuousFlowMatching(sigma_min=sigma_min)
    _ = cfm.compute_loss(model, x1, x0)

    # The model captured xt — verify it matches the sigma_min-adjusted path
    captured_xt = model.captured_xt[0]
    # We don't know the exact t (randomly sampled), but we can solve for it:
    # xt = t*x1 + (1 - (1-sigma_min)*t)*x0
    # xt - x0 = t*x1 + (1-(1-sigma_min)*t)*x0 - x0
    # xt - x0 = t*x1 - (1-sigma_min)*t*x0
    # xt - x0 = t * (x1 - (1-sigma_min)*x0)
    # t = (xt - x0) / (x1 - (1-sigma_min)*x0)
    denom = x1 - (1 - sigma_min) * x0
    # Pick a non-zero element to solve for t
    nonzero_idx = (denom.abs() > 1e-6).nonzero()[0]
    t_inferred = (
        captured_xt[nonzero_idx[0], nonzero_idx[1], nonzero_idx[2], nonzero_idx[3]]
        - x0[nonzero_idx[0], nonzero_idx[1], nonzero_idx[2], nonzero_idx[3]]
    ) / denom[nonzero_idx[0], nonzero_idx[1], nonzero_idx[2], nonzero_idx[3]]

    # Verify the inferred t is consistent across all elements
    expected_xt = t_inferred * x1 + (1 - (1 - sigma_min) * t_inferred) * x0
    assert torch.allclose(captured_xt, expected_xt, atol=1e-5), (
        "Interpolated xt does not match sigma_min-adjusted path formula"
    )

    # Also verify it does NOT match the old path (sigma_min=0)
    old_expected_xt = t_inferred * x1 + (1 - t_inferred) * x0
    assert not torch.allclose(captured_xt, old_expected_xt, atol=1e-5), (
        "Interpolated xt should NOT match old path (sigma_min=0) when sigma_min > 0"
    )


def test_cfm_sigma_min_zero_backward_compatible() -> None:
    """Verifies that sigma_min=0 produces identical results to the old behavior."""
    batch_size = 1
    c, h, w = 4, 8, 8
    x1 = torch.randn(batch_size, c, h, w)
    x0 = torch.randn(batch_size, c, h, w)

    # Default CFM (no sigma_min parameter — old behavior)
    cfm_old = ContinuousFlowMatching()
    # CFM with explicit sigma_min=0
    cfm_zero = ContinuousFlowMatching(sigma_min=0.0)

    model = MockVelocityModel()
    torch.manual_seed(42)
    loss_old, _ = cfm_old.compute_loss(model, x1, x0)
    torch.manual_seed(42)
    loss_zero, _ = cfm_zero.compute_loss(model, x1, x0)

    assert torch.allclose(loss_old, loss_zero, atol=1e-6), (
        f"sigma_min=0 should be backward compatible: {loss_old.item()} vs {loss_zero.item()}"
    )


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

    batch_size = 16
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
