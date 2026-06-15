import pytest
import torch

from kernels.fused_scan_2d import fused_2d_scan, naive_ssd_reference_2d
from models.modules.ssm_mixer import Mamba2DMixer


@pytest.fixture
def ssd_inputs_2d():
    torch.manual_seed(42)
    batch_size = 2
    H = 8
    W = 8
    n_heads = 4
    head_dim = 16
    state_dim = 8

    x = torch.randn(batch_size, H, W, n_heads, head_dim, requires_grad=True)
    dt = (torch.randn(batch_size, H, W, n_heads) * 0.1).requires_grad_(True)
    A = (-torch.rand(n_heads) - 1.0).requires_grad_(True)
    B = (torch.randn(batch_size, H, W, n_heads, state_dim) * 0.1).requires_grad_(True)
    C = (torch.randn(batch_size, H, W, n_heads, state_dim) * 0.1).requires_grad_(True)

    return x, dt, A, B, C


def test_shape_consistency():
    """Verify that Mamba2DMixer outputs correct shapes for 'ssd' and 'v1' modes."""
    batch_size, dim, H, W = 2, 64, 8, 8

    mixer_ssd = Mamba2DMixer(dim=dim, ssm_version="ssd", dt_rank=4, n_heads=4)
    mixer_v1 = Mamba2DMixer(dim=dim, ssm_version="v1")

    x = torch.randn(batch_size, dim, H, W)

    out_ssd = mixer_ssd(x)
    out_v1 = mixer_v1(x)

    assert out_ssd.shape == (batch_size, dim, H, W), f"SSD output shape mismatch: {out_ssd.shape}"
    assert out_v1.shape == (batch_size, dim, H, W), f"V1 output shape mismatch: {out_v1.shape}"


def test_comparison_reference_naive(ssd_inputs_2d):
    """Verify 2D fused scan matches the naive sequential SSD reference."""
    x, dt, A, B, C = ssd_inputs_2d

    # Run fused 2D scan
    out_fused = fused_2d_scan(x, dt, A, B, C)

    # Run naive reference
    out_naive = naive_ssd_reference_2d(x, dt, A, B, C)

    # Compare
    max_diff = (out_fused - out_naive).abs().max().item()
    assert max_diff < 2e-3, (
        f"Output mismatch between fused and naive implementation: {max_diff:.6e}"
    )


def test_gradient_flow(ssd_inputs_2d):
    """Verify gradients flow correctly through the fused 2D scan."""
    x, dt, A, B, C = ssd_inputs_2d

    out_fused = fused_2d_scan(x, dt, A, B, C)

    loss = out_fused.sum()
    loss.backward()

    for name, tensor in zip(["x", "dt", "A", "B", "C"], [x, dt, A, B, C], strict=True):
        assert tensor.grad is not None, f"Gradient did not flow to {name}"
        assert not torch.isnan(tensor.grad).any(), f"NaN in {name} gradient"
        assert not torch.isinf(tensor.grad).any(), f"Inf in {name} gradient"


def test_forward_backward_numerical_correctness(ssd_inputs_2d):
    """Verify gradients match between fused 2D scan and naive reference."""
    x, dt, A, B, C = ssd_inputs_2d

    # Fused path
    x_b, dt_b, A_b, B_b, C_b = [t.clone().detach().requires_grad_(True) for t in [x, dt, A, B, C]]
    out_b = fused_2d_scan(x_b, dt_b, A_b, B_b, C_b)
    loss_b = out_b.sum()
    loss_b.backward()

    # Naive path
    x_n, dt_n, A_n, B_n, C_n = [t.clone().detach().requires_grad_(True) for t in [x, dt, A, B, C]]
    out_n = naive_ssd_reference_2d(x_n, dt_n, A_n, B_n, C_n)
    loss_n = out_n.sum()
    loss_n.backward()

    # Compare gradients
    for name, grad_b, grad_n in zip(
        ["x", "dt", "A", "B", "C"],
        [x_b.grad, dt_b.grad, A_b.grad, B_b.grad, C_b.grad],
        [x_n.grad, dt_n.grad, A_n.grad, B_n.grad, C_n.grad],
        strict=True,
    ):
        diff = (grad_b - grad_n).abs().max().item()
        assert diff < 2e-3, f"Gradient mismatch for {name}: max_diff={diff:.6e}"
