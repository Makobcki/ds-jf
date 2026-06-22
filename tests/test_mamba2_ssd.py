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
    inner_dim = n_heads * head_dim

    x = (torch.randn(batch_size, H, W, inner_dim) * 0.1).requires_grad_(True)
    W_B = (torch.randn(n_heads, state_dim, inner_dim) * 0.1).requires_grad_(True)
    W_C = (torch.randn(n_heads, state_dim, inner_dim) * 0.1).requires_grad_(True)
    W_dt = (torch.randn(n_heads, inner_dim) * 0.1).requires_grad_(True)
    dt_bias = (torch.randn(n_heads) * 0.1).requires_grad_(True)
    A = (-torch.rand(n_heads) - 1.0).requires_grad_(True)

    return x, A, W_B, W_C, W_dt, dt_bias, head_dim


def pre_project(x, W_B, W_C, W_dt, dt_bias):
    B = torch.einsum("bxyd,hnd->bhxyn", x, W_B).contiguous()
    C = torch.einsum("bxyd,hnd->bhxyn", x, W_C).contiguous()
    dt = torch.einsum("bxyd,hd->bhxy", x, W_dt)
    if dt_bias is not None:
        dt = dt + dt_bias.view(1, -1, 1, 1)
    dt = dt.contiguous()
    return B, C, dt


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
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    # Run fused 2D scan
    out_fused = fused_2d_scan(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    # Run naive reference
    out_naive = naive_ssd_reference_2d(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    torch.testing.assert_close(out_fused, out_naive, rtol=1e-3, atol=1e-3)


def test_gradient_flow(ssd_inputs_2d):
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    out_fused = fused_2d_scan(x, A, W_B, W_C, W_dt, dt_bias, head_dim)
    loss = out_fused.sum()
    loss.backward()

    assert x.grad is not None
    assert A.grad is not None


def test_forward_backward_numerical_correctness(ssd_inputs_2d):
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    # Fused path
    x_b, A_b, W_B_b, W_C_b, W_dt_b, dt_bias_b = [
        t.clone().detach().requires_grad_(True) for t in [x, A, W_B, W_C, W_dt, dt_bias]
    ]
    out_b = fused_2d_scan(x_b, A_b, W_B_b, W_C_b, W_dt_b, dt_bias_b, head_dim)
    loss_b = out_b.sum()
    loss_b.backward()

    # Naive path
    x_ref, A_ref, W_B_ref, W_C_ref, W_dt_ref, dt_bias_ref = [
        t.clone().detach().requires_grad_(True) for t in [x, A, W_B, W_C, W_dt, dt_bias]
    ]
    out_ref = naive_ssd_reference_2d(
        x_ref, A_ref, W_B_ref, W_C_ref, W_dt_ref, dt_bias_ref, head_dim
    )
    loss_ref = out_ref.sum()
    loss_ref.backward()

    # Compare gradients
    for name, grad_b, grad_n in zip(
        ["x", "A", "W_B", "W_C", "W_dt", "dt_bias"],
        [x_b.grad, A_b.grad, W_B_b.grad, W_C_b.grad, W_dt_b.grad, dt_bias_b.grad],
        [x_ref.grad, A_ref.grad, W_B_ref.grad, W_C_ref.grad, W_dt_ref.grad, dt_bias_ref.grad],
        strict=True,
    ):
        diff = (grad_b - grad_n).abs().max().item()
        assert diff < 2e-3, f"Gradient mismatch for {name}: max_diff={diff:.6e}"
