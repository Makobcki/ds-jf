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
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    # Run fused 2D scan
    out_fused = fused_2d_scan(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    # Run naive reference
    out_naive = naive_ssd_reference_2d(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    # Compare
    max_diff = (out_fused - out_naive).abs().max().item()
    assert max_diff < 2e-3, (
        f"Output mismatch between fused and naive implementation: {max_diff:.6e}"
    )


def test_gradient_flow(ssd_inputs_2d):
    """Verify gradients flow correctly through the fused 2D scan."""
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    out_fused = fused_2d_scan(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    loss = out_fused.sum()
    loss.backward()

    for name, tensor in zip(
        ["x", "A", "W_B", "W_C", "W_dt", "dt_bias"], [x, A, W_B, W_C, W_dt, dt_bias], strict=True
    ):
        assert tensor.grad is not None, f"Gradient did not flow to {name}"
        assert not torch.isnan(tensor.grad).any(), f"NaN in {name} gradient"
        assert not torch.isinf(tensor.grad).any(), f"Inf in {name} gradient"


def test_forward_backward_numerical_correctness(ssd_inputs_2d):
    """Verify gradients match between fused 2D scan and naive reference."""
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    # Fused path
    x_b, A_b, W_B_b, W_C_b, W_dt_b, dt_bias_b = [
        t.clone().detach().requires_grad_(True) for t in [x, A, W_B, W_C, W_dt, dt_bias]
    ]
    out_b = fused_2d_scan(x_b, A_b, W_B_b, W_C_b, W_dt_b, dt_bias_b, head_dim)
    loss_b = out_b.sum()
    loss_b.backward()

    # Naive path
    x_n, A_n, W_B_n, W_C_n, W_dt_n, dt_bias_n = [
        t.clone().detach().requires_grad_(True) for t in [x, A, W_B, W_C, W_dt, dt_bias]
    ]
    out_n = naive_ssd_reference_2d(x_n, A_n, W_B_n, W_C_n, W_dt_n, dt_bias_n, head_dim)
    loss_n = out_n.sum()
    loss_n.backward()

    # Compare gradients
    for name, grad_b, grad_n in zip(
        ["x", "A", "W_B", "W_C", "W_dt", "dt_bias"],
        [x_b.grad, A_b.grad, W_B_b.grad, W_C_b.grad, W_dt_b.grad, dt_bias_b.grad],
        [x_n.grad, A_n.grad, W_B_n.grad, W_C_n.grad, W_dt_n.grad, dt_bias_n.grad],
        strict=True,
    ):
        diff = (grad_b - grad_n).abs().max().item()
        assert diff < 2e-3, f"Gradient mismatch for {name}: max_diff={diff:.6e}"


def naive_rnn_reference_2d(
    x: torch.Tensor,
    A: torch.Tensor,
    W_B: torch.Tensor,
    W_C: torch.Tensor,
    W_dt: torch.Tensor,
    dt_bias: torch.Tensor | None,
    head_dim: int,
) -> torch.Tensor:
    """Strict recurrent formulation of the 4-way 2D scan."""
    batch_size, H, W, inner_dim = x.shape
    n_heads, state_dim, _ = W_B.shape

    B = torch.einsum("bhwd,nsd->bhwns", x, W_B)
    C = torch.einsum("bhwd,nsd->bhwns", x, W_C)
    dt = torch.einsum("bhwd,nd->bhwn", x, W_dt)
    if dt_bias is not None:
        dt += dt_bias

    x_ssm = x.view(batch_size, H, W, n_heads, head_dim)

    dt_soft = torch.nn.functional.softplus(dt)  # (B, H, W, n_heads)
    A_neg = -torch.exp(A)  # (n_heads,)
    dA = torch.exp(dt_soft * A_neg)  # (B, H, W, n_heads)
    dB = B * dt_soft.unsqueeze(-1)  # (B, H, W, n_heads, state_dim)

    x = x_ssm

    # 1. Forward Horizontal (Left to Right)
    y_fwd = torch.zeros_like(x)
    h_fwd = torch.zeros(batch_size, H, n_heads, state_dim, head_dim, device=x.device, dtype=x.dtype)
    for w in range(W):
        dA_t = dA[:, :, w, :]
        dB_t = dB[:, :, w, :, :]
        x_t = x[:, :, w, :, :]
        h_fwd = dA_t.unsqueeze(-1).unsqueeze(-1) * h_fwd + dB_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        y_fwd[:, :, w, :, :] = torch.einsum("bhnd,bhndp->bhnp", C[:, :, w, :, :], h_fwd)

    # 2. Backward Horizontal (Right to Left)
    y_bwd = torch.zeros_like(x)
    h_bwd = torch.zeros(batch_size, H, n_heads, state_dim, head_dim, device=x.device, dtype=x.dtype)
    for w in range(W - 1, -1, -1):
        dA_t = dA[:, :, w, :]
        dB_t = dB[:, :, w, :, :]
        x_t = x[:, :, w, :, :]
        h_bwd = dA_t.unsqueeze(-1).unsqueeze(-1) * h_bwd + dB_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        y_bwd[:, :, w, :, :] = torch.einsum("bhnd,bhndp->bhnp", C[:, :, w, :, :], h_bwd)

    # 3. Forward Vertical (Top to Bottom)
    y_dn = torch.zeros_like(x)
    h_dn = torch.zeros(batch_size, W, n_heads, state_dim, head_dim, device=x.device, dtype=x.dtype)
    for h in range(H):
        dA_t = dA[:, h, :, :]
        dB_t = dB[:, h, :, :, :]
        x_t = x[:, h, :, :, :]
        h_dn = dA_t.unsqueeze(-1).unsqueeze(-1) * h_dn + dB_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        y_dn[:, h, :, :, :] = torch.einsum("bwnd,bwndp->bwnp", C[:, h, :, :, :], h_dn)

    # 4. Backward Vertical (Bottom to Top)
    y_up = torch.zeros_like(x)
    h_up = torch.zeros(batch_size, W, n_heads, state_dim, head_dim, device=x.device, dtype=x.dtype)
    for h in range(H - 1, -1, -1):
        dA_t = dA[:, h, :, :]
        dB_t = dB[:, h, :, :, :]
        x_t = x[:, h, :, :, :]
        h_up = dA_t.unsqueeze(-1).unsqueeze(-1) * h_up + dB_t.unsqueeze(-1) * x_t.unsqueeze(-2)
        y_up[:, h, :, :, :] = torch.einsum("bwnd,bwndp->bwnp", C[:, h, :, :, :], h_up)

    return y_fwd + y_bwd + y_dn + y_up


def test_mathematical_equivalence_to_rnn(ssd_inputs_2d):
    """Verify 2D fused scan mathematically equals the strict RNN recurrence."""
    x, A, W_B, W_C, W_dt, dt_bias, head_dim = ssd_inputs_2d

    out_fused = fused_2d_scan(x, A, W_B, W_C, W_dt, dt_bias, head_dim)
    out_rnn = naive_rnn_reference_2d(x, A, W_B, W_C, W_dt, dt_bias, head_dim)

    max_diff = (out_fused - out_rnn).abs().max().item()
    # A tolerance of 1e-2 is used for strict RNN vs SSD due to compounding rounding
    # differences between seq addition and matrix multiplication in float32/TF32.
    assert max_diff < 1e-2, f"Mathematical deviation from RNN recurrence: {max_diff:.6e}"
