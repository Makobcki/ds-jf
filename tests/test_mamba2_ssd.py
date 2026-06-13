import pytest
import torch

from models.modules.ssm_mixer import Mamba2DMixer


def naive_ssd_reference(x, dt, A, B, C):
    """Naive sequential implementation of Mamba-2 SSD for reference."""
    dt_soft = torch.nn.functional.softplus(dt)
    A_neg = -torch.exp(A)
    dA = dt_soft * A_neg
    dB = B * dt_soft.unsqueeze(-1)

    batch_size, seq_len, n_heads, head_dim = x.shape
    state_dim = B.shape[-1]

    h = torch.zeros(batch_size, n_heads, state_dim, head_dim, device=x.device, dtype=x.dtype)
    y = torch.zeros_like(x)

    for t in range(seq_len):
        dA_t = torch.exp(dA[:, t, :])  # (Batch, H)
        dB_t = dB[:, t, :, :]  # (Batch, H, N)
        x_t = x[:, t, :, :]  # (Batch, H, P)

        h = dA_t.unsqueeze(-1).unsqueeze(-1) * h + dB_t.unsqueeze(-1) * x_t.unsqueeze(-2)

        C_t = C[:, t, :, :]  # (Batch, H, N)
        y[:, t, :, :] = torch.einsum("bhn,bhnp->bhp", C_t, h)

    return y


@pytest.fixture
def ssd_inputs():
    torch.manual_seed(42)
    batch_size = 2
    seq_len = 128
    n_heads = 4
    head_dim = 16
    state_dim = 8

    x = torch.randn(batch_size, seq_len, n_heads, head_dim, requires_grad=True)
    dt = (torch.randn(batch_size, seq_len, n_heads) * 0.1).requires_grad_(True)
    A = (-torch.rand(n_heads) - 1.0).requires_grad_(True)
    B = (torch.randn(batch_size, seq_len, n_heads, state_dim) * 0.1).requires_grad_(True)
    C = (torch.randn(batch_size, seq_len, n_heads, state_dim) * 0.1).requires_grad_(True)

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


def test_comparison_reference_naive(ssd_inputs):
    """Verify block-semiseparable matmul matches the naive sequential SSD reference."""
    x, dt, A, B, C = ssd_inputs

    # We create a dummy mixer just to access the method
    mixer = Mamba2DMixer(dim=64, ssm_version="ssd", n_heads=4)

    # Run block-semiseparable matmul
    out_block = mixer._block_semiseparable_matmul(x, dt, A, B, C, chunk_size=32)

    # Run naive reference
    out_naive = naive_ssd_reference(x, dt, A, B, C)

    # Compare
    max_diff = (out_block - out_naive).abs().max().item()
    assert max_diff < 1e-4, (
        f"Output mismatch between block and naive implementation: {max_diff:.6e}"
    )


def test_gradient_flow(ssd_inputs):
    """Verify gradients flow correctly through the block-semiseparable matmul."""
    x, dt, A, B, C = ssd_inputs

    mixer = Mamba2DMixer(dim=64, ssm_version="ssd", n_heads=4)
    out_block = mixer._block_semiseparable_matmul(x, dt, A, B, C, chunk_size=32)

    loss = out_block.sum()
    loss.backward()

    for name, tensor in zip(["x", "dt", "A", "B", "C"], [x, dt, A, B, C], strict=True):
        assert tensor.grad is not None, f"Gradient did not flow to {name}"
        assert not torch.isnan(tensor.grad).any(), f"NaN in {name} gradient"
        assert not torch.isinf(tensor.grad).any(), f"Inf in {name} gradient"


def test_forward_backward_numerical_correctness(ssd_inputs):
    """Verify gradients match between block-semiseparable matmul and naive reference."""
    x, dt, A, B, C = ssd_inputs

    # Block path
    x_b, dt_b, A_b, B_b, C_b = [t.clone().detach().requires_grad_(True) for t in [x, dt, A, B, C]]
    mixer = Mamba2DMixer(dim=64, ssm_version="ssd", n_heads=4)
    out_b = mixer._block_semiseparable_matmul(x_b, dt_b, A_b, B_b, C_b, chunk_size=32)
    loss_b = out_b.sum()
    loss_b.backward()

    # Naive path
    x_n, dt_n, A_n, B_n, C_n = [t.clone().detach().requires_grad_(True) for t in [x, dt, A, B, C]]
    out_n = naive_ssd_reference(x_n, dt_n, A_n, B_n, C_n)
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
