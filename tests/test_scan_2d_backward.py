"""Tests for 2D-scan backward kernel correctness and performance.

Verifies that the Triton backward kernel produces identical gradients
to the naive PyTorch reference implementation (naive_ssd_reference_2d).
"""

import pytest
import torch

from kernels.fused_scan_2d import fused_2d_scan_op, naive_ssd_reference_2d


def _make_inputs(
    batch: int = 2,
    H: int = 8,
    W: int = 8,
    inner_dim: int = 64,
    n_heads: int = 4,
    state_dim: int = 16,
    head_dim: int = 8,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor | int]:
    """Creates deterministic test inputs for the 2D scan op."""
    torch.manual_seed(42)
    x = torch.randn(batch, H, W, inner_dim, device=device, dtype=dtype)
    A = torch.randn(n_heads, device=device, dtype=dtype) * 0.1
    W_B = torch.randn(n_heads, state_dim, inner_dim, device=device, dtype=dtype) * 0.01
    W_C = torch.randn(n_heads, state_dim, inner_dim, device=device, dtype=dtype) * 0.01
    W_dt = torch.randn(n_heads, inner_dim, device=device, dtype=dtype) * 0.01
    dt_bias = torch.randn(n_heads, device=device, dtype=dtype) * 0.1
    return {
        "x": x,
        "A": A,
        "W_B": W_B,
        "W_C": W_C,
        "W_dt": W_dt,
        "dt_bias": dt_bias,
        "head_dim": head_dim,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scan_2d_backward_gradient_equivalence():
    """Triton backward must produce gradients matching naive reference autograd."""
    inputs = _make_inputs(batch=2, H=8, W=8, inner_dim=32, n_heads=4, state_dim=16, head_dim=8)

    # --- Triton path ---
    x_t = inputs["x"].clone().requires_grad_(True)
    A_t = inputs["A"].clone().requires_grad_(True)
    W_B_t = inputs["W_B"].clone().requires_grad_(True)
    W_C_t = inputs["W_C"].clone().requires_grad_(True)
    W_dt_t = inputs["W_dt"].clone().requires_grad_(True)
    dt_bias_t = inputs["dt_bias"].clone().requires_grad_(True)

    y_triton = fused_2d_scan_op(x_t, A_t, W_B_t, W_C_t, W_dt_t, dt_bias_t, inputs["head_dim"])
    loss_triton = y_triton.sum()
    loss_triton.backward()

    # --- Naive reference path ---
    x_r = inputs["x"].clone().requires_grad_(True)
    A_r = inputs["A"].clone().requires_grad_(True)
    W_B_r = inputs["W_B"].clone().requires_grad_(True)
    W_C_r = inputs["W_C"].clone().requires_grad_(True)
    W_dt_r = inputs["W_dt"].clone().requires_grad_(True)
    dt_bias_r = inputs["dt_bias"].clone().requires_grad_(True)

    y_ref = naive_ssd_reference_2d(x_r, A_r, W_B_r, W_C_r, W_dt_r, dt_bias_r, inputs["head_dim"])
    loss_ref = y_ref.sum()
    loss_ref.backward()

    # Compare all 6 gradients
    pairs = [
        ("grad_x", x_t.grad, x_r.grad),
        ("grad_A", A_t.grad, A_r.grad),
        ("grad_W_B", W_B_t.grad, W_B_r.grad),
        ("grad_W_C", W_C_t.grad, W_C_r.grad),
        ("grad_W_dt", W_dt_t.grad, W_dt_r.grad),
        ("grad_dt_bias", dt_bias_t.grad, dt_bias_r.grad),
    ]

    for name, g_triton, g_ref in pairs:
        assert g_triton is not None, f"{name}: Triton gradient is None"
        assert g_ref is not None, f"{name}: Reference gradient is None"
        max_diff = (g_triton - g_ref).abs().max().item()
        rel_err = max_diff / (g_ref.abs().max().item() + 1e-8)
        assert rel_err < 0.02, (
            f"{name}: relative error {rel_err:.4f} > 0.02 "
            f"(max_diff={max_diff:.6f}, ref_max={g_ref.abs().max().item():.6f})"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_scan_2d_backward_no_dt_bias():
    """Backward must work correctly when dt_bias is None."""
    inputs = _make_inputs(batch=2, H=8, W=8, inner_dim=32, n_heads=4, state_dim=16, head_dim=8)

    x_t = inputs["x"].clone().requires_grad_(True)
    A_t = inputs["A"].clone().requires_grad_(True)
    W_B_t = inputs["W_B"].clone().requires_grad_(True)
    W_C_t = inputs["W_C"].clone().requires_grad_(True)
    W_dt_t = inputs["W_dt"].clone().requires_grad_(True)

    y = fused_2d_scan_op(x_t, A_t, W_B_t, W_C_t, W_dt_t, None, inputs["head_dim"])
    y.sum().backward()

    # Reference
    x_r = inputs["x"].clone().requires_grad_(True)
    A_r = inputs["A"].clone().requires_grad_(True)
    W_B_r = inputs["W_B"].clone().requires_grad_(True)
    W_C_r = inputs["W_C"].clone().requires_grad_(True)
    W_dt_r = inputs["W_dt"].clone().requires_grad_(True)

    y_ref = naive_ssd_reference_2d(x_r, A_r, W_B_r, W_C_r, W_dt_r, None, inputs["head_dim"])
    y_ref.sum().backward()

    for name, g_t, g_r in [
        ("grad_x", x_t.grad, x_r.grad),
        ("grad_W_B", W_B_t.grad, W_B_r.grad),
    ]:
        assert g_t is not None and g_r is not None
        rel_err = (g_t - g_r).abs().max().item() / (g_r.abs().max().item() + 1e-8)
        assert rel_err < 0.02, f"{name}: relative error {rel_err:.4f}"
