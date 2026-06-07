"""Unit tests for GPU kernel fusions and operations (fused dequantization, AdaLN-Zero)."""

import torch

from kernels.fused_ops import fused_adaln_zero_mamba_first_layer


def test_fused_adaln_zero() -> None:
    """Tests the custom fused AdaLN-Zero + first layer operations."""
    batch_size = 2
    seq_len = 256
    dim = 64

    x = torch.randn(batch_size, seq_len, dim)
    scale = torch.randn(batch_size, seq_len, dim)
    shift = torch.randn(batch_size, seq_len, dim)
    gate = torch.randn(batch_size, seq_len, dim)

    out = fused_adaln_zero_mamba_first_layer(x, scale, shift, gate)

    assert out.shape == x.shape, f"Expected shape {x.shape}, got {out.shape}"
    assert not torch.isnan(out).any(), "NaN detected in fused adaln output"


def test_fused_dequant_gemm() -> None:
    """Tests the custom fused dequantization + GEMM operation, including forward/backward and GPU if available."""
    from kernels.fused_ops import fused_dequant_gemm

    # Test on CPU and GPU (if available)
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")

    for device in devices:
        m, n, k = 8, 16, 32

        # Test float32 and float16
        dtypes = [torch.float32]
        if device == "cuda":
            dtypes.append(torch.float16)

        for dtype in dtypes:
            # Inputs requiring grad
            activations = torch.randn(m, k, device=device, dtype=dtype, requires_grad=True)
            weights = torch.randn(n, k, device=device, dtype=dtype, requires_grad=True)
            scales = torch.randn(n, k, device=device, dtype=dtype, requires_grad=True)

            # Reference computation
            dequant_w_ref = weights * scales
            out_ref = activations @ dequant_w_ref.t()

            # Custom fused computation
            out = fused_dequant_gemm(weights, activations, scales)

            assert out.shape == (m, n), f"Expected shape {(m, n)}, got {out.shape}"
            assert not torch.isnan(out).any(), (
                f"NaN detected in fused dequant gemm output on {device}"
            )

            # Verify forward precision
            max_diff_fwd = torch.max(torch.abs(out - out_ref)).item()
            threshold = 2e-2 if device == "cuda" else 1e-3
            assert max_diff_fwd < threshold, (
                f"Forward mismatch: diff={max_diff_fwd} on {device} with {dtype}"
            )

            # Test backward pass
            grad_output = torch.randn(m, n, device=device, dtype=dtype)

            # Reference backward
            out_ref.backward(grad_output)
            grad_act_ref = activations.grad.clone()
            grad_w_ref = weights.grad.clone()
            grad_s_ref = scales.grad.clone()

            # Reset grads
            activations.grad = None
            weights.grad = None
            scales.grad = None

            # Custom backward
            out.backward(grad_output)
            grad_act = activations.grad
            grad_w = weights.grad
            grad_s = scales.grad

            # Verify backward precision
            diff_act = torch.max(torch.abs(grad_act - grad_act_ref)).item()
            diff_w = torch.max(torch.abs(grad_w - grad_w_ref)).item()
            diff_s = torch.max(torch.abs(grad_s - grad_s_ref)).item()

            assert diff_act < threshold, (
                f"Gradient mismatch for activations: diff={diff_act} on {device} with {dtype}"
            )
            assert diff_w < threshold, (
                f"Gradient mismatch for weights: diff={diff_w} on {device} with {dtype}"
            )
            assert diff_s < threshold, (
                f"Gradient mismatch for scales: diff={diff_s} on {device} with {dtype}"
            )
