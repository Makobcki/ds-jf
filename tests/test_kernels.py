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
            group_size = 16
            activations = torch.randn(m, k, device=device, dtype=dtype, requires_grad=True)
            weights = torch.randn(n, k, device=device, dtype=dtype, requires_grad=True)
            scales = torch.randn(n, k // group_size, device=device, dtype=dtype, requires_grad=True)

            # Reference computation
            scales_exp = scales.repeat_interleave(group_size, dim=-1)
            dequant_w_ref = weights * scales_exp
            out_ref = activations @ dequant_w_ref.t()

            # Custom fused computation
            out = fused_dequant_gemm(weights, activations, scales, group_size=group_size)

            assert out.shape == (m, n), f"Expected shape {(m, n)}, got {out.shape}"
            assert not torch.isnan(out).any(), (
                f"NaN detected in fused dequant gemm output on {device}"
            )

            # Verify forward precision
            max_diff_fwd = torch.max(torch.abs(out - out_ref)).item()
            threshold = 5e-2 if device == "cuda" else 1e-3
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


def test_fused_dequant_gemm_nvfp4_packed() -> None:
    """Tests backward pass with genuinely packed NVFP4 uint8 weights.

    Ensures the backward kernels correctly unpack nibbles from uint8 bytes
    rather than interpreting them as raw float values.
    """
    from kernels.fused_ops import fused_dequant_gemm
    from kernels.nvfp4_quantize import pack_to_nvfp4, unpack_from_nvfp4

    m, n, k = 8, 16, 128  # K must be divisible by group_size
    group_size = 128

    # Generate reference float weights and pack them
    weight_float = torch.randn(n, k, dtype=torch.float32)
    packed_w, scales = pack_to_nvfp4(weight_float, group_size=group_size)

    assert packed_w.dtype == torch.uint8, f"Expected uint8, got {packed_w.dtype}"
    assert packed_w.shape == (n, k // 2), f"Expected shape {(n, k // 2)}, got {packed_w.shape}"

    # Reference: unpack -> standard matmul
    dequantized_w = unpack_from_nvfp4(
        packed_w, scales, group_size=group_size, out_dtype=torch.float32
    )
    activations = torch.randn(m, k, dtype=torch.float32, requires_grad=True)

    out_ref = activations @ dequantized_w.t()
    grad_output = torch.randn_like(out_ref)
    out_ref.backward(grad_output)
    grad_act_ref = activations.grad.clone()
    activations.grad = None

    # Custom path: passes packed uint8 weights through FusedDequantGemmFunction
    out_custom = fused_dequant_gemm(packed_w.clone(), activations, scales, group_size=group_size)

    assert out_custom.shape == (m, n), f"Expected shape {(m, n)}, got {out_custom.shape}"
    assert not torch.isnan(out_custom).any(), "NaN detected in NVFP4 forward output"

    # Verify forward matches reference
    max_diff_fwd = torch.max(torch.abs(out_custom - out_ref)).item()
    assert max_diff_fwd < 5e-2, f"NVFP4 forward mismatch: diff={max_diff_fwd}"

    # Custom backward
    out_custom.backward(grad_output)
    grad_act_custom = activations.grad

    assert grad_act_custom is not None, "Activation gradient is None after backward"
    assert not torch.isnan(grad_act_custom).any(), "NaN in NVFP4 backward activation gradient"

    # Verify backward matches reference
    max_diff_bwd = torch.max(torch.abs(grad_act_custom - grad_act_ref)).item()
    assert max_diff_bwd < 1e-2, f"NVFP4 backward gradient mismatch: diff={max_diff_bwd}"

    grad_w_custom = packed_w.grad
    grad_s_custom = scales.grad

    # Note: we don't have reference grad for packed_w directly since we unpacked it in the ref.
    # But we can at least check for NaNs/Infs
    if grad_s_custom is not None:
        assert not torch.isnan(grad_s_custom).any(), "NaN in NVFP4 backward scale gradient"
    if grad_w_custom is not None:
        assert not torch.isnan(grad_w_custom).any(), "NaN in NVFP4 backward weight gradient"
