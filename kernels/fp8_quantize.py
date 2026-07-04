"""FP8 Dynamic Quantization Engine for the DS-JF hardware optimization layer.

FP8/FP4 Casting for Blackwell tensor cores:

- Per-tensor absmax dynamic quantization (no calibration required)
- ``torch.float8_e4m3fn`` casting matching NVIDIA's NVFP8 E4M3 format
- ``torch._scaled_mm`` for hardware-accelerated FP8 GEMM
- Straight-Through Estimator (STE) for gradient flow through quantization
- Transparent BF16 fallback on CPU or pre-Ada/Blackwell hardware

All operations are designed to:
- Keep weights in FP8 storage (2x memory reduction vs BF16)
- Accumulate in FP32 for numerical stability
- Emit BF16 outputs for compatibility with the rest of the pipeline
"""

from __future__ import annotations

import logging
import typing

import torch

logger = logging.getLogger("ds-jf.fp8")

# ---------------------------------------------------------------------------
# Hardware capability detection
# ---------------------------------------------------------------------------

# FP8 GEMM via torch._scaled_mm requires Ada (sm_89+) or Blackwell (sm_100+)
# and PyTorch >= 2.1 with CUDA >= 11.8.
_FP8_DTYPE = torch.float8_e4m3fn  # NVIDIA E4M3: range ±448, 8-bit
_FP8_MAX = 448.0  # Max representable value in float8_e4m3fn


def _fp8_gemm_available() -> bool:
    """Returns True if hardware-accelerated FP8 GEMM is available.

    Requires:
    - CUDA device present
    - Compute capability >= 8.9 (Ada Lovelace / Hopper / Blackwell)
    - torch._scaled_mm present (PyTorch >= 2.1)
    """
    if not torch.cuda.is_available():
        return False
    if not hasattr(torch, "_scaled_mm"):
        return False
    cap = torch.cuda.get_device_capability()
    # sm_89 = Ada (RTX 4090), sm_90 = H100, sm_100 = B100/B200
    return cap[0] > 8 or (cap[0] == 8 and cap[1] >= 9)


FP8_GEMM_AVAILABLE = _fp8_gemm_available()


# ---------------------------------------------------------------------------
# Core quantization primitives
# ---------------------------------------------------------------------------


def quantize_to_fp8(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = _FP8_DTYPE,
    scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes a float tensor to FP8 using per-tensor absmax scaling.

    Dynamic quantization: no offline calibration needed. The scale is computed
    on the fly from the absolute maximum of the current tensor, mapping the
    full FP8 range to the data distribution.

    Quantization formula:
        scale = max(|x|) / FP8_MAX
        x_fp8 = clamp(x / scale, -FP8_MAX, FP8_MAX).to(fp8_dtype)

    Args:
        x: Input float tensor (any shape, any float dtype).
        fp8_dtype: Target FP8 dtype. Default: ``torch.float8_e4m3fn`` (E4M3).
        scale: Optional pre-computed scale. If None, computed from absmax of x.

    Returns:
        Tuple of:
            - ``x_fp8``: Quantized tensor in ``fp8_dtype``.
            - ``scale``: Per-tensor scale factor (scalar float32 tensor).
    """
    if scale is None:
        amax = x.abs().max().float()
        # Guard against all-zero tensors
        scale = (amax / 448.0).clamp(min=1e-12)

    # Scale, clamp to FP8 range, cast
    x_scaled = (x.float() / scale).clamp(-448.0, 448.0)
    x_fp8 = x_scaled.to(fp8_dtype)

    return x_fp8, scale


def dequantize_from_fp8(
    x_fp8: torch.Tensor,
    scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantizes an FP8 tensor back to a higher-precision float.

    Args:
        x_fp8: Quantized FP8 tensor.
        scale: Per-tensor scale used during quantization.
        out_dtype: Output dtype. Default: ``torch.bfloat16``.

    Returns:
        Dequantized tensor in ``out_dtype``.
    """
    return x_fp8.to(torch.float32).mul_(scale).to(out_dtype)


def fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Hardware-accelerated FP8 GEMM via ``torch._scaled_mm``.

    Computes: ``out = (a_fp8 @ b_fp8.T) * (scale_a * scale_b)``

    Uses the FP8 tensor cores on Ada/Hopper/Blackwell for maximum throughput.
    Falls back to BF16 matmul on unsupported hardware.

    Args:
        a: Activation tensor in ``torch.float8_e4m3fn``, shape (M, K).
        b: Weight tensor in ``torch.float8_e4m3fn``, shape (N, K).
        scale_a: Per-tensor scale for ``a`` (scalar float32).
        scale_b: Per-tensor scale for ``b`` (scalar float32).
        out_dtype: Output accumulation dtype. Default: ``torch.bfloat16``.

    Returns:
        Output tensor of shape (M, N) in ``out_dtype``.
    """
    if FP8_GEMM_AVAILABLE and a.is_cuda and b.is_cuda:
        try:
            # _scaled_mm: C = A @ B^T, accumulates in FP32, emits out_dtype
            # scale_a and scale_b must be float32 scalars on CUDA
            sa = scale_a.float().cuda() if not scale_a.is_cuda else scale_a.float()
            sb = scale_b.float().cuda() if not scale_b.is_cuda else scale_b.float()

            # _scaled_mm requires row-major contiguous inputs
            a_contig = a if a.is_contiguous() else a.contiguous()
            b_contig = b if b.is_contiguous() else b.contiguous()

            out = torch._scaled_mm(  # type: ignore
                a_contig,
                b_contig.T,
                scale_a=sa,
                scale_b=sb,
                out_dtype=out_dtype,
            )
            return out
        except Exception as e:
            logger.warning("torch._scaled_mm FP8 GEMM failed (%s), falling back to BF16 matmul.", e)

    # BF16 fallback: dequantize both tensors and do standard matmul
    a_dequant = dequantize_from_fp8(a, scale_a, out_dtype=torch.float32)
    b_dequant = dequantize_from_fp8(b, scale_b, out_dtype=torch.float32)
    return torch.matmul(a_dequant, b_dequant.T).to(out_dtype)


# ---------------------------------------------------------------------------
# Straight-Through Estimator for quantization
# ---------------------------------------------------------------------------


try:

    @torch.library.custom_op("ds_jf::quantize_ste", mutates_args=())
    def _quantize_ste_op(
        x: torch.Tensor, fp8_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        amax = x.abs().max().float()
        scale = (amax / 448.0).clamp(min=1e-12)
        x_float = x.float()
        x_float.div_(scale)
        x_float.clamp_(-448.0, 448.0)
        return x_float.to(fp8_dtype), scale

    @_quantize_ste_op.register_fake
    def _quantize_ste_fake(
        x: torch.Tensor, fp8_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(x, dtype=fp8_dtype), torch.empty(
            (), dtype=torch.float32, device=x.device
        )

    def _quantize_ste_backward(
        ctx: typing.Any, grad_fp8: torch.Tensor, grad_scale: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        scale = ctx.saved_tensors[0]
        grad_x = grad_fp8.to(torch.float32)
        grad_x.mul_(scale)
        grad_x = grad_x.to(grad_fp8.dtype if grad_fp8.dtype != _FP8_DTYPE else torch.float32)
        return grad_x, None

    _quantize_ste_op.register_autograd(
        _quantize_ste_backward,  # type: ignore
        setup_context=lambda ctx, inputs, output: ctx.save_for_backward(output[1]),
    )
    HAS_CUSTOM_OP = True
except Exception:
    HAS_CUSTOM_OP = False


class _StraightThroughQuantize(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: typing.Any, x: torch.Tensor, fp8_dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_fp8, scale = quantize_to_fp8(x, fp8_dtype=fp8_dtype)
        ctx.save_for_backward(scale)
        return x_fp8, scale

    @staticmethod
    def backward(
        ctx: typing.Any, grad_fp8: torch.Tensor, grad_scale: torch.Tensor
    ) -> tuple[torch.Tensor, None]:
        (scale,) = ctx.saved_tensors
        grad_x = grad_fp8.to(torch.float32)
        grad_x.mul_(scale)
        grad_x = grad_x.to(grad_fp8.dtype if grad_fp8.dtype != _FP8_DTYPE else torch.float32)
        return grad_x, None


def quantize_to_fp8_ste(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = _FP8_DTYPE,
) -> tuple[torch.Tensor, torch.Tensor]:
    if HAS_CUSTOM_OP:
        return _quantize_ste_op(x, fp8_dtype)
    return _StraightThroughQuantize.apply(x, fp8_dtype)


class _FP8LinearFunction(torch.autograd.Function):
    """Custom autograd Function for FP8 quantized linear operation.

    Forward: quantize activations + weights to FP8, compute GEMM (fast, low-memory).
    Backward: use dequantized float tensors for gradient computation (differentiable).

    This is the standard Quantization-Aware Training (QAT) pattern:
    - Forward uses low-precision (FP8) hardware path
    - Backward uses full-precision (FP32/BF16) path
    - STE applied to the quantization step (gradients flow through)
    """

    @staticmethod
    def forward(
        ctx: typing.Any,
        x: torch.Tensor,  # (M, K) float
        weight: torch.Tensor,  # (N, K) float
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        # Quantize to FP8 for forward GEMM
        x_fp8, scale_x = quantize_to_fp8(x)
        w_fp8, scale_w = quantize_to_fp8(weight)

        # FP8 GEMM (hardware-accelerated on Ada/Blackwell, BF16 fallback otherwise)
        out = fp8_gemm(x_fp8, w_fp8, scale_x, scale_w, out_dtype=out_dtype)

        if bias is not None:
            out = out + bias.to(out_dtype)

        # Save original floats for backward (not FP8 — we need differentiable backward)
        ctx.save_for_backward(x, weight, bias)
        ctx.out_dtype = out_dtype
        return out

    @staticmethod
    def backward(
        ctx: typing.Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        x, weight, bias = ctx.saved_tensors

        # Standard matmul backward (STE: treat quantization as identity)
        # We perform the backward pass in the incoming gradient's dtype (e.g. bfloat16)
        # to utilize fast bf16_s16816gemm TensorCores instead of slow s1688gemm TF32.
        grad_x = torch.matmul(grad_output, weight.to(grad_output.dtype))  # (M, K)
        grad_w = torch.matmul(grad_output.T, x.to(grad_output.dtype))  # (N, K)
        grad_b = grad_output.sum(0) if bias is not None else None

        return grad_x.to(x.dtype), grad_w.to(weight.dtype), grad_b, None


# ---------------------------------------------------------------------------
# Full FP8 linear layer function
# ---------------------------------------------------------------------------


@torch.compiler.allow_in_graph
def dynamic_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    training: bool = False,
) -> torch.Tensor:
    """Performs dynamic FP8 quantized linear transformation.

    Training mode (``training=True``):
        Activations and weights are quantized to FP8 dynamically for the
        FP8 GEMM; backward uses full-precision matmul (standard QAT pattern).

    Inference mode (``training=False``):
        Pure FP8 quantization and GEMM with no autograd overhead.

    Args:
        x: Input activation tensor of shape (..., in_features).
        weight: Weight tensor of shape (out_features, in_features) in any
            float dtype. Will be quantized to FP8 on the fly.
        bias: Optional bias of shape (out_features,).
        out_dtype: Output dtype. Default: ``torch.bfloat16``.
        training: Whether in training mode (enables STE QAT backward).

    Returns:
        Output tensor of shape (..., out_features) in ``out_dtype``.
    """
    orig_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])  # (M, K)

    if training and (x_flat.requires_grad or weight.requires_grad):
        # QAT path: forward=FP8 GEMM, backward=full-precision matmul (STE)
        out = _FP8LinearFunction.apply(x_flat, weight, bias, out_dtype)
    else:
        # Inference path: pure FP8 quantization + GEMM, no autograd
        x_fp8, scale_x = quantize_to_fp8(x_flat)
        w_fp8, scale_w = quantize_to_fp8(weight)
        out = fp8_gemm(x_fp8, w_fp8, scale_x, scale_w, out_dtype=out_dtype)
        if bias is not None:
            out = out + bias.to(out_dtype)

    return out.reshape(*orig_shape[:-1], weight.shape[0])


# ---------------------------------------------------------------------------
# FP8 weight compression utility (for model export / checkpoint size)
# ---------------------------------------------------------------------------


def compress_weight_to_fp8(
    weight: torch.Tensor,
    fp8_dtype: torch.dtype = _FP8_DTYPE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compresses a float weight tensor to FP8 for storage.

    Used to reduce checkpoint size by 2x compared to BF16 weights.
    The original weights can be approximately recovered via
    ``dequantize_from_fp8(w_fp8, scale)``.

    Args:
        weight: Float weight tensor (any shape).
        fp8_dtype: Target FP8 dtype.

    Returns:
        Tuple of:
            - ``w_fp8``: Compressed weight in FP8.
            - ``scale``: Per-tensor scale for reconstruction.
    """
    with torch.no_grad():
        return quantize_to_fp8(weight, fp8_dtype=fp8_dtype)
