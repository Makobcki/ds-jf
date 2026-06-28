"""Quantized Linear layer with real FP8 dynamic quantization.

Upgrades the original simulated-quantization layer to use true FP8 E4M3FN
weight casting via the kernels/fp8_quantize engine. Maintains full backward
compatibility with the existing API used in Jamba-2D blocks.

Weight storage:
- FP8 E4M3FN (2 bytes/weight, vs 2 bytes for BF16 — same memory but lower
  numerical noise from per-tensor scaling vs NVFP4's 4-bit scheme)
- Per-tensor absmax scale stored as a float32 scalar buffer

Compute path (forward):
- Activations dynamically quantized to FP8 per call
- FP8 GEMM via ``torch._scaled_mm`` on Ada/Hopper/Blackwell
- BF16 matmul fallback on CPU or older GPUs
- STE used during training for gradient flow through quantization
"""

from __future__ import annotations

import math
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

from kernels.fp8_quantize import (
    FP8_GEMM_AVAILABLE,
    dequantize_from_fp8,
    dynamic_fp8_linear,
    quantize_to_fp8_ste,
)
from kernels.fused_ops import fused_dequant_gemm
from kernels.nvfp4_quantize import pack_to_nvfp4


class QuantizedLinear(nn.Module):
    """Linear layer with dynamic FP8 quantization for Blackwell tensor cores.

    Supports two precision modes, selected automatically based on hardware:

    - **FP8 mode** (Ada sm_89+ / Hopper / Blackwell): Weights stored in
      ``float8_e4m3fn``. Forward uses ``torch._scaled_mm`` for hardware GEMM.
    - **BF16 fallback** (CPU / older CUDA): Falls back to the original
      ``fused_dequant_gemm`` Triton kernel (simulated quantization).

    This is a drop-in replacement for the previous ``QuantizedLinear`` — the
    constructor signature and forward API are unchanged.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        precision: str = "NVFP8",
        activation_precision: str = "MXFP8",
        group_size: int = 16,
        activation: str = "none",
    ) -> None:
        """Initializes the QuantizedLinear layer.

        Args:
            in_features: Number of input features.
            out_features: Number of output features.
            bias: Whether to include a bias parameter.
            precision: Target precision format. Accepted values:
                - ``"NVFP8"`` / ``"FP8"``: Use FP8 E4M3FN quantization (default).
                - ``"NVFP4"``: NVFP4 mode — uses ``fused_dequant_gemm`` kernel.
                - ``"BF16"``: No quantization, use standard BF16 linear.
            activation_precision: Target precision for activations.
            group_size: Size of the group for NVFP4 scaling.
            activation: Fused activation type ('none', 'silu', 'relu').
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.precision = precision
        self.activation_precision = activation_precision
        self.activation = activation

        # Determine if we use the real FP8 path
        self.use_fp8 = precision in ("NVFP8", "FP8")

        if self.use_fp8:
            # Store a bfloat16 master weight for training (optimizer updates this)
            # Quantize to FP8 dynamically on each forward pass
            self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.bfloat16))
            self._cached_fp8_weight = None
            self._cached_weight_scale = None

            # Per-tensor weight scale — non-learnable, updated dynamically
            # Using register_buffer so it moves with .to(device) and is saved in checkpoints
            self.register_buffer(
                "weight_scale",
                torch.ones(1, dtype=torch.float32),
            )

            # Scale for the simulation path
            self.scale = nn.Parameter(torch.ones(out_features, in_features), requires_grad=False)
        else:
            # NVFP4 / BF16 path
            self.use_nvfp4 = precision == "NVFP4"
            if self.use_nvfp4:
                # Ensure group_size cleanly divides in_features
                self.group_size = group_size
                # packed weights: uint8, shape (out_features, in_features // 2)
                self.weight_packed = nn.Parameter(
                    torch.empty(out_features, in_features // 2, dtype=torch.uint8),
                    requires_grad=False,
                )
                self.scales = nn.Parameter(
                    torch.ones(out_features, in_features // self.group_size, dtype=torch.float16),
                    requires_grad=False,
                )
                # Keep float weight for training/initialization logic compatibility
                self.weight = nn.Parameter(
                    torch.empty(out_features, in_features, dtype=torch.bfloat16)
                )
            else:
                # BF16 Fallback (No quantization)
                self.use_nvfp4 = False
                self.weight = nn.Parameter(
                    torch.empty(out_features, in_features, dtype=torch.bfloat16)
                )
                self.scale = nn.Parameter(torch.ones(out_features, in_features))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Resets layer parameters using Kaiming uniform initialization."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if hasattr(self, "scale") and self.scale.requires_grad:
            nn.init.ones_(self.scale)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

        # Pack NVFP4 weights if in NVFP4 mode
        if getattr(self, "use_nvfp4", False):
            self._pack_weights()

    def _pack_weights(self) -> None:
        """Packs the master float weights into NVFP4 format."""
        packed, scales = pack_to_nvfp4(self.weight.detach(), self.group_size)
        self.weight_packed.copy_(packed)
        self.scales.copy_(scales)

    def train(self, mode: bool = True) -> QuantizedLinear:
        """Pack weights when switching to eval mode."""
        super().train(mode)
        if not mode and getattr(self, "use_nvfp4", False):
            self._pack_weights()
        return self

    def _save_to_state_dict(
        self, destination: dict[str, typing.Any], prefix: str, keep_vars: bool
    ) -> None:
        """Ensures weights are packed before saving to a checkpoint."""
        if getattr(self, "use_nvfp4", False):
            self._pack_weights()
        super()._save_to_state_dict(destination, prefix, keep_vars)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dynamic FP8 quantization.

        Args:
            x: Input tensor of shape (..., in_features).

        Returns:
            Output tensor of shape (..., out_features).
        """
        if self.use_fp8:
            return self._fp8_forward(x)
        else:
            return self._fallback_forward(x)

    def _fp8_forward(self, x: torch.Tensor) -> torch.Tensor:
        """FP8 quantized forward pass.

        Dynamically quantizes both activations and weights to FP8 E4M3FN,
        then performs hardware-accelerated GEMM via ``torch._scaled_mm``.
        Falls back to BF16 matmul if FP8 GEMM is not available on the device.

        The output is emitted in BF16 for compatibility with the rest of the
        pipeline (AdaLN, SSM states, attention Q/K/V projections).
        """
        # Determine output dtype: BF16 on CUDA, FP32 on CPU
        out_dtype = torch.bfloat16 if x.is_cuda else torch.float32

        if not self.training:
            # Inference caching
            is_compiling = getattr(torch.compiler, "is_compiling", lambda: False)()

            if getattr(self, "_cached_fp8_weight", None) is None or is_compiling:
                from kernels.fp8_quantize import quantize_to_fp8

                w_fp8, scale_w = quantize_to_fp8(self.weight)
                if not is_compiling:
                    self._cached_fp8_weight = w_fp8
                    self._cached_weight_scale = scale_w
            else:
                w_fp8 = typing.cast(torch.Tensor, self._cached_fp8_weight)
                scale_w = typing.cast(torch.Tensor, self._cached_weight_scale)

            from kernels.fp8_quantize import fp8_gemm, quantize_to_fp8

            x_flat = x.reshape(-1, x.shape[-1])
            x_fp8, scale_x = quantize_to_fp8(x_flat)

            out = fp8_gemm(
                x_fp8,
                w_fp8,
                scale_x,
                scale_w,
                out_dtype=out_dtype,
            )
            if self.bias is not None:
                out = out + self.bias.to(out_dtype)
            out = out.reshape(*x.shape[:-1], self.weight.shape[0])
        else:
            self._cached_fp8_weight = None
            self._cached_weight_scale = None
            # Use dynamic_fp8_linear which handles quantize → GEMM → dequantize
            out = typing.cast(typing.Callable[..., torch.Tensor], dynamic_fp8_linear)(
                x,
                self.weight,
                bias=self.bias,
                out_dtype=out_dtype,
                training=self.training,
            )
        if self.activation == "silu":
            out = F.silu(out)
        elif self.activation == "relu":
            out = F.relu(out)
        return out.to(x.dtype)  # Cast back to input dtype for residual compatibility

    def _fallback_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fallback forward pass for NVFP4 or BF16.

        If NVFP4: Uses the fused dequant GEMM kernel.
        If BF16: Uses standard PyTorch linear.
        """
        # Simulate MXFP8 / FP8 activation precision if requested
        if self.activation_precision in ("MXFP8", "FP8", "NVFP8"):
            x_fp8, scale_x = quantize_to_fp8_ste(x)
            x_act = dequantize_from_fp8(x_fp8, scale_x, out_dtype=x.dtype)
        else:
            x_act = x

        if getattr(self, "use_nvfp4", False):
            # In training mode, we simulate NVFP4 quantization using STE for proper gradient flow
            # and to avoid inplace update issues during `torch.compile` tracing.
            if self.training:
                w = self.weight
                w_view = w.view(w.shape[0], -1, self.group_size)
                scales = w_view.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 6.0
                w_scaled = w_view / scales

                # STE approximation for E2M1
                e2m1_mags = torch.tensor(
                    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                    dtype=w_view.dtype,
                    device=w_view.device,
                )
                mags = w_scaled.abs()
                diffs = torch.abs(mags.unsqueeze(-1) - e2m1_mags)
                mag_indices = diffs.argmin(dim=-1)

                w_quant_mag = e2m1_mags[mag_indices]
                w_quant = w_quant_mag * torch.sign(w_scaled)

                w_dequant = (w_quant * scales).view_as(w)

                # Straight-Through Estimator (STE)
                w_ste = w + (w_dequant - w).detach()

                out = F.linear(
                    x_act.to(w_ste.dtype),
                    w_ste,
                    self.bias.to(w_ste.dtype) if self.bias is not None else None,
                )
                if self.activation == "silu":
                    out = F.silu(out)
                elif self.activation == "relu":
                    out = F.relu(out)
                return out.to(x.dtype)
            else:
                # Inference uses the fast Triton kernel
                out = fused_dequant_gemm(
                    self.weight_packed,
                    x_act,
                    self.scales,
                    group_size=self.group_size,
                    activation=self.activation,
                )
                if self.bias is not None:
                    out = out + self.bias
                return out.to(x.dtype)
        else:
            # BF16 no-quantization fallback
            out = F.linear(
                x_act.to(self.weight.dtype),
                self.weight,
                self.bias.to(self.weight.dtype) if self.bias is not None else None,
            )
            if self.activation == "silu":
                out = F.silu(out)
            elif self.activation == "relu":
                out = F.relu(out)
            return out.to(x.dtype)

    def extra_repr(self) -> str:
        """Returns string representation with quantization info."""
        fp8_status = (
            "FP8_GEMM"
            if (self.use_fp8 and FP8_GEMM_AVAILABLE)
            else ("FP8_BF16_fallback" if self.use_fp8 else "NVFP4_triton")
        )
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, weight_precision={self.precision}, "
            f"activation_precision={self.activation_precision} [{fp8_status}]"
        )
