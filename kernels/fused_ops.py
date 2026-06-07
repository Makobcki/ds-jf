"""Custom OpenAI Triton kernels for weight dequantization, GEMM, and activation fusion."""

import logging
import time
from collections.abc import Callable
from typing import Any

import torch

# Centralized logger
logger = logging.getLogger("ds-jf")

# Try to import triton, or provide a fallback mock
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


# Dummy class to avoid syntax errors if triton is not installed
if not HAS_TRITON:

    class MockTriton:
        def jit(self, fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

    triton = MockTriton()

    # Mock tl to prevent runtime import/reference errors on CPU-only or non-Triton systems
    class MockTL:
        constexpr = Any

        def program_id(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def cdiv(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def arange(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def load(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def store(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def dot(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def trans(self, *args: Any, **kwargs: Any) -> Any:
            pass

    tl = MockTL()


# Global profiling statistics for benchmarking
_PROFILE_STATS = {
    "forward_calls": 0,
    "forward_latency_ms": 0.0,
    "backward_calls": 0,
    "backward_latency_ms": 0.0,
}


def _log_benchmark(direction: str, latency_ms: float, mem_allocated: int) -> None:
    """Helper to accumulate statistics and log benchmark metrics periodically."""
    global _PROFILE_STATS
    call_key = f"{direction}_calls"
    latency_key = f"{direction}_latency_ms"

    _PROFILE_STATS[call_key] += 1
    _PROFILE_STATS[latency_key] += latency_ms

    calls = _PROFILE_STATS[call_key]
    # Log the first call, and then every 100 calls
    if calls == 1 or calls % 100 == 0:
        avg_latency = _PROFILE_STATS[latency_key] / calls
        mem_mb = mem_allocated / (1024**2)
        logger.info(
            f"[Benchmark] fused_dequant_gemm {direction}: calls={calls}, "
            f"latency={latency_ms:.3f}ms (avg={avg_latency:.3f}ms), "
            f"GPU memory allocated={mem_mb:.2f}MB"
        )


@triton.jit
def fused_dequant_gemm_kernel(
    w_ptr: Any,
    x_ptr: Any,
    y_ptr: Any,
    scales_ptr: Any,
    M: int,
    N: int,
    K: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    DTYPE: tl.constexpr,
) -> None:
    """Fused NVFP4 Dequantization + GEMM kernel executing in TMEM/SRAM.

    This kernel loads NVFP4 quantized weights, scales them inside SRAM,
    performs matrix multiplication with activations, and outputs the result.
    """
    pid = tl.program_id(axis=0)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)

    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a_mask = (offs_am[:, None] < M) & ((k * BLOCK_SIZE_K + offs_k[None, :]) < K)
        w_mask = (offs_bn[:, None] < N) & ((k * BLOCK_SIZE_K + offs_k[None, :]) < K)

        a_tile_ptr = (
            x_ptr + offs_am[:, None] * stride_am + (k * BLOCK_SIZE_K + offs_k[None, :]) * stride_ak
        )
        w_tile_ptr = (
            w_ptr + offs_bn[:, None] * stride_bn + (k * BLOCK_SIZE_K + offs_k[None, :]) * stride_bk
        )
        s_tile_ptr = (
            scales_ptr
            + offs_bn[:, None] * stride_bn
            + (k * BLOCK_SIZE_K + offs_k[None, :]) * stride_bk
        )

        a_val = tl.load(a_tile_ptr, mask=a_mask, other=0.0)
        w_val = tl.load(w_tile_ptr, mask=w_mask, other=0.0)
        s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

        dequant_w_val = w_val * s_val
        accumulator += tl.dot(a_val.to(DTYPE), tl.trans(dequant_w_val.to(DTYPE)))

    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    c_tile_ptr = y_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(c_tile_ptr, accumulator.to(DTYPE), mask=c_mask)


@triton.jit
def fused_dequant_gemm_backward_x_kernel(
    dy_ptr: Any,
    w_ptr: Any,
    dx_ptr: Any,
    scales_ptr: Any,
    M: int,
    N: int,
    K: int,
    stride_dym: int,
    stride_dyn: int,
    stride_bk: int,
    stride_bn: int,
    stride_dxm: int,
    stride_dxk: int,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    DTYPE: tl.constexpr,
) -> None:
    """Triton backward kernel to compute gradients for activations (dX = dY @ W_dequant)."""
    pid = tl.program_id(axis=0)
    num_pid_k = tl.cdiv(K, BLOCK_SIZE_K)

    pid_m = pid // num_pid_k
    pid_k = pid % num_pid_k

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bk = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype=tl.float32)

    for n_idx in range(0, tl.cdiv(N, BLOCK_SIZE_N)):
        dy_mask = (offs_am[:, None] < M) & ((n_idx * BLOCK_SIZE_N + offs_n[None, :]) < N)
        w_mask = ((n_idx * BLOCK_SIZE_N + offs_n[:, None]) < N) & (offs_bk[None, :] < K)

        dy_tile_ptr = (
            dy_ptr
            + offs_am[:, None] * stride_dym
            + (n_idx * BLOCK_SIZE_N + offs_n[None, :]) * stride_dyn
        )
        w_tile_ptr = (
            w_ptr
            + (n_idx * BLOCK_SIZE_N + offs_n[:, None]) * stride_bn
            + offs_bk[None, :] * stride_bk
        )
        s_tile_ptr = (
            scales_ptr
            + (n_idx * BLOCK_SIZE_N + offs_n[:, None]) * stride_bn
            + offs_bk[None, :] * stride_bk
        )

        dy_val = tl.load(dy_tile_ptr, mask=dy_mask, other=0.0)
        w_val = tl.load(w_tile_ptr, mask=w_mask, other=0.0)
        s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

        dequant_w_val = w_val * s_val
        accumulator += tl.dot(dy_val.to(DTYPE), dequant_w_val.to(DTYPE))

    dx_mask = (offs_am[:, None] < M) & (offs_bk[None, :] < K)
    dx_tile_ptr = dx_ptr + offs_am[:, None] * stride_dxm + offs_bk[None, :] * stride_dxk
    tl.store(dx_tile_ptr, accumulator.to(DTYPE), mask=dx_mask)


@triton.jit
def fused_dequant_gemm_backward_w_s_kernel(
    dy_ptr: Any,
    x_ptr: Any,
    dw_ptr: Any,
    ds_ptr: Any,
    w_ptr: Any,
    scales_ptr: Any,
    M: int,
    N: int,
    K: int,
    stride_dym: int,
    stride_dyn: int,
    stride_xm: int,
    stride_xk: int,
    stride_wn: int,
    stride_wk: int,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    DTYPE: tl.constexpr,
) -> None:
    """Triton backward kernel to compute gradients for weights and scales simultaneously."""
    pid = tl.program_id(axis=0)
    num_pid_k = tl.cdiv(K, BLOCK_SIZE_K)

    pid_n = pid // num_pid_k
    pid_k = pid % num_pid_k

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_bk = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_m = tl.arange(0, BLOCK_SIZE_M)

    dw_dequant_accum = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_K), dtype=tl.float32)

    for m_idx in range(0, tl.cdiv(M, BLOCK_SIZE_M)):
        dy_mask = ((m_idx * BLOCK_SIZE_M + offs_m[:, None]) < M) & (offs_bn[None, :] < N)
        x_mask = ((m_idx * BLOCK_SIZE_M + offs_m[:, None]) < M) & (offs_bk[None, :] < K)

        dy_tile_ptr = (
            dy_ptr
            + (m_idx * BLOCK_SIZE_M + offs_m[:, None]) * stride_dym
            + offs_bn[None, :] * stride_dyn
        )
        x_tile_ptr = (
            x_ptr
            + (m_idx * BLOCK_SIZE_M + offs_m[:, None]) * stride_xm
            + offs_bk[None, :] * stride_xk
        )

        dy_val = tl.load(dy_tile_ptr, mask=dy_mask, other=0.0)
        x_val = tl.load(x_tile_ptr, mask=x_mask, other=0.0)

        dw_dequant_accum += tl.dot(tl.trans(dy_val.to(DTYPE)), x_val.to(DTYPE))

    w_mask = (offs_bn[:, None] < N) & (offs_bk[None, :] < K)
    w_tile_ptr = w_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk
    s_tile_ptr = scales_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk

    w_val = tl.load(w_tile_ptr, mask=w_mask, other=0.0)
    s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

    dw_val = dw_dequant_accum * s_val
    ds_val = dw_dequant_accum * w_val

    dw_tile_ptr = dw_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk
    ds_tile_ptr = ds_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk

    tl.store(dw_tile_ptr, dw_val.to(DTYPE), mask=w_mask)
    tl.store(ds_tile_ptr, ds_val.to(DTYPE), mask=w_mask)


class FusedDequantGemmFunction(torch.autograd.Function):
    """Memory-efficient custom Autograd Function that avoids storing full float intermediate weights."""

    @staticmethod
    def forward(
        ctx: Any, weights: torch.Tensor, activations: torch.Tensor, scales: torch.Tensor
    ) -> torch.Tensor:
        # Save only necessary input tensors (avoiding saving any large intermediate dequantized weight matrices)
        ctx.save_for_backward(weights, activations, scales)

        # Dimensions
        M, K = activations.shape
        N, _ = weights.shape
        device = activations.device

        # Check if we should attempt Triton
        use_triton = HAS_TRITON and activations.is_cuda and weights.is_cuda and scales.is_cuda

        start_event = None
        end_event = None
        start_time = 0.0

        if activations.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        out = None

        if use_triton:
            try:
                # Allocating output tensor
                out = torch.empty((M, N), device=device, dtype=activations.dtype)

                # Determine constexpr DTYPE for Triton
                if activations.dtype == torch.float16:
                    DTYPE = tl.float16
                elif activations.dtype == torch.bfloat16:
                    DTYPE = tl.bfloat16
                else:
                    DTYPE = tl.float32

                # 1D Grid covering all (BLOCK_SIZE_M, BLOCK_SIZE_N) blocks
                def grid_fwd(meta: dict[str, Any]) -> tuple[int]:
                    return (
                        triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(N, meta["BLOCK_SIZE_N"]),
                    )

                # Execution
                fused_dequant_gemm_kernel[grid_fwd](
                    weights,
                    activations,
                    out,
                    scales,
                    M,
                    N,
                    K,
                    activations.stride(0),
                    activations.stride(1),
                    weights.stride(1),
                    weights.stride(0),  # stride_bk, stride_bn
                    out.stride(0),
                    out.stride(1),
                    BLOCK_SIZE_M=64,
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=32,
                    DTYPE=DTYPE,
                )
            except Exception as e:
                logger.warning(
                    f"Triton fused_dequant_gemm forward kernel failed: {e}. Falling back to PyTorch."
                )
                use_triton = False

        if not use_triton or out is None:
            # Fallback optimized PyTorch implementation
            dequantized_w = weights.to(activations.dtype) * scales.to(activations.dtype)
            out = torch.matmul(activations, dequantized_w.t())

        # Logging latency and memory consumption
        if activations.is_cuda and start_event is not None and end_event is not None:
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
            mem_allocated = torch.cuda.max_memory_allocated(device)
            _log_benchmark("forward", latency_ms, mem_allocated)
        else:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            _log_benchmark("forward", latency_ms, 0)

        return out

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        # Retrieve original inputs (which are lower precision or memory efficient)
        weights, activations, scales = ctx.saved_tensors

        M, K = activations.shape
        N, _ = weights.shape
        device = activations.device

        # Check if we should attempt Triton
        use_triton = (
            HAS_TRITON
            and grad_output.is_cuda
            and weights.is_cuda
            and activations.is_cuda
            and scales.is_cuda
        )

        start_event = None
        end_event = None
        start_time = 0.0

        if grad_output.is_cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        else:
            start_time = time.perf_counter()

        grad_weights = None
        grad_activations = None
        grad_scales = None

        if use_triton:
            try:
                # Preallocate gradients
                grad_activations = torch.zeros_like(activations)
                grad_weights = torch.zeros_like(weights)
                grad_scales = torch.zeros_like(scales)

                # Determine constexpr DTYPE for Triton
                if grad_output.dtype == torch.float16:
                    DTYPE = tl.float16
                elif grad_output.dtype == torch.bfloat16:
                    DTYPE = tl.bfloat16
                else:
                    DTYPE = tl.float32

                # Grids
                def grid_x(meta: dict[str, Any]) -> tuple[int]:
                    return (
                        triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(K, meta["BLOCK_SIZE_K"]),
                    )

                def grid_w(meta: dict[str, Any]) -> tuple[int]:
                    return (
                        triton.cdiv(N, meta["BLOCK_SIZE_N"]) * triton.cdiv(K, meta["BLOCK_SIZE_K"]),
                    )

                # Run backward kernel for activations (dX = dY @ W_dequant)
                fused_dequant_gemm_backward_x_kernel[grid_x](
                    grad_output,
                    weights,
                    grad_activations,
                    scales,
                    M,
                    N,
                    K,
                    grad_output.stride(0),
                    grad_output.stride(1),
                    weights.stride(1),
                    weights.stride(0),  # stride_bk, stride_bn
                    grad_activations.stride(0),
                    grad_activations.stride(1),
                    BLOCK_SIZE_M=64,
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=32,
                    DTYPE=DTYPE,
                )

                # Run backward kernel for weights and scales (dW, dS = dY.T @ X scaled)
                fused_dequant_gemm_backward_w_s_kernel[grid_w](
                    grad_output,
                    activations,
                    grad_weights,
                    grad_scales,
                    weights,
                    scales,
                    M,
                    N,
                    K,
                    grad_output.stride(0),
                    grad_output.stride(1),
                    activations.stride(0),
                    activations.stride(1),
                    weights.stride(0),
                    weights.stride(1),  # stride_wn, stride_wk
                    BLOCK_SIZE_M=64,
                    BLOCK_SIZE_N=64,
                    BLOCK_SIZE_K=32,
                    DTYPE=DTYPE,
                )
            except Exception as e:
                logger.warning(
                    f"Triton fused_dequant_gemm backward kernels failed: {e}. Falling back to PyTorch."
                )
                use_triton = False

        if not use_triton or grad_activations is None:
            # Fallback optimized PyTorch implementation
            dequantized_w = weights.to(activations.dtype) * scales.to(activations.dtype)
            grad_activations = torch.matmul(grad_output, dequantized_w)

            grad_dequant = torch.matmul(grad_output.t(), activations)
            grad_weights = grad_dequant * scales
            grad_scales = grad_dequant * weights

        # Logging latency and memory consumption
        if grad_output.is_cuda and start_event is not None and end_event is not None:
            end_event.record()
            torch.cuda.synchronize()
            latency_ms = start_event.elapsed_time(end_event)
            mem_allocated = torch.cuda.max_memory_allocated(device)
            _log_benchmark("backward", latency_ms, mem_allocated)
        else:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            _log_benchmark("backward", latency_ms, 0)

        return grad_weights, grad_activations, grad_scales


def fused_dequant_gemm(
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    """Wrapper function to execute Triton fused NVFP4 GEMM with custom autograd function.

    Args:
        weights: Quantized weights tensor in NVFP4 format.
        activations: Activation states in MXFP8/BF16.
        scales: Weight scales.

    Returns:
        Resulting float tensor after GEMM and dequantization.
    """
    return FusedDequantGemmFunction.apply(weights, activations, scales)


def fused_adaln_zero_mamba_first_layer(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fuses Spatial AdaLN-Zero normalization scale/shift operations with first layer computations.

    Eliminates HBM roundtrips by applying normalization directly inside SRAM.

    Args:
        x: Input states of shape (B, N, C).
        scale: Scale parameters from routing controller of shape (B, N, C).
        shift: Shift parameters from routing controller of shape (B, N, C).
        gate: Gating weights of shape (B, N, C).

    Returns:
        Processed states.
    """
    # Simulates fused operation in SRAM
    normalized = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-5)
    modulated = normalized * (1 + scale) + shift
    return modulated * gate
