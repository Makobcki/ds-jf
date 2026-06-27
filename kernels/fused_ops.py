"""Custom OpenAI Triton kernels for weight dequantization, GEMM, and activation fusion."""

import logging
import typing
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

        def cdiv(self, a: int, b: int) -> int:
            return (a + b - 1) // b

        def next_power_of_2(self, n: int) -> int:
            return 1 << (n - 1).bit_length()

    triton = MockTriton()

    # Mock tl to prevent runtime import/reference errors on CPU-only or non-Triton systems
    class MockTL:
        class constexpr:
            pass

        class float32:
            pass

        class int32:
            pass

        class bfloat16:
            pass

        class float16:
            pass

        class tensor:
            pass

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

        def zeros(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def where(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def sum(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def sqrt(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def exp(self, *args: Any, **kwargs: Any) -> Any:
            pass

        def log(self, *args: Any, **kwargs: Any) -> Any:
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
    w_ptr: tl.tensor,  # type: ignore
    x_ptr: tl.tensor,  # type: ignore
    y_ptr: tl.tensor,  # type: ignore
    scales_ptr: tl.tensor,  # type: ignore
    M: int,
    N: int,
    K: int,
    stride_am: int,
    stride_ak: int,
    stride_bk: int,
    stride_bn: int,
    stride_cm: int,
    stride_cn: int,
    stride_sn: int,
    stride_sk: int,
    BLOCK_SIZE_M: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_N: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_K: tl.constexpr,  # type: ignore
    # type: ignore
    GROUP_SIZE: tl.constexpr,  # type: ignore
    # type: ignore
    DTYPE: tl.constexpr,  # type: ignore
    ACTIVATION: tl.constexpr,  # type: ignore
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

        # k_idx is the absolute K index: (k * BLOCK_SIZE_K + offs_k)
        k_idx = k * BLOCK_SIZE_K + offs_k[None, :]
        w_mask = (offs_bn[:, None] < N) & (k_idx < K)

        # For weights (uint8 packed), two K elements share one byte.
        # k_idx_byte = k_idx // 2
        k_idx_byte = k_idx // 2

        a_tile_ptr = x_ptr + offs_am[:, None] * stride_am + k_idx * stride_ak

        # Load packed weights
        w_tile_ptr = w_ptr + offs_bn[:, None] * stride_bn + k_idx_byte * stride_bk

        # Load scales. Scales are block-wise (group_size)
        # We pass GROUP_SIZE as a constexpr
        k_idx_group = k_idx // GROUP_SIZE
        s_tile_ptr = scales_ptr + offs_bn[:, None] * stride_sn + k_idx_group * stride_sk

        a_val = tl.load(a_tile_ptr, mask=a_mask, other=0.0)
        w_val_packed = tl.load(w_tile_ptr, mask=w_mask, other=0).to(tl.int32)
        s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

        # Unpack:
        # if k_idx % 2 == 0: val = w_val_packed & 0x0F
        # if k_idx % 2 == 1: val = (w_val_packed >> 4) & 0x0F
        is_high_nibble = (k_idx % 2) == 1

        w_val_unpacked = tl.where(is_high_nibble, (w_val_packed >> 4) & 0x0F, w_val_packed & 0x0F)

        # Unpack NVFP4 (E2M1) format
        mag_idx = w_val_unpacked & 0x07
        is_neg = (w_val_unpacked & 0x08) != 0

        w_val_mag = tl.where(mag_idx == 0, 0.0, 0.0)
        w_val_mag = tl.where(mag_idx == 1, 0.5, w_val_mag)
        w_val_mag = tl.where(mag_idx == 2, 1.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 3, 1.5, w_val_mag)
        w_val_mag = tl.where(mag_idx == 4, 2.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 5, 3.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 6, 4.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 7, 6.0, w_val_mag)

        w_val = tl.where(is_neg, -w_val_mag, w_val_mag)

        dequant_w_val = w_val * s_val
        accumulator += tl.dot(a_val.to(DTYPE), tl.trans(dequant_w_val.to(DTYPE)))

    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)

    if ACTIVATION == "silu":
        accumulator = accumulator * tl.sigmoid(accumulator.to(tl.float32))  # pyright: ignore
    elif ACTIVATION == "relu":
        accumulator = tl.where(accumulator > 0, accumulator, 0.0)

    c_tile_ptr = y_ptr + offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(c_tile_ptr, accumulator.to(DTYPE), mask=c_mask)


@triton.jit
def fused_dequant_gemm_backward_x_kernel(
    dy_ptr: tl.tensor,  # type: ignore
    w_ptr: tl.tensor,  # type: ignore
    dx_ptr: tl.tensor,  # type: ignore
    scales_ptr: tl.tensor,  # type: ignore
    M: int,
    N: int,
    K: int,
    stride_dym: int,
    stride_dyn: int,
    stride_bk: int,
    stride_bn: int,
    stride_dxm: int,
    stride_dxk: int,
    stride_sn: int,
    stride_sk: int,
    BLOCK_SIZE_M: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_N: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_K: tl.constexpr,  # type: ignore
    # type: ignore
    GROUP_SIZE: tl.constexpr,  # type: ignore
    # type: ignore
    DTYPE: tl.constexpr,  # type: ignore
) -> None:
    """Triton backward kernel to compute gradients for activations (dX = dY @ W_dequant).

    Loads NVFP4 packed uint8 weights, performs bit-unpacking in SRAM,
    applies group-wise scales, then computes dX = dY @ W_dequant.
    """
    pid = tl.program_id(axis=0)
    num_pid_k = tl.cdiv(K, BLOCK_SIZE_K)

    pid_m = pid // num_pid_k
    pid_k = pid % num_pid_k

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bk = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_N)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_K), dtype=tl.float32)

    for n_idx in range(0, tl.cdiv(N, BLOCK_SIZE_N)):
        n_offs = n_idx * BLOCK_SIZE_N + offs_n
        dy_mask = (offs_am[:, None] < M) & (n_offs[None, :] < N)
        w_mask = (n_offs[:, None] < N) & (offs_bk[None, :] < K)

        dy_tile_ptr = dy_ptr + offs_am[:, None] * stride_dym + n_offs[None, :] * stride_dyn

        # Packed weight pointer: two K elements share one byte
        k_idx_byte = offs_bk[None, :] // 2
        w_tile_ptr = w_ptr + n_offs[:, None] * stride_bn + k_idx_byte * stride_bk

        # Scale pointer: group-wise indexing
        k_idx_group = offs_bk[None, :] // GROUP_SIZE
        s_tile_ptr = scales_ptr + n_offs[:, None] * stride_sn + k_idx_group * stride_sk

        dy_val = tl.load(dy_tile_ptr, mask=dy_mask, other=0.0)
        w_val_packed = tl.load(w_tile_ptr, mask=w_mask, other=0).to(tl.int32)
        s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

        # Unpack nibbles: even k_idx -> low nibble, odd k_idx -> high nibble
        is_high_nibble = (offs_bk[None, :] % 2) == 1
        w_val_unpacked = tl.where(
            is_high_nibble,
            (w_val_packed >> 4) & 0x0F,
            w_val_packed & 0x0F,
        )
        # Unpack NVFP4 (E2M1) format
        mag_idx = w_val_unpacked & 0x07
        is_neg = (w_val_unpacked & 0x08) != 0

        w_val_mag = tl.where(mag_idx == 0, 0.0, 0.0)
        w_val_mag = tl.where(mag_idx == 1, 0.5, w_val_mag)
        w_val_mag = tl.where(mag_idx == 2, 1.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 3, 1.5, w_val_mag)
        w_val_mag = tl.where(mag_idx == 4, 2.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 5, 3.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 6, 4.0, w_val_mag)
        w_val_mag = tl.where(mag_idx == 7, 6.0, w_val_mag)

        w_val = tl.where(is_neg, -w_val_mag, w_val_mag)

        dequant_w_val = w_val * s_val
        accumulator += tl.dot(dy_val.to(DTYPE), dequant_w_val.to(DTYPE))

    dx_mask = (offs_am[:, None] < M) & (offs_bk[None, :] < K)
    dx_tile_ptr = dx_ptr + offs_am[:, None] * stride_dxm + offs_bk[None, :] * stride_dxk
    tl.store(dx_tile_ptr, accumulator.to(DTYPE), mask=dx_mask)


@triton.jit
def fused_dequant_gemm_backward_w_s_kernel(
    dy_ptr: tl.tensor,  # type: ignore
    x_ptr: tl.tensor,  # type: ignore
    dw_ptr: tl.tensor,  # type: ignore
    ds_ptr: tl.tensor,  # type: ignore
    w_ptr: tl.tensor,  # type: ignore
    scales_ptr: tl.tensor,  # type: ignore
    M: int,
    N: int,
    K: int,
    stride_dym: int,
    stride_dyn: int,
    stride_xm: int,
    stride_xk: int,
    stride_wn: int,
    stride_wk: int,
    stride_sn: int,
    stride_sk: int,
    BLOCK_SIZE_M: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_N: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_SIZE_K: tl.constexpr,  # type: ignore
    # type: ignore
    GROUP_SIZE: tl.constexpr,  # type: ignore
    # type: ignore
    DTYPE: tl.constexpr,  # type: ignore
) -> None:
    """Triton backward kernel to compute gradients for weights and scales.

    Loads NVFP4 packed uint8 weights, performs bit-unpacking in SRAM,
    then computes dW and dS from dY^T @ X and the unpacked weight values.
    """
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

    # Load packed weights and unpack nibbles
    w_mask = (offs_bn[:, None] < N) & (offs_bk[None, :] < K)

    k_idx_byte = offs_bk[None, :] // 2
    w_tile_ptr = w_ptr + offs_bn[:, None] * stride_wn + k_idx_byte * stride_wk

    k_idx_group = offs_bk[None, :] // GROUP_SIZE
    s_tile_ptr = scales_ptr + offs_bn[:, None] * stride_sn + k_idx_group * stride_sk

    w_val_packed = tl.load(w_tile_ptr, mask=w_mask, other=0).to(tl.int32)
    s_val = tl.load(s_tile_ptr, mask=w_mask, other=0.0)

    # Unpack: even k_idx -> low nibble, odd k_idx -> high nibble
    is_high_nibble = (offs_bk[None, :] % 2) == 1
    w_val_unpacked = tl.where(
        is_high_nibble,
        (w_val_packed >> 4) & 0x0F,
        w_val_packed & 0x0F,
    )
    # Unpack NVFP4 (E2M1) format
    mag_idx = w_val_unpacked & 0x07
    is_neg = (w_val_unpacked & 0x08) != 0

    w_val_mag = tl.where(mag_idx == 0, 0.0, 0.0)
    w_val_mag = tl.where(mag_idx == 1, 0.5, w_val_mag)
    w_val_mag = tl.where(mag_idx == 2, 1.0, w_val_mag)
    w_val_mag = tl.where(mag_idx == 3, 1.5, w_val_mag)
    w_val_mag = tl.where(mag_idx == 4, 2.0, w_val_mag)
    w_val_mag = tl.where(mag_idx == 5, 3.0, w_val_mag)
    w_val_mag = tl.where(mag_idx == 6, 4.0, w_val_mag)
    w_val_mag = tl.where(mag_idx == 7, 6.0, w_val_mag)

    w_val = tl.where(is_neg, -w_val_mag, w_val_mag)

    # dW = dW_dequant_accum * scale  (gradient w.r.t. unpacked integer weights)
    # dS = dW_dequant_accum * w_val  (gradient w.r.t. group scales)
    dw_val = dw_dequant_accum * s_val
    ds_val = dw_dequant_accum * w_val

    dw_tile_ptr = dw_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk
    ds_tile_ptr = ds_ptr + offs_bn[:, None] * stride_wn + offs_bk[None, :] * stride_wk

    tl.store(dw_tile_ptr, dw_val.to(DTYPE), mask=w_mask)
    tl.store(ds_tile_ptr, ds_val.to(DTYPE), mask=w_mask)


@torch.library.custom_op("ds_jf::fused_dequant_gemm_op", mutates_args=())
def fused_dequant_gemm_op(
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    activation: str = "none",
) -> torch.Tensor:
    print(f"DEBUG: group_size in op = {group_size}")
    orig_shape = activations.shape
    if activations.ndim != 2:
        activations_flat = activations.reshape(-1, orig_shape[-1])
    else:
        activations_flat = activations

    M, K = activations_flat.shape
    N, _ = weights.shape
    device = activations_flat.device

    use_triton = (
        HAS_TRITON
        and activations_flat.is_cuda
        and weights.is_cuda
        and scales.is_cuda
        and weights.dtype == torch.uint8
    )

    out = None

    if use_triton:
        try:
            out = torch.empty((M, N), device=device, dtype=activations_flat.dtype)

            if activations_flat.dtype == torch.float16:
                DTYPE = tl.float16
            elif activations_flat.dtype == torch.bfloat16:
                DTYPE = tl.bfloat16
            else:
                DTYPE = tl.float32

            def grid_fwd(meta: dict[str, Any]) -> tuple[typing.Any, ...]:
                return (
                    triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(N, meta["BLOCK_SIZE_N"]),
                )

            fused_dequant_gemm_kernel[grid_fwd](  # type: ignore
                weights,
                activations_flat,
                out,
                scales,
                M,
                N,
                K,
                activations_flat.stride(0),
                activations_flat.stride(1),
                weights.stride(1),
                weights.stride(0),
                out.stride(0),
                out.stride(1),
                scales.stride(0),
                scales.stride(1),
                BLOCK_SIZE_M=128,
                BLOCK_SIZE_N=128,
                BLOCK_SIZE_K=64,
                GROUP_SIZE=group_size,
                DTYPE=DTYPE,
                ACTIVATION=activation,
            )
        except Exception as e:
            logger.warning(
                f"Triton fused_dequant_gemm forward kernel failed: {e}. Falling back to PyTorch."
            )
            use_triton = False

    if not use_triton or out is None:
        if weights.dtype == torch.uint8:
            from kernels.nvfp4_quantize import unpack_from_nvfp4

            dequantized_w = unpack_from_nvfp4(
                weights, scales, group_size, out_dtype=activations_flat.dtype
            )
        else:
            scales_exp = scales.repeat_interleave(group_size, dim=-1)
            dequantized_w = weights.to(activations_flat.dtype) * scales_exp.to(
                activations_flat.dtype
            )
        out = torch.matmul(activations_flat, dequantized_w.t())
        if activation == "silu":
            out = torch.nn.functional.silu(out)
        elif activation == "relu":
            out = torch.nn.functional.relu(out)

    if len(orig_shape) != 2:
        out = out.reshape(*orig_shape[:-1], N).clone()

    return out


@fused_dequant_gemm_op.register_fake
def _fused_dequant_gemm_fake(
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    activation: str = "none",
) -> torch.Tensor:
    orig_shape = activations.shape
    N = weights.shape[0]
    out_shape = list(orig_shape[:-1]) + [N]
    return torch.empty(out_shape, dtype=activations.dtype, device=activations.device)


@torch.compiler.disable
def _run_dequant_gemm_backward(
    grad_output: torch.Tensor,
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
    activation: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig_shape = activations.shape

    if len(orig_shape) != 2:
        activations_flat = activations.reshape(-1, orig_shape[-1])
        grad_output_flat = grad_output.reshape(-1, grad_output.shape[-1])
    else:
        activations_flat = activations
        grad_output_flat = grad_output

    M, K = activations_flat.shape
    N, _ = weights.shape

    HAS_TRITON = True
    import triton
    import triton.language as tl

    from kernels.fused_ops import (
        fused_dequant_gemm_backward_w_s_kernel,
        fused_dequant_gemm_backward_x_kernel,
    )

    use_triton = (
        HAS_TRITON
        and grad_output_flat.is_cuda
        and weights.is_cuda
        and activations_flat.is_cuda
        and scales.is_cuda
        and weights.dtype == torch.uint8
        and activation == "none"
    )

    grad_weights = torch.empty_like(weights)
    grad_activations = torch.empty_like(activations_flat)
    grad_scales = torch.empty_like(scales)

    if use_triton:
        try:
            grad_activations.zero_()

            if grad_output_flat.dtype == torch.float16:
                DTYPE = tl.float16
            elif grad_output_flat.dtype == torch.bfloat16:
                DTYPE = tl.bfloat16
            else:
                DTYPE = tl.float32

            def grid_x(meta: dict) -> tuple[typing.Any, ...]:
                return (
                    triton.cdiv(M, meta["BLOCK_SIZE_M"]) * triton.cdiv(K, meta["BLOCK_SIZE_K"]),
                )

            fused_dequant_gemm_backward_x_kernel[grid_x](  # type: ignore
                grad_output_flat,
                weights,
                grad_activations,
                scales,
                M,
                N,
                K,
                grad_output_flat.stride(0),
                grad_output_flat.stride(1),
                weights.stride(1),
                weights.stride(0),
                grad_activations.stride(0),
                grad_activations.stride(1),
                scales.stride(0),
                scales.stride(1),
                BLOCK_SIZE_M=64,
                BLOCK_SIZE_N=64,
                BLOCK_SIZE_K=32,
                GROUP_SIZE=group_size,
                DTYPE=DTYPE,
            )

            grad_weights.zero_()
            grad_scales.zero_()

            def grid_w(meta: dict) -> tuple[typing.Any, ...]:
                return (
                    triton.cdiv(N, meta["BLOCK_SIZE_N"]) * triton.cdiv(K, meta["BLOCK_SIZE_K"]),
                )

            fused_dequant_gemm_backward_w_s_kernel[grid_w](  # type: ignore
                grad_output_flat,
                activations_flat,
                grad_weights,
                grad_scales,
                weights,
                scales,
                M,
                N,
                K,
                grad_output_flat.stride(0),
                grad_output_flat.stride(1),
                activations_flat.stride(0),
                activations_flat.stride(1),
                weights.stride(0),
                weights.stride(1),
                scales.stride(0),
                scales.stride(1),
                BLOCK_SIZE_M=32,
                BLOCK_SIZE_N=32,
                BLOCK_SIZE_K=32,
                GROUP_SIZE=group_size,
                DTYPE=DTYPE,
            )
            if len(orig_shape) != 2:
                grad_activations = grad_activations.reshape(orig_shape)
            return grad_weights, grad_activations, grad_scales

        except Exception:
            pass

    from kernels.nvfp4_quantize import unpack_from_nvfp4

    if weights.dtype == torch.uint8:
        from kernels.nvfp4_quantize import unpack_from_nvfp4

        weights_fp32 = unpack_from_nvfp4(weights, scales, group_size).to(activations.dtype)
    else:
        scales_exp = scales.repeat_interleave(group_size, dim=-1).to(activations.dtype)
        weights_fp32 = weights.to(activations.dtype) * scales_exp

    grad_activations_matmul = torch.matmul(grad_output_flat, weights_fp32)
    grad_dequant = torch.matmul(grad_output_flat.t(), activations_flat)

    scales_exp = scales.repeat_interleave(group_size, dim=-1).to(activations_flat.dtype)
    grad_weights = grad_dequant * scales_exp

    if weights.dtype == torch.uint8:
        grad_scales = (grad_dequant * weights_fp32).view(N, -1, group_size).sum(dim=-1) / scales.to(
            activations_flat.dtype
        ).clamp(min=1e-12)
    else:
        grad_scales = (
            (grad_dequant * weights.to(activations_flat.dtype)).view(N, -1, group_size).sum(dim=-1)
        )

    if len(orig_shape) != 2:
        grad_activations_matmul = grad_activations_matmul.reshape(orig_shape)

    return grad_weights, grad_activations_matmul, grad_scales


def _fused_dequant_gemm_backward(
    ctx: typing.Any, grad_output: torch.Tensor
) -> tuple[typing.Any, ...]:
    weights, activations, scales = ctx.saved_tensors
    group_size = ctx.group_size
    activation = ctx.activation

    gw, ga, gs = _run_dequant_gemm_backward(  # type: ignore
        grad_output, weights, activations, scales, group_size, activation
    )
    return gw, ga, gs, None, None


def _setup_context(ctx: typing.Any, inputs: tuple, output: typing.Any) -> None:
    weights, activations, scales, group_size, activation = inputs
    ctx.save_for_backward(weights, activations, scales)
    ctx.group_size = group_size
    ctx.activation = activation


fused_dequant_gemm_op.register_autograd(
    _fused_dequant_gemm_backward,
    setup_context=_setup_context,
)


@torch.compiler.allow_in_graph
def fused_dequant_gemm(
    weights: torch.Tensor,
    activations: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    activation: str = "none",
) -> torch.Tensor:
    """Computes a fused NVFP4/quantized matrix multiplication.

    Args:
        weights: Quantized weights (uint8).
        activations: Float16/BFloat16 activation tensor.
        scales: Scale factors.
        group_size: Quantization block size.
        activation: Optional fused activation function ('none', 'silu', 'relu').

    Returns:
        The resulting GEMM output in the dtype of the activations.
    """
    return fused_dequant_gemm_op(weights, activations, scales, group_size, activation)


@triton.jit
def _fused_adaln_zero_fwd_kernel(
    x_ptr: tl.tensor,  # type: ignore
    scale_ptr: tl.tensor,  # type: ignore
    shift_ptr: tl.tensor,  # type: ignore
    gate_ptr: tl.tensor,  # type: ignore
    out_ptr: tl.tensor,  # type: ignore
    mean_ptr: tl.tensor,  # type: ignore
    rstd_ptr: tl.tensor,  # type: ignore
    stride_x: int,
    stride_s: int,
    stride_sh: int,
    stride_g: int,
    stride_o: int,
    C: int,
    eps: float,
    HAS_GATE: tl.constexpr,  # type: ignore
    BLOCK_SIZE: tl.constexpr,  # type: ignore
    # type: ignore
) -> None:
    """Triton forward kernel for Fused AdaLN-Zero + Gating.

    Computes LayerNorm, scaling, shifting, and gating entirely in SRAM.

    Args:
        x_ptr: Pointer to input tensor of shape (M, C).
        scale_ptr: Pointer to scale tensor of shape (M, C).
        shift_ptr: Pointer to shift tensor of shape (M, C).
        gate_ptr: Pointer to gate tensor of shape (M, C).
        out_ptr: Pointer to output tensor of shape (M, C).
        mean_ptr: Pointer to store row means of shape (M,).
        rstd_ptr: Pointer to store row reciprocal standard deviations of shape (M,).
        stride_x: Row stride for x.
        stride_s: Row stride for scale.
        stride_sh: Row stride for shift.
        stride_g: Row stride for gate.
        stride_o: Row stride for out.
        C: Feature dimension size (number of columns).
        eps: Epsilon value for numerical stability in variance calculation.
        HAS_GATE: Whether to apply gating.
        BLOCK_SIZE: Size of the block (must be >= C, power of 2).
    """
    row_idx = tl.program_id(0)

    # Calculate pointers for the current row
    x_row_ptr = x_ptr + row_idx * stride_x
    s_row_ptr = scale_ptr + row_idx * stride_s
    sh_row_ptr = shift_ptr + row_idx * stride_sh
    g_row_ptr = gate_ptr + row_idx * stride_g
    o_row_ptr = out_ptr + row_idx * stride_o

    # Load data for the row
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < C

    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(s_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(sh_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(g_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    # Compute Mean
    mean = tl.sum(x, axis=0) / C

    # Compute Variance
    x_centered = tl.where(mask, x - mean, 0.0)
    var = tl.sum(x_centered * x_centered, axis=0) / C

    # Compute RSTD
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize
    x_norm = x_centered * rstd

    # Modulate
    x_mod = x_norm * (1.0 + scale) + shift

    # Gate
    out = x_mod * gate if HAS_GATE else x_mod

    # Store results
    tl.store(o_row_ptr + col_offsets, out, mask=mask)
    tl.store(mean_ptr + row_idx, mean)
    tl.store(rstd_ptr + row_idx, rstd)


@triton.jit
def _fused_adaln_zero_bwd_kernel(
    dout_ptr: tl.tensor,  # type: ignore
    x_ptr: tl.tensor,  # type: ignore
    scale_ptr: tl.tensor,  # type: ignore
    shift_ptr: tl.tensor,  # type: ignore
    gate_ptr: tl.tensor,  # type: ignore
    mean_ptr: tl.tensor,  # type: ignore
    rstd_ptr: tl.tensor,  # type: ignore
    dx_ptr: tl.tensor,  # type: ignore
    dscale_ptr: tl.tensor,  # type: ignore
    dshift_ptr: tl.tensor,  # type: ignore
    dgate_ptr: tl.tensor,  # type: ignore
    stride_dout: int,
    stride_x: int,
    stride_s: int,
    stride_sh: int,
    stride_g: int,
    stride_dx: int,
    stride_ds: int,
    stride_dsh: int,
    stride_dg: int,
    C: int,
    HAS_GATE: tl.constexpr,  # pyright: ignore
    BLOCK_SIZE: tl.constexpr,  # type: ignore
    # type: ignore
) -> None:
    """Triton backward kernel for Fused AdaLN-Zero + Gating.

    Recomputes intermediate states from saved variables and computes gradients
    with respect to x, scale, shift, and gate in SRAM.

    Args:
        dout_ptr: Pointer to upstream gradient tensor of shape (M, C).
        x_ptr: Pointer to input tensor of shape (M, C).
        scale_ptr: Pointer to scale tensor of shape (M, C).
        shift_ptr: Pointer to shift tensor of shape (M, C).
        gate_ptr: Pointer to gate tensor of shape (M, C).
        mean_ptr: Pointer to saved row means of shape (M,).
        rstd_ptr: Pointer to saved row reciprocal standard deviations of shape (M,).
        dx_ptr: Pointer to store x gradient tensor of shape (M, C).
        dscale_ptr: Pointer to store scale gradient tensor of shape (M, C).
        dshift_ptr: Pointer to store shift gradient tensor of shape (M, C).
        dgate_ptr: Pointer to store gate gradient tensor of shape (M, C).
        stride_dout: Row stride for dout.
        stride_x: Row stride for x.
        stride_s: Row stride for scale.
        stride_sh: Row stride for shift.
        stride_g: Row stride for gate.
        stride_dx: Row stride for dx.
        stride_ds: Row stride for dscale.
        stride_dsh: Row stride for dshift.
        stride_dg: Row stride for dgate.
        C: Feature dimension size (number of columns).
        HAS_GATE: Whether to apply gating.
        BLOCK_SIZE: Size of the block (must be >= C, power of 2).
    """
    row_idx = tl.program_id(0)

    # Row pointers
    dout_row_ptr = dout_ptr + row_idx * stride_dout
    x_row_ptr = x_ptr + row_idx * stride_x
    s_row_ptr = scale_ptr + row_idx * stride_s
    sh_row_ptr = shift_ptr + row_idx * stride_sh
    g_row_ptr = gate_ptr + row_idx * stride_g

    dx_row_ptr = dx_ptr + row_idx * stride_dx
    dscale_row_ptr = dscale_ptr + row_idx * stride_ds
    dshift_row_ptr = dshift_ptr + row_idx * stride_dsh
    dgate_row_ptr = dgate_ptr + row_idx * stride_dg

    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < C

    # Load forward saved variables
    dout = tl.load(dout_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(s_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_GATE:
        gate = tl.load(g_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

    mean = tl.load(mean_ptr + row_idx)
    rstd = tl.load(rstd_ptr + row_idx)

    # Recompute intermediate states
    x_norm = (x - mean) * rstd
    x_mod = x_norm * (1.0 + scale)
    # The shift cancels out when taking derivatives w.r.t x, scale, shift (not used in x_mod for dgate)
    # Actually, for dgate, we need full x_mod:
    shift = tl.load(sh_row_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
    x_mod_full = x_mod + shift

    # Gradients w.r.t Gate
    if HAS_GATE:
        dgate = x_mod_full * dout
        dmod = dout * gate
    else:
        dmod = dout

    # Gradients w.r.t Shift and Scale
    dshift = dmod
    dscale = x_norm * dmod

    # Gradients w.r.t normalized x
    dnorm = dmod * (1.0 + scale)

    # LayerNorm backward pass
    sum_dnorm = tl.sum(dnorm, axis=0)
    sum_dnorm_xnorm = tl.sum(dnorm * x_norm, axis=0)

    dx = rstd / C * (C * dnorm - sum_dnorm - x_norm * sum_dnorm_xnorm)

    # Store gradients
    tl.store(dx_row_ptr + col_offsets, dx, mask=mask)
    tl.store(dscale_row_ptr + col_offsets, dscale, mask=mask)
    tl.store(dshift_row_ptr + col_offsets, dshift, mask=mask)
    if HAS_GATE:
        tl.store(dgate_row_ptr + col_offsets, dgate, mask=mask)


@triton.jit
def _fused_adaln_zero_gemm_fwd_kernel(
    x_ptr: tl.tensor,  # type: ignore
    scale_ptr: tl.tensor,  # type: ignore
    shift_ptr: tl.tensor,  # type: ignore
    gate_ptr: tl.tensor,  # type: ignore
    w_ptr: tl.tensor,  # type: ignore
    b_ptr: tl.tensor,  # type: ignore
    out_ptr: tl.tensor,  # type: ignore
    mean_ptr: tl.tensor,  # type: ignore
    rstd_ptr: tl.tensor,  # type: ignore
    stride_xm: int,
    stride_xc: int,
    stride_sm: int,
    stride_sc: int,
    stride_shm: int,
    stride_shc: int,
    stride_gm: int,
    stride_gc: int,
    stride_wn: int,
    stride_wc: int,
    stride_om: int,
    stride_on: int,
    M: int,
    N: int,
    C: int,
    eps: float,
    HAS_BIAS: tl.constexpr,  # type: ignore
    HAS_GATE: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_M: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_N: tl.constexpr,  # type: ignore
    # type: ignore
    BLOCK_K: tl.constexpr,  # type: ignore
    # type: ignore
) -> None:
    """Triton forward kernel for Fused AdaLN-Zero + Gating + GEMM."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M

    # PASS 1: Compute mean and variance
    mean = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, C, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < C
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xc
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        mean += tl.sum(x, axis=1)
    mean = mean / C

    var = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, C, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < C
        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xc
        x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
        x_centered = tl.where(mask_k[None, :], x - mean[:, None], 0.0)
        var += tl.sum(x_centered * x_centered, axis=1)
    var = var / C
    rstd = 1.0 / tl.sqrt(var + eps)

    if pid_n == 0:
        tl.store(mean_ptr + offs_m, mean, mask=mask_m)
        tl.store(rstd_ptr + offs_m, rstd, mask=mask_m)

    # PASS 2: Compute AdaLN and GEMM
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, C, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        mask_k = offs_k < C
        mask_mk = mask_m[:, None] & mask_k[None, :]
        mask_nk = mask_n[:, None] & mask_k[None, :]

        x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xc
        s_ptrs = scale_ptr + offs_m[:, None] * stride_sm + offs_k[None, :] * stride_sc
        sh_ptrs = shift_ptr + offs_m[:, None] * stride_shm + offs_k[None, :] * stride_shc
        g_ptrs = gate_ptr + offs_m[:, None] * stride_gm + offs_k[None, :] * stride_gc

        x = tl.load(x_ptrs, mask=mask_mk, other=0.0).to(tl.float32)
        scale = tl.load(s_ptrs, mask=mask_mk, other=0.0).to(tl.float32)
        shift = tl.load(sh_ptrs, mask=mask_mk, other=0.0).to(tl.float32)
        if HAS_GATE:
            gate = tl.load(g_ptrs, mask=mask_mk, other=0.0).to(tl.float32)

        x_norm = (x - mean[:, None]) * rstd[:, None]
        x_mod = x_norm * (1.0 + scale) + shift
        x_out = x_mod * gate if HAS_GATE else x_mod

        w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wc
        w = tl.load(w_ptrs, mask=mask_nk, other=0.0)  # (BLOCK_N, BLOCK_K)

        acc += tl.dot(x_out.to(w_ptr.dtype.element_ty), tl.trans(w))

    if HAS_BIAS:
        b_ptrs = b_ptr + offs_n
        b = tl.load(b_ptrs, mask=mask_n, other=0.0)
        acc += b[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(w_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@torch.library.custom_op("ds_jf::fused_adaln_zero_op", mutates_args=())
def fused_adaln_zero_op(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        eps = 1e-5
        x_fp32 = x.float()
        normalized = (x_fp32 - x_fp32.mean(dim=-1, keepdim=True)) / (
            x_fp32.std(dim=-1, keepdim=True, unbiased=False) + eps
        )
        normalized = normalized.to(x.dtype)
        modulated = normalized * (1 + scale) + shift
        out = modulated * gate if gate is not None else modulated
        if weight is not None:
            out = torch.nn.functional.linear(out, weight, bias)
        return out

    orig_shape = x.shape
    x_flat = x.view(-1, orig_shape[-1])
    scale_flat = scale.view(-1, orig_shape[-1])
    shift_flat = shift.view(-1, orig_shape[-1])
    gate_flat = gate.view(-1, orig_shape[-1]) if gate is not None else x_flat

    M, C = x_flat.shape
    eps = 1e-5

    use_triton = HAS_TRITON and x.is_cuda and scale.is_cuda and shift.is_cuda
    if gate is not None:
        use_triton = use_triton and gate.is_cuda

    out_flat = None

    if use_triton:
        try:
            mean = torch.empty(M, device=x.device, dtype=torch.float32)
            rstd = torch.empty(M, device=x.device, dtype=torch.float32)

            if weight is not None:
                N = weight.shape[0]
                out_flat = torch.empty((M, N), device=x.device, dtype=x.dtype)

                def grid_gemm(meta: dict) -> tuple[typing.Any, ...]:
                    return (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]))

                w_triton = weight

                _fused_adaln_zero_gemm_fwd_kernel[grid_gemm](  # type: ignore
                    x_flat,
                    scale_flat,
                    shift_flat,
                    gate_flat,
                    w_triton,
                    bias if bias is not None else w_triton,
                    out_flat,
                    mean,
                    rstd,
                    x_flat.stride(0),
                    x_flat.stride(1),
                    scale_flat.stride(0),
                    scale_flat.stride(1),
                    shift_flat.stride(0),
                    shift_flat.stride(1),
                    gate_flat.stride(0),
                    gate_flat.stride(1),
                    w_triton.stride(0),
                    w_triton.stride(1),
                    out_flat.stride(0),
                    out_flat.stride(1),
                    M,
                    N,
                    C,
                    eps,
                    HAS_BIAS=(bias is not None),
                    HAS_GATE=(gate is not None),
                    BLOCK_M=64,
                    BLOCK_N=64,
                    BLOCK_K=32,
                )
                out_shape = list(orig_shape)
                out_shape[-1] = N
            else:
                out_flat = torch.empty_like(x_flat)
                BLOCK_SIZE = triton.next_power_of_2(C)

                def grid(meta: dict) -> tuple[typing.Any, ...]:
                    return (M,)

                _fused_adaln_zero_fwd_kernel[grid](  # type: ignore
                    x_flat,
                    scale_flat,
                    shift_flat,
                    gate_flat,
                    out_flat,
                    mean,
                    rstd,
                    x_flat.stride(0),
                    scale_flat.stride(0),
                    shift_flat.stride(0),
                    gate_flat.stride(0),
                    out_flat.stride(0),
                    C,
                    eps,
                    HAS_GATE=(gate is not None),
                    BLOCK_SIZE=BLOCK_SIZE,
                )
                out_shape = orig_shape

            return out_flat.view(*out_shape).clone()
        except Exception as e:
            logger.warning(f"Triton AdaLN fwd failed: {e}. Falling back to PyTorch.")
            use_triton = False

    if not use_triton or out_flat is None:
        normalized = (x - x.mean(dim=-1, keepdim=True)) / (
            x.std(dim=-1, keepdim=True, unbiased=False) + eps
        )
        modulated = normalized * (1 + scale) + shift
        out = modulated * gate if gate is not None else modulated
        if weight is not None:
            out = torch.nn.functional.linear(out, weight, bias)
        return out
    raise RuntimeError("Unreachable")


@fused_adaln_zero_op.register_fake
def _fused_adaln_zero_fake(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_shape = x.shape
    if weight is not None:
        out_shape = list(orig_shape)
        out_shape[-1] = weight.shape[0]
        return torch.empty(out_shape, dtype=x.dtype, device=x.device)
    return torch.empty_like(x)


@torch.compiler.disable
def _run_adaln_backward_with_autograd(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    eps = 1e-5
    with torch.enable_grad():
        x_ = x.detach().requires_grad_(True)
        scale_ = scale.detach().requires_grad_(True)
        shift_ = shift.detach().requires_grad_(True)
        gate_ = gate.detach().requires_grad_(True) if gate is not None else None
        weight_ = weight.detach().requires_grad_(True) if weight is not None else None
        bias_ = bias.detach().requires_grad_(True) if bias is not None else None

        x_fp32 = x_.float()
        normalized = (x_fp32 - x_fp32.mean(dim=-1, keepdim=True)) / (
            x_fp32.std(dim=-1, keepdim=True, unbiased=False) + eps
        )
        normalized = normalized.to(x_.dtype)
        modulated = normalized * (1 + scale_) + shift_
        out = modulated * gate_ if gate_ is not None else modulated

        if weight_ is not None:
            out = torch.nn.functional.linear(out, weight_, bias_)

        inputs = [x_, scale_, shift_]
        if gate_ is not None:
            inputs.append(gate_)
        if weight_ is not None:
            inputs.append(weight_)
        if bias_ is not None:
            inputs.append(bias_)

        grads = torch.autograd.grad(out, inputs, grad_outputs=grad_output)

        gx, gs, gsh = grads[0], grads[1], grads[2]
        idx = 3
        gg = grads[idx] if gate_ is not None else None
        idx += 1 if gate_ is not None else 0
        gw = grads[idx] if weight_ is not None else None
        idx += 1 if weight_ is not None else 0
        gb = grads[idx] if bias_ is not None else None

    return gx, gs, gsh, gg, gw, gb


def _fused_adaln_zero_backward(
    ctx: typing.Any, grad_output: torch.Tensor
) -> tuple[typing.Any, ...]:
    x, scale, shift, gate, weight, bias = ctx.saved_tensors

    return _run_adaln_backward_with_autograd(grad_output, x, scale, shift, gate, weight, bias)


def _setup_context_adaln(ctx: typing.Any, inputs: tuple, output: typing.Any) -> None:
    x, scale, shift, gate, weight, bias = inputs
    ctx.save_for_backward(x, scale, shift, gate, weight, bias)


fused_adaln_zero_op.register_autograd(
    _fused_adaln_zero_backward,
    setup_context=_setup_context_adaln,
)


@torch.compiler.allow_in_graph
def fused_adaln_zero_mamba_first_layer(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    gate: torch.Tensor | None = None,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuses Spatial AdaLN-Zero normalization scale/shift operations with first layer computations.

    Eliminates HBM roundtrips by applying normalization directly inside SRAM via a custom Triton kernel.

    Args:
        x: Input states of shape (B, N, C).
        scale: Scale parameters from routing controller of shape (B, N, C).
        shift: Shift parameters from routing controller of shape (B, N, C).
        gate: Gating weights of shape (B, N, C).
        weight: Optional weight tensor for fused linear projection.
        bias: Optional bias tensor for fused linear projection.

    Returns:
        Processed states.
    """
    return fused_adaln_zero_op(x, scale, shift, gate, weight, bias)
