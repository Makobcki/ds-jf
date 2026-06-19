#!/usr/bin/env python3
"""Script to run NSight Compute analysis for SRAM residency profiling.

Run this script with `nsys profile` or `ncu` to verify Triton kernels.

Example:
    ncu --set full python scripts/profile_kernels.py
"""

import torch

from kernels.fused_ops import fused_dequant_gemm
from kernels.fused_rope_attention import fused_rope_attention


def main() -> None:
    device = "cuda"
    torch.manual_seed(42)

    # fused_dequant_gemm profiling
    print("Profiling fused_dequant_gemm...")
    M, N, K = 512, 1024, 1024
    group_size = 128

    activations = torch.randn((M, K), dtype=torch.float16, device=device)
    scales = torch.randn((N, K // group_size), dtype=torch.float16, device=device)
    weights = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=device)

    # Warmup
    for _ in range(5):
        _ = fused_dequant_gemm(
            weights, activations, scales, group_size=group_size, activation="silu"
        )

    torch.cuda.synchronize()

    # Profile
    torch.cuda.cudart().cudaProfilerStart()  # pyright: ignore
    with torch.autograd.profiler.emit_nvtx():
        _ = fused_dequant_gemm(
            weights, activations, scales, group_size=group_size, activation="silu"
        )
    torch.cuda.cudart().cudaProfilerStop()  # pyright: ignore

    print("fused_dequant_gemm profiling done.")

    # fused_rope_attention profiling
    print("Profiling fused_rope_attention...")
    Z, H, N_CTX, HEAD_DIM = 2, 4, 1024, 64
    q = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=device)
    k = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=device)
    v = torch.randn((Z, H, N_CTX, HEAD_DIM), dtype=torch.float16, device=device)

    freqs_cos = torch.randn((Z, 1, N_CTX, HEAD_DIM), dtype=torch.float16, device=device)
    freqs_sin = torch.randn((Z, 1, N_CTX, HEAD_DIM), dtype=torch.float16, device=device)

    # Warmup
    for _ in range(5):
        _ = fused_rope_attention(q, k, v, freqs_cos, freqs_sin)

    torch.cuda.synchronize()

    # Profile
    torch.cuda.cudart().cudaProfilerStart()  # pyright: ignore
    with torch.autograd.profiler.emit_nvtx():
        _ = fused_rope_attention(q, k, v, freqs_cos, freqs_sin)
    torch.cuda.cudart().cudaProfilerStop()  # pyright: ignore

    print("fused_rope_attention profiling done.")


if __name__ == "__main__":
    if torch.cuda.is_available():
        main()
    else:
        print("CUDA not available. Profiling requires an NVIDIA GPU.")
