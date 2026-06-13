"""Custom kernels package."""

from kernels.parallel_scan import fused_mamba_scan_1d

__all__ = [
    "fused_mamba_scan_1d"
]
