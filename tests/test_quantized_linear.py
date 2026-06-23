import torch

from models.modules.quantized_linear import QuantizedLinear


def test_quantized_linear_master_weight_bfloat16():
    """Verify that the master weight defaults to bfloat16 to halve VRAM."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP8")
    assert layer.weight.dtype == torch.bfloat16, (
        f"Master weight must be bfloat16, got {layer.weight.dtype}"
    )


def test_quantized_linear_master_weight_nvfp4_bfloat16():
    """Verify NVFP4 mode master weights are also bfloat16."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP4")
    assert layer.weight.dtype == torch.bfloat16, (
        f"Master weight must be bfloat16, got {layer.weight.dtype}"
    )


def test_quantized_linear_master_weight_bf16_bfloat16():
    """Verify BF16 mode master weights are bfloat16."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="BF16")
    assert layer.weight.dtype == torch.bfloat16, (
        f"Master weight must be bfloat16, got {layer.weight.dtype}"
    )


def test_quantized_linear_inference_caching():
    """Verify that FP8 weights are cached during inference to avoid re-quantization."""
    layer = QuantizedLinear(in_features=64, out_features=32, precision="NVFP8")

    # Needs to be tested with data to trigger forward pass
    x = torch.randn(2, 64)

    # Forward in eval mode
    layer.eval()

    # First pass should cache
    _ = layer(x)
    assert hasattr(layer, "_cached_fp8_weight")
    assert layer._cached_fp8_weight is not None
    assert layer._cached_fp8_weight.dtype == torch.float8_e4m3fn
    assert layer._cached_weight_scale is not None

    # Train mode should clear the cache
    layer.train()
    _ = layer(x)
    assert not hasattr(layer, "_cached_fp8_weight") or layer._cached_fp8_weight is None
