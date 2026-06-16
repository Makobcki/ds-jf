"""Tests for Critical Layer Isolation."""

import torch
import torch.nn as nn

import models.quantization as q_module
from models.modules.quantized_linear import QuantizedLinear
from models.quantization import apply_quantization


class DummyNetwork(nn.Module):
    """A dummy network to test precision routing."""

    def __init__(self):
        super().__init__()
        # Should be kept in BF16/FP32
        self.embedding_proj = nn.Linear(32, 64)

        # Backbone block
        self.backbone = nn.ModuleDict(
            {
                "blocks": nn.ModuleList(
                    [
                        nn.ModuleDict(
                            {
                                "local_attn": nn.ModuleDict(
                                    {
                                        "q_proj": nn.Linear(64, 64),
                                        "k_proj": nn.Linear(64, 64),
                                        "out_proj": nn.Linear(64, 64),
                                    }
                                ),
                                "ssm": nn.ModuleDict(
                                    {"x_proj": nn.Linear(64, 128), "dt_proj": nn.Linear(64, 64)}
                                ),
                            }
                        )
                    ]
                )
            }
        )

        # Should be kept in BF16/FP32
        self.first_denoise = nn.Linear(64, 64)
        self.last_denoise_proj = nn.Linear(64, 32)


def test_apply_quantization_whitelisting():
    """Verifies that whitelisted layers remain nn.Linear while others are quantized."""
    model = DummyNetwork()

    quant_config = {
        "weight_precision": "NVFP8",
        "whitelist_layers": ["embedding", "first_denoise", "last_denoise"],
    }

    # Store old weight references to verify copying
    old_q_weight = model.backbone["blocks"][0]["local_attn"]["q_proj"].weight.clone()
    old_first_denoise = model.first_denoise.weight.clone()

    model = apply_quantization(model, quant_config)

    # Check whitelisted layers
    assert isinstance(model.embedding_proj, nn.Linear)
    assert not isinstance(model.embedding_proj, QuantizedLinear)

    assert isinstance(model.first_denoise, nn.Linear)
    assert not isinstance(model.first_denoise, QuantizedLinear)

    assert isinstance(model.last_denoise_proj, nn.Linear)
    assert not isinstance(model.last_denoise_proj, QuantizedLinear)

    # Check quantized layers
    q_proj = model.backbone["blocks"][0]["local_attn"]["q_proj"]
    assert isinstance(q_proj, QuantizedLinear)
    assert q_proj.precision == "NVFP8"

    x_proj = model.backbone["blocks"][0]["ssm"]["x_proj"]
    assert isinstance(x_proj, QuantizedLinear)

    # Verify weights were copied correctly
    if q_proj.use_fp8:
        assert torch.allclose(q_proj.weight, old_q_weight)
    else:
        assert torch.allclose(q_proj.weight, old_q_weight)

    assert torch.allclose(model.first_denoise.weight, old_first_denoise)


def test_apply_quantization_bf16_skip():
    """Verifies that if precision is BF16/FP32, no layers are replaced."""
    model = DummyNetwork()

    quant_config = {"weight_precision": "BF16", "whitelist_layers": []}

    model = apply_quantization(model, quant_config)

    # Nothing should be quantized
    assert not isinstance(model.backbone["blocks"][0]["local_attn"]["q_proj"], QuantizedLinear)
    assert isinstance(model.backbone["blocks"][0]["local_attn"]["q_proj"], nn.Linear)


def test_apply_quantization_with_te_mock(monkeypatch):
    """Verifies that if TE is available, te.Linear is used for FP8 routing."""

    # Create a mock TE module and Linear class
    class MockTELinear(nn.Module):
        def __init__(self, in_features, out_features, bias=True, params_dtype=None):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = nn.Parameter(torch.empty(out_features, in_features))
            if bias:
                self.bias = nn.Parameter(torch.empty(out_features))
            else:
                self.register_parameter("bias", None)

    class MockTE:
        Linear = MockTELinear

    # Patch the quantization module
    monkeypatch.setattr(q_module, "HAS_TE", True)
    monkeypatch.setattr(q_module, "te", MockTE, raising=False)

    model = DummyNetwork()

    quant_config = {"weight_precision": "NVFP8", "whitelist_layers": ["embedding"]}

    model = apply_quantization(model, quant_config)

    # Check whitelisted
    assert isinstance(model.embedding_proj, nn.Linear)
    assert not isinstance(model.embedding_proj, MockTELinear)

    # Check TE layer was routed correctly
    q_proj = model.backbone["blocks"][0]["local_attn"]["q_proj"]
    assert isinstance(q_proj, MockTELinear)
    assert not isinstance(q_proj, QuantizedLinear)
