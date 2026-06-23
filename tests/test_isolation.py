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
        blocks_list = []
        for _ in range(3):
            blocks_list.append(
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
            )
        self.backbone = nn.ModuleDict({"blocks": nn.ModuleList(blocks_list)})


def test_apply_quantization_whitelisting():
    """Verifies that whitelisted layers remain nn.Linear while others are quantized."""
    model = DummyNetwork()

    quant_config = {
        "weight_precision": "NVFP8",
        "whitelist_layers": ["embedding", "first_denoise", "last_denoise"],
    }

    # Store old weight references to verify copying
    old_emb_weight = model.embedding_proj.weight.clone()
    old_q_weight_0 = model.backbone["blocks"][0]["local_attn"]["q_proj"].weight.clone()
    old_q_weight_1 = model.backbone["blocks"][1]["local_attn"]["q_proj"].weight.clone()
    old_q_weight_2 = model.backbone["blocks"][2]["local_attn"]["q_proj"].weight.clone()

    model = apply_quantization(model, quant_config)

    # Check whitelisted layers
    assert isinstance(model.embedding_proj, nn.Linear)
    assert not isinstance(model.embedding_proj, QuantizedLinear)

    # first_denoise matches blocks.0
    q_proj_0 = model.backbone["blocks"][0]["local_attn"]["q_proj"]
    assert isinstance(q_proj_0, nn.Linear)
    assert not isinstance(q_proj_0, QuantizedLinear)

    # last_denoise matches blocks.2
    q_proj_2 = model.backbone["blocks"][2]["local_attn"]["q_proj"]
    assert isinstance(q_proj_2, nn.Linear)
    assert not isinstance(q_proj_2, QuantizedLinear)

    # Check quantized layers (middle block)
    q_proj_1 = model.backbone["blocks"][1]["local_attn"]["q_proj"]
    assert isinstance(q_proj_1, QuantizedLinear)
    assert q_proj_1.precision == "NVFP8"

    x_proj_1 = model.backbone["blocks"][1]["ssm"]["x_proj"]
    assert isinstance(x_proj_1, QuantizedLinear)

    # Verify weights were copied correctly
    assert torch.allclose(
        model.embedding_proj.weight, old_emb_weight.to(model.embedding_proj.weight.dtype)
    )
    assert torch.allclose(q_proj_0.weight, old_q_weight_0.to(q_proj_0.weight.dtype))
    assert torch.allclose(q_proj_2.weight, old_q_weight_2.to(q_proj_2.weight.dtype))

    if q_proj_1.use_fp8:
        assert torch.allclose(q_proj_1.weight, old_q_weight_1.to(q_proj_1.weight.dtype))
    else:
        assert torch.allclose(q_proj_1.weight, old_q_weight_1.to(q_proj_1.weight.dtype))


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
