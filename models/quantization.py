"""Dynamic Quantization Routing (Critical Layer Isolation).

This module implements post-initialization precision routing to selectively
quantize layers based on a whitelist. This prevents catastrophic degradation
by isolating hypersensitive layers (e.g., embeddings, initial convolutions)
in high precision (BF16/FP32), while compressing the rest (FP8/FP4).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from models.modules.quantized_linear import QuantizedLinear

try:
    import transformer_engine.pytorch as te

    HAS_TE = True
except (ImportError, RuntimeError):
    HAS_TE = False

logger = logging.getLogger(__name__)


def _is_whitelisted(module_name: str, whitelist: list[str]) -> bool:
    """Checks if a module name matches any substring in the whitelist.

    Args:
        module_name: Full path name of the module (e.g., 'backbone.blocks.0.local_attn.q_proj').
        whitelist: List of substrings to match against.

    Returns:
        True if the module should be kept in full precision, False otherwise.
    """
    return any(pattern in module_name for pattern in whitelist)


def apply_quantization(model: nn.Module, quant_config: dict[str, Any]) -> nn.Module:
    """Recursively replaces nn.Linear layers with QuantizedLinear.

    Hyper-sensitive layers identified by the `whitelist_layers` list in the
    configuration are skipped and remain in full precision.

    Args:
        model: The PyTorch module to quantize in-place.
        quant_config: The 'quantization' section of the model config.

    Returns:
        The modified model (modified in-place).
    """
    weight_precision = quant_config.get("weight_precision", "NVFP8")
    activation_precision = quant_config.get("activation_precision", "MXFP8")
    whitelist = quant_config.get("whitelist_layers", []).copy()

    # Process dynamic whitelist mappings like "first_denoise" and "last_denoise"
    max_block = -1
    if "first_denoise" in whitelist or "last_denoise" in whitelist:
        for name, _ in model.named_modules():
            if "blocks." in name:
                parts = name.split("blocks.")[1].split(".")
                if parts[0].isdigit():
                    max_block = max(max_block, int(parts[0]))

    if "first_denoise" in whitelist:
        whitelist.append("blocks.0.")
    if "last_denoise" in whitelist:
        if max_block >= 0:
            whitelist.append(f"blocks.{max_block}.")
        else:
            logger.warning("last_denoise specified but no blocks found in model.")

    if weight_precision in ("BF16", "FP16", "FP32"):
        # No quantization requested
        logger.info(f"Skipping quantization (requested precision: {weight_precision})")
        return model

    replaced_count = 0
    skipped_count = 0

    # We must iterate over named_modules(), but since we are modifying the module tree
    # during iteration, it's safer to collect the targets first.
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            targets.append((name, module))

    for name, module in targets:
        if _is_whitelisted(name, whitelist):
            skipped_count += 1
            logger.debug(f"Skipping whitelisted layer: {name}")
            continue

        # Determine if we should use Nvidia Transformer Engine for FP8
        use_te = HAS_TE and weight_precision in ("NVFP8", "FP8")

        if use_te:
            # transformer_engine.pytorch.Linear natively manages FP8 scaling
            quantized_layer = te.Linear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                params_dtype=torch.float32,
            )
        else:
            # Fallback to custom QuantizedLinear
            quantized_layer = QuantizedLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                precision=weight_precision,
                activation_precision=activation_precision,
            )

        # Copy existing weights and biases (if any have been initialized/loaded)
        with torch.no_grad():
            if use_te:
                quantized_layer.weight.copy_(module.weight)  # type: ignore
            elif quantized_layer.use_fp8:
                # QuantizedLinear manages its own master FP32 weight in FP8 mode
                quantized_layer.weight.copy_(module.weight)  # type: ignore
            else:
                # legacy/NVFP4 paths
                if hasattr(quantized_layer, "weight"):
                    quantized_layer.weight.copy_(module.weight)  # type: ignore

            if module.bias is not None:
                quantized_layer.bias.copy_(module.bias)  # type: ignore

        # To replace the module in the tree, we need its parent and its local name
        parent_name = name.rpartition(".")[0]
        child_name = name.rpartition(".")[2]

        if not parent_name:
            # It's a top-level module (very unlikely for our architectures)
            setattr(model, child_name, quantized_layer)
        else:
            parent_module = model.get_submodule(parent_name)
            setattr(parent_module, child_name, quantized_layer)

        replaced_count += 1

    logger.info(
        f"Applied {weight_precision} quantization: "
        f"{replaced_count} replaced, {skipped_count} skipped (whitelisted)."
    )

    return model
