"""Unit tests for configuration validation."""

import pytest

from training.config_validation import (
    ValidationError,
    validate_model_config,
    validate_training_config,
)


@pytest.fixture
def valid_model_cfg() -> dict:
    """Returns a valid model configuration dictionary."""
    return {
        "model": {
            "name": "ds-jf-hybrid",
            "dimension": 1024,
            "num_layers": 24,
            "block_size": 16,
            "ssm_mixer": {
                "state_dim": 64,
                "d_conv": 4,
                "expand": 2,
                "scan_directions": 4,
            },
            "attention": {
                "num_heads": 16,
                "head_dim": 64,
                "linear_attention": True,
                "compression_ratio": 8,
            },
            "routing": {
                "num_routes": 4,
                "gumbel_temperature": 1.0,
                "sparsity_factor": 0.1,
            },
            "quantization": {
                "weight_precision": "NVFP4",
                "activation_precision": "MXFP8",
                "kv_cache_precision": "MXFP8",
                "whitelist_layers": ["embedding", "norm"],
            },
        }
    }


@pytest.fixture
def valid_training_cfg() -> dict:
    """Returns a valid training configuration dictionary."""
    return {
        "training": {
            "learning_rate": 1.0e-4,
            "batch_size": 16,
            "num_epochs": 100,
            "precision": "bf16",
            "grad_clip": 1.0,
            "flow_matching": {
                "sigma_min": 1.0e-4,
                "time_sampling": "logit-normal",
            },
            "ema": {
                "decay": 0.9999,
                "warmup_steps": 100,
                "ema_update_every": 0,
            },
            "distillation": {
                "teacher_model_path": "checkpoints/teacher",
                "num_steps": 4,
                "adversarial_weight": 0.1,
                "perceptual_weight": 0.5,
                "mse_weight": 1.0,
            },
            "reward_tuning": {
                "enabled": True,
                "reward_model": "ImageReward",
                "reward_weight": 0.05,
                "dpo_beta": 0.1,
            },
        }
    }


def test_valid_model_config(valid_model_cfg: dict) -> None:
    """Verifies that a valid model configuration passes validation."""
    validate_model_config(valid_model_cfg)


def test_valid_training_config(valid_training_cfg: dict) -> None:
    """Verifies that a valid training configuration passes validation."""
    validate_training_config(valid_training_cfg)


def test_invalid_model_dimension(valid_model_cfg: dict) -> None:
    """Verifies that mismatched model dimension throwsValidationError."""
    valid_model_cfg["model"]["dimension"] = 512  # num_heads=16 * head_dim=64 = 1024
    with pytest.raises(ValidationError, match="dimension.*match attention"):
        validate_model_config(valid_model_cfg)


def test_invalid_quantization_precision(valid_model_cfg: dict) -> None:
    """Verifies that invalid quantization precision throws ValidationError."""
    valid_model_cfg["model"]["quantization"]["weight_precision"] = "INVALID"
    with pytest.raises(ValidationError, match="must be one of"):
        validate_model_config(valid_model_cfg)


def test_invalid_learning_rate(valid_training_cfg: dict) -> None:
    """Verifies that invalid learning rate throws ValidationError."""
    valid_training_cfg["training"]["learning_rate"] = -1.0
    with pytest.raises(ValidationError, match="must be a positive number"):
        validate_training_config(valid_training_cfg)
