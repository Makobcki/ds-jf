"""Configuration schema validation for the DS-JF engine."""

from typing import Any


class ValidationError(ValueError):
    """Raised when configuration validation fails."""

    pass


def validate_model_config(cfg: dict[str, Any]) -> None:
    """Validates the model configuration structure and values.

    Args:
        cfg: The parsed model configuration dictionary.

    Raises:
        ValidationError: If any configuration value is invalid.
    """
    if "model" not in cfg:
        raise ValidationError("Model configuration must contain a root 'model' key.")

    model = cfg["model"]
    if not isinstance(model, dict):
        raise ValidationError("'model' config must be a nested dictionary.")

    # Base Fields
    required_fields = ["name", "dimension", "num_layers", "block_size"]
    for field in required_fields:
        if field not in model:
            raise ValidationError(f"Model config missing required field: 'model.{field}'")

    if not isinstance(model["name"], str) or not model["name"]:
        raise ValidationError("'model.name' must be a non-empty string.")

    for field in ["dimension", "num_layers", "block_size"]:
        val = model[field]
        if not isinstance(val, int) or val <= 0:
            raise ValidationError(f"'model.{field}' must be a positive integer.")

    # SSM Mixer
    if "ssm_mixer" not in model:
        raise ValidationError("Model config missing 'model.ssm_mixer' section.")
    ssm = model["ssm_mixer"]
    if not isinstance(ssm, dict):
        raise ValidationError("'model.ssm_mixer' must be a dictionary.")

    for field in ["state_dim", "d_conv", "expand", "scan_directions"]:
        if field not in ssm:
            raise ValidationError(f"SSM Mixer config missing field: 'model.ssm_mixer.{field}'")
        if not isinstance(ssm[field], int) or ssm[field] <= 0:
            raise ValidationError(f"'model.ssm_mixer.{field}' must be a positive integer.")

    # Attention
    if "attention" not in model:
        raise ValidationError("Model config missing 'model.attention' section.")
    attn = model["attention"]
    if not isinstance(attn, dict):
        raise ValidationError("'model.attention' must be a dictionary.")

    for field in ["num_heads", "head_dim", "linear_attention", "compression_ratio"]:
        if field not in attn:
            raise ValidationError(f"Attention config missing field: 'model.attention.{field}'")

    for field in ["num_heads", "head_dim", "compression_ratio"]:
        if not isinstance(attn[field], int) or attn[field] <= 0:
            raise ValidationError(f"'model.attention.{field}' must be a positive integer.")

    if not isinstance(attn["linear_attention"], bool):
        raise ValidationError("'model.attention.linear_attention' must be a boolean.")

    # Dimension consistency check
    expected_dim = attn["num_heads"] * attn["head_dim"]
    if model["dimension"] != expected_dim:
        raise ValidationError(
            f"Model dimension ({model['dimension']}) must match attention num_heads * head_dim "
            f"({attn['num_heads']} * {attn['head_dim']} = {expected_dim})."
        )

    # Routing
    if "routing" not in model:
        raise ValidationError("Model config missing 'model.routing' section.")
    routing = model["routing"]
    if not isinstance(routing, dict):
        raise ValidationError("'model.routing' must be a dictionary.")

    for field in ["num_routes", "gumbel_temperature", "sparsity_factor"]:
        if field not in routing:
            raise ValidationError(f"Routing config missing field: 'model.routing.{field}'")

    if not isinstance(routing["num_routes"], int) or routing["num_routes"] <= 0:
        raise ValidationError("'model.routing.num_routes' must be a positive integer.")

    for field in ["gumbel_temperature", "sparsity_factor"]:
        val = routing[field]
        if not isinstance(val, (int, float)) or val <= 0:
            raise ValidationError(f"'model.routing.{field}' must be a positive number.")

    # Quantization
    if "quantization" not in model:
        raise ValidationError("Model config missing 'model.quantization' section.")
    quant = model["quantization"]
    if not isinstance(quant, dict):
        raise ValidationError("'model.quantization' must be a dictionary.")

    valid_precisions = {"NVFP4", "MXFP8", "BF16", "FP16", "FP32"}
    for field in ["weight_precision", "activation_precision", "kv_cache_precision"]:
        if field not in quant:
            raise ValidationError(
                f"Quantization config missing field: 'model.quantization.{field}'"
            )
        if quant[field] not in valid_precisions:
            raise ValidationError(
                f"'model.quantization.{field}' must be one of {valid_precisions}."
            )

    if "whitelist_layers" not in quant:
        raise ValidationError("Quantization config missing 'whitelist_layers'.")
    whitelist = quant["whitelist_layers"]
    if not isinstance(whitelist, list):
        raise ValidationError("'model.quantization.whitelist_layers' must be a list.")
    for item in whitelist:
        if not isinstance(item, str):
            raise ValidationError("Each item in 'whitelist_layers' must be a string.")


def validate_training_config(cfg: dict[str, Any]) -> None:
    """Validates the training configuration structure and values.

    Args:
        cfg: The parsed training configuration dictionary.

    Raises:
        ValidationError: If any configuration value is invalid.
    """
    if "training" not in cfg:
        raise ValidationError("Training configuration must contain a root 'training' key.")

    training = cfg["training"]
    if not isinstance(training, dict):
        raise ValidationError("'training' config must be a nested dictionary.")

    # Base training fields
    required_fields = ["learning_rate", "batch_size", "num_epochs", "precision", "grad_clip"]
    for field in required_fields:
        if field not in training:
            raise ValidationError(f"Training config missing required field: 'training.{field}'")

    if not isinstance(training["learning_rate"], (int, float)) or training["learning_rate"] <= 0:
        raise ValidationError("'training.learning_rate' must be a positive number.")

    if "warmup_percentage" in training and (
        not isinstance(training["warmup_percentage"], (float, int))
        or not (0 <= training["warmup_percentage"] <= 1)
    ):
        raise ValidationError("'training.warmup_percentage' must be a number between 0 and 1.")

    for field in ["batch_size", "num_epochs"]:
        if not isinstance(training[field], int) or training[field] <= 0:
            raise ValidationError(f"'training.{field}' must be a positive integer.")

    if training["batch_size"] == 3:
        import warnings

        warnings.warn(
            "Batch size of 3 is not optimal for Tensor Cores. Expected a multiple of 4 or 8.",
            UserWarning,
            stacklevel=2,
        )

    if "num_workers" in training and (
        not isinstance(training["num_workers"], int) or training["num_workers"] < 0
    ):
        raise ValidationError("'training.num_workers' must be a non-negative integer.")

    valid_precisions = {"bf16", "fp16", "fp32"}
    if training["precision"] not in valid_precisions:
        raise ValidationError(f"'training.precision' must be one of {valid_precisions}.")

    if not isinstance(training["grad_clip"], (int, float)) or training["grad_clip"] <= 0:
        raise ValidationError("'training.grad_clip' must be a positive number.")

    # Overfitting (Optional)
    if "overfitting" in training:
        overfitting = training["overfitting"]
        if not isinstance(overfitting, dict):
            raise ValidationError("'training.overfitting' must be a dictionary.")
        if "steps" in overfitting and (
            not isinstance(overfitting["steps"], int) or overfitting["steps"] <= 0
        ):
            raise ValidationError("'training.overfitting.steps' must be a positive integer.")
        if "lr" in overfitting and (
            not isinstance(overfitting["lr"], (float, int)) or overfitting["lr"] <= 0
        ):
            raise ValidationError("'training.overfitting.lr' must be a positive number.")

    # Flow Matching
    if "flow_matching" not in training:
        raise ValidationError("Training config missing 'training.flow_matching' section.")
    fm = training["flow_matching"]
    if not isinstance(fm, dict):
        raise ValidationError("'training.flow_matching' must be a dictionary.")

    for field in ["sigma_min", "time_sampling"]:
        if field not in fm:
            raise ValidationError(
                f"Flow matching config missing field: 'training.flow_matching.{field}'"
            )

    if not isinstance(fm["sigma_min"], (int, float)) or not (0 <= fm["sigma_min"] < 1):
        raise ValidationError(
            "'training.flow_matching.sigma_min' must be a number between 0 and 1."
        )

    # EMA
    if "ema" not in training:
        raise ValidationError("Training config missing 'training.ema' section.")
    ema = training["ema"]
    if not isinstance(ema, dict):
        raise ValidationError("'training.ema' must be a dictionary.")

    for field in ["decay", "warmup_steps", "ema_update_every"]:
        if field not in ema:
            raise ValidationError(f"EMA config missing field: 'training.ema.{field}'")

    if not isinstance(ema["decay"], (int, float)) or not (0 <= ema["decay"] <= 1):
        raise ValidationError("'training.ema.decay' must be a number between 0 and 1.")

    for field in ["warmup_steps", "ema_update_every"]:
        if not isinstance(ema[field], int) or ema[field] < 0:
            raise ValidationError(f"'training.ema.{field}' must be a non-negative integer.")

    # Distillation
    if "distillation" not in training:
        raise ValidationError("Training config missing 'training.distillation' section.")
    dist = training["distillation"]
    if not isinstance(dist, dict):
        raise ValidationError("'training.distillation' must be a dictionary.")

    for field in [
        "teacher_model_path",
        "num_steps",
        "adversarial_weight",
        "perceptual_weight",
        "mse_weight",
    ]:
        if field not in dist:
            raise ValidationError(
                f"Distillation config missing field: 'training.distillation.{field}'"
            )

    if not isinstance(dist["teacher_model_path"], str) or not dist["teacher_model_path"]:
        raise ValidationError(
            "'training.distillation.teacher_model_path' must be a non-empty string."
        )

    if not isinstance(dist["num_steps"], int) or dist["num_steps"] <= 0:
        raise ValidationError("'training.distillation.num_steps' must be a positive integer.")

    for field in ["adversarial_weight", "perceptual_weight", "mse_weight"]:
        if not isinstance(dist[field], (int, float)) or dist[field] < 0:
            raise ValidationError(f"'training.distillation.{field}' must be a non-negative number.")

    # Reward Tuning
    if "reward_tuning" not in training:
        raise ValidationError("Training config missing 'training.reward_tuning' section.")
    rt = training["reward_tuning"]
    if not isinstance(rt, dict):
        raise ValidationError("'training.reward_tuning' must be a dictionary.")

    for field in ["enabled", "reward_model", "reward_weight", "dpo_beta"]:
        if field not in rt:
            raise ValidationError(
                f"Reward tuning config missing field: 'training.reward_tuning.{field}'"
            )

    if not isinstance(rt["enabled"], bool):
        raise ValidationError("'training.reward_tuning.enabled' must be a boolean.")

    if not isinstance(rt["reward_model"], str) or not rt["reward_model"]:
        raise ValidationError("'training.reward_tuning.reward_model' must be a non-empty string.")

    for field in ["reward_weight", "dpo_beta"]:
        if not isinstance(rt[field], (int, float)) or rt[field] < 0:
            raise ValidationError(
                f"'training.reward_tuning.{field}' must be a non-negative number."
            )
