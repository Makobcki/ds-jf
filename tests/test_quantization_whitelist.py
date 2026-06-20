import yaml


def test_quantization_whitelist_matches_modules():
    # Load config and initialize pipeline
    config_path = "configs/model_config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # Check if the critical layers are properly whitelisted
    whitelist = cfg["model"]["quantization"]["whitelist_layers"]
    assert "time_embed" in whitelist, "time_embed must be in whitelist"
    assert "input_proj" in whitelist, "input_proj must be in whitelist"
    assert "output_proj" in whitelist, "output_proj must be in whitelist"
    assert "semantic_proj" in whitelist, "semantic_proj must be in whitelist"
