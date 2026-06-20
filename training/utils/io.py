"""I/O utilities for training."""

import yaml


def load_yaml_config(path: str) -> dict:
    """Loads a YAML configuration file."""
    with open(path) as f:
        return yaml.safe_load(f)
