"""
Configuration loading and management utilities.

Supports YAML configuration files with base + experiment override pattern.
"""

import os
import copy
from typing import Dict, Any, Optional

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Configuration dictionary.

    Raises:
        FileNotFoundError: If the config file doesn't exist.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def merge_configs(
    base_config: Dict[str, Any],
    override_config: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Deep merge two configuration dictionaries.

    Values in override_config take precedence over base_config.
    Nested dictionaries are merged recursively.

    Args:
        base_config: Base configuration dictionary.
        override_config: Override configuration dictionary.

    Returns:
        Merged configuration dictionary.
    """
    merged = copy.deepcopy(base_config)

    for key, value in override_config.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)

    return merged


def get_experiment_config(
    base_config_path: str,
    experiment_config_path: str,
    experiment_name: str,
) -> Dict[str, Any]:
    """
    Load and merge base config with a specific experiment config.

    Args:
        base_config_path: Path to base_config.yaml.
        experiment_config_path: Path to experiment_config.yaml.
        experiment_name: Name of the experiment to run.

    Returns:
        Merged configuration for the specified experiment.
    """
    base_config = load_config(base_config_path)
    experiment_configs = load_config(experiment_config_path)

    if "experiments" not in experiment_configs:
        raise ValueError(
            f"No 'experiments' key found in {experiment_config_path}"
        )

    if experiment_name not in experiment_configs["experiments"]:
        available = list(experiment_configs["experiments"].keys())
        raise ValueError(
            f"Experiment '{experiment_name}' not found. "
            f"Available: {available}"
        )

    experiment_overrides = experiment_configs["experiments"][experiment_name]
    final_config = merge_configs(base_config, experiment_overrides)

    return final_config
