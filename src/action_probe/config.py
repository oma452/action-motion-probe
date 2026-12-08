from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML configuration and check the fields required by the pipeline."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    required = {"dataset", "classes", "models", "experiment", "output_dir"}
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Missing configuration sections: {', '.join(sorted(missing))}")
    if not config["classes"] or not isinstance(config["classes"], dict):
        raise ValueError("'classes' must map UCF101 class names to Kinetics labels")
    if not config["models"] or not isinstance(config["models"], (list, dict)):
        raise ValueError("'models' must be a non-empty list or mapping")
    seeds = config["experiment"].get("seeds", [])
    if len(seeds) != 3:
        raise ValueError("The configured 95% intervals require exactly three random seeds")
    if config["dataset"].get("frames_per_clip", 0) < 1:
        raise ValueError("'frames_per_clip' must be positive")
    return config
