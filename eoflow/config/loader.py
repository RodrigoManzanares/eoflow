"""YAML pipeline configuration loader with clear validation error reporting."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from eoflow.exceptions import ConfigurationError
from eoflow.models.config import PipelineConfig


def load_pipeline_config(config_path: Path) -> PipelineConfig:
    """Load and validate an EOFlow YAML pipeline configuration file."""
    if not config_path.exists():
        raise ConfigurationError(f"Configuration file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration path is not a file: {config_path}")

    try:
        raw_text = config_path.read_text(encoding="utf-8")
        raw_data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in '{config_path}': {exc}") from exc

    if not isinstance(raw_data, dict):
        raise ConfigurationError(
            f"Configuration file '{config_path}' must contain a top-level YAML mapping."
        )

    try:
        return PipelineConfig.model_validate(raw_data)
    except ValidationError as exc:
        formatted_errors = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"]) or "<root>"
            formatted_errors.append(f"  - {loc}: {err['msg']}")
        details = "\n".join(formatted_errors)
        raise ConfigurationError(
            f"Pipeline configuration validation failed for '{config_path}':\n{details}"
        ) from exc
