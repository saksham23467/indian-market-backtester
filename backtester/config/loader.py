"""YAML configuration loader."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import yaml

from backtester.config.schema import BacktestConfig

logger = logging.getLogger(__name__)

__all__ = ["DEFAULT_CONFIG_PATH", "load_config", "load_raw", "resolve_config_paths"]

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent / "default.yaml"


def load_raw(path: str | Path) -> dict[str, Any]:
    """Load the raw YAML at ``path`` into a plain dictionary.

    Performs no validation — use :func:`load_config` for a validated
    :class:`BacktestConfig`.
    """
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping, got {type(data).__name__}")
    return data


def resolve_config_paths(raw: dict[str, Any], base: Path) -> dict[str, Any]:
    """Resolve relative ``data.path`` and ``output.directory`` against ``base``."""
    return _resolve_paths(raw, base)


def _resolve_paths(raw: dict[str, Any], base: Path) -> dict[str, Any]:
    """Resolve relative ``data.path`` and ``output.directory`` against ``base``."""
    out = copy.deepcopy(raw)
    data = out.get("data")
    if isinstance(data, dict):
        p = data.get("path")
        if p not in (None, ""):
            path = Path(str(p))
            if not path.is_absolute():
                data["path"] = str((base / path).resolve())
    outp = out.get("output")
    if isinstance(outp, dict):
        d = outp.get("directory")
        if d not in (None, ""):
            directory = Path(str(d))
            if not directory.is_absolute():
                outp["directory"] = str((base / directory).resolve())
    return out


def load_config(path: str | Path | None = None) -> BacktestConfig:
    """Load and validate a YAML configuration file.

    Parameters
    ----------
    path :
        Path to the YAML file. Defaults to :data:`DEFAULT_CONFIG_PATH`.
    """
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = load_raw(cfg_path)
    resolved = resolve_config_paths(raw, cfg_path.resolve().parent)
    return BacktestConfig.model_validate(resolved)
