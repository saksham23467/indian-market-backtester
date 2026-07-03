"""Load and validate paper-trading YAML."""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import yaml

from backtester.config.paper_schema import PaperTradingConfig

logger = logging.getLogger(__name__)

__all__ = ["load_paper_config", "resolve_paper_paths"]


def resolve_paper_paths(raw: dict[str, Any], base: Path) -> dict[str, Any]:
    """Resolve relative ``feed.path`` and ``paper.logs_directory`` against ``base``."""
    out = copy.deepcopy(raw)
    feed = out.get("feed")
    if isinstance(feed, dict):
        p = feed.get("path")
        if p not in (None, ""):
            path = Path(str(p))
            if not path.is_absolute():
                feed["path"] = str((base / path).resolve())
    paper = out.get("paper")
    if isinstance(paper, dict):
        d = paper.get("logs_directory")
        if d not in (None, ""):
            directory = Path(str(d))
            if not directory.is_absolute():
                paper["logs_directory"] = str((base / directory).resolve())
    return out


def load_paper_config(path: str | Path) -> PaperTradingConfig:
    p = Path(path)
    with p.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if data is None or not isinstance(data, dict):
        raise ValueError(f"paper config must be a YAML mapping: {p}")
    resolved = resolve_paper_paths(data, p.resolve().parent)
    return PaperTradingConfig.model_validate(resolved)
