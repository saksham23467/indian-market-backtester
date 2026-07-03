"""Shared helpers for flattening nested analytics payloads (metrics, reports)."""

from __future__ import annotations

from typing import Any

__all__ = ["flatten_nested_mapping"]


def flatten_nested_mapping(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts into dot-separated keys (e.g. ``risk.var``).

    Used by :mod:`backtester.analytics.export` and the Streamlit dashboard so
    HTML tables and CSV exports stay consistent.
    """
    flat: dict[str, Any] = {}
    for key, value in data.items():
        full_key = key if not prefix else f"{prefix}.{key}"
        if isinstance(value, dict):
            flat.update(flatten_nested_mapping(value, full_key))
        else:
            flat[full_key] = value
    return flat
