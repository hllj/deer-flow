"""Map one entry of OpenRouter's model list onto managed model capabilities.

Only what OpenRouter publishes is used. A missing or wrong-typed field stays
empty, and nothing is inferred from the model ID.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from deerflow.config.model_config import ReasoningCapabilities

_LEVELS = ("minimal", "low", "medium", "high", "xhigh", "max")
_GENERIC_LEVELS = ("minimal", "low", "medium", "high")
_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,32}$")


def _effort(reasoning: Mapping[str, Any]) -> dict[str, Any] | None:
    published = reasoning.get("supported_efforts")
    if not isinstance(published, list):
        return None
    # "none" is the off switch, not a level.
    tokens = dict.fromkeys(value for value in published if isinstance(value, str) and value != "none" and _TOKEN.match(value))
    values = sorted(tokens, key=lambda value: _LEVELS.index(value) if value in _LEVELS else len(_LEVELS))
    if not values:
        return None
    ranked = [value for value in values if value in _LEVELS]
    aliases = {}
    if ranked:
        for generic in _GENERIC_LEVELS:
            if generic not in values:
                rank = _LEVELS.index(generic)
                # ``ranked`` ascends, so a tie picks the lower level.
                aliases[generic] = min(ranked, key=lambda value: abs(_LEVELS.index(value) - rank))
    default = reasoning.get("default_effort")
    return {"values": values, "default": default if default in values else None, "aliases": aliases}


def _reasoning(published: Any) -> ReasoningCapabilities | None:
    if published is None:
        return ReasoningCapabilities(thinking="unsupported", dialect="none")
    if not isinstance(published, Mapping):
        return None
    return ReasoningCapabilities(
        thinking="required" if published.get("mandatory") is True else "optional",
        dialect="none",
        history="preserve",
        effort=_effort(published),
    )


def openrouter_capabilities(entry: Mapping[str, Any]) -> dict[str, Any]:
    """``supports_vision``, ``context_window`` and ``reasoning`` for one catalog entry."""
    architecture = entry.get("architecture")
    modalities = architecture.get("input_modalities") if isinstance(architecture, Mapping) else None
    window = entry.get("context_length")
    return {
        "supports_vision": "image" in modalities if isinstance(modalities, list) else None,
        "context_window": window if type(window) is int and window > 0 else None,
        "reasoning": _reasoning(entry.get("reasoning")),
    }
