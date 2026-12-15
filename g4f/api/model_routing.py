"""Model routing for coding-agent harnesses.

Harnesses such as Claude Code ask for vendor model names (for example
"claude-opus-4-1-20250805" or "claude-3-5-haiku-latest").  This module maps
those names onto any model of any g4f provider.

Resolution order for an incoming model name:

1. Exact alias  - env G4F_MODEL_ALIASES (JSON object) or config.yaml
   "model_aliases:" mapping.
2. Claude tier  - when the name contains "fable", "opus", "sonnet" or
   "haiku": env G4F_CLAUDE_<TIER>_MODEL (optionally G4F_CLAUDE_<TIER>_PROVIDER)
   or config.yaml "claude_code: {<tier>: ...}".
3. Unchanged.

A route target is either "model", "Provider:model" (Provider must be a
known g4f provider name) or a mapping {"provider": ..., "model": ...}.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Tuple

CLAUDE_TIERS = ("fable", "opus", "sonnet", "haiku")

_TIER_PATTERN = re.compile(r"(?<![a-z])(" + "|".join(CLAUDE_TIERS) + r")(?![a-z])", re.IGNORECASE)


def claude_tier(model: Optional[str]) -> Optional[str]:
    """Return the Claude model tier mentioned in *model* (or None)."""
    if not model or not isinstance(model, str):
        return None
    match = _TIER_PATTERN.search(model)
    return match.group(1).lower() if match else None


def _known_provider(name: str) -> bool:
    try:
        from ..Provider import ProviderUtils
    except Exception:  # pragma: no cover - import errors only in broken installs
        return False
    return name in ProviderUtils.convert


def split_target(target: Any) -> Tuple[Optional[str], Optional[str]]:
    """Split a route target into (model, provider)."""
    if target is None:
        return None, None
    if isinstance(target, dict):
        model = target.get("model")
        provider = target.get("provider")
        return (str(model) if model else None), (str(provider) if provider else None)
    target = str(target).strip()
    if not target:
        return None, None
    if ":" in target:
        prefix, rest = target.split(":", 1)
        if rest and _known_provider(prefix):
            return rest, prefix
    return target, None


def _env_aliases() -> dict[str, Any]:
    raw = os.environ.get("G4F_MODEL_ALIASES")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _config() -> Any:
    try:
        from ..providers.config_provider import RouterConfig
    except Exception:  # pragma: no cover
        return None
    return RouterConfig


def get_claude_route(tier: str) -> Any:
    tier = tier.lower()
    env_model = os.environ.get(f"G4F_CLAUDE_{tier.upper()}_MODEL")
    if env_model:
        env_provider = os.environ.get(f"G4F_CLAUDE_{tier.upper()}_PROVIDER")
        if env_provider:
            return {"provider": env_provider, "model": env_model}
        return env_model
    config = _config()
    routes = getattr(config, "claude_code", None) or {}
    return routes.get(tier)


def get_alias(model: str) -> Any:
    aliases = _env_aliases()
    if model in aliases:
        return aliases[model]
    config = _config()
    return (getattr(config, "model_aliases", None) or {}).get(model)


def resolve_model(model: Optional[str], provider: Optional[str] = None) -> Tuple[Optional[str], Optional[str]]:
    """Resolve harness model names to a (model, provider) pair.

    An explicit *provider* given by the request always wins over a provider
    from the route; the route's model is still applied.
    """
    if not model:
        return model, provider
    target = get_alias(model)
    if target is None:
        tier = claude_tier(model)
        if tier is not None:
            target = get_claude_route(tier)
    if target is None:
        # Allow "Provider:model" directly from any harness.
        new_model, new_provider = split_target(model)
        if new_provider and not provider:
            return new_model, new_provider
        return model, provider
    new_model, new_provider = split_target(target)
    return new_model or model, provider or new_provider


def describe_routes() -> dict[str, Any]:
    """Return the effective Claude tier routes (for diagnostics)."""
    out = {}
    for tier in CLAUDE_TIERS:
        target = get_claude_route(tier)
        if target is not None:
            model, provider = split_target(target)
            out[tier] = {"model": model, "provider": provider}
    return out
