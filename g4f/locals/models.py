from __future__ import annotations

import os
import requests
import json

from ..requests.raise_for_status import raise_for_status
from typing import Any, Optional


def load_models() -> dict[str, Any]:
    response = requests.get("https://gpt4all.io/models/models3.json", timeout=30)
    raise_for_status(response)
    return format_models(response.json())


def get_model_name(filename: str) -> str:
    """Model name for a catalog filename: the full name, minus ``.gguf``.

    Only the extension is stripped. Truncating at the first dot (the old
    behaviour) mangled dotted names and made distinct models collide:
    ``qwen2.5-coder-7b-instruct-q4_0.gguf`` became ``qwen2``, and both
    ``Llama-3.2-3B-Instruct-Q4_0.gguf`` and
    ``Llama-3.2-1B-Instruct-Q4_0.gguf`` became ``Llama-3``, so one
    silently overwrote the other in the model dict.
    """
    name = os.path.basename(filename)
    if name.lower().endswith(".gguf"):
        name = name[: -len(".gguf")]
    return name


def _legacy_model_name(filename: str) -> str:
    """The pre-fix truncated name, kept only as a lookup alias."""
    name = os.path.basename(filename).split(".", 1)[0]
    for replace in [
        "-v1_5",
        "-v1",
        "-q4_0",
        "_v01",
        "-v0",
        "-f16",
        "-gguf2",
        "-newbpe",
    ]:
        name = name.replace(replace, "")
    return name


def format_models(models: list[Any]) -> dict[str, Any]:
    formatted: dict[str, Any] = {}
    for model in models:
        name = get_model_name(model["filename"])
        if name in formatted and formatted[name]["path"] != model["filename"]:
            # Distinct files must never overwrite each other.
            suffix = 2
            while f"{name}-{suffix}" in formatted:
                suffix += 1
            name = f"{name}-{suffix}"
        formatted[name] = {
            "path": model["filename"],
            "ram": model["ramrequired"],
            "prompt": model["promptTemplate"] if "promptTemplate" in model else None,
            "system": model["systemPrompt"] if "systemPrompt" in model else None,
        }
    return formatted


def resolve_model_name(models: dict[str, Any], name: str) -> Optional[str]:
    """Resolve *name* to a key of *models*, tolerating legacy names.

    Exact (then case-insensitive) full names win. A legacy truncated name
    from before the ``get_model_name`` fix (e.g. ``qwen2``) resolves to
    the first catalog entry that used to truncate to it; ambiguous legacy
    names (``Llama-3`` for both the 3B and 1B) therefore pick the first
    match in catalog order — use the full name to be explicit.
    """
    if name in models:
        return name
    lowered = name.lower()
    for key in models:
        if key.lower() == lowered:
            return key
    for key, info in models.items():
        path = info.get("path") if isinstance(info, dict) else None
        if path and _legacy_model_name(path).lower() == lowered:
            return key
    return None


def read_models(file_path: str) -> dict[str, Any]:
    with open(file_path, "rb") as f:
        data: dict[str, Any] = json.load(f)
        return data


def save_models(file_path: str, data: Any) -> None:
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def migrate_models(models: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Re-key a cached catalog written with legacy truncated names.

    Each cached entry carries its ``path`` (filename), so the full name
    can be recomputed offline. Returns ``(models, changed)``. Entries
    without a path are kept as-is. Note a legacy cache may already have
    lost entries to name collisions; ``get_models`` tries a catalog
    refresh in that case.
    """
    migrated: dict[str, Any] = {}
    changed = False
    for name, info in models.items():
        path = info.get("path") if isinstance(info, dict) else None
        new_name = get_model_name(path) if path else name
        if new_name != name:
            changed = True
        if new_name in migrated and migrated[new_name] != info:
            suffix = 2
            while f"{new_name}-{suffix}" in migrated:
                suffix += 1
            new_name = f"{new_name}-{suffix}"
            changed = True
        migrated[new_name] = info
    return migrated, changed


def get_model_dir() -> str:
    local_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(os.path.dirname(local_dir))
    model_dir = os.path.join(project_dir, "models")
    if not os.path.exists(model_dir):
        os.mkdir(model_dir)
    return model_dir


def get_models() -> dict[str, dict[str, Any]]:
    model_dir = get_model_dir()
    file_path = os.path.join(model_dir, "models.json")
    if os.path.isfile(file_path):
        models, changed = migrate_models(read_models(file_path))
        if changed:
            # Legacy cache: entries may have been lost to truncated-name
            # collisions, so try to refresh from the catalog; offline,
            # keep the migrated cache.
            try:
                models = load_models()
            except Exception:
                pass
            save_models(file_path, models)
        return models
    else:
        models = load_models()
        save_models(file_path, models)
        return models
