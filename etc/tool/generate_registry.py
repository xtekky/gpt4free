#!/usr/bin/env python3
"""Regenerate the packaged provider/model registry files.

Regenerates, from the live provider registry and model catalogs:

* ``g4f/providers/any_model_map.py`` via
  ``AnyProvider.create_model_map()`` / ``render_model_map()``
* ``g4f/providers.json`` via ``g4f.providers.provider_info`` (the
  build ``Api.get_providers()`` delegates to), without reading the
  packaged cache or the storage fallback

Usage:
    python etc/tool/generate_registry.py            # live catalogs
    python etc/tool/generate_registry.py --offline  # static lists only
    python etc/tool/generate_registry.py --check    # fail if stale

Generation must be reproducible and must not bake in whoever ran it,
so before importing g4f this script:

* removes credential-looking environment variables (API keys, tokens,
  secrets, passwords, cookies) -- proxy variables are kept, catalog
  requests go through them;
* points the g4f config/cache directories at a fresh temporary
  directory, so cached logins and cached model lists are not read
  and nothing is written back to the real cache.

Only catalog ``get_models()`` calls are made (GETs); no generation
calls.  Live catalogs drift and occasionally time out, so a live
``--check`` can flag small differences (an alias or two) shortly
after a regeneration; review the printed summary rather than
treating it as a strict CI gate.  Providers whose model list needs auth and which have no
credentials configured contribute their static metadata only, which
is the ``ProviderRouter.get_provider_models`` behaviour.  The
``working`` flags of a few providers depend on optional dependencies
being installed (e.g. Local/GPT4All, MarkItDown), so run this in an
environment with the full requirements installed and review the
printed provider diff before committing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_MAP_FILE = REPO_ROOT / "g4f" / "providers" / "any_model_map.py"
PROVIDERS_FILE = REPO_ROOT / "g4f" / "providers.json"

_CREDENTIAL_ENV = re.compile(
    r"(API_KEY|TOKEN|SECRET|PASSWORD|PASSWD|COOKIE|CREDENTIAL|AUTH)",
    re.IGNORECASE,
)


def _isolate_environment() -> tempfile.TemporaryDirectory:
    """Scrub credentials and isolate g4f state; keep proxy variables."""
    for name in list(os.environ):
        if "PROXY" in name.upper():
            continue
        if _CREDENTIAL_ENV.search(name):
            del os.environ[name]
    tmp = tempfile.TemporaryDirectory(prefix="g4f-registry-gen-")
    os.environ["G4F_CONFIG_DIR"] = tmp.name
    os.environ["G4F_CACHE_DIR"] = str(Path(tmp.name) / "cache")
    os.environ["G4F_PROVIDER_MODELS_CACHE_FILE"] = str(
        Path(tmp.name) / "provider_models_cache.json"
    )
    os.environ["G4F_LATELY_USED_FILE"] = str(Path(tmp.name) / "lately_used.json")
    # Provider cookie loading also looks at ./har_and_cookies relative
    # to the working directory; generate from the isolated directory.
    os.chdir(tmp.name)
    sys.path.insert(0, str(REPO_ROOT))
    return tmp


def _load_current() -> tuple[dict, list]:
    """Parse the currently packaged files for the diff summary."""
    import ast

    values: dict = {}
    tree = ast.parse(MODEL_MAP_FILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            values[node.target.id] = ast.literal_eval(node.value)
    providers = json.loads(PROVIDERS_FILE.read_text(encoding="utf-8"))
    return values, providers


def _validate(model_map: dict, models_count: dict, model_aliases: dict,
              providers: list, expected_providers: set) -> list[str]:
    problems = []
    for name, count in models_count.items():
        if name not in model_map or len(model_map[name]) != count:
            problems.append(f"models_count[{name!r}]={count} does not match map")
    for alias, target in model_aliases.items():
        if target not in model_map:
            problems.append(f"model_aliases[{alias!r}] -> missing {target!r}")
    names = [provider["name"] for provider in providers]
    if len(names) != len(set(names)):
        problems.append("providers.json contains duplicate names")
    if set(names) != expected_providers:
        problems.append(
            "providers.json names != working registry + AnyProvider: "
            f"extra={sorted(set(names) - expected_providers)} "
            f"missing={sorted(expected_providers - set(names))}"
        )
    # Verified Gemini API replacement mapping (see g4f/models.py):
    # legacy names must keep resolving, replacements must be listed.
    for legacy, replacement in (
        ("gemini-2.5-pro", "gemini-3.8-flash"),
        ("gemini-2.5-flash", "gemini-3.5-flash-lite"),
    ):
        if replacement not in model_map:
            problems.append(f"{replacement} missing from model_map")
        if legacy not in model_map and model_aliases.get(legacy) != replacement:
            problems.append(f"legacy {legacy} does not resolve to {replacement}")
    return problems


async def _generate(offline: bool) -> tuple[str, str, dict]:
    from g4f import Provider
    from g4f.Provider import ProviderLoader
    from g4f.providers.any_provider import AnyProvider, PROVIDERS_LIST_3
    from g4f.providers.provider_info import build_providers_list, provider_info
    from g4f.providers.provider_router import ProviderRouter, _static_models

    if not offline:
        # The router's 4s probe timeout is tuned for request routing;
        # for generation a longer timeout avoids catalogs dropping in
        # and out of the map between runs.
        original_get_provider_models = ProviderRouter.get_provider_models

        async def patient_models(provider, api_key=None, timeout=20.0, refresh=False):
            return await original_get_provider_models(
                provider, api_key=api_key, timeout=20.0, refresh=refresh
            )

        ProviderRouter.get_provider_models = patient_models  # type: ignore[method-assign]
    if offline:
        async def static_models(provider, api_key=None, timeout=0, refresh=False):
            return tuple(_static_models(provider))

        ProviderRouter.get_provider_models = static_models  # type: ignore[method-assign]
        for name in PROVIDERS_LIST_3:
            provider = ProviderLoader.from_name(name)
            provider.get_models = (  # type: ignore[method-assign]
                lambda provider=provider: _static_models(provider)
            )

    # Snapshot providers.json before catalog probing: get_models()
    # calls populate image/audio/video model lists and live flags on
    # the provider classes, and those live counts must not leak into
    # the packaged file (they would depend on which catalogs happened
    # to answer).  Only the AnyProvider entry is refreshed afterwards,
    # so its counts match the regenerated map.
    providers = build_providers_list(Provider.__providers__)

    await AnyProvider.create_model_map()
    model_map_text = AnyProvider.render_model_map()
    assert providers[0]["name"] == "AnyProvider"
    providers[0] = provider_info(AnyProvider)
    # Same rendering as Api._write_providers_cache (no trailing newline).
    providers_text = json.dumps(providers, indent=2)
    expected = {"AnyProvider"} | {
        provider.__name__ for provider in Provider.__providers__ if provider.working
    }
    state = {
        "model_map": AnyProvider.model_map,
        "models_count": AnyProvider.models_count,
        "model_aliases": AnyProvider.model_aliases or {},
        "audio_models": AnyProvider.audio_models,
        "image_models": AnyProvider.image_models,
        "vision_models": AnyProvider.vision_models,
        "video_models": AnyProvider.video_models,
        "parents": AnyProvider.parents,
        "providers": providers,
        "expected_providers": expected,
    }
    return model_map_text, providers_text, state


def _summarize(before: dict, before_providers: list, state: dict) -> None:
    def count(values: dict, key: str) -> int:
        return len(values.get(key) or {})

    print("any_model_map.py:")
    for key in ("model_map", "models_count", "model_aliases", "parents",
                "audio_models", "image_models", "vision_models", "video_models"):
        print(f"  {key}: {count(before, key)} -> {count(state, key)}")
    old_models = set((before.get("model_map") or {}).keys())
    new_models = set(state["model_map"].keys())
    print(f"  models added: {sorted(new_models - old_models)}")
    print(f"  models removed: {sorted(old_models - new_models)}")
    old_providers_in_map = {
        name for entry in (before.get("model_map") or {}).values() for name in entry
    }
    new_providers_in_map = {
        name for entry in state["model_map"].values() for name in entry
    }
    print(f"  providers in map: {len(old_providers_in_map)} -> "
          f"{len(new_providers_in_map)} "
          f"(+{sorted(new_providers_in_map - old_providers_in_map)} "
          f"-{sorted(old_providers_in_map - new_providers_in_map)})")
    for name in sorted(new_models):
        if "gemini" in name or "gemma" in name or "gpt-image" in name:
            print(f"  {name}: {state['model_map'][name]}")
    for legacy in ("gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.5-flash-lite"):
        print(f"  alias {legacy}: {state['model_aliases'].get(legacy)!r} "
              f"(in map: {legacy in state['model_map']})")
    old_names = {provider["name"] for provider in before_providers}
    new_names = {provider["name"] for provider in state["providers"]}
    print(f"providers.json: {len(before_providers)} -> {len(state['providers'])} "
          f"(+{sorted(new_names - old_names)} -{sorted(old_names - new_names)})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true",
                        help="use static model lists only, no catalog requests")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if the packaged files differ from generated")
    args = parser.parse_args()

    before, before_providers = _load_current()
    tmp = _isolate_environment()
    try:
        model_map_text, providers_text, state = asyncio.run(
            _generate(offline=args.offline)
        )
    finally:
        tmp.cleanup()

    _summarize(before, before_providers, state)
    problems = _validate(
        state["model_map"], state["models_count"], state["model_aliases"],
        state["providers"], state["expected_providers"],
    )
    if problems:
        print("validation problems:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    if args.check:
        stale = []
        if MODEL_MAP_FILE.read_text(encoding="utf-8") != model_map_text:
            stale.append(str(MODEL_MAP_FILE.relative_to(REPO_ROOT)))
        if PROVIDERS_FILE.read_text(encoding="utf-8") != providers_text:
            stale.append(str(PROVIDERS_FILE.relative_to(REPO_ROOT)))
        if stale:
            print(f"stale: {', '.join(stale)} (rerun without --check)")
            return 1
        print("registry files are up to date")
        return 0

    MODEL_MAP_FILE.write_text(model_map_text, encoding="utf-8")
    PROVIDERS_FILE.write_text(providers_text, encoding="utf-8")
    print(f"wrote {MODEL_MAP_FILE.relative_to(REPO_ROOT)} and "
          f"{PROVIDERS_FILE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
