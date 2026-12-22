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
    python etc/tool/generate_registry.py --check    # CI drift check
    python etc/tool/generate_registry.py --check-live  # byte-compare live

``--check`` is the deterministic, network-free drift check wired into
CI (Validate workflow + etc/unittest/test_registry.py).  The packaged
files are generated from live catalogs, so a byte comparison against
a fresh live generation is not reproducible (catalogs drift, time
out, and are auth-gated); instead ``--check`` regenerates from the
static lists only (``--offline``) and fails when the committed files
drift from everything that generation can prove:

* every statically derived model key and provider claim is present in
  the committed map (live catalogs may add more, and may overwrite a
  claim's catalog id, so presence -- not the id -- is checked;
  auth-gated and optional-dependency providers are exempt, see
  ``STATIC_CLAIM_EXCLUSIONS`` / ``ENV_DEPENDENT_PROVIDERS``);
* ``parents`` and the audio/image/vision/video lists cover the
  statically derived entries;
* ``providers.json`` matches the static provider metadata exactly
  (order included), except the AnyProvider counts, which must match
  the committed map's capability lists, the ``nodriver`` field (GLM
  derives it from optional-dependency availability), and providers
  whose ``working`` flag depends on optional dependencies
  (``ENV_DEPENDENT_PROVIDERS``);
* the committed files are internally consistent (models_count,
  alias targets, claim-value aliases, registry legacy aliases, no
  duplicates or empty claims, every named provider still resolves)
  and byte-identical to their canonical rendering, so hand edits and
  nondeterministic ordering fail.

``--check-live`` keeps the old strict byte comparison against a live
regeneration for maintainers; it is not a CI gate.

Generation must be reproducible and must not bake in whoever ran it,
so before importing g4f this script:

* removes credential-looking environment variables (API keys, tokens,
  secrets, passwords, cookies) -- proxy variables are kept, catalog
  requests go through them;
* points the g4f config/cache directories at a fresh temporary
  directory, so cached logins and cached model lists are not read
  and nothing is written back to the real cache.

Only catalog ``get_models()`` calls are made (GETs); no generation
calls.  Live catalogs drift and occasionally time out, so a
``--check-live`` can flag small differences (an alias or two) shortly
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

# Providers whose `working` flag depends on optional dependencies
# being installed in the generating environment (working = has_*).
# They may be present in the committed providers.json but absent from
# a static regeneration (or vice versa) without that being drift.
ENV_DEPENDENT_PROVIDERS = frozenset({
    "Local",
    "MarkItDown",
    "EdgeTTS",
    "gTTS",
    "DeepSeek",
    "DDGS",
    "YouTube",
})

# Providers whose static `models` list over-claims what an
# unauthenticated catalog probe returns, so the live-generated map
# legitimately carries none of their static claims.  Their claims are
# exempt from the --check presence rule; everything else about them
# (providers.json metadata, resolvability) is still checked.
STATIC_CLAIM_EXCLUSIONS = {
    # Premium model list gated behind a HAR session:
    # unauthenticated get_models() returns fallback_models ([""])
    # only, so no BlackboxPro claim reaches the generated map.
    "BlackboxPro": "auth-gated premium model list",
}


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


def check_drift(committed: dict, committed_providers: list, state: dict, *,
                model_map_text: str, rendered_committed_text: str,
                providers_text: str,
                known_providers: set) -> list[str]:
    """Deterministic drift check: committed files vs static generation.

    ``committed`` is the parsed any_model_map.py, ``state`` the result
    of an offline ``_generate()``.  Pure: no I/O, no network, so tests
    can feed it mutated fixtures.  Returns a list of problems; empty
    means no drift.  See the module docstring for the exact rules.
    """
    problems: list[str] = []
    model_map = committed.get("model_map") or {}
    models_count = committed.get("models_count") or {}
    model_aliases = committed.get("model_aliases") or {}

    # Canonical rendering: hand edits / nondeterministic ordering.
    if model_map_text != rendered_committed_text:
        problems.append(
            "any_model_map.py is not the canonical rendering of its "
            "contents (hand-edited or reordered); regenerate it"
        )
    if providers_text != json.dumps(committed_providers, indent=2):
        problems.append(
            "providers.json is not the canonical rendering of its "
            "contents (hand-edited or reordered); regenerate it"
        )

    # Internal consistency of the committed map.
    for name, claims in model_map.items():
        if not claims:
            problems.append(f"model_map[{name!r}] has no provider claims")
        expected_count = len(claims) if len(claims) > 1 else None
        if models_count.get(name) != expected_count:
            problems.append(
                f"models_count[{name!r}]={models_count.get(name)!r} "
                f"does not match {len(claims)} claims"
            )
    for name in models_count:
        if name not in model_map:
            problems.append(f"models_count[{name!r}] has no model_map entry")
    for alias, target in model_aliases.items():
        if target not in model_map:
            problems.append(f"model_aliases[{alias!r}] -> missing {target!r}")
        if alias in model_map:
            problems.append(f"model_aliases[{alias!r}] shadows a model_map key")
    for name, claims in model_map.items():
        for alias in claims.values():
            if (isinstance(alias, str) and alias and alias != name
                    and alias not in model_map and alias not in model_aliases):
                problems.append(
                    f"claim alias {alias!r} for {name!r} missing from "
                    "model_aliases"
                )
    for key in ("audio_models", "image_models", "vision_models",
                "video_models"):
        values = committed.get(key) or []
        if len(values) != len(set(values)):
            problems.append(f"{key} contains duplicates")
        missing = [v for v in (state.get(key) or []) if v not in values]
        if missing:
            problems.append(f"{key} is missing static entries {missing}")

    # Registry legacy-name aliases must resolve exactly as seeded.
    for alias, target in (state.get("registry_aliases") or {}).items():
        if model_aliases.get(alias) != target:
            problems.append(
                f"registry alias {alias!r} -> {target!r} missing from "
                "model_aliases"
            )

    # Every statically derived model key and provider claim must be
    # present.  Claim ids are not compared: a live catalog may
    # overwrite the static id with its own.
    for name, claims in (state.get("model_map") or {}).items():
        if name not in model_map:
            problems.append(
                f"static model {name!r} missing from committed model_map; "
                "regenerate the registry"
            )
            continue
        for provider in claims:
            # Auth-gated static lists over-claim (see
            # STATIC_CLAIM_EXCLUSIONS), and env-dependent providers
            # only claim in environments with their optional
            # dependencies installed (e.g. DeepSeek needs
            # wasmtime+numpy), while the committed files were
            # generated without them.
            if (provider in STATIC_CLAIM_EXCLUSIONS
                    or provider in ENV_DEPENDENT_PROVIDERS):
                continue
            if provider not in model_map[name]:
                problems.append(
                    f"static claim {provider!r} for {name!r} missing from "
                    "committed model_map; regenerate the registry"
                )

    # Parents: static children must be covered; committed names are
    # resolvability-checked below (a removed provider must not linger).
    committed_parents = committed.get("parents") or {}
    for parent, children in (state.get("parents") or {}).items():
        if parent in ENV_DEPENDENT_PROVIDERS:
            continue
        missing = [c for c in children
                   if c not in ENV_DEPENDENT_PROVIDERS
                   and c not in (committed_parents.get(parent) or [])]
        if missing:
            problems.append(
                f"parents[{parent!r}] is missing static children {missing}"
            )

    # Every provider named by the committed files must still resolve.
    named = {p for claims in model_map.values() for p in claims}
    for parent, children in committed_parents.items():
        named.add(parent)
        named.update(children)
    for provider in sorted(named - known_providers):
        problems.append(
            f"provider {provider!r} named in any_model_map.py no longer "
            "resolves; regenerate the registry"
        )

    # providers.json vs static provider metadata.
    names = [provider["name"] for provider in committed_providers]
    if len(names) != len(set(names)):
        problems.append("providers.json contains duplicate names")
    if not names or names[0] != "AnyProvider":
        problems.append("providers.json does not start with AnyProvider")
    generated = state.get("providers") or []
    generated_names = [provider["name"] for provider in generated]
    drifted = (set(names) ^ set(generated_names)) - ENV_DEPENDENT_PROVIDERS
    if drifted:
        problems.append(
            "providers.json names drift from the working registry: "
            f"{sorted(drifted)}; regenerate the registry"
        )
    common = [n for n in names if n in set(generated_names)]
    if common != [n for n in generated_names if n in set(names)]:
        problems.append("providers.json order drifts from the registry order")
    committed_by_name = {p["name"]: p for p in committed_providers}
    for entry in generated:
        name = entry["name"]
        if name not in committed_by_name:
            continue  # env-dependent absence, handled above
        committed_entry = committed_by_name[name]
        for field, value in entry.items():
            if field == "nodriver":
                continue  # optional-dependency availability (GLM)
            if name == "AnyProvider" and field in (
                    "image", "audio", "video"):
                value = len(committed.get(f"{field}_models") or [])
            if committed_entry.get(field) != value:
                problems.append(
                    f"providers.json[{name!r}][{field!r}]="
                    f"{committed_entry.get(field)!r} != static {value!r}; "
                    "regenerate the registry"
                )
        extra = set(committed_entry) - set(entry)
        if extra:
            problems.append(
                f"providers.json[{name!r}] has unknown fields {sorted(extra)}"
            )
    return problems


async def _generate(offline: bool) -> tuple[str, str, dict]:
    from g4f import Provider, models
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
        "registry_aliases": dict(models.ModelRegistry.all_aliases()),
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


def _known_providers(committed: dict) -> set:
    """Committed provider names that still resolve via ProviderLoader.

    A provider whose module fails to import because an optional
    dependency is missing counts as known (environment difference,
    not drift); only an unknown name is drift.
    """
    from g4f.Provider import ProviderLoader

    named = {p for claims in (committed.get("model_map") or {}).values()
             for p in claims}
    for parent, children in (committed.get("parents") or {}).items():
        named.add(parent)
        named.update(children)
    known = set()
    for name in named:
        try:
            if ProviderLoader.from_name(name) is not None:
                known.add(name)
        except ImportError as e:
            if "Provider not found" not in str(e):
                known.add(name)
        except Exception:
            known.add(name)
    return known


def _render_committed(committed: dict) -> str:
    """Canonical any_model_map.py rendering of the committed values."""
    from g4f.providers.any_provider import AnyProvider

    for key in ("audio_models", "image_models", "vision_models",
                "video_models", "model_map", "models_count", "parents",
                "model_aliases"):
        setattr(AnyProvider, key, committed.get(key))
    return AnyProvider.render_model_map()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true",
                        help="use static model lists only, no catalog requests")
    parser.add_argument("--check", action="store_true",
                        help="deterministic offline drift check for CI "
                             "(implies --offline, no network)")
    parser.add_argument("--check-live", action="store_true",
                        help="exit 1 if the packaged files differ byte for "
                             "byte from a live regeneration (not a CI gate)")
    args = parser.parse_args()
    if args.check and args.check_live:
        parser.error("--check and --check-live are mutually exclusive")

    before, before_providers = _load_current()
    tmp = _isolate_environment()
    try:
        model_map_text, providers_text, state = asyncio.run(
            _generate(offline=args.offline or args.check)
        )
        if args.check:
            problems = check_drift(
                before, before_providers, state,
                model_map_text=MODEL_MAP_FILE.read_text(encoding="utf-8"),
                rendered_committed_text=_render_committed(before),
                providers_text=PROVIDERS_FILE.read_text(encoding="utf-8"),
                known_providers=_known_providers(before),
            )
            if problems:
                print("registry drift detected:")
                for problem in problems:
                    print(f"  - {problem}")
                print("regenerate with: python etc/tool/generate_registry.py")
                return 1
            print(
                "registry drift check passed: "
                f"{len(before.get('model_map') or {})} committed models cover "
                f"{len(state['model_map'])} static models, "
                f"{len(before_providers)} providers match static metadata"
            )
            return 0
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

    if args.check_live:
        stale = []
        if MODEL_MAP_FILE.read_text(encoding="utf-8") != model_map_text:
            stale.append(str(MODEL_MAP_FILE.relative_to(REPO_ROOT)))
        if PROVIDERS_FILE.read_text(encoding="utf-8") != providers_text:
            stale.append(str(PROVIDERS_FILE.relative_to(REPO_ROOT)))
        if stale:
            print(f"stale: {', '.join(stale)} (rerun without --check-live)")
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
