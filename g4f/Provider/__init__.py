from __future__ import annotations

import types, importlib, importlib.util, sys, threading

from ..providers.types import BaseProvider, ProviderType as ProviderType
from ..providers.retry_provider import RetryProvider, IterListProvider as IterListProvider, RotatedProvider, ProviderCircuitBreaker
from ..providers.base_provider import AsyncProvider, AsyncGeneratorProvider
from ..providers.create_images import CreateImagesProvider
from .. import debug
from .provider_modules import (
    ALIASES, EXTRA_PROVIDERS, NORMALIZED_ALIASES, PROVIDER_MODULES, PROVIDERS, REMOTE_PROVIDERS,
)
from typing import Any, Optional, cast

__others__ = [
    "AnyProvider",
    "BaseProvider",
    "ProviderType",
    "RetryProvider",
    "IterListProvider",
    "RotatedProvider",
    "ProviderCircuitBreaker",
    "AsyncProvider",
    "AsyncGeneratorProvider",
    "CreateImagesProvider",
    "ProviderUtils",
    "ProviderLoader",
]

def _normalize(name: str) -> str:
    return name.lower().replace("-", "").replace("_", "")


class ProviderLoader:
    """Imports providers by name, each on first use (see provider_modules)."""

    names: list[str] = list(PROVIDERS)
    extra: list[str] = list(EXTRA_PROVIDERS)
    loaded: dict[str, ProviderType] = {}
    ignored: list[str] = []
    # Importing provider modules is expensive (dozens of imports and several
    # seconds on a cold interpreter).  The GUI issues provider/model requests
    # concurrently, so serialize cache misses instead of loading the same
    # module several times in parallel.
    _load_lock = threading.RLock()
    _providers_cache: Optional[list[Any]] = None
    _providers_cache_key: Optional[tuple[Any, ...]] = None
    # Only listed providers are found regardless of case: a lower-case name
    # such as "openrouter" or "custom" belongs to the live registry of
    # AbstractClientFactory, which is asked after this loader.
    _lower_names: dict[str, str] = {
        **{_normalize(name): name for name in PROVIDERS},
        **NORMALIZED_ALIASES,
    }

    @classmethod
    def resolve(cls, name: str) -> Optional[str]:
        """Return the canonical name of a provider without importing it."""
        name = ALIASES.get(name, name)
        if name == "AnyProvider" or name in PROVIDER_MODULES:
            return name
        return cls._lower_names.get(_normalize(name))

    @classmethod
    def from_name(cls, name: str) -> Optional[ProviderType]:
        if not name or not isinstance(name, str):
            return None
        provider = cls.loaded.get(name)
        if provider is not None:
            return provider
        canonical = cls.resolve(name)
        if canonical is None:
            raise ImportError(f"Provider not found: {name}")
        with cls._load_lock:
            # Another thread may have loaded it while we waited.
            provider = cls.loaded.get(canonical)
            if provider is None:
                provider = cls._load(canonical)
                cls.loaded[canonical] = provider
            cls.loaded[name] = provider
            return provider

    @classmethod
    def all(cls) -> list[Any]:
        """Return every non-ignored provider, loading the list only once.

        ``g4f.Provider.__providers__`` is used by the GUI and the API on every
        provider listing.  Re-walking ``names`` (and importing each provider)
        for every request dominated cold-start latency, so the result is
        cached and only rebuilt when ``ProviderLoader.ignored`` changes.
        """
        cache_key = tuple(cls.ignored)
        if cls._providers_cache is not None and cls._providers_cache_key == cache_key:
            return cls._providers_cache
        with cls._load_lock:
            if cls._providers_cache is not None and cls._providers_cache_key == cache_key:
                return cls._providers_cache
            providers_list = []
            for provider_name in cls.names:
                if provider_name in cls.ignored:
                    continue
                try:
                    providers_list.append(cls.from_name(provider_name))
                except ImportError:
                    pass
            cls._providers_cache = providers_list
            cls._providers_cache_key = cache_key
            return providers_list

    @classmethod
    def _load(cls, name: str) -> ProviderType:
        """Import the provider with this canonical name."""
        debug.log(f"Loading provider: {name}")
        if name == "AnyProvider":
            from ..providers.any_provider import AnyProvider

            return AnyProvider
        if name in REMOTE_PROVIDERS:
            return cls._create_remote(name)
        module = importlib.import_module(f"{__name__}.{PROVIDER_MODULES[name]}")
        try:
            return cast(ProviderType, getattr(module, name))
        except AttributeError as e:
            raise ImportError(f"Provider '{name}' not found in {module.__name__}") from e

    @classmethod
    def _create_remote(cls, name: str) -> ProviderType:
        from ..client.factory import AbstractClientFactory

        client_name, address, attributes = REMOTE_PROVIDERS[name]
        provider = AbstractClientFactory.create_provider(client_name, address)
        assert provider is not None
        provider.__name__ = name
        for key, value in attributes.items():
            setattr(provider, key, value)
        return provider


__all__ = __others__ + ProviderLoader.names + ProviderLoader.extra

def __getattr__(name: str) -> Any:
    if name == "__providers__":
        # Load all providers if specifically requested (cached afterwards).
        return ProviderLoader.all()
    value = globals().get(name)
    # Importing a provider submodule (e.g. g4f.Provider.ChatGPT) sets the
    # module object as a package attribute, shadowing the provider class of
    # the same name.  Prefer the class from ProviderLoader so callers always
    # get a provider, and fall back to the module only if it is not a provider.
    if value is not None and not isinstance(value, types.ModuleType):
        return value
    if name not in ProviderLoader.names and name not in ProviderLoader.extra:
        # A submodule name wins over a case-insensitive provider match:
        # g4f.Provider.local is the subpackage, g4f.Provider.Local the
        # provider (same for glm/GLM and qwen/Qwen).  Returning the class
        # here breaks dotted traversal such as
        # mock.patch("g4f.Provider.local.Ollama.get_cookies_dir") on
        # Python 3.10, whose mock resolves each component with getattr.
        submodule = sys.modules.get(f"{__name__}.{name}")
        if submodule is not None:
            return submodule
        if value is not None:
            return value
        try:
            spec = importlib.util.find_spec(f"{__name__}.{name}")
        except (ImportError, AttributeError, ValueError):
            spec = None
        if spec is not None:
            return importlib.import_module(f"{__name__}.{name}")
    try:
        return ProviderLoader.from_name(name)
    except ImportError as e:
        if value is not None:
            return value
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'") from e


def __dir__() -> list[str]:
    return __all__


class _ConvertDict(dict):  # type: ignore[type-arg]
    def __contains__(self, item: object) -> bool:
        if not isinstance(item, str):
            return False
        try:
            return ProviderLoader.from_name(item) is not None
        except Exception:
            return False

    def __getitem__(self, item: str) -> Any:
        try:
            return ProviderLoader.from_name(item)
        except Exception as e:
            raise KeyError(f"Provider '{item}' not found") from e

    def keys(self) -> Any:
        return ProviderLoader.names

    def items(self) -> Any:
        return [(k, self[k]) for k in ProviderLoader.names]

    def get(self, item: str, default: Any = None) -> Any:
        try:
            return self[item]
        except KeyError:
            return default


__map__ = _ConvertDict()


class ProviderUtils:
    convert = __map__

    @classmethod
    def get_by_label(cls, label: str) -> ProviderType:
        if not label:
            raise ValueError("Label must be provided")

        # Check explicit map
        try:
            provider = ProviderLoader.from_name(label)
            if provider is not None:
                return provider
        except ImportError:
            pass

        # Fallback to search
        for provider_name in ProviderLoader.names:
            if provider_name.lower().startswith(label.lower()):
                try:
                    provider = ProviderLoader.from_name(provider_name)
                    if provider is not None and provider.working:
                        return provider
                except ImportError:
                    pass

        raise ValueError(f"Provider with label '{label}' not found")


class LazyProviderModule(types.ModuleType):
    def __getattribute__(self, name: str) -> Any:
        if name.startswith("__"):
            return super().__getattribute__(name)

        try:
            return __getattr__(name)
        except AttributeError:
            pass

        return super().__getattribute__(name)


sys.modules[__name__].__class__ = LazyProviderModule
