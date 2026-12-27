from __future__ import annotations

import copy
from typing import Any, Optional, Union

from .. import debug, version
from ..errors import (
    ProviderNotFoundError,
    ModelNotFoundError,
    ProviderNotWorkingError,
    StreamNotSupportedError,
)
from ..models import Model, ModelUtils, default, default_vision
from ..Provider import ProviderUtils
from ..providers.types import BaseRetryProvider, ProviderType
from ..providers.retry_provider import IterListProvider


def convert_to_provider(provider: str) -> Optional[ProviderType]:
    """A provider (or a retry list for "A B") by name; None for an empty name."""
    if " " in provider:
        provider_list = [
            ProviderUtils.convert[p]
            for p in provider.split()
            if p in ProviderUtils.convert
        ]
        if not provider_list:
            raise ProviderNotFoundError(f"Providers not found: {provider}")
        return IterListProvider(provider_list, False)
    if provider in ProviderUtils.convert:
        converted: ProviderType = ProviderUtils.convert[provider]
        return converted
    if provider:
        raise ProviderNotFoundError(f"Provider not found: {provider}")
    return None


def get_model_and_provider(
    model: Union[Model, str],
    provider: Union[ProviderType, str, None],
    stream: bool = False,
    ignore_working: bool = False,
    ignore_stream: bool = False,
    logging: bool = True,
    has_images: bool = False,
) -> tuple[str, ProviderType]:
    """
    Retrieves the model and provider based on input parameters.

    Args:
        model (Union[Model, str]): The model to use, either as an object or a string identifier.
        provider (Union[ProviderType, str, None]): The provider to use, either as an object, a string identifier, or None.
        stream (bool): Indicates if the operation should be performed as a stream.
        ignored (list[str], optional): List of provider names to be ignored.
        ignore_working (bool, optional): If True, ignores the working status of the provider.
        ignore_stream (bool, optional): If True, ignores the streaming capability of the provider.

    Returns:
        tuple[str, ProviderType]: A tuple containing the model name and the provider type.

    Raises:
        ProviderNotFoundError: If the provider is not found.
        ModelNotFoundError: If the model is not found.
        ProviderNotWorkingError: If the provider is not working.
        StreamNotSupportedError: If streaming is not supported by the provider.
    """
    if debug.version_check:
        debug.version_check = False
        import threading
        threading.Thread(target=version.utils.check_version, daemon=True).start()

    if isinstance(provider, str):
        provider = convert_to_provider(provider)

    # Check if model string specifies agent-tools or Provider:Model format
    if isinstance(model, str):
        if model.startswith("agent-tools") or model.startswith("agent:"):
            from ..Provider.free.AgentTools import AgentTools
            return model, AgentTools
        if ":" in model and not provider:
            splited = model.split(":", 1)
            if splited[0] in ProviderUtils.convert:
                provider = ProviderUtils.convert[splited[0]]
                model = splited[1] if len(splited) > 1 else getattr(provider, "default_model", "auto")

    if not provider:
        # Check config.yaml custom model routes first
        if isinstance(model, str):
            try:
                from ..providers.config_provider import (
                    RouterConfig,
                    ConfigModelProvider,
                )

                route_config = RouterConfig.get(model)
                if route_config is not None:
                    config_provider = ConfigModelProvider(route_config)
                    debug.last_provider = config_provider
                    debug.last_model = model
                    if logging:
                        debug.log(f"Using config.yaml route for model {model!r}")
                    return model, config_provider
            except Exception as e:
                debug.error("config.yaml: Error resolving config route:", e)

        if isinstance(model, str):
            if model in ModelUtils.convert:
                model = ModelUtils.convert[model]
            else:
                dynamic_model = ModelUtils.get_model(model)
                if dynamic_model is not None:
                    model = dynamic_model

        if not model or model == "auto":
            if has_images:
                model = default_vision
                provider = default_vision.best_provider
            else:
                model = default
                provider = model.best_provider
        elif isinstance(model, str):
            provider = default.best_provider
        elif isinstance(model, Model):
            provider = model.best_provider
        else:
            raise ValueError(f"Unexpected type: {type(model)}")
    if not provider:
        raise ProviderNotFoundError(f"No provider found for model: {model}")

    if isinstance(provider, str):
        provider = convert_to_provider(provider)
    if provider is None:
        raise ProviderNotFoundError(f"No provider found for model: {model}")

    provider_name = (
        provider.__name__ if hasattr(provider, "__name__") else type(provider).__name__
    )

    if isinstance(model, Model):
        model = model.get_long_name()

    if not ignore_working and not provider.working:
        raise ProviderNotWorkingError(f"{provider_name} is not working")

    if isinstance(provider, BaseRetryProvider):
        if not ignore_working:
            # Filter a copy: model lists are shared between requests, and
            # get_providers() orders them for this moment (cooling-down
            # providers last), which must not become their stored order.
            available = getattr(
                provider, "get_providers", lambda _: getattr(provider, "providers")
            )([])
            provider = copy.copy(provider)
            provider.providers = [p for p in available if getattr(p, "working", False)]

    if not ignore_stream and not provider.supports_stream and stream:
        raise StreamNotSupportedError(
            f'{provider_name} does not support "stream" argument'
        )

    if logging:
        if model:
            debug.log(f"Using {provider_name} provider and {model} model")
        else:
            debug.log(f"Using {provider_name} provider")

    debug.last_provider = provider
    debug.last_model = model

    return model, provider


def get_last_provider(
    as_dict: bool = False,
) -> Union[ProviderType, dict[str, Optional[str]], None]:
    """
    Retrieves the last used provider.

    Args:
        as_dict (bool, optional): If True, returns the provider information as a dictionary.

    Returns:
        Union[ProviderType, dict[str, str]]: The last used provider, either as an object or a dictionary.
    """
    last: Optional[ProviderType] = debug.last_provider
    if isinstance(last, BaseRetryProvider):
        last = last.last_provider
    if as_dict:
        if last:
            return {
                "name": last.__name__
                if hasattr(last, "__name__")
                else type(last).__name__,
                "url": last.url,
                "model": debug.last_model,
                "label": getattr(last, "label", None)
                if hasattr(last, "label")
                else None,
            }
        else:
            return {}
    return last
