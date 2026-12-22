"""Regressions found while making the core modules pass mypy --strict."""

from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from g4f.Provider import ProviderLoader
from g4f.Provider.needs_auth.OpenaiChat import OpenaiChat
from g4f.Provider.openai.har_file import RequestConfig, arkose_url
from g4f.providers import any_provider
from g4f.providers.any_provider import AnyModelProviderMixin


class _Stop(Exception):
    pass


class FakeModelsProvider:
    __name__ = "FakeModelsProvider"
    working = True
    model_aliases = None
    needs_auth = False

    @classmethod
    def get_parent(cls) -> str:
        return cls.__name__

    @classmethod
    def get_models(cls, **kwargs: Any) -> list[str]:
        return ["gpt-4"]


class OtherProvider:
    __name__ = "OtherProvider"
    working = False
    model_aliases = None

    @classmethod
    def get_parent(cls) -> str:
        return cls.__name__


class CreateModelMapTest(unittest.TestCase):
    def test_provider_models_are_merged(self) -> None:
        # create_model_map called a missing cls.get_provider_models: the
        # AttributeError was swallowed and no provider's models were merged.
        class Mixin(AnyModelProviderMixin):
            models_count: dict[str, Any] = {}
            model_aliases: dict[str, Any] = {}
            parents: dict[str, list[str]] = {}

        def from_name(name: str) -> Any:
            if name == "FakeModelsProvider":
                return FakeModelsProvider
            return OtherProvider

        with patch.object(any_provider, "PROVIDERS_LIST_3", []), patch.object(
            ProviderLoader, "names", ["FakeModelsProvider"]
        ), patch.object(ProviderLoader, "from_name", side_effect=from_name):
            asyncio.run(Mixin.create_model_map())

        self.assertEqual(Mixin.model_map["gpt-4"].get("FakeModelsProvider"), "gpt-4")


class ExtendIgnoredTest(unittest.TestCase):
    def test_children_are_not_duplicated(self) -> None:
        parents = {"Parent": ["ChildA", "ChildB"]}
        with patch.object(any_provider, "parents", parents):
            ignored = AnyModelProviderMixin.extend_ignored(["Parent", "ChildA"])
        self.assertEqual(ignored, ["Parent", "ChildA", "ChildB"])


class OpenaiChatArkoseCaptureTest(unittest.TestCase):
    def test_arkose_request_is_captured(self) -> None:
        # arkReq() was called without its required arkCookies argument, so
        # the CDP request handler raised TypeError for the arkose request.
        handlers: list[Any] = []

        class Page:
            async def send(self, command: Any) -> None:
                return None

            def add_handler(self, event_type: Any, handler: Any) -> None:
                handlers.append(handler)

            async def reload(self) -> None:
                raise _Stop()

        with patch.object(OpenaiChat, "request_config", RequestConfig()):
            with self.assertRaises(_Stop):
                asyncio.run(OpenaiChat._nodriver_auth_page(Page()))
            self.assertEqual(len(handlers), 1)
            event = SimpleNamespace(
                request=SimpleNamespace(
                    url=arkose_url,
                    headers={"User-Agent": "UA"},
                    post_data="a=b",
                )
            )
            handlers[0](event)
            ark = OpenaiChat.request_config.arkose_request
            self.assertIsNotNone(ark)
            assert ark is not None
            self.assertEqual(ark.arkCookies, {})
            self.assertEqual(ark.userAgent, "UA")


if __name__ == "__main__":
    unittest.main()
