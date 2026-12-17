"""Dead-model alias sweep: GPT-5/o3 shutdowns and Groq free limits.

Static/fake tests only -- no network, no generation.  Evidence
(probed 2026-12-17): OpenAI's deprecations page lists gpt-5/o3 and
their mini/nano/pro variants as shut down 2026-12-11 with
gpt-6.2-sol / gpt-6.1-terra / gpt-6-luna as replacements, the
gpt-image-1.5/1-mini family on 2026-12-01, and o1/o3-mini/o4-mini
earlier; the live DuckDuckGo/Pollinations catalogs and the GitHub
Copilot catalog list the GPT-6 names and no gpt-5/o3; Perplexity's
selector listed GPT-6.2 Sol and no GPT-5/o3.  Groq's rate-limits
docs list the free-plan table pinned below (request caps cut
effective 2026-12-14).  Auth-gated catalogs (OpenAI, GitHub
Copilot, Groq) and actual generation remain untested.
"""

from __future__ import annotations

import unittest

from g4f import models
from g4f.Provider.free.ChatGPT import ChatGPT
from g4f.Provider.free.ChatGPTLightweight import ChatGPTLightweight
from g4f.Provider.free.ChatGptOss import ChatGptOss
from g4f.Provider.free.Copilot import Copilot
from g4f.Provider.free.CopilotApp import CopilotApp
from g4f.Provider.free.CopilotLeagcy import Copilot as CopilotLegacy
from g4f.Provider.free.Perplexity import Perplexity
from g4f.Provider.github.GithubCopilot import GithubCopilot
from g4f.Provider.needs_auth.GithubCopilot import (
    GithubCopilot as GithubCopilotWeb,
)
from g4f.Provider.needs_auth.Groq import Groq
from g4f.Provider.needs_auth.OpenaiAccount import OpenaiAccount
from g4f.Provider.openai import models as openai_models

DEAD = ("gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-pro", "o3", "o3-pro")


class TestCentralRegistry(unittest.TestCase):
    def test_replacements_registered_dead_names_aliased(self):
        for name in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"):
            self.assertIn(name, models.__models__)
        for dead in DEAD + ("o1", "o3-mini", "o4-mini"):
            self.assertNotIn(dead, models.__models__)
        self.assertEqual(
            models.ModelUtils.get_model("gpt-5").name, "gpt-6.2-sol"
        )
        self.assertEqual(models.ModelUtils.get_model("o3").name, "gpt-6.2-sol")
        self.assertEqual(
            models.ModelUtils.get_model("gpt-5-mini").name, "gpt-6.1-terra"
        )
        self.assertEqual(
            models.ModelUtils.get_model("gpt-5-nano").name, "gpt-6-luna"
        )
        self.assertIs(models.o3_mini, models.gpt_6_2_sol)


class TestOpenaiWebModels(unittest.TestCase):
    def test_dead_names_not_advertised_but_resolve(self):
        for dead in DEAD + ("o1", "o3-mini", "o4-mini", "gpt-4"):
            self.assertNotIn(dead, openai_models.text_models)
            self.assertEqual(openai_models.model_aliases[dead], "auto")
        # Still-live names stay advertised.
        for live in ("gpt-5-2", "gpt-5-1", "gpt-4o", "gpt-4.1"):
            self.assertIn(live, openai_models.text_models)

    def test_dead_image_names_resolve_to_web_image_model(self):
        for dead in ("gpt-image-1", "gpt-image-1.5", "gpt-image-1-mini"):
            self.assertEqual(
                openai_models.model_aliases[dead], "gpt-image"
            )

    def test_chatgpt_guest_aliases(self):
        for name in DEAD + ("gpt-6.2-sol", "gpt-6-luna"):
            self.assertEqual(ChatGPT.get_model(name), "")
        self.assertNotIn("gpt-5", ChatGPTLightweight.models)
        self.assertEqual(ChatGPTLightweight.get_model("gpt-5"), "auto")
        self.assertEqual(OpenaiAccount.get_model("gpt-5"), "auto")
        self.assertEqual(OpenaiAccount.get_model("o3"), "auto")
        self.assertEqual(OpenaiAccount.get_model("gpt-5-2"), "gpt-5-2")


class TestCopilotModes(unittest.TestCase):
    def test_smart_mode_not_named_gpt5(self):
        for provider in (Copilot, CopilotLegacy):
            self.assertIn("Smart", provider.models)
            self.assertNotIn("Smart (GPT-5)", provider.models)
            self.assertEqual(provider.get_model("gpt-5"), "Smart")
            self.assertEqual(provider.get_model("Smart (GPT-5)"), "Smart")
            self.assertEqual(provider.get_model("o3"), "Think Deeper")

    def test_copilot_app_modes(self):
        self.assertEqual(CopilotApp.get_model("gpt-5"), "smart")
        self.assertEqual(CopilotApp.get_model("gpt-6.2-sol"), "smart")
        self.assertEqual(CopilotApp.get_model("o3"), "reasoning")


class TestPerplexity(unittest.TestCase):
    def test_dead_internal_ids_not_advertised(self):
        for dead in ("gpt5", "gpt5_thinking", "o3", "o3pro", "o3mini", "o1"):
            self.assertNotIn(dead, Perplexity.models)

    def test_dead_names_resolve_to_auto(self):
        for name in ("gpt-5", "gpt-5-thinking", "o3", "gpt5", "o3pro"):
            self.assertEqual(Perplexity.get_model(name), "auto")


class TestGithubCopilot(unittest.TestCase):
    def test_fallback_has_gpt6_no_dead(self):
        for provider, advertised in (
            (GithubCopilot, GithubCopilot.fallback_models),
            (GithubCopilotWeb, GithubCopilotWeb.models),
        ):
            for dead in ("gpt-5", "gpt-5-mini", "gpt-5.1", "gpt-5.2"):
                self.assertNotIn(dead, advertised)
            for live in ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"):
                self.assertIn(live, advertised)
            self.assertEqual(provider.default_model, "gpt-6-luna")
            self.assertEqual(provider.get_model("gpt-5"), "gpt-6.2-sol")
            self.assertEqual(provider.get_model("gpt-5-mini"), "gpt-6-luna")
            self.assertEqual(provider.get_model("o3"), "gpt-6.2-sol")


class TestChatGptOss(unittest.TestCase):
    def test_gpt5_nano_alias_only(self):
        self.assertNotIn("gpt-5-nano", ChatGptOss.models)
        self.assertEqual(ChatGptOss.get_model("gpt-5-nano"), "gpt-oss-120b")


class TestGroqFreeLimits(unittest.TestCase):
    def test_verified_free_plan_table(self):
        limits = Groq.free_tier_limits
        self.assertEqual(
            limits["openai/gpt-oss-120b"],
            {"rpm": 10, "rpd": 100, "tpm": 8_000, "tpd": 200_000},
        )
        self.assertEqual(limits["openai/gpt-oss-safeguard-20b"]["rpm"], 3)
        self.assertEqual(
            limits["whisper-large-v3"],
            {"rpm": 10, "rpd": 100, "ash": 1_800, "asd": 7_200},
        )
        # The deprecated Llama models are not on the free plan.
        self.assertNotIn("llama-3.3-70b-versatile", limits)

    def test_llama_migration_aliases(self):
        self.assertEqual(
            Groq.model_aliases["llama-3.1-8b-instant"], "openai/gpt-oss-20b"
        )
        self.assertEqual(
            Groq.model_aliases["llama-3.3-70b-versatile"],
            "openai/gpt-oss-120b",
        )


__all__ = [
    "TestCentralRegistry",
    "TestOpenaiWebModels",
    "TestCopilotModes",
    "TestPerplexity",
    "TestGithubCopilot",
    "TestChatGptOss",
    "TestGroqFreeLimits",
]
