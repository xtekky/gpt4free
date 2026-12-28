"""Where every provider lives: provider name -> module below ``g4f.Provider``.

Add a new provider here, or it cannot be found by its name;
``etc/unittest/test_provider_loader.py`` fails for files that are missing.
The order is the order of the provider lists in the GUI and the API.
"""

from __future__ import annotations

from typing import Any, Optional

#: Not a module: created from an API address, see ``REMOTE_PROVIDERS``.
REMOTE = ""

#: Listed providers.
PROVIDERS: dict[str, str] = {
    "Antigravity": "needs_auth.Antigravity",
    "AgentTools": "free.AgentTools",
    "Airforce": "needs_auth.Airforce",
    "AIHorde": "free.AIHorde",
    "BingCreateImages": "needs_auth.BingCreateImages",
    "BraveSearch": "free.BraveSearch",
    "BlackForestLabs_Flux1Dev": "hf_space.BlackForestLabs_Flux1Dev",
    "BlackForestLabs_Flux1KontextDev": "hf_space.BlackForestLabs_Flux1KontextDev",
    "BlackboxPro": "needs_auth.BlackboxPro",
    "CachedSearch": "search.CachedSearch",
    "Cerebras": "needs_auth.Cerebras",
    "Claude": "needs_auth.Claude",
    "ClaudePlan": "needs_auth.ClaudePlan",
    "Cloudflare": "free.Cloudflare",
    "CohereForAI_C4AI_Command": "hf_space.CohereForAI_C4AI_Command",
    "Copilot": "free.Copilot",
    "DeepInfra": "free.DeepInfra",
    "DeepSeek": "needs_auth.DeepSeek",
    "DuckDuckGo": "free.DuckDuckGo",
    "EdgeTTS": "audio.EdgeTTS",
    "ElevenLabs": "audio.ElevenLabs",
    "G4FSpace": REMOTE,
    "GLM": "glm",
    "Gemini": "needs_auth.Gemini",
    "GeminiCLI": "needs_auth.GeminiCLI",
    "GeminiPro": "needs_auth.GeminiPro",
    "GithubCopilot": "github.GithubCopilot",
    "GoogleAiMode": "search.GoogleAiMode",
    "GoogleSearch": "search.GoogleSearch",
    "Grok": "needs_auth.Grok",
    "Groq": "needs_auth.Groq",
    "HailuoAI": "needs_auth.mini_max",
    "HuggingChat": "needs_auth.hf",
    "HuggingFace": "needs_auth.hf",
    "HuggingFaceMedia": "needs_auth.hf",
    "HuggingSpace": "hf_space",
    "Arena": "needs_auth.Arena",
    "Local": "local.Local",
    "LlamaCpp": "local.LlamaCpp",
    "MarkItDown": "audio.MarkItDown",
    "MetaAI": "needs_auth.MetaAI",
    "MetaAIAccount": "needs_auth.MetaAIAccount",
    "Muse": "needs_auth.Muse",
    "MuseAPI": "needs_auth.Muse",
    "Nvidia": "needs_auth.Nvidia",
    "RelayRouter": REMOTE,
    "KiloCode": "free.KiloCode",
    "Ollama": "local.Ollama",
    "OmniRoute": "local.OmniRoute",
    "PiFreeflow": "local.PiFreeflow",
    "OpenaiAccount": "needs_auth.OpenaiAccount",
    "OpenAIFM": "audio.OpenAIFM",
    "OpenCodeFree": "local.OpenCodeFree",
    "OpenRouterFree": "free.OpenRouterFree",
    "OVHcloud": "free.OVHcloud",
    "ChatGPT": "free.ChatGPT",
    "OperaAria": "free.OperaAria",
    "Perplexity": "free.Perplexity",
    "Pi": "needs_auth.Pi",
    "Pollinations": "free.Pollinations",
    "PollinationsAudio": "audio.PollinationsAudio",
    "PollinationsImage": "free.PollinationsImage",
    "Qwen": "free.Qwen",
    "QwenCode": "qwen.QwenCode",
    "SearXNG": "search.SearXNG",
    "StabilityAI_SD35Large": "hf_space.StabilityAI_SD35Large",
    "TeachAnything": "free.TeachAnything",
    "WhiteRabbitNeo": "needs_auth.WhiteRabbitNeo",
    "You": "needs_auth.You",
    "YouTube": "search.YouTube",
    "Yqcloud": "free.Yqcloud",
    "gTTS": "audio.gTTS",
}

#: Exported and found by name, but left out of the provider lists.
EXTRA_PROVIDERS: dict[str, str] = {
    "APIRoute": "extra.APIRoute",
    "AinestraCloud": "extra.AinestraCloud",
    "AIHubMix": "extra.AIHubMix",
    "BlazeAPI": "extra.BlazeAPI",
    "Requesty": "extra.Requesty",
    "VoidAI": "extra.VoidAI",
    "ZenMux": "extra.ZenMux",
    "LLM7": REMOTE,
    "OpenCode": "needs_auth.OpenCode",
    "OpenaiTemplate": "template.OpenaiTemplate",
    "OrcaRouter": REMOTE,
    "AIBadgr": "extra.AIBadgr",
    "Anthropic": "needs_auth.Anthropic",
    "GigaChat": "needs_auth.GigaChat",
    "GithubCopilotAPI": "extra.GithubCopilotAPI",
    "CheaperInference": "extra.CheaperInference",
    "MiniMax": "needs_auth.mini_max",
    "OpenaiAPI": "extra.OpenaiAPI",
    "Cohere": "needs_auth.Cohere",
    "OpenRouter": "needs_auth.OpenRouter",
    "PerplexityApi": "extra.PerplexityApi",
    "PhindAi": "free.PhindAi",
    "Replicate": "extra.Replicate",
    "ThebApi": "extra.ThebApi",
    "Together": "extra.Together",
    "xAI": "extra.xAI",
}

#: Only found by their exact name.
UNLISTED_PROVIDERS: dict[str, str] = {
    "Azure": "needs_auth.Azure",
    "ChatGPTLightweight": "free.ChatGPTLightweight",
    "ChatGptOss": "free.ChatGptOss",
    "CopilotAccount": "needs_auth.CopilotAccount",
    "CopilotApp": "free.CopilotApp",
    "CopilotSession": "free.CopilotSession",
    "Custom": "needs_auth.Custom",
    "DDGS": "search.DDGS",
    "DeepAI": "free.DeepAI",
    "MicrosoftDesigner": "needs_auth.MicrosoftDesigner",
    "Quillbot": "free.Quillbot",
    "Reka": "needs_auth.Reka",
    "Video": "needs_auth.Video",
}

PROVIDER_MODULES: dict[str, str] = {
    **PROVIDERS,
    **EXTRA_PROVIDERS,
    **UNLISTED_PROVIDERS,
}

#: Other exact names of a provider.
ALIASES: dict[str, str] = {
    "Default": "AnyProvider",
    "default": "AnyProvider",
    "OpenaiChat": "ChatGPT",
}

#: Other names, compared without case, "-" and "_".
NORMALIZED_ALIASES: dict[str, str] = {
    "agent": "AgentTools",
    "freeflow": "PiFreeflow",
    # Client-side WebGPU providers of the chat UI. When a request for one
    # reaches the backend (WebGPU missing in the Android WebView, so the UI
    # cannot run it locally), serve it with the on-device llama.cpp model
    # instead of "Provider not found".
    "bonsai": "LlamaCpp",
    "bonsai2": "LlamaCpp",
    "webgpu": "LlamaCpp",
    "chromeai": "LlamaCpp",
}

#: name -> (name and address for ``AbstractClientFactory.create_provider``,
#: attributes set on the new class).
REMOTE_PROVIDERS: dict[str, tuple[Optional[str], str, dict[str, Any]]] = {
    "G4FSpace": (
        "G4FSpace", "default",
        {"url": "https://g4f.dev", "active_by_default": True},
    ),
    "RelayRouter": (
        None, "custom:srv_mt1wbaxgf9c946af0c58",
        {"url": "https://relayrouter.org", "active_by_default": True},
    ),
    "LLM7": (
        None, "https://api.llm7.io/v1",
        {
            "url": "https://llm7.io",
            # Disabled: hidden from provider lists and skipped by AnyProvider.
            # LLM7 retired its published free tier in Nov 2026 and moved
            # to pay-as-you-go; the live catalog (api.llm7.io/v1/models,
            # probed 2026-12-16, 93 models) is usage-based.  Trackers
            # conflict on whether an occasional keyless call still
            # answers, which is not a free tier to build on, so this
            # stays disabled until a free allowance is published again.
            "working": False,
            "active_by_default": False,
            "default_model": "default",
            "models": ["default"],
            "add_user": False,
        },
    ),
    "OrcaRouter": (
        "OrcaRouter", "https://api.orcarouter.ai/v1",
        {"url": "https://orcarouter.ai"},
    ),
}
