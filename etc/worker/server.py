"""g4f's API server as one program without CPython, for a Worker.

Provider modules are normally imported by name from source files; a compiled
program only has what is imported here.
"""
import os
import uvicorn

import g4f.Provider.extra.AIBadgr
import g4f.Provider.extra.AIHubMix
import g4f.Provider.extra.APIRoute
import g4f.Provider.extra.AinestraCloud
import g4f.Provider.extra.BlazeAPI
import g4f.Provider.extra.CheaperInference
import g4f.Provider.extra.GithubCopilotAPI
import g4f.Provider.extra.OpenaiAPI
import g4f.Provider.extra.PerplexityApi
import g4f.Provider.extra.Requesty
import g4f.Provider.extra.ThebApi
import g4f.Provider.extra.Together
import g4f.Provider.extra.VoidAI
import g4f.Provider.extra.ZenMux
import g4f.Provider.extra.xAI
import g4f.Provider.free.AIHorde
import g4f.Provider.free.DeepInfra
import g4f.Provider.free.KiloCode
import g4f.Provider.free.OVHcloud
import g4f.Provider.free.OpenRouterFree
import g4f.Provider.github.GithubCopilot
import g4f.Provider.local.LlamaCpp
import g4f.Provider.local.OmniRoute
import g4f.Provider.local.PiFreeflow
import g4f.Provider.needs_auth.Airforce
import g4f.Provider.needs_auth.Anthropic
import g4f.Provider.needs_auth.Azure
import g4f.Provider.needs_auth.Cerebras
import g4f.Provider.needs_auth.Claude
import g4f.Provider.needs_auth.Custom
import g4f.Provider.needs_auth.GeminiPro
import g4f.Provider.needs_auth.Groq
import g4f.Provider.needs_auth.Nvidia
import g4f.Provider.needs_auth.OpenCode
import g4f.Provider.needs_auth.OpenRouter
import g4f.Provider.needs_auth.You
import g4f.Provider.needs_auth.hf
import g4f.Provider.qwen.QwenCode

from g4f.api import create_app
from g4f.cookies import get_cookies_dir


def write_config() -> None:
    """A Worker has no files: take config.yaml from a variable."""
    text = os.environ.get("G4F_CONFIG_YAML")
    if text:
        with open(os.path.join(get_cookies_dir(), "config.yaml"), "w", encoding="utf-8") as file:
            file.write(text)


if __name__ == "__main__":
    write_config()
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
