from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

from .Provider import ProviderType, IterListProvider
from .Provider.free.AgentTools import AgentTools


class ModelRegistry:
    """Simplified registry for automatic model discovery"""

    _models: Dict[str, "Model"] = {}
    _aliases: Dict[str, str] = {}

    @classmethod
    def register(cls, model: "Model", aliases: Optional[List[str]] = None) -> None:
        """Register a model and optional aliases"""
        if model.name:
            cls._models[model.name] = model
            if aliases:
                for alias in aliases:
                    cls._aliases[alias] = model.name

    @classmethod
    def get(cls, name: str) -> Optional["Model"]:
        """Get model by name or alias"""
        if name in cls._models:
            return cls._models[name]
        if name in cls._aliases:
            return cls._models[cls._aliases[name]]
        return None

    @classmethod
    def all_models(cls) -> Dict[str, "Model"]:
        """Get all registered models"""
        return cls._models.copy()

    @classmethod
    def all_aliases(cls) -> Dict[str, str]:
        """Get all registered legacy-name aliases (alias -> model name)"""
        return cls._aliases.copy()

    @classmethod
    def clear(cls) -> None:
        """Clear registry (for testing)"""
        cls._models.clear()
        cls._aliases.clear()

    @classmethod
    def list_models_by_provider(cls, provider_name: str) -> List[str]:
        """List all models that use specific provider"""
        return [
            name
            for name, model in cls._models.items()
            if provider_name in str(model.best_provider)
        ]

    @classmethod
    def validate_all_models(cls) -> Dict[str, List[str]]:
        """Validate all models and return issues"""
        issues = {}
        for name, model in cls._models.items():
            model_issues = []
            if not model.name:
                model_issues.append("Empty name")
            if not model.base_provider:
                model_issues.append("Empty base_provider")
            if model.best_provider is None:
                model_issues.append("No best_provider")
            if model_issues:
                issues[name] = model_issues
        return issues


@dataclass(unsafe_hash=True)
class Model:
    """
    Represents a machine learning model configuration.

    Attributes:
        name (str): Name of the model.
        base_provider (str): Default provider for the model.
        best_provider (ProviderType | str | None): The preferred provider for the model,
            typically with retry logic; a provider name is resolved lazily.
    """

    name: str
    base_provider: str
    best_provider: Union[ProviderType, str, None] = None
    long_name: Optional[str] = None

    def get_long_name(self) -> str:
        """Get the long name of the model, if available."""
        return self.long_name if self.long_name else self.name

    def __post_init__(self) -> None:
        """Auto-register model after initialization"""
        if self.name:
            ModelRegistry.register(self)

    @staticmethod
    def __all__() -> list[str]:
        """Returns a list of all model names."""
        return list(ModelRegistry.all_models().keys())


class ImageModel(Model):
    pass


class AudioModel(Model):
    pass


class VideoModel(Model):
    pass


class VisionModel(Model):
    pass


### Default ###
default = Model(
    name="",
    base_provider="",
    best_provider=IterListProvider(
        [
            "Ollama",
            "DeepInfra",
            "OperaAria",
            "GLM",
            "Pollinations",
            "Qwen",
            "TeachAnything",
            "OpenaiChat",
            "ChatGPT",
            "KiloCode",
            "OpenRouterFree",
            "GeminiPro",
        ]
    ),
)

default_vision = VisionModel(
    name="",
    base_provider="",
    best_provider=IterListProvider(
        [
            "DeepInfra",
            "Pollinations",
            "OperaAria",
            "OpenRouterFree",
            "GeminiPro",
            "Ollama",
            "OpenaiAccount",
            "Gemini",
            "KiloCode"
        ],
        shuffle=False,
    ),
)

# agent with MCP tools (browser, notebooks, files) behind /chat/completions
agent_tools = Model(
    name="agent-tools",
    base_provider="g4f",
    best_provider=AgentTools,
    long_name="Agent Tools (MCP)",
)

# gpt-4
gpt_4 = Model(
    name="gpt-4",
    base_provider="OpenAI",
    best_provider=IterListProvider(["Yqcloud", "OpenaiChat"]),
)

# gpt-4o
gpt_4o = VisionModel(
    name="gpt-4o",
    base_provider="OpenAI",
    best_provider=IterListProvider(["OpenaiChat"]),
)

gpt_4o_mini = Model(
    name="gpt-4o-mini",
    base_provider="OpenAI",
    best_provider=IterListProvider(["OpenaiChat", "ChatGPT", "Surfsense"]),
)


gpt_4o_mini_tts = AudioModel(
    name="gpt-4o-mini-tts", base_provider="OpenAI", best_provider="OpenAIFM"
)

# GPT-6 (verified live in the DuckDuckGo and Pollinations catalogs,
# 2026-12-16/17).  OpenAI shut gpt-5/o3 (and mini/nano/pro) down on
# 2026-12-11 with gpt-6.2-sol / gpt-6.1-terra / gpt-6-luna as the
# named replacements, and o1/o1-mini/o3-mini/o4-mini on 2026-10-23.
# The registry entries therefore carry the replacement names and the
# dead names stay registered as aliases so legacy configs keep
# resolving (the Gemini 2.5 relabel pattern below).  Web providers
# whose replacement slug/mode is unverified alias the dead names to
# their own default routing instead; see their model_aliases.
# Sol/Terra are Plus/Pro-only on Duck.ai and paid on Pollinations,
# so their best provider is the auth-gated GitHub Copilot catalog
# that lists them; Luna is Duck.ai's anonymous default.
gpt_6_2_sol = VisionModel(
    name="gpt-6.2-sol",
    base_provider="OpenAI",
    best_provider=IterListProvider(["GithubCopilot"]),
)
gpt_6_1_terra = VisionModel(
    name="gpt-6.1-terra",
    base_provider="OpenAI",
    best_provider=IterListProvider(["GithubCopilot"]),
)
gpt_6_luna = VisionModel(
    name="gpt-6-luna",
    base_provider="OpenAI",
    best_provider=IterListProvider(["DuckDuckGo"]),
)
ModelRegistry.register(
    gpt_6_2_sol,
    aliases=["gpt-5", "gpt-5-pro", "o3", "o3-pro", "o1", "o3-mini", "o3-mini-high"],
)
ModelRegistry.register(gpt_6_1_terra, aliases=["gpt-5-mini"])
ModelRegistry.register(
    gpt_6_luna, aliases=["gpt-5-nano", "o1-mini", "o4-mini", "o4-mini-high"]
)

# Legacy variable names point at the replacement models.
o1 = gpt_6_2_sol
o1_mini = gpt_6_luna
o3_mini = gpt_6_2_sol
o3_mini_high = gpt_6_2_sol
o4_mini = gpt_6_luna
o4_mini_high = gpt_6_luna

# gpt-4.1
gpt_4_1 = Model(
    name="gpt-4.1",
    base_provider="OpenAI",
    best_provider=IterListProvider(["OpenaiChat"]),
)

gpt_4_1_mini = Model(
    name="gpt-4.1-mini",
    base_provider="OpenAI",
    best_provider=IterListProvider(["OpenaiChat"]),
)

gpt_4_1_nano = Model(
    name="gpt-4.1-nano",
    base_provider="OpenAI",
    best_provider=IterListProvider(["Pollinations"]),
)

gpt_4_5 = Model(name="gpt-4.5", base_provider="OpenAI", best_provider="OpenaiChat")

gpt_oss_120b = Model(
    name="gpt-oss-120b",
    long_name="openai/gpt-oss-120b",
    base_provider="OpenAI",
    best_provider=IterListProvider(["Together", "OpenRouter", "Groq"]),
)

# dall-e
dall_e_3 = ImageModel(
    name="dall-e-3",
    base_provider="OpenAI",
    best_provider=IterListProvider(
        ["OpenaiAccount", "BingCreateImages"]
    ),
)

gpt_image = ImageModel(
    name="gpt-image",
    base_provider="OpenAI",
    best_provider=IterListProvider(["PollinationsImage"]),
)

### Meta ###
meta = Model(name="meta-ai", base_provider="Meta", best_provider="MetaAI")

# llama 2
llama_2_7b = Model(name="llama-2-7b", base_provider="Meta Llama", best_provider=None)

llama_2_70b = Model(
    name="llama-2-70b", base_provider="Meta Llama", best_provider="Together"
)

# llama-3
llama_3_8b = Model(
    name="llama-3-8b",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Together"]),
)

llama_3_70b = Model(
    name="llama-3-70b",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Together"]),
)

# llama-3.1
llama_3_1_8b = Model(
    name="llama-3.1-8b",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Together"]),
)

llama_3_1_70b = Model(
    name="llama-3.1-70b", base_provider="Meta Llama", best_provider="Together"
)

llama_3_1_405b = Model(
    name="llama-3.1-405b", base_provider="Meta Llama", best_provider="Together"
)

# llama-3.2
llama_3_2_1b = Model(
    name="llama-3.2-1b", base_provider="Meta Llama", best_provider=None
)

llama_3_2_3b = Model(
    name="llama-3.2-3b", base_provider="Meta Llama", best_provider="Together"
)

llama_3_2_11b = VisionModel(
    name="llama-3.2-11b", base_provider="Meta Llama", best_provider=None
)

llama_3_2_90b = Model(
    name="llama-3.2-90b",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Together"]),
)

# llama-3.3
llama_3_3_70b = Model(
    name="llama-3.3-70b", base_provider="Meta Llama", best_provider=None
)

# llama-4
llama_4_scout = Model(
    name="llama-4-scout",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Pollinations", "Together"]),
)

llama_4_maverick = Model(
    name="llama-4-maverick",
    base_provider="Meta Llama",
    best_provider=IterListProvider(["Together"]),
)

### MistralAI ###
mistral_7b = Model(
    name="mistral-7b", base_provider="Mistral AI", best_provider="Together"
)

mixtral_8x7b = Model(
    name="mixtral-8x7b", base_provider="Mistral AI", best_provider="Together"
)

mistral_nemo = Model(
    name="mistral-nemo", base_provider="Mistral AI", best_provider=None
)

mistral_small_24b = Model(
    name="mistral-small-24b", base_provider="Mistral AI", best_provider="Together"
)

mistral_small_3_1_24b = Model(
    name="mistral-small-3.1-24b",
    base_provider="Mistral AI",
    best_provider=IterListProvider(["Pollinations"]),
)

### NousResearch ###
# hermes-2
hermes_2_dpo = Model(
    name="hermes-2-dpo", base_provider="NousResearch", best_provider="Together"
)

# phi-3.5
phi_3_5_mini = Model(name="phi-3.5-mini", base_provider="Microsoft", best_provider=None)

### Google DeepMind ###

# Since 2026-12-01 the Gemini API reroutes gemini-2.5-pro to
# gemini-3.8-flash and gemini-2.5-flash to gemini-3.5-flash-lite, and
# the live backup catalog (probed 2026-12-16) lists the replacements
# with no gemini-2.5 model.  The registry entries are therefore
# relabelled to the replacement names; the legacy names stay
# registered as aliases below so they keep resolving.  This is a
# Gemini API change only: the Gemini web provider keeps its own
# alias targets (gemini-2.5-pro -> gemini-3.1-pro, gemini-2.5-flash
# -> gemini-3.6-flash) and GeminiCLI keeps its gemini-2.5 fallback
# models, so neither is relabelled here.  gemini-2.5-flash-lite is
# not deprecated, has no verified replacement mapping and is left
# untouched.  GeminiCLI is not a best_provider for the replacements:
# its catalog is account-gated and gemini-3.8-flash /
# gemini-3.5-flash-lite are not verified there; the explicit
# GeminiCLI:gemini-2.5-pro route is unaffected.

gemini_3_pro_preview = Model(
    name="gemini-3-pro-preview", base_provider="Google", best_provider="GeminiCLI"
)

gemini_3_1_pro = Model(
    name="gemini-3.1-pro", base_provider="Google", best_provider="Gemini"
)

gemini_3_1_flash_lite = Model(
    name="gemini-3.1-flash-lite", base_provider="Google", best_provider="Gemini"
)

gemini_3_6_flash = Model(
    name="gemini-3.6-flash", base_provider="Google", best_provider="Gemini"
)

gemini_3_7_flash = Model(
    name="gemini-3.7-flash", base_provider="Google", best_provider="Gemini"
)

gemini_3_8_flash = Model(
    name="gemini-3.8-flash",
    base_provider="Google",
    best_provider=IterListProvider(["Gemini", "GeminiPro"]),
)

gemini_3_8_pro = Model(
    name="gemini-3.8-pro", base_provider="Google", best_provider="Gemini"
)

gemini_3_5_flash_lite = Model(
    name="gemini-3.5-flash-lite",
    base_provider="Google",
    best_provider=IterListProvider(["Gemini", "GeminiPro"]),
)

# Legacy Gemini 2.5 names resolve to their verified replacements.
gemini_2_5_pro = gemini_3_8_flash
gemini_2_5_flash = gemini_3_5_flash_lite
ModelRegistry.register(gemini_3_8_flash, aliases=["gemini-2.5-pro"])
ModelRegistry.register(gemini_3_5_flash_lite, aliases=["gemini-2.5-flash"])

gemini_3_5_flash = Model(
    name="gemini-3.5-flash", base_provider="Google", best_provider="Gemini"
)

gemini_3_5_flash_thinking = Model(
    name="gemini-3.5-flash-thinking", base_provider="Google", best_provider="Gemini"
)

gemini = Model(name="gemini-auto", base_provider="Google", best_provider="Gemini")

gemini_3_5_flash_thinking_lite = Model(
    name="gemini-3.5-flash-thinking-lite",
    base_provider="Google",
    best_provider="Gemini",
)

gemini_flash_lite = Model(
    name="gemini-flash-lite", base_provider="Google", best_provider="Gemini"
)

### CohereForAI ###
command_r = Model(name="command-r", base_provider="CohereForAI", best_provider=None)

command_r_plus = Model(
    name="command-r-plus", base_provider="CohereForAI", best_provider=None
)

command_r7b = Model(
    name="command-r7b", base_provider="CohereForAI", best_provider="HuggingSpace"
)

command_a = Model(
    name="command-a", base_provider="CohereForAI", best_provider="HuggingSpace"
)

### "Qwen" ###
qwen_2_5_coder_32b = Model(
    name="qwen-2.5-coder-32b",
    base_provider="Qwen",
    best_provider=IterListProvider(["Together", "HuggingChat"]),
)

qwen_2_5_vl_72b = Model(
    name="qwen-2.5-vl-72b", base_provider="Qwen", best_provider="Together"
)

qwen_3_235b = Model(
    name="qwen-3-235b",
    base_provider="Qwen",
    best_provider=IterListProvider(["Together"]),
)

qwen_3_32b = Model(
    name="qwen-3-32b",
    base_provider="Qwen",
    best_provider=IterListProvider(["Together"]),
)


### qwq/qvq ###
qwq_32b = Model(
    name="qwq-32b",
    base_provider="Qwen",
    best_provider=IterListProvider(["Together", "HuggingChat"]),
)

### "DeepSeek" ###
# deepseek-v3
deepseek_v3 = Model(
    name="deepseek-v3",
    base_provider="DeepSeek",
    best_provider=IterListProvider(["Together"]),
)

# deepseek-r1
deepseek_r1 = Model(
    name="deepseek-r1",
    base_provider="DeepSeek",
    best_provider=IterListProvider(["Pollinations", "Together"]),
)


deepseek_r1_distill_llama_70b = Model(
    name="deepseek-r1-distill-llama-70b",
    base_provider="DeepSeek",
    best_provider=IterListProvider(["Together"]),
)

deepseek_r1_distill_qwen_1_5b = Model(
    name="deepseek-r1-distill-qwen-1.5b",
    base_provider="DeepSeek",
    best_provider="Together",
)

deepseek_r1_distill_qwen_14b = Model(
    name="deepseek-r1-distill-qwen-14b",
    base_provider="DeepSeek",
    best_provider="Together",
)


### x.ai ###
grok_2 = Model(name="grok-2", base_provider="x.ai", best_provider="Grok")

grok_3 = Model(name="grok-3", base_provider="x.ai", best_provider="Grok")

grok_3_r1 = Model(name="grok-3-r1", base_provider="x.ai", best_provider="Grok")

kimi = Model(
    name="kimi-k2",
    base_provider="kimi.com",
    best_provider=IterListProvider(["Groq"]),
    long_name="moonshotai/Kimi-K2-Instruct",
)

### "Perplexity" AI ###
# The sonar models are served by the paid API, not the perplexity.ai web
# chat (the free "Perplexity" provider has its own model ids).
sonar = Model(name="sonar", base_provider="Perplexity AI", best_provider="PerplexityApi")

sonar_pro = Model(
    name="sonar-pro", base_provider="Perplexity AI", best_provider="PerplexityApi"
)

sonar_reasoning = Model(
    name="sonar-reasoning", base_provider="Perplexity AI", best_provider="PerplexityApi"
)

sonar_reasoning_pro = Model(
    name="sonar-reasoning-pro", base_provider="Perplexity AI", best_provider="PerplexityApi"
)

r1_1776 = Model(
    name="r1-1776",
    base_provider="Perplexity AI",
    best_provider=IterListProvider(["Together", "Perplexity"]),
)

### "Nvidia" ###
nemotron_70b = Model(
    name="nemotron-70b",
    base_provider="Nvidia",
    best_provider=IterListProvider(["Together", "HuggingChat"]),
)

### Opera ###
aria = Model(name="aria", base_provider="Opera", best_provider="OperaAria")

### Stability AI ###
sdxl_turbo = ImageModel(
    name="sdxl-turbo",
    base_provider="Stability AI",
    best_provider=IterListProvider(["HuggingFaceMedia", "PollinationsImage"]),
)

sd_3_5_large = ImageModel(
    name="sd-3.5-large",
    base_provider="Stability AI",
    best_provider=IterListProvider(["HuggingFaceMedia", "HuggingSpace"]),
)

### Black Forest Labs ###
flux = ImageModel(
    name="flux",
    base_provider="Black Forest Labs",
    best_provider=IterListProvider(
        ["HuggingFaceMedia", "PollinationsImage", "Together", "HuggingSpace"]
    ),
)

flux_pro = ImageModel(
    name="flux-pro",
    base_provider="Black Forest Labs",
    best_provider=IterListProvider(["PollinationsImage", "Together"]),
)
flux_kontext_max = ImageModel(
    name="flux-kontext",
    base_provider="Black Forest Labs",
    best_provider=IterListProvider(["Pollinations", "Together"]),
)


class ModelUtils:
    """
    Utility class for mapping string identifiers to Model instances.
    Now uses automatic discovery instead of manual mapping.
    """

    convert: Dict[str, Model] = {}

    @classmethod
    def refresh(cls) -> None:
        """Refresh the model registry and update convert"""
        cls.convert = ModelRegistry.all_models()

    @classmethod
    def get_model(cls, name: str) -> Optional[Model]:
        """Get model by name or alias"""
        model = ModelRegistry.get(name)
        # Unknown gemini-* names get an explicit fallback order --
        # Gemini web first, then the Gemini API, then GeminiCLI.
        # This is a request-time fallback for a name the user asked
        # for, not a catalog claim: it does not add the name to the
        # generated model_map (see create_model_map()).
        if model is None and isinstance(name, str) and name.startswith("gemini-"):
            model = Model(
                name=name,
                base_provider="Google",
                best_provider=IterListProvider(["Gemini", "GeminiPro", "GeminiCLI"]),
            )
            cls.refresh()
        return model

    @classmethod
    def register_alias(cls, alias: str, model_name: str) -> None:
        """Register an alias for a model"""
        ModelRegistry._aliases[alias] = model_name


# Fill the convert dictionary
ModelUtils.convert = ModelRegistry.all_models()


# Create a list of all models and their providers
def _get_best_providers(model: Model) -> List[Any]:
    """Get list of working providers for a model"""
    if model.best_provider is None:
        return []

    if isinstance(model.best_provider, IterListProvider):
        return model.best_provider.providers

    return [model.best_provider]


# Generate __models__ using the auto-discovered models
__models__ = {
    name: (model, _get_best_providers(model))
    for name, model in ModelRegistry.all_models().items()
    if name and _get_best_providers(model)
}

# Generate _all_models list
_all_models = list(__models__.keys())

# Backward compatibility - ensure Model.__all__() returns the correct list
setattr(Model, "__all__", staticmethod(lambda: _all_models))
