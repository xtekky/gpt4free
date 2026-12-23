from typing import Any

audio_models: list[str] = []
image_models: list[str] = ['dall-e-3', 'gpt-image', 'sdxl-turbo', 'sd-3.5-large', 'flux', 'flux-pro', 'flux-kontext', 'black-forest-labs/FLUX-2-klein-9b', 'flux-2-klein-9b']
vision_models: list[str] = []
video_models: list[str] = ['video']
model_map: dict[str, dict[str, Any]] = {
  "auto": {
    "GLM": "",
    "Qwen": "",
    "Pollinations": "auto",
    "TeachAnything": "",
    "KiloCode": "",
    "OperaAria": "",
    "Ollama": "",
    "DeepInfra": "",
    "GeminiPro": "",
    "OpenRouterFree": "",
    "ChatGPT": "auto",
    "Antigravity": "auto",
    "G4FSpace": "auto",
    "Grok": "auto",
    "Arena": "auto",
    "OmniRoute": "auto"
  },
  "agent-tools": {
    "AgentTools": "Agent Tools (MCP)"
  },
  "gpt-4": {
    "Yqcloud": "gpt-4",
    "ChatGPT": "",
    "Airforce": "gpt-4",
    "Copilot": "Copilot",
    "GithubCopilot": "gpt-4",
    "Pollinations": "openai-fast"
  },
  "gpt-4o": {
    "ChatGPT": "",
    "Airforce": "gpt-4o",
    "Copilot": "Copilot",
    "GithubCopilot": "gpt-4o",
    "Pollinations": "openai-fast"
  },
  "gpt-4o-mini": {
    "ChatGPT": "",
    "Airforce": "gpt-4o-mini",
    "GithubCopilot": "gpt-4o-mini",
    "Pollinations": "openai-fast"
  },
  "gpt-4o-mini-tts": {
    "OpenAIFM": "coral",
    "Airforce": "gpt-4o-mini-tts"
  },
  "gpt-6.2-sol": {
    "DuckDuckGo": "gpt-6.2-sol",
    "Pollinations": "gpt-6.2-sol",
    "Airforce": "gpt-6.2-sol",
    "Copilot": "Smart",
    "GithubCopilot": "gpt-6.2-sol",
    "ChatGPT": ""
  },
  "gpt-6.1-terra": {
    "DuckDuckGo": "gpt-6.1-terra",
    "Pollinations": "gpt-6.1-terra",
    "Airforce": "gpt-6.1-terra",
    "GithubCopilot": "gpt-6.1-terra",
    "ChatGPT": ""
  },
  "gpt-6-luna": {
    "DuckDuckGo": "gpt-6-luna",
    "Pollinations": "community/scriptsnsenses-sys/gpt-6-luna:free",
    "Airforce": "gpt-6-luna",
    "G4FSpace": "community/scriptsnsenses-sys/gpt-6-luna:free",
    "GithubCopilot": "gpt-6-luna",
    "ChatGPT": ""
  },
  "gpt-4.1": {
    "ChatGPT": "",
    "Airforce": "gpt-4.1",
    "GithubCopilot": "gpt-4.1"
  },
  "gpt-4.1-mini": {
    "ChatGPT": "",
    "Airforce": "gpt-4.1-mini"
  },
  "gpt-4.1-nano": {
    "Pollinations": "openai-fast",
    "Airforce": "gpt-4.1-nano"
  },
  "gpt-4.5": {
    "ChatGPT": "",
    "Airforce": "gpt-4.5-preview-2025-02-27"
  },
  "gpt-oss-120b": {
    "Together": "openai/gpt-oss-120b",
    "OpenRouter": "openai/gpt-oss-120b",
    "Groq": "openai/gpt-oss-120b",
    "HuggingFace": "openai/gpt-oss-120b",
    "Airforce": "gpt-oss-120b",
    "Cloudflare": "@cf/openai/gpt-oss-120b",
    "DuckDuckGo": "tinfoil/gpt-oss-120b",
    "G4FSpace": "openai/gpt-oss-120b",
    "HuggingChat": "openai/gpt-oss-120b",
    "Ollama": "gpt-oss:120b",
    "OVHcloud": "gpt-oss-120b"
  },
  "dall-e-3": {
    "OpenaiAccount": "dall-e-3",
    "BingCreateImages": "dall-e-3"
  },
  "gpt-image": {
    "PollinationsImage": "gpt-image",
    "Pollinations": "gptimage"
  },
  "meta-ai": {
    "MetaAI": "meta-ai",
    "MetaAIAccount": "meta-ai"
  },
  "llama-2-70b": {
    "Together": "llama-2-70b",
    "Airforce": "llama-2-70b"
  },
  "llama-3-8b": {
    "Together": "llama-3-8b",
    "Airforce": "llama-3-8b",
    "Cloudflare": "@hf/meta-llama/meta-llama-3-8b-instruct"
  },
  "llama-3-70b": {
    "Together": "llama-3-70b",
    "Airforce": "llama-3-70b"
  },
  "llama-3.1-8b": {
    "Together": "llama-3.1-8b",
    "HuggingFace": "meta-llama/Llama-3.1-8B-Instruct",
    "Airforce": "llama-3.1-8b-instruct",
    "Cerebras": "llama3.1-8b",
    "Cloudflare": "@cf/meta/llama-3.1-8b-instruct-fp8",
    "HuggingChat": "meta-llama/Llama-3.1-8B-Instruct"
  },
  "llama-3.1-70b": {
    "Together": "llama-3.1-70b",
    "HuggingFace": "meta-llama/Llama-3.1-70B-Instruct",
    "Airforce": "llama-3.1-70b-instruct",
    "Cerebras": "llama3.1-70b",
    "HuggingChat": "meta-llama/Llama-3.1-70B-Instruct"
  },
  "llama-3.1-405b": {
    "Together": "llama-3.1-405b",
    "Airforce": "llama-3.1-405b-instruct"
  },
  "llama-3.2-3b": {
    "Together": "llama-3.2-3b",
    "HuggingFace": "meta-llama/Llama-3.2-3B-Instruct",
    "Airforce": "llama-3.2-3b-instruct",
    "AIHorde": "koboldcpp/Llama-3.2-3B-Instruct",
    "Cloudflare": "@cf/meta/llama-3.2-3b-instruct",
    "HuggingChat": "meta-llama/Llama-3.2-3B-Instruct"
  },
  "llama-3.2-90b": {
    "Together": "llama-3.2-90b"
  },
  "llama-4-scout": {
    "Pollinations": "llamascout",
    "Together": "llama-4-scout",
    "Airforce": "llama-4-scout",
    "Cloudflare": "@cf/meta/llama-4-scout-17b-16e-instruct"
  },
  "llama-4-maverick": {
    "Together": "llama-4-maverick",
    "Airforce": "llama-4-maverick"
  },
  "mistral-7b": {
    "Together": "mistral-7b"
  },
  "mixtral-8x7b": {
    "Together": "mixtral-8x7b",
    "Groq": "mixtral-8x7b-32768"
  },
  "mistral-small-24b": {
    "Together": "mistral-small-24b"
  },
  "mistral-small-3.1-24b": {
    "Pollinations": "mistral-small",
    "Cloudflare": "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "G4FSpace": "@cf/mistralai/mistral-small-3.1-24b-instruct"
  },
  "hermes-2-dpo": {
    "Together": "hermes-2-dpo"
  },
  "gemini-3-pro-preview": {
    "GeminiCLI": "gemini-3-pro-preview"
  },
  "gemini-3.1-pro": {
    "Gemini": "gemini-3.1-pro",
    "Airforce": "gemini-3.1-pro"
  },
  "gemini-3.1-flash-lite": {
    "Gemini": "gemini-3.5-flash-lite",
    "Antigravity": "gemini-3.1-flash-lite",
    "Airforce": "gemini-3.1-flash-lite",
    "G4FSpace": "models/gemini-3.1-flash-lite",
    "GeminiPro": "models/gemini-3.1-flash-lite"
  },
  "gemini-3.6-flash": {
    "Gemini": "gemini-3.6-flash",
    "Antigravity": "gemini-3.6-flash",
    "Airforce": "gemini-3.6-flash",
    "G4FSpace": "gemini-3.6-flash:free",
    "GeminiPro": "models/gemini-3.6-flash"
  },
  "gemini-3.7-flash": {
    "Gemini": "gemini-3.7-flash",
    "Antigravity": "gemini-3.7-flash",
    "Airforce": "gemini-3.7-flash",
    "G4FSpace": "models/gemini-3.7-flash",
    "GeminiPro": "models/gemini-3.7-flash"
  },
  "gemini-3.8-flash": {
    "Gemini": "gemini-3.8-flash",
    "GeminiPro": "models/gemini-3.8-flash",
    "Antigravity": "gemini-3.8-flash",
    "Airforce": "gemini-3.8-flash",
    "G4FSpace": "models/gemini-3.8-flash"
  },
  "gemini-3.8-pro": {
    "Gemini": "gemini-3.8-pro"
  },
  "gemini-3.5-flash-lite": {
    "Gemini": "gemini-3.5-flash-lite",
    "GeminiPro": "models/gemini-3.5-flash-lite",
    "Airforce": "gemini-3.5-flash-lite",
    "G4FSpace": "models/gemini-3.5-flash-lite"
  },
  "gemini-3.5-flash": {
    "Gemini": "gemini-3.6-flash",
    "Airforce": "gemini-3.5-flash",
    "G4FSpace": "models/gemini-3.5-flash",
    "GeminiPro": "models/gemini-3.5-flash"
  },
  "gemini-3.5-flash-thinking": {
    "Gemini": "gemini-3.6-flash"
  },
  "gemini-auto": {
    "Gemini": "gemini-3.6-flash"
  },
  "gemini-3.5-flash-thinking-lite": {
    "Gemini": "gemini-3.5-flash-lite"
  },
  "gemini-flash-lite": {
    "Gemini": "gemini-3.5-flash-lite",
    "Airforce": "gemini-flash-lite-latest",
    "G4FSpace": "models/gemini-flash-lite-latest",
    "GeminiPro": "models/gemini-flash-lite-latest"
  },
  "command-r7b": {
    "HuggingSpace": [
      "command-r7b-12-2024",
      "command-r7b-arabic-02-2025"
    ],
    "CohereForAI_C4AI_Command": [
      "command-r7b-12-2024",
      "command-r7b-arabic-02-2025"
    ]
  },
  "command-a": {
    "HuggingSpace": "command-a-03-2025",
    "Airforce": "command-a",
    "CohereForAI_C4AI_Command": "command-a-03-2025"
  },
  "qwen-2.5-coder-32b": {
    "Together": "qwen-2.5-coder-32b",
    "HuggingChat": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "HuggingFace": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "Airforce": "qwen-2.5-coder-32b-instruct",
    "Cloudflare": "@cf/qwen/qwen2.5-coder-32b-instruct",
    "Pollinations": "qwen/qwen3-coder-30b-a3b-instruct"
  },
  "qwen-2.5-vl-72b": {
    "Together": "qwen-2.5-vl-72b",
    "HuggingFace": "Qwen/Qwen2.5-VL-72B-Instruct",
    "Airforce": "qwen2.5-vl-72b-instruct",
    "HuggingChat": "Qwen/Qwen2.5-VL-72B-Instruct",
    "OVHcloud": "Qwen2.5-VL-72B-Instruct"
  },
  "qwen-3-235b": {
    "Together": "qwen-3-235b"
  },
  "qwen-3-32b": {
    "Together": "qwen-3-32b",
    "HuggingFace": "Qwen/Qwen3-32B",
    "Airforce": "qwen3-32b",
    "HuggingChat": "Qwen/Qwen3-32B",
    "RelayRouter": "qwen3-32b"
  },
  "qwq-32b": {
    "Together": "qwq-32b",
    "HuggingChat": "qwq-32b",
    "Airforce": "qwq-32b-preview",
    "Cloudflare": "@cf/qwen/qwq-32b"
  },
  "deepseek-v3": {
    "Together": "deepseek-v3"
  },
  "deepseek-r1": {
    "Pollinations": "deepseek-reasoning",
    "Together": "deepseek-r1",
    "Airforce": "deepseek-r1",
    "Cerebras": "deepseek-r1-distill-llama-70b"
  },
  "deepseek-r1-distill-llama-70b": {
    "Together": "deepseek-r1-distill-llama-70b",
    "Cerebras": "deepseek-r1-distill-llama-70b"
  },
  "deepseek-r1-distill-qwen-1.5b": {
    "Together": "deepseek-r1-distill-qwen-1.5b"
  },
  "deepseek-r1-distill-qwen-14b": {
    "Together": "deepseek-r1-distill-qwen-14b"
  },
  "grok-2": {
    "Grok": "auto"
  },
  "grok-3": {
    "Grok": "auto",
    "Airforce": "grok-3"
  },
  "grok-3-r1": {
    "Grok": "reasoning"
  },
  "kimi-k2": {
    "Groq": "moonshotai/Kimi-K2-Instruct",
    "Airforce": "kimi-k2"
  },
  "sonar": {
    "PerplexityApi": "sonar"
  },
  "sonar-pro": {
    "PerplexityApi": "sonar-pro"
  },
  "sonar-reasoning": {
    "PerplexityApi": "sonar-reasoning"
  },
  "sonar-reasoning-pro": {
    "PerplexityApi": "sonar-reasoning-pro"
  },
  "r1-1776": {
    "Together": "r1-1776",
    "Perplexity": "r1-1776"
  },
  "nemotron-70b": {
    "Together": "nemotron-70b",
    "HuggingChat": "nemotron-70b"
  },
  "aria": {
    "OperaAria": "aria"
  },
  "sdxl-turbo": {
    "HuggingFaceMedia": "stabilityai/sdxl-turbo",
    "PollinationsImage": "sdxl-turbo",
    "Pollinations": "turbo"
  },
  "sd-3.5-large": {
    "HuggingFaceMedia": "stabilityai/stable-diffusion-3.5-large",
    "HuggingSpace": "stabilityai-stable-diffusion-3-5-large",
    "StabilityAI_SD35Large": "stabilityai-stable-diffusion-3-5-large"
  },
  "flux": {
    "HuggingFaceMedia": "black-forest-labs/FLUX.1-dev",
    "PollinationsImage": "flux",
    "Together": "flux",
    "HuggingSpace": "black-forest-labs-flux-1-dev",
    "BlackForestLabs_Flux1Dev": "black-forest-labs-flux-1-dev",
    "G4FSpace": "flux",
    "Pollinations": "flux"
  },
  "flux-pro": {
    "PollinationsImage": "flux-pro",
    "Together": "flux-pro",
    "Pollinations": "flux"
  },
  "flux-kontext": {
    "Pollinations": "kontext",
    "Together": "flux-kontext"
  },
  "deepseek-v4.1-flash-1214": {
    "DeepInfra": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "HuggingFace": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "G4FSpace": "deepseek/deepseek-v4.1-flash-1214-free",
    "HuggingChat": "deepseek-ai/DeepSeek-V4.1-Flash-1214"
  },
  "glm-5.3": {
    "DeepInfra": "zai-org/GLM-5.3",
    "HuggingFace": "zai-org/GLM-5.3",
    "Airforce": "glm-5.3",
    "G4FSpace": "zai-org/GLM-5.3",
    "GLM": "GLM-5.3",
    "HuggingChat": "zai-org/GLM-5.3",
    "RelayRouter": "glm-5.3",
    "KiloCode": "z-ai/glm-5.3:free",
    "Ollama": "glm-5.3",
    "OpenRouterFree": "z-ai/glm-5.3:free"
  },
  "kimi-k3.1-pro": {
    "DeepInfra": "moonshotai/Kimi-K3.1-Pro",
    "HuggingFace": "moonshotai/Kimi-K3.1-Pro",
    "Airforce": "kimi-k3.1-pro",
    "G4FSpace": "moonshotai/kimi-k3.1-pro",
    "HuggingChat": "moonshotai/Kimi-K3.1-Pro",
    "Nvidia": "moonshotai/kimi-k3.1-pro",
    "Ollama": "kimi-k3.1-pro"
  },
  "qwen-4-35b-a3b": {
    "DeepInfra": "Qwen/Qwen4-35B-A3B",
    "HuggingFace": "Qwen/Qwen4-35B-A3B",
    "AIHorde": "Qwen/Qwen4-35B-A3B",
    "G4FSpace": "qwen/qwen4-35b-a3b",
    "HuggingChat": "Qwen/Qwen4-35B-A3B",
    "Nvidia": "qwen/qwen4-35b-a3b"
  },
  "hy4": {
    "DeepInfra": "tencent/Hy4",
    "HuggingFace": "tencent/Hy4",
    "HuggingChat": "tencent/Hy4",
    "Arena": "hy4",
    "Ollama": "hy4"
  },
  "mimo-v2.6-pro": {
    "DeepInfra": "XiaomiMiMo/MiMo-V2.6-Pro",
    "Arena": "mimo-v2.6-pro",
    "Ollama": "mimo-v2.6-pro"
  },
  "nemotron-3.5-super-vl": {
    "DeepInfra": "nvidia/NVIDIA-Nemotron-3.5-Super-VL",
    "Airforce": "nemotron-3.5-super-vl",
    "G4FSpace": "nvidia/nemotron-3.5-super-vl:free",
    "KiloCode": "nvidia/nemotron-3.5-super-vl:free",
    "OpenRouterFree": "nvidia/nemotron-3.5-super-vl:free"
  },
  "gemma-4-31b-it-turbo": {
    "DeepInfra": "google/gemma-4-31B-it-turbo"
  },
  "flux-2-klein-9b": {
    "DeepInfra": "black-forest-labs/FLUX-2-klein-9b"
  },
  "deepseek-v4.1-flash-1017": {
    "DeepInfra": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "HuggingFace": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "Airforce": "deepseek-v4.1-flash-1017",
    "G4FSpace": "deepseek/deepseek-v4.1-flash-1017-free",
    "HuggingChat": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "RelayRouter": "deepseek-v4.1-flash-1017",
    "OVHcloud": "DeepSeek-V4.1-Flash-1017"
  },
  "glm-5.2": {
    "DeepInfra": "zai-org/GLM-5.2",
    "HuggingFace": "zai-org/GLM-5.2",
    "Airforce": "glm-5.2",
    "Cloudflare": "@cf/zai-org/glm-5.2",
    "G4FSpace": "zai-org/GLM-5.2",
    "GLM": "GLM-5.2",
    "HuggingChat": "zai-org/GLM-5.2",
    "RelayRouter": "glm-5.2",
    "Ollama": "glm-5.2"
  },
  "deepseek-v4-pro-0813": {
    "DeepInfra": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "HuggingFace": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "Airforce": "deepseek-v4-pro-0813",
    "G4FSpace": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "HuggingChat": "deepseek-ai/DeepSeek-V4-Pro-0813",
    "RelayRouter": "deepseek-v4-pro-0813"
  },
  "hy4-flash": {
    "DeepInfra": "tencent/Hy4-flash",
    "HuggingFace": "tencent/Hy4-flash",
    "HuggingChat": "tencent/Hy4-flash",
    "Arena": "hy4-flash"
  },
  "deepseek-v4.1-flash": {
    "DeepInfra": "deepseek-ai/DeepSeek-V4.1-Flash",
    "HuggingFace": "deepseek-ai/DeepSeek-V4.1-Flash",
    "Airforce": "deepseek-v4.1-flash",
    "G4FSpace": "deepseek-v4.1-flash",
    "HuggingChat": "deepseek-ai/DeepSeek-V4.1-Flash",
    "RelayRouter": "deepseek-v4.1-flash",
    "Ollama": "deepseek-v4.1-flash:1017",
    "OpenCodeFree": "deepseek-v4.1-flash-free"
  },
  "nemotron-3-ultra-550b-a55b": {
    "DeepInfra": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B",
    "HuggingFace": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    "Airforce": "nemotron-3-ultra-550b-a55b",
    "G4FSpace": "nvidia/nemotron-3-ultra-550b-a55b",
    "HuggingChat": "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    "Nvidia": "nvidia/nemotron-3-ultra-550b-a55b",
    "KiloCode": "nvidia/nemotron-3-ultra-550b-a55b:free",
    "OpenRouterFree": "nvidia/nemotron-3-ultra-550b-a55b:free"
  },
  "nemotron-3-super-120b-a12b": {
    "DeepInfra": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B",
    "HuggingFace": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8",
    "HuggingChat": "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8"
  },
  "inkling-2-mini": {
    "HuggingFace": "thinkingmachines/Inkling-2-Mini",
    "AIHorde": "koboldcpp/Inkling-2-Mini",
    "G4FSpace": "thinkingmachines/inkling-2-mini",
    "HuggingChat": "thinkingmachines/Inkling-2-Mini",
    "Nvidia": "thinkingmachines/inkling-2-mini"
  },
  "ergo": {
    "HuggingFace": "Amazon-FMR/Ergo",
    "HuggingChat": "Amazon-FMR/Ergo",
    "Ollama": "ergo"
  },
  "qwen-3.8-27b": {
    "HuggingFace": "Qwen/Qwen3.8-27B",
    "Airforce": "qwen3.8-27b",
    "G4FSpace": "qwen/qwen3.8-27b",
    "Groq": "qwen/qwen3.8-27b",
    "HuggingChat": "Qwen/Qwen3.8-27B",
    "Arena": "qwen3.8-27b",
    "OVHcloud": "Qwen3.8-27B"
  },
  "inkling-2-small": {
    "HuggingFace": "thinkingmachines/Inkling-2-Small",
    "G4FSpace": "thinkingmachines/inkling-2-small",
    "HuggingChat": "thinkingmachines/Inkling-2-Small",
    "Nvidia": "thinkingmachines/inkling-2-small",
    "Ollama": "inkling-2-small"
  },
  "glm-5.3-flash": {
    "HuggingFace": "zai-org/GLM-5.3-Flash",
    "Airforce": "glm-5.3-flash",
    "G4FSpace": "z-ai/glm-5.3-flash",
    "GLM": "GLM-5.3-Flash",
    "HuggingChat": "zai-org/GLM-5.3-Flash",
    "Nvidia": "z-ai/glm-5.3-flash",
    "RelayRouter": "glm-5.3-flash",
    "Ollama": "glm-5.3-flash"
  },
  "lfm3-1.7b": {
    "HuggingFace": "LiquidAI/LFM3-1.7B",
    "HuggingChat": "LiquidAI/LFM3-1.7B"
  },
  "qwen-3.5-9b": {
    "HuggingFace": "Qwen/Qwen3.5-9B",
    "Airforce": "qwen3.5-9b",
    "HuggingChat": "Qwen/Qwen3.5-9B",
    "OVHcloud": "Qwen3.5-9B"
  },
  "gemma-4-31b-it": {
    "HuggingFace": "google/gemma-4-31B-it",
    "Airforce": "gemma-4-31b-it",
    "HuggingChat": "google/gemma-4-31B-it",
    "OpenRouterFree": "google/gemma-4-31b-it:free"
  },
  "gemma-4-26b-a4b-it": {
    "HuggingFace": "google/gemma-4-26B-A4B-it",
    "Cloudflare": "@cf/google/gemma-4-26b-a4b-it",
    "G4FSpace": "@cf/google/gemma-4-26b-a4b-it",
    "HuggingChat": "google/gemma-4-26B-A4B-it",
    "RelayRouter": "gemma-4-26b-a4b-it",
    "OpenRouterFree": "google/gemma-4-26b-a4b-it:free"
  },
  "gpt-oss-20b": {
    "HuggingFace": "openai/gpt-oss-20b",
    "Airforce": "gpt-oss-20b",
    "Cloudflare": "@cf/openai/gpt-oss-20b",
    "G4FSpace": "openai/gpt-oss-20b",
    "Groq": "openai/gpt-oss-20b",
    "HuggingChat": "openai/gpt-oss-20b",
    "Ollama": "gpt-oss:20b",
    "OVHcloud": "gpt-oss-20b"
  },
  "muse-glimmer-30b": {
    "HuggingFace": "meta-models/Muse-Glimmer-30B",
    "Airforce": "muse-glimmer-30b",
    "HuggingChat": "meta-models/Muse-Glimmer-30B"
  },
  "gemma-3-4b-it": {
    "HuggingFace": "google/gemma-3-4b-it",
    "Airforce": "gemma-3-4b-it",
    "HuggingChat": "google/gemma-3-4b-it",
    "Nvidia": "google/gemma-3-4b-it",
    "RelayRouter": "gemma-3-4b-it"
  },
  "kimi-k3": {
    "HuggingFace": "moonshotai/Kimi-K3",
    "Airforce": "kimi-k3",
    "HuggingChat": "moonshotai/Kimi-K3",
    "Arena": "kimi-k3",
    "RelayRouter": "kimi-k3",
    "Ollama": "kimi-k3"
  },
  "minimax-m3.1-flash": {
    "HuggingFace": "MiniMaxAI/MiniMax-M3.1-Flash",
    "Airforce": "minimax-m3.1-flash",
    "G4FSpace": "minimaxai/minimax-m3.1-flash",
    "HuggingChat": "MiniMaxAI/MiniMax-M3.1-Flash",
    "Nvidia": "minimaxai/minimax-m3.1-flash",
    "Ollama": "minimax-m3.1-flash",
    "Pollinations": "community/scriptsnsenses-sys/minimax-m3.1-flash-free"
  },
  "deepseek-v4-flash": {
    "HuggingFace": "deepseek-ai/DeepSeek-V4-Flash",
    "Airforce": "deepseek-v4-flash",
    "G4FSpace": "deepseek-ai/DeepSeek-V4-Flash",
    "HuggingChat": "deepseek-ai/DeepSeek-V4-Flash"
  },
  "deepseek-v4-pro": {
    "HuggingFace": "deepseek-ai/DeepSeek-V4-Pro",
    "Airforce": "deepseek-v4-pro",
    "G4FSpace": "deepseek-ai/DeepSeek-V4-Pro",
    "HuggingChat": "deepseek-ai/DeepSeek-V4-Pro",
    "RelayRouter": "deepseek-v4-pro",
    "Ollama": "deepseek-v4-pro:0813"
  },
  "gemma-3-12b-it": {
    "HuggingFace": "google/gemma-3-12b-it",
    "Airforce": "gemma-3-12b-it",
    "HuggingChat": "google/gemma-3-12b-it",
    "Nvidia": "google/gemma-3-12b-it",
    "RelayRouter": "gemma-3-12b-it"
  },
  "dolphin-mistral-24b-venice-edition": {
    "HuggingFace": "dphn/Dolphin-Mistral-24B-Venice-Edition",
    "Airforce": "dolphin-mistral-24b-venice-edition",
    "HuggingChat": "dphn/Dolphin-Mistral-24B-Venice-Edition"
  },
  "qwen-3-coder-30b-a3b": {
    "HuggingFace": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Airforce": "qwen3-coder-30b-a3b",
    "HuggingChat": "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "RelayRouter": "qwen3-coder-30b-a3b-instruct"
  },
  "qwen-3-vl-8b": {
    "HuggingFace": "Qwen/Qwen3-VL-8B-Instruct",
    "Airforce": "qwen3-vl-8b",
    "HuggingChat": "Qwen/Qwen3-VL-8B-Instruct"
  },
  "llama-3.3-70b": {
    "HuggingFace": "meta-llama/Llama-3.3-70B-Instruct",
    "Airforce": "llama-3.3-70b",
    "Cerebras": "llama-3.3-70b",
    "Cloudflare": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    "HuggingChat": "meta-llama/Llama-3.3-70B-Instruct",
    "OVHcloud": "Meta-Llama-3_3-70B-Instruct"
  },
  "qwen-3-coder-next": {
    "HuggingFace": "Qwen/Qwen3-Coder-Next",
    "Airforce": "qwen3-coder-next",
    "HuggingChat": "Qwen/Qwen3-Coder-Next",
    "RelayRouter": "qwen3-coder-next"
  },
  "qwen-3.6-35b-a3b": {
    "HuggingFace": "Qwen/Qwen3.6-35B-A3B",
    "Airforce": "qwen3.6-35b-a3b",
    "HuggingChat": "Qwen/Qwen3.6-35B-A3B",
    "OVHcloud": "qwen3.6-35b-a3b",
    "Qwen": "qwen3.6-35b-a3b"
  },
  "mistral-large-4-1t-a52b": {
    "HuggingFace": "mistralai/Mistral-Large-4-1T-A52B",
    "HuggingChat": "mistralai/Mistral-Large-4-1T-A52B"
  },
  "deepseek-v3.2": {
    "HuggingFace": "deepseek-ai/DeepSeek-V3.2",
    "Airforce": "deepseek-v3.2",
    "HuggingChat": "deepseek-ai/DeepSeek-V3.2",
    "RelayRouter": "deepseek-v3.2"
  },
  "muse-spark-open-816b-a42b": {
    "HuggingFace": "meta-models/Muse-Spark-Open-816B-A42B",
    "HuggingChat": "meta-models/Muse-Spark-Open-816B-A42B"
  },
  "inkling": {
    "HuggingFace": "thinkingmachines/Inkling",
    "Airforce": "inkling",
    "HuggingChat": "thinkingmachines/Inkling"
  },
  "beam-1.0-501b-a23b": {
    "HuggingFace": "reflection/Beam-1.0-501B-A23B",
    "Airforce": "beam-1.0-501b-a23b",
    "HuggingChat": "reflection/Beam-1.0-501B-A23B"
  },
  "lfm2.5-24b-a2b": {
    "HuggingFace": "LiquidAI/LFM2.5-24B-A2B",
    "HuggingChat": "LiquidAI/LFM2.5-24B-A2B"
  },
  "qwen-3-14b": {
    "HuggingFace": "Qwen/Qwen3-14B",
    "Airforce": "qwen3-14b",
    "HuggingChat": "Qwen/Qwen3-14B"
  },
  "inkling-small": {
    "HuggingFace": "thinkingmachines/Inkling-Small",
    "HuggingChat": "thinkingmachines/Inkling-Small"
  },
  "deepseek-v4-flash-0731": {
    "HuggingFace": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "Airforce": "deepseek-v4-flash-0731",
    "G4FSpace": "community/scriptsnsenses-sys/deepseek-v4-flash-0731",
    "HuggingChat": "deepseek-ai/DeepSeek-V4-Flash-0731",
    "RelayRouter": "deepseek-v4-flash-0731",
    "Pollinations": "community/scriptsnsenses-sys/deepseek-v4-flash-0731"
  },
  "nemotron-3.5-lightning-30b-a3b": {
    "HuggingFace": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "G4FSpace": "nvidia/nemotron-3.5-lightning-30b-a3b",
    "HuggingChat": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "Nvidia": "nvidia/nemotron-3.5-lightning-30b-a3b"
  },
  "daisyrose-27b": {
    "HuggingFace": "RadixArk/DaisyRose-27B",
    "HuggingChat": "RadixArk/DaisyRose-27B"
  },
  "qwen-3-coder-480b-a35b": {
    "HuggingFace": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
    "Airforce": "qwen3-coder-480b-a35b-instruct",
    "HuggingChat": "Qwen/Qwen3-Coder-480B-A35B-Instruct"
  },
  "deepseek-v4-flash-vision-exp": {
    "HuggingFace": "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp",
    "Airforce": "deepseek-v4-flash-vision-exp",
    "HuggingChat": "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp"
  },
  "nemotron-3.5-super-vl-120b-a12b": {
    "HuggingFace": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    "G4FSpace": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "HuggingChat": "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16",
    "Nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b"
  },
  "qwen-3.5-35b-a3b": {
    "HuggingFace": "Qwen/Qwen3.5-35B-A3B",
    "Airforce": "qwen3.5-35b-a3b",
    "HuggingChat": "Qwen/Qwen3.5-35B-A3B",
    "Qwen": "qwen3.5-35b-a3b"
  },
  "mimo-v2.6-flash-rl": {
    "HuggingFace": "XiaomiMiMo/MiMo-V2.6-Flash-RL",
    "HuggingChat": "XiaomiMiMo/MiMo-V2.6-Flash-RL"
  },
  "gemma-3-27b-it": {
    "HuggingFace": "google/gemma-3-27b-it",
    "Airforce": "gemma-3-27b-it",
    "HuggingChat": "google/gemma-3-27b-it",
    "RelayRouter": "gemma-3-27b-it"
  },
  "llama-4-scout-17b-16e": {
    "HuggingFace": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "G4FSpace": "@cf/meta/llama-4-scout-17b-16e-instruct",
    "HuggingChat": "meta-llama/Llama-4-Scout-17B-16E-Instruct"
  },
  "ui-tars-1.5-7b": {
    "HuggingFace": "ByteDance-Seed/UI-TARS-1.5-7B",
    "Airforce": "ui-tars-1.5-7b",
    "HuggingChat": "ByteDance-Seed/UI-TARS-1.5-7B"
  },
  "llama-guard-4-12b": {
    "HuggingFace": "meta-llama/Llama-Guard-4-12B",
    "Airforce": "llama-guard-4-12b",
    "HuggingChat": "meta-llama/Llama-Guard-4-12B"
  },
  "qwen-3-30b-a3b": {
    "HuggingFace": "Qwen/Qwen3-30B-A3B",
    "Airforce": "qwen3-30b-a3b",
    "Cloudflare": "qwen3-30b-a3b",
    "HuggingChat": "Qwen/Qwen3-30B-A3B"
  },
  "glm-4.7-flash": {
    "HuggingFace": "zai-org/GLM-4.7-Flash",
    "Airforce": "glm-4.7-flash",
    "Cloudflare": "@cf/zai-org/glm-4.7-flash",
    "G4FSpace": "glm-4.7-flash:free",
    "HuggingChat": "zai-org/GLM-4.7-Flash",
    "RelayRouter": "glm-4.7-flash"
  },
  "minimax-m3": {
    "HuggingFace": "MiniMaxAI/MiniMax-M3",
    "Airforce": "minimax-m3",
    "G4FSpace": "logfare/minimax-m3",
    "HuggingChat": "MiniMaxAI/MiniMax-M3",
    "Arena": "minimax-m3",
    "Ollama": "minimax-m3"
  },
  "kimi-k2.7-code": {
    "HuggingFace": "moonshotai/Kimi-K2.7-Code",
    "Airforce": "kimi-k2.7-code",
    "Cloudflare": "@cf/moonshotai/kimi-k2.7-code",
    "HuggingChat": "moonshotai/Kimi-K2.7-Code",
    "RelayRouter": "kimi-k2.7-code",
    "Ollama": "kimi-k2.7-code"
  },
  "granite-4.2-8b": {
    "HuggingFace": "ibm-granite/granite-4.2-8b",
    "Airforce": "granite-4.2-8b",
    "HuggingChat": "ibm-granite/granite-4.2-8b"
  },
  "qwen-3.8-2.4t-a95b": {
    "HuggingFace": "Qwen/Qwen3.8-2.4T-A95B",
    "Airforce": "qwen3.8-2.4t-a95b",
    "HuggingChat": "Qwen/Qwen3.8-2.4T-A95B"
  },
  "mimo-v2.6-pro-rl": {
    "HuggingFace": "XiaomiMiMo/MiMo-V2.6-Pro-RL",
    "HuggingChat": "XiaomiMiMo/MiMo-V2.6-Pro-RL"
  },
  "lingsante-3.1-air-vl": {
    "HuggingFace": "inclusionAI/LingSante-3.1-air-VL",
    "HuggingChat": "inclusionAI/LingSante-3.1-air-VL"
  },
  "mythomax-l2-13b": {
    "HuggingFace": "Gryphe/MythoMax-L2-13b",
    "Airforce": "mythomax-l2-13b",
    "HuggingChat": "Gryphe/MythoMax-L2-13b"
  },
  "gemma-2-27b-it": {
    "HuggingFace": "google/gemma-2-27b-it",
    "Airforce": "gemma-2-27b-it",
    "HuggingChat": "google/gemma-2-27b-it"
  },
  "phi-4": {
    "HuggingFace": "microsoft/phi-4",
    "Airforce": "phi-4",
    "HuggingChat": "microsoft/phi-4"
  },
  "deepseek": {
    "HuggingFace": "deepseek-ai/DeepSeek-V3",
    "Airforce": "deepseek",
    "HuggingChat": "deepseek-ai/DeepSeek-V3"
  },
  "llama-4-maverick-17b-128e": {
    "HuggingFace": "meta-llama/Llama-4-Maverick-17B-128E-Instruct",
    "HuggingChat": "meta-llama/Llama-4-Maverick-17B-128E-Instruct"
  },
  "deepseek-tng-r1t2-chimera": {
    "HuggingFace": "tngtech/DeepSeek-TNG-R1T2-Chimera",
    "HuggingChat": "tngtech/DeepSeek-TNG-R1T2-Chimera"
  },
  "qwen-3-30b-a3b-2507": {
    "HuggingFace": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Airforce": "qwen3-30b-a3b-instruct-2507",
    "HuggingChat": "Qwen/Qwen3-30B-A3B-Instruct-2507"
  },
  "deepseek-v3.1": {
    "HuggingFace": "deepseek-ai/DeepSeek-V3.1",
    "Airforce": "deepseek-v3.1",
    "HuggingChat": "deepseek-ai/DeepSeek-V3.1",
    "RelayRouter": "deepseek-v3.1"
  },
  "qwen-3-vl-235b-a22b": {
    "HuggingFace": "Qwen/Qwen3-VL-235B-A22B-Instruct",
    "Airforce": "qwen3-vl-235b-a22b",
    "HuggingChat": "Qwen/Qwen3-VL-235B-A22B-Instruct",
    "RelayRouter": "qwen3-vl-235b-a22b-instruct"
  },
  "qwen-3-vl-30b-a3b": {
    "HuggingFace": "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Airforce": "qwen3-vl-30b-a3b",
    "HuggingChat": "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "OVHcloud": "qwen3-vl-30b-a3b"
  },
  "kimi-k2.5": {
    "HuggingFace": "moonshotai/Kimi-K2.5",
    "Airforce": "kimi-k2.5",
    "HuggingChat": "moonshotai/Kimi-K2.5",
    "RelayRouter": "kimi-k2.5"
  },
  "minimax-m2.5": {
    "HuggingFace": "MiniMaxAI/MiniMax-M2.5",
    "HuggingChat": "MiniMaxAI/MiniMax-M2.5",
    "RelayRouter": "minimax-m2.5"
  },
  "qwen-3.5-397b-a17b": {
    "HuggingFace": "Qwen/Qwen3.5-397B-A17B",
    "Airforce": "qwen3.5-397b-a17b",
    "HuggingChat": "Qwen/Qwen3.5-397B-A17B",
    "RelayRouter": "qwen3.5-397b-a17b",
    "OVHcloud": "Qwen3.5-397B-A17B",
    "Qwen": "qwen3.5-397b-a17b"
  },
  "minimax-m2.7": {
    "HuggingFace": "MiniMaxAI/MiniMax-M2.7",
    "Airforce": "minimax-m2.7",
    "HuggingChat": "MiniMaxAI/MiniMax-M2.7"
  },
  "mimo-v2.6-flash-mopd": {
    "HuggingFace": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD",
    "HuggingChat": "XiaomiMiMo/MiMo-V2.6-Flash-MOPD"
  },
  "l3-8b-lunaris": {
    "HuggingFace": "Sao10K/L3-8B-Lunaris-v1",
    "HuggingChat": "Sao10K/L3-8B-Lunaris-v1"
  },
  "command-r24": {
    "HuggingFace": "CohereLabs/c4ai-command-r-08-2024",
    "Airforce": "command-r-08-2024",
    "CohereForAI_C4AI_Command": "command-r-08-2024",
    "HuggingSpace": "command-r-08-2024"
  },
  "command-r-plus24": {
    "HuggingFace": "CohereLabs/c4ai-command-r-plus-08-2024",
    "Airforce": "command-r-plus-08-2024",
    "CohereForAI_C4AI_Command": "command-r-plus-08-2024",
    "HuggingSpace": "command-r-plus-08-2024"
  },
  "qwen-2.5-72b": {
    "HuggingFace": "Qwen/Qwen2.5-72B-Instruct",
    "Airforce": "qwen2.5-72b-instruct",
    "HuggingChat": "Qwen/Qwen2.5-72B-Instruct"
  },
  "command-r7b24": {
    "HuggingFace": "CohereLabs/c4ai-command-r7b-12-2024",
    "Airforce": "command-r7b-12-2024",
    "CohereForAI_C4AI_Command": "command-r7b-12-2024",
    "HuggingSpace": "command-r7b-12-2024"
  },
  "command-a25": {
    "HuggingFace": "CohereLabs/c4ai-command-a-03-2025",
    "CohereForAI_C4AI_Command": "command-a-03-2025",
    "HuggingSpace": "command-a-03-2025"
  },
  "deepseek-v3-0324": {
    "HuggingFace": "deepseek-ai/DeepSeek-V3-0324",
    "HuggingChat": "deepseek-ai/DeepSeek-V3-0324"
  },
  "deepseek-r1-0528": {
    "HuggingFace": "deepseek-ai/DeepSeek-R1-0528",
    "Airforce": "deepseek-r1-0528",
    "HuggingChat": "deepseek-ai/DeepSeek-R1-0528"
  },
  "qwen-3-235b-a22b-2507": {
    "HuggingFace": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "Airforce": "qwen3-235b-a22b-instruct-2507",
    "HuggingChat": "Qwen/Qwen3-235B-A22B-Instruct-2507",
    "RelayRouter": "qwen3-235b-a22b-2507"
  },
  "hermes-4-405b": {
    "HuggingFace": "NousResearch/Hermes-4-405B",
    "Airforce": "hermes-4-405b",
    "HuggingChat": "NousResearch/Hermes-4-405B"
  },
  "qwen-3-next-80b-a3b": {
    "HuggingFace": "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "Airforce": "qwen3-next-80b-a3b-instruct",
    "HuggingChat": "Qwen/Qwen3-Next-80B-A3B-Instruct",
    "RelayRouter": "qwen3-next-80b-a3b-instruct"
  },
  "gpt-oss-safeguard-20b": {
    "HuggingFace": "openai/gpt-oss-safeguard-20b",
    "Airforce": "gpt-oss-safeguard-20b",
    "G4FSpace": "openai/gpt-oss-safeguard-20b",
    "Groq": "openai/gpt-oss-safeguard-20b",
    "HuggingChat": "openai/gpt-oss-safeguard-20b"
  },
  "glm-4.6": {
    "HuggingFace": "zai-org/GLM-4.6",
    "Airforce": "glm-4.6",
    "HuggingChat": "zai-org/GLM-4.6",
    "RelayRouter": "glm-4.6"
  },
  "nemotron-3-nano-30b-a3b": {
    "HuggingFace": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "Airforce": "nemotron-3-nano-30b-a3b",
    "HuggingChat": "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "RelayRouter": "nvidia-nemotron-3-nano-30b-a3b"
  },
  "glm-4.7": {
    "HuggingFace": "zai-org/GLM-4.7",
    "Airforce": "glm-4.7",
    "HuggingChat": "zai-org/GLM-4.7",
    "RelayRouter": "glm-4.7"
  },
  "glm-5": {
    "HuggingFace": "zai-org/GLM-5",
    "Airforce": "glm-5",
    "HuggingChat": "zai-org/GLM-5",
    "RelayRouter": "glm-5"
  },
  "qwen-3.5-27b": {
    "HuggingFace": "Qwen/Qwen3.5-27B",
    "Airforce": "qwen3.5-27b",
    "HuggingChat": "Qwen/Qwen3.5-27B",
    "Qwen": "qwen3.5-27b"
  },
  "reka-edge-2603": {
    "HuggingFace": "RekaAI/reka-edge-2603",
    "HuggingChat": "RekaAI/reka-edge-2603"
  },
  "kimi-k2.6": {
    "HuggingFace": "moonshotai/Kimi-K2.6",
    "Airforce": "kimi-k2.6",
    "Cloudflare": "@cf/moonshotai/kimi-k2.6",
    "HuggingChat": "moonshotai/Kimi-K2.6",
    "RelayRouter": "kimi-k2.6",
    "Ollama": "kimi-k2.6"
  },
  "qwen-3.6-27b": {
    "HuggingFace": "Qwen/Qwen3.6-27B",
    "Airforce": "qwen3.6-27b",
    "HuggingChat": "Qwen/Qwen3.6-27B",
    "RelayRouter": "qwen3.6-27b",
    "OVHcloud": "Qwen3.6-27B",
    "Qwen": "qwen3.6-27b"
  },
  "command-a-plus26": {
    "HuggingFace": "CohereLabs/command-a-plus-05-2026-bf16",
    "HuggingChat": "CohereLabs/command-a-plus-05-2026-bf16"
  },
  "perplexity": {
    "Perplexity": "perplexity"
  },
  "pplx_pro": {
    "Perplexity": "pplx_pro"
  },
  "video": {
    "Video": "video"
  }
}
models_count: dict[str, int] = {
  "auto": 16,
  "gpt-4": 6,
  "gpt-4o": 5,
  "gpt-4o-mini": 4,
  "gpt-4o-mini-tts": 2,
  "gpt-6.2-sol": 6,
  "gpt-6.1-terra": 5,
  "gpt-6-luna": 6,
  "gpt-4.1": 3,
  "gpt-4.1-mini": 2,
  "gpt-4.1-nano": 2,
  "gpt-4.5": 2,
  "gpt-oss-120b": 11,
  "dall-e-3": 2,
  "gpt-image": 2,
  "meta-ai": 2,
  "llama-2-70b": 2,
  "llama-3-8b": 3,
  "llama-3-70b": 2,
  "llama-3.1-8b": 6,
  "llama-3.1-70b": 5,
  "llama-3.1-405b": 2,
  "llama-3.2-3b": 6,
  "llama-4-scout": 4,
  "llama-4-maverick": 2,
  "mixtral-8x7b": 2,
  "mistral-small-3.1-24b": 3,
  "gemini-3.1-pro": 2,
  "gemini-3.1-flash-lite": 5,
  "gemini-3.6-flash": 5,
  "gemini-3.7-flash": 5,
  "gemini-3.8-flash": 5,
  "gemini-3.5-flash-lite": 4,
  "gemini-3.5-flash": 4,
  "gemini-flash-lite": 4,
  "command-r7b": 2,
  "command-a": 3,
  "qwen-2.5-coder-32b": 6,
  "qwen-2.5-vl-72b": 5,
  "qwen-3-32b": 5,
  "qwq-32b": 4,
  "deepseek-r1": 4,
  "deepseek-r1-distill-llama-70b": 2,
  "grok-3": 2,
  "kimi-k2": 2,
  "r1-1776": 2,
  "nemotron-70b": 2,
  "sdxl-turbo": 3,
  "sd-3.5-large": 3,
  "flux": 7,
  "flux-pro": 3,
  "flux-kontext": 2,
  "deepseek-v4.1-flash-1214": 4,
  "glm-5.3": 10,
  "kimi-k3.1-pro": 7,
  "qwen-4-35b-a3b": 6,
  "hy4": 5,
  "mimo-v2.6-pro": 3,
  "nemotron-3.5-super-vl": 5,
  "deepseek-v4.1-flash-1017": 7,
  "glm-5.2": 9,
  "deepseek-v4-pro-0813": 6,
  "hy4-flash": 4,
  "deepseek-v4.1-flash": 8,
  "nemotron-3-ultra-550b-a55b": 8,
  "nemotron-3-super-120b-a12b": 3,
  "inkling-2-mini": 5,
  "ergo": 3,
  "qwen-3.8-27b": 7,
  "inkling-2-small": 5,
  "glm-5.3-flash": 8,
  "lfm3-1.7b": 2,
  "qwen-3.5-9b": 4,
  "gemma-4-31b-it": 4,
  "gemma-4-26b-a4b-it": 6,
  "gpt-oss-20b": 8,
  "muse-glimmer-30b": 3,
  "gemma-3-4b-it": 5,
  "kimi-k3": 6,
  "minimax-m3.1-flash": 7,
  "deepseek-v4-flash": 4,
  "deepseek-v4-pro": 6,
  "gemma-3-12b-it": 5,
  "dolphin-mistral-24b-venice-edition": 3,
  "qwen-3-coder-30b-a3b": 4,
  "qwen-3-vl-8b": 3,
  "llama-3.3-70b": 6,
  "qwen-3-coder-next": 4,
  "qwen-3.6-35b-a3b": 5,
  "mistral-large-4-1t-a52b": 2,
  "deepseek-v3.2": 4,
  "muse-spark-open-816b-a42b": 2,
  "inkling": 3,
  "beam-1.0-501b-a23b": 3,
  "lfm2.5-24b-a2b": 2,
  "qwen-3-14b": 3,
  "inkling-small": 2,
  "deepseek-v4-flash-0731": 6,
  "nemotron-3.5-lightning-30b-a3b": 4,
  "daisyrose-27b": 2,
  "qwen-3-coder-480b-a35b": 3,
  "deepseek-v4-flash-vision-exp": 3,
  "nemotron-3.5-super-vl-120b-a12b": 4,
  "qwen-3.5-35b-a3b": 4,
  "mimo-v2.6-flash-rl": 2,
  "gemma-3-27b-it": 4,
  "llama-4-scout-17b-16e": 3,
  "ui-tars-1.5-7b": 3,
  "llama-guard-4-12b": 3,
  "qwen-3-30b-a3b": 4,
  "glm-4.7-flash": 6,
  "minimax-m3": 6,
  "kimi-k2.7-code": 6,
  "granite-4.2-8b": 3,
  "qwen-3.8-2.4t-a95b": 3,
  "mimo-v2.6-pro-rl": 2,
  "lingsante-3.1-air-vl": 2,
  "mythomax-l2-13b": 3,
  "gemma-2-27b-it": 3,
  "phi-4": 3,
  "deepseek": 3,
  "llama-4-maverick-17b-128e": 2,
  "deepseek-tng-r1t2-chimera": 2,
  "qwen-3-30b-a3b-2507": 3,
  "deepseek-v3.1": 4,
  "qwen-3-vl-235b-a22b": 4,
  "qwen-3-vl-30b-a3b": 4,
  "kimi-k2.5": 4,
  "minimax-m2.5": 3,
  "qwen-3.5-397b-a17b": 6,
  "minimax-m2.7": 3,
  "mimo-v2.6-flash-mopd": 2,
  "l3-8b-lunaris": 2,
  "command-r24": 4,
  "command-r-plus24": 4,
  "qwen-2.5-72b": 3,
  "command-r7b24": 4,
  "command-a25": 3,
  "deepseek-v3-0324": 2,
  "deepseek-r1-0528": 3,
  "qwen-3-235b-a22b-2507": 4,
  "hermes-4-405b": 3,
  "qwen-3-next-80b-a3b": 4,
  "gpt-oss-safeguard-20b": 5,
  "glm-4.6": 4,
  "nemotron-3-nano-30b-a3b": 4,
  "glm-4.7": 4,
  "glm-5": 4,
  "qwen-3.5-27b": 4,
  "reka-edge-2603": 2,
  "kimi-k2.6": 6,
  "qwen-3.6-27b": 6,
  "command-a-plus26": 2
}
parents: dict[str, list[str]] = {
  "HuggingSpace": [
    "BlackForestLabs_Flux1Dev",
    "BlackForestLabs_Flux1KontextDev",
    "CohereForAI_C4AI_Command",
    "StabilityAI_SD35Large"
  ],
  "HuggingFace": [
    "HuggingFaceMedia"
  ],
  "MetaAI": [
    "MetaAIAccount"
  ],
  "Muse": [
    "MuseAPI"
  ],
  "Pollinations": [
    "PollinationsAudio",
    "PollinationsImage"
  ]
}
model_aliases: dict[str, Any] = {
  "gpt-5": "gpt-6.2-sol",
  "gpt-5-pro": "gpt-6.2-sol",
  "o3": "gpt-6.2-sol",
  "o3-pro": "gpt-6.2-sol",
  "o1": "gpt-6.2-sol",
  "o3-mini": "gpt-6.2-sol",
  "o3-mini-high": "gpt-6.2-sol",
  "gpt-5-mini": "gpt-6.1-terra",
  "gpt-5-nano": "gpt-6-luna",
  "o1-mini": "gpt-6-luna",
  "o4-mini": "gpt-6-luna",
  "o4-mini-high": "gpt-6-luna",
  "gemini-2.5-pro": "gemini-3.8-flash",
  "gemini-2.5-flash": "gemini-3.5-flash-lite",
  "": "auto",
  "Agent Tools (MCP)": "agent-tools",
  "Copilot": "gpt-4",
  "openai-fast": "gpt-4",
  "coral": "gpt-4o-mini-tts",
  "Smart": "gpt-6.2-sol",
  "community/scriptsnsenses-sys/gpt-6-luna:free": "gpt-6-luna",
  "gpt-4.5-preview-2025-02-27": "gpt-4.5",
  "openai/gpt-oss-120b": "gpt-oss-120b",
  "@cf/openai/gpt-oss-120b": "gpt-oss-120b",
  "tinfoil/gpt-oss-120b": "gpt-oss-120b",
  "gpt-oss:120b": "gpt-oss-120b",
  "gptimage": "gpt-image",
  "@hf/meta-llama/meta-llama-3-8b-instruct": "llama-3-8b",
  "meta-llama/Llama-3.1-8B-Instruct": "llama-3.1-8b",
  "llama-3.1-8b-instruct": "llama-3.1-8b",
  "llama3.1-8b": "llama-3.1-8b",
  "@cf/meta/llama-3.1-8b-instruct-fp8": "llama-3.1-8b",
  "meta-llama/Llama-3.1-70B-Instruct": "llama-3.1-70b",
  "llama-3.1-70b-instruct": "llama-3.1-70b",
  "llama3.1-70b": "llama-3.1-70b",
  "llama-3.1-405b-instruct": "llama-3.1-405b",
  "meta-llama/Llama-3.2-3B-Instruct": "llama-3.2-3b",
  "llama-3.2-3b-instruct": "llama-3.2-3b",
  "koboldcpp/Llama-3.2-3B-Instruct": "llama-3.2-3b",
  "@cf/meta/llama-3.2-3b-instruct": "llama-3.2-3b",
  "llamascout": "llama-4-scout",
  "@cf/meta/llama-4-scout-17b-16e-instruct": "llama-4-scout",
  "mixtral-8x7b-32768": "mixtral-8x7b",
  "mistral-small": "mistral-small-3.1-24b",
  "@cf/mistralai/mistral-small-3.1-24b-instruct": "mistral-small-3.1-24b",
  "models/gemini-3.1-flash-lite": "gemini-3.1-flash-lite",
  "gemini-3.6-flash:free": "gemini-3.6-flash",
  "models/gemini-3.6-flash": "gemini-3.6-flash",
  "models/gemini-3.7-flash": "gemini-3.7-flash",
  "models/gemini-3.8-flash": "gemini-3.8-flash",
  "models/gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
  "models/gemini-3.5-flash": "gemini-3.5-flash",
  "gemini-flash-lite-latest": "gemini-flash-lite",
  "models/gemini-flash-lite-latest": "gemini-flash-lite",
  "command-a-03-2025": "command-a",
  "Qwen/Qwen2.5-Coder-32B-Instruct": "qwen-2.5-coder-32b",
  "qwen-2.5-coder-32b-instruct": "qwen-2.5-coder-32b",
  "@cf/qwen/qwen2.5-coder-32b-instruct": "qwen-2.5-coder-32b",
  "qwen/qwen3-coder-30b-a3b-instruct": "qwen-2.5-coder-32b",
  "Qwen/Qwen2.5-VL-72B-Instruct": "qwen-2.5-vl-72b",
  "qwen2.5-vl-72b-instruct": "qwen-2.5-vl-72b",
  "Qwen2.5-VL-72B-Instruct": "qwen-2.5-vl-72b",
  "Qwen/Qwen3-32B": "qwen-3-32b",
  "qwen3-32b": "qwen-3-32b",
  "qwq-32b-preview": "qwq-32b",
  "@cf/qwen/qwq-32b": "qwq-32b",
  "deepseek-reasoning": "deepseek-r1",
  "reasoning": "grok-3-r1",
  "moonshotai/Kimi-K2-Instruct": "kimi-k2",
  "stabilityai/sdxl-turbo": "sdxl-turbo",
  "turbo": "sdxl-turbo",
  "stabilityai/stable-diffusion-3.5-large": "sd-3.5-large",
  "stabilityai-stable-diffusion-3-5-large": "sd-3.5-large",
  "black-forest-labs/FLUX.1-dev": "flux",
  "black-forest-labs-flux-1-dev": "flux",
  "kontext": "flux-kontext",
  "deepseek-ai/DeepSeek-V4.1-Flash-1214": "deepseek-v4.1-flash-1214",
  "deepseek/deepseek-v4.1-flash-1214-free": "deepseek-v4.1-flash-1214",
  "zai-org/GLM-5.3": "glm-5.3",
  "GLM-5.3": "glm-5.3",
  "GLM-5.2": "glm-5.2",
  "z-ai/glm-5.3:free": "glm-5.3",
  "moonshotai/Kimi-K3.1-Pro": "kimi-k3.1-pro",
  "moonshotai/kimi-k3.1-pro": "kimi-k3.1-pro",
  "Qwen/Qwen4-35B-A3B": "qwen-4-35b-a3b",
  "qwen/qwen4-35b-a3b": "qwen-4-35b-a3b",
  "tencent/Hy4": "hy4",
  "XiaomiMiMo/MiMo-V2.6-Pro": "mimo-v2.6-pro",
  "nvidia/NVIDIA-Nemotron-3.5-Super-VL": "nemotron-3.5-super-vl",
  "nvidia/nemotron-3.5-super-vl:free": "nemotron-3.5-super-vl",
  "google/gemma-4-31B-it-turbo": "gemma-4-31b-it-turbo",
  "black-forest-labs/FLUX-2-klein-9b": "flux-2-klein-9b",
  "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash-1017",
  "deepseek/deepseek-v4.1-flash-1017-free": "deepseek-v4.1-flash-1017",
  "DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash-1017",
  "zai-org/GLM-5.2": "glm-5.2",
  "@cf/zai-org/glm-5.2": "glm-5.2",
  "deepseek-ai/DeepSeek-V4-Pro-0813": "deepseek-v4-pro-0813",
  "tencent/Hy4-flash": "hy4-flash",
  "deepseek-ai/DeepSeek-V4.1-Flash": "deepseek-v4.1-flash",
  "deepseek-v4.1-flash:1017": "deepseek-v4.1-flash",
  "deepseek-v4.1-flash-free": "deepseek-v4.1-flash",
  "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B": "nemotron-3-ultra-550b-a55b",
  "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16": "nemotron-3-ultra-550b-a55b",
  "nvidia/nemotron-3-ultra-550b-a55b": "nemotron-3-ultra-550b-a55b",
  "nvidia/nemotron-3-ultra-550b-a55b:free": "nemotron-3-ultra-550b-a55b",
  "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B": "nemotron-3-super-120b-a12b",
  "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": "nemotron-3-super-120b-a12b",
  "thinkingmachines/Inkling-2-Mini": "inkling-2-mini",
  "koboldcpp/Inkling-2-Mini": "inkling-2-mini",
  "thinkingmachines/inkling-2-mini": "inkling-2-mini",
  "Amazon-FMR/Ergo": "ergo",
  "Qwen/Qwen3.8-27B": "qwen-3.8-27b",
  "qwen3.8-27b": "qwen-3.8-27b",
  "qwen/qwen3.8-27b": "qwen-3.8-27b",
  "Qwen3.8-27B": "qwen-3.8-27b",
  "thinkingmachines/Inkling-2-Small": "inkling-2-small",
  "thinkingmachines/inkling-2-small": "inkling-2-small",
  "zai-org/GLM-5.3-Flash": "glm-5.3-flash",
  "z-ai/glm-5.3-flash": "glm-5.3-flash",
  "GLM-5.3-Flash": "glm-5.3-flash",
  "LiquidAI/LFM3-1.7B": "lfm3-1.7b",
  "Qwen/Qwen3.5-9B": "qwen-3.5-9b",
  "qwen3.5-9b": "qwen-3.5-9b",
  "Qwen3.5-9B": "qwen-3.5-9b",
  "google/gemma-4-31B-it": "gemma-4-31b-it",
  "google/gemma-4-31b-it:free": "gemma-4-31b-it",
  "google/gemma-4-26B-A4B-it": "gemma-4-26b-a4b-it",
  "@cf/google/gemma-4-26b-a4b-it": "gemma-4-26b-a4b-it",
  "google/gemma-4-26b-a4b-it:free": "gemma-4-26b-a4b-it",
  "openai/gpt-oss-20b": "gpt-oss-20b",
  "@cf/openai/gpt-oss-20b": "gpt-oss-20b",
  "gpt-oss:20b": "gpt-oss-20b",
  "meta-models/Muse-Glimmer-30B": "muse-glimmer-30b",
  "google/gemma-3-4b-it": "gemma-3-4b-it",
  "moonshotai/Kimi-K3": "kimi-k3",
  "MiniMaxAI/MiniMax-M3.1-Flash": "minimax-m3.1-flash",
  "minimaxai/minimax-m3.1-flash": "minimax-m3.1-flash",
  "community/scriptsnsenses-sys/minimax-m3.1-flash-free": "minimax-m3.1-flash",
  "deepseek-ai/DeepSeek-V4-Flash": "deepseek-v4-flash",
  "deepseek-ai/DeepSeek-V4-Pro": "deepseek-v4-pro",
  "deepseek-v4-pro:0813": "deepseek-v4-pro",
  "google/gemma-3-12b-it": "gemma-3-12b-it",
  "dphn/Dolphin-Mistral-24B-Venice-Edition": "dolphin-mistral-24b-venice-edition",
  "Qwen/Qwen3-Coder-30B-A3B-Instruct": "qwen-3-coder-30b-a3b",
  "qwen3-coder-30b-a3b": "qwen-3-coder-30b-a3b",
  "qwen3-coder-30b-a3b-instruct": "qwen-3-coder-30b-a3b",
  "Qwen/Qwen3-VL-8B-Instruct": "qwen-3-vl-8b",
  "qwen3-vl-8b": "qwen-3-vl-8b",
  "meta-llama/Llama-3.3-70B-Instruct": "llama-3.3-70b",
  "@cf/meta/llama-3.3-70b-instruct-fp8-fast": "llama-3.3-70b",
  "Meta-Llama-3_3-70B-Instruct": "llama-3.3-70b",
  "Qwen/Qwen3-Coder-Next": "qwen-3-coder-next",
  "qwen3-coder-next": "qwen-3-coder-next",
  "Qwen/Qwen3.6-35B-A3B": "qwen-3.6-35b-a3b",
  "qwen3.6-35b-a3b": "qwen-3.6-35b-a3b",
  "mistralai/Mistral-Large-4-1T-A52B": "mistral-large-4-1t-a52b",
  "deepseek-ai/DeepSeek-V3.2": "deepseek-v3.2",
  "meta-models/Muse-Spark-Open-816B-A42B": "muse-spark-open-816b-a42b",
  "thinkingmachines/Inkling": "inkling",
  "reflection/Beam-1.0-501B-A23B": "beam-1.0-501b-a23b",
  "LiquidAI/LFM2.5-24B-A2B": "lfm2.5-24b-a2b",
  "Qwen/Qwen3-14B": "qwen-3-14b",
  "qwen3-14b": "qwen-3-14b",
  "thinkingmachines/Inkling-Small": "inkling-small",
  "deepseek-ai/DeepSeek-V4-Flash-0731": "deepseek-v4-flash-0731",
  "community/scriptsnsenses-sys/deepseek-v4-flash-0731": "deepseek-v4-flash-0731",
  "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "nemotron-3.5-lightning-30b-a3b",
  "nvidia/nemotron-3.5-lightning-30b-a3b": "nemotron-3.5-lightning-30b-a3b",
  "RadixArk/DaisyRose-27B": "daisyrose-27b",
  "Qwen/Qwen3-Coder-480B-A35B-Instruct": "qwen-3-coder-480b-a35b",
  "qwen3-coder-480b-a35b-instruct": "qwen-3-coder-480b-a35b",
  "deepseek-ai/DeepSeek-V4-Flash-Vision-Exp": "deepseek-v4-flash-vision-exp",
  "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": "nemotron-3.5-super-vl-120b-a12b",
  "nvidia/nemotron-3.5-super-vl-120b-a12b": "nemotron-3.5-super-vl-120b-a12b",
  "Qwen/Qwen3.5-35B-A3B": "qwen-3.5-35b-a3b",
  "qwen3.5-35b-a3b": "qwen-3.5-35b-a3b",
  "XiaomiMiMo/MiMo-V2.6-Flash-RL": "mimo-v2.6-flash-rl",
  "google/gemma-3-27b-it": "gemma-3-27b-it",
  "meta-llama/Llama-4-Scout-17B-16E-Instruct": "llama-4-scout-17b-16e",
  "ByteDance-Seed/UI-TARS-1.5-7B": "ui-tars-1.5-7b",
  "meta-llama/Llama-Guard-4-12B": "llama-guard-4-12b",
  "Qwen/Qwen3-30B-A3B": "qwen-3-30b-a3b",
  "qwen3-30b-a3b": "qwen-3-30b-a3b",
  "zai-org/GLM-4.7-Flash": "glm-4.7-flash",
  "@cf/zai-org/glm-4.7-flash": "glm-4.7-flash",
  "glm-4.7-flash:free": "glm-4.7-flash",
  "MiniMaxAI/MiniMax-M3": "minimax-m3",
  "logfare/minimax-m3": "minimax-m3",
  "moonshotai/Kimi-K2.7-Code": "kimi-k2.7-code",
  "@cf/moonshotai/kimi-k2.7-code": "kimi-k2.7-code",
  "ibm-granite/granite-4.2-8b": "granite-4.2-8b",
  "Qwen/Qwen3.8-2.4T-A95B": "qwen-3.8-2.4t-a95b",
  "qwen3.8-2.4t-a95b": "qwen-3.8-2.4t-a95b",
  "XiaomiMiMo/MiMo-V2.6-Pro-RL": "mimo-v2.6-pro-rl",
  "inclusionAI/LingSante-3.1-air-VL": "lingsante-3.1-air-vl",
  "Gryphe/MythoMax-L2-13b": "mythomax-l2-13b",
  "google/gemma-2-27b-it": "gemma-2-27b-it",
  "microsoft/phi-4": "phi-4",
  "deepseek-ai/DeepSeek-V3": "deepseek",
  "meta-llama/Llama-4-Maverick-17B-128E-Instruct": "llama-4-maverick-17b-128e",
  "tngtech/DeepSeek-TNG-R1T2-Chimera": "deepseek-tng-r1t2-chimera",
  "Qwen/Qwen3-30B-A3B-Instruct-2507": "qwen-3-30b-a3b-2507",
  "qwen3-30b-a3b-instruct-2507": "qwen-3-30b-a3b-2507",
  "deepseek-ai/DeepSeek-V3.1": "deepseek-v3.1",
  "Qwen/Qwen3-VL-235B-A22B-Instruct": "qwen-3-vl-235b-a22b",
  "qwen3-vl-235b-a22b": "qwen-3-vl-235b-a22b",
  "qwen3-vl-235b-a22b-instruct": "qwen-3-vl-235b-a22b",
  "Qwen/Qwen3-VL-30B-A3B-Instruct": "qwen-3-vl-30b-a3b",
  "qwen3-vl-30b-a3b": "qwen-3-vl-30b-a3b",
  "moonshotai/Kimi-K2.5": "kimi-k2.5",
  "MiniMaxAI/MiniMax-M2.5": "minimax-m2.5",
  "Qwen/Qwen3.5-397B-A17B": "qwen-3.5-397b-a17b",
  "qwen3.5-397b-a17b": "qwen-3.5-397b-a17b",
  "Qwen3.5-397B-A17B": "qwen-3.5-397b-a17b",
  "MiniMaxAI/MiniMax-M2.7": "minimax-m2.7",
  "XiaomiMiMo/MiMo-V2.6-Flash-MOPD": "mimo-v2.6-flash-mopd",
  "Sao10K/L3-8B-Lunaris-v1": "l3-8b-lunaris",
  "CohereLabs/c4ai-command-r-08-2024": "command-r24",
  "command-r-08-2024": "command-r24",
  "CohereLabs/c4ai-command-r-plus-08-2024": "command-r-plus24",
  "command-r-plus-08-2024": "command-r-plus24",
  "Qwen/Qwen2.5-72B-Instruct": "qwen-2.5-72b",
  "qwen2.5-72b-instruct": "qwen-2.5-72b",
  "CohereLabs/c4ai-command-r7b-12-2024": "command-r7b24",
  "command-r7b-12-2024": "command-r7b24",
  "CohereLabs/c4ai-command-a-03-2025": "command-a25",
  "deepseek-ai/DeepSeek-V3-0324": "deepseek-v3-0324",
  "deepseek-ai/DeepSeek-R1-0528": "deepseek-r1-0528",
  "Qwen/Qwen3-235B-A22B-Instruct-2507": "qwen-3-235b-a22b-2507",
  "qwen3-235b-a22b-instruct-2507": "qwen-3-235b-a22b-2507",
  "qwen3-235b-a22b-2507": "qwen-3-235b-a22b-2507",
  "NousResearch/Hermes-4-405B": "hermes-4-405b",
  "Qwen/Qwen3-Next-80B-A3B-Instruct": "qwen-3-next-80b-a3b",
  "qwen3-next-80b-a3b-instruct": "qwen-3-next-80b-a3b",
  "openai/gpt-oss-safeguard-20b": "gpt-oss-safeguard-20b",
  "zai-org/GLM-4.6": "glm-4.6",
  "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16": "nemotron-3-nano-30b-a3b",
  "nvidia-nemotron-3-nano-30b-a3b": "nemotron-3-nano-30b-a3b",
  "zai-org/GLM-4.7": "glm-4.7",
  "zai-org/GLM-5": "glm-5",
  "Qwen/Qwen3.5-27B": "qwen-3.5-27b",
  "qwen3.5-27b": "qwen-3.5-27b",
  "RekaAI/reka-edge-2603": "reka-edge-2603",
  "moonshotai/Kimi-K2.6": "kimi-k2.6",
  "@cf/moonshotai/kimi-k2.6": "kimi-k2.6",
  "Qwen/Qwen3.6-27B": "qwen-3.6-27b",
  "qwen3.6-27b": "qwen-3.6-27b",
  "Qwen3.6-27B": "qwen-3.6-27b",
  "CohereLabs/command-a-plus-05-2026-bf16": "command-a-plus26"
}
