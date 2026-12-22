from __future__ import annotations

from ..template import OpenaiTemplate


class Groq(OpenaiTemplate):
    """GroqCloud (OpenAI-compatible API, own API key).

    Free-plan rate limits verified 2026-12-17 against Groq's rate
    limits documentation (console.groq.com/docs/rate-limits).  They
    apply per organization, not per key, and Groq calls the table a
    high-level summary: the exact limits for an organization are on
    its console Limits page, and live responses carry them in the
    x-ratelimit-* headers.  The request caps were cut effective
    2026-12-14 (chat models were 30 RPM / 1,000 RPD before); older
    third-party tables still showing those numbers are stale.
    """

    url = "https://console.groq.com/playground"
    login_url = "https://console.groq.com/keys"
    base_url = "https://api.groq.com/openai/v1"
    backup_url = "https://g4f.space/api/groq"
    working = True
    active_by_default = True

    # Free-plan limits per model: requests/minute, requests/day,
    # tokens/minute, tokens/day (audio: seconds/hour, seconds/day).
    free_tier_limits = {
        "openai/gpt-oss-120b": {"rpm": 10, "rpd": 100, "tpm": 8_000, "tpd": 200_000},
        "openai/gpt-oss-20b": {"rpm": 10, "rpd": 100, "tpm": 8_000, "tpd": 200_000},
        "openai/gpt-oss-safeguard-20b": {"rpm": 3, "rpd": 100, "tpm": 2_000, "tpd": 200_000},
        "qwen/qwen3.8-27b": {"rpm": 10, "rpd": 100, "tpm": 8_000, "tpd": 200_000},
        "meta-llama/llama-prompt-guard-2-22m": {"rpm": 10, "rpd": 100, "tpm": 15_000, "tpd": 500_000},
        "meta-llama/llama-prompt-guard-2-86m": {"rpm": 10, "rpd": 100, "tpm": 15_000, "tpd": 500_000},
        "canopylabs/orpheus-v1-english": {"rpm": 10, "rpd": 100, "tpm": 1_200, "tpd": 3_600},
        "canopylabs/orpheus-arabic-saudi": {"rpm": 10, "rpd": 100, "tpm": 1_200, "tpd": 3_600},
        "whisper-large-v3": {"rpm": 10, "rpd": 100, "ash": 1_800, "asd": 7_200},
        "whisper-large-v3-turbo": {"rpm": 10, "rpd": 100, "ash": 1_800, "asd": 7_200},
    }

    model_aliases = {
        "mixtral-8x7b": "mixtral-8x7b-32768",
        "llama2-70b": "llama2-70b-4096",
        "moonshotai/Kimi-K2-Instruct": "moonshotai/kimi-k2-Instruct",
        # Groq deprecated llama-3.1-8b-instant / llama-3.3-70b-versatile
        # for free and developer tiers (shutdown 2026-08-16) and named
        # these replacements; neither is in the free-plan table above.
        "llama-3.1-8b-instant": "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    }
