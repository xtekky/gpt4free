from __future__ import annotations

import sys
import json
import time
import asyncio
import aiohttp
from pathlib import Path
from typing import Any, Optional

from ...typing import Messages, AsyncResult, MediaListType
from ...errors import MissingAuthError
from ...requests import StreamSession, raise_for_status
from ...providers.response import ProviderInfo
from ...tools.media import render_messages
from ..template import OpenaiTemplate
from ..template.responses_api import build_responses_request, read_responses_stream
from ...providers.asyncio import run_async
from .copilotTokenProvider import (
    CopilotTokenProvider,
    EDITOR_VERSION,
    EDITOR_PLUGIN_VERSION,
    USER_AGENT,
    API_VERSION,
)
from .sharedTokenManager import TokenManagerError, SharedTokenManager
from .githubOAuth2 import GithubOAuth2Client, GITHUB_COPILOT_SCOPE
from .oauthFlow import launch_browser_for_oauth


class GithubCopilot(OpenaiTemplate):
    """
    GitHub Copilot provider with OAuth authentication.

    This provider uses GitHub OAuth device flow for authentication,
    allowing users to authenticate via browser without sharing credentials.

    Usage:
        1. Run `g4f auth github-copilot` to authenticate
        2. Use the provider normally after authentication

    Example:
        >>> from g4f.client import Client
        >>> from g4f.Provider.github import GithubCopilot
        >>> client = Client(provider=GithubCopilot)
        >>> response = client.chat.completions.create(
        ...     model="gpt-4o",
        ...     messages=[{"role": "user", "content": "Hello!"}]
        ... )
    """

    label = "GitHub Copilot (OAuth) 🔐"
    url = "https://github.com/copilot"
    login_url = "https://github.com/login"
    working = True
    needs_auth = True
    active_by_default = True

    default_model = "gpt-6-luna"
    base_url = "https://api.githubcopilot.com"

    fallback_models = [
        # GPT-6 Series (verified in the Copilot catalog, Dec 2026;
        # gpt-5/gpt-5-mini retired from Copilot 2026-10-19 and shut
        # down in the OpenAI API 2026-12-11, and no other GPT-5.x
        # chat model remains in the catalog)
        "gpt-6.3-astra",
        "gpt-6.2-sol",
        "gpt-6.2-astra",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "gpt-6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-luna",
        "gpt-5.4-nano",
        "gpt-5.3-codex",
        # GPT-4 Series
        "gpt-4.1",
        "gpt-4.1-2025-04-14",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4o-2024-11-20",
        "gpt-4o-2024-08-06",
        "gpt-4o-2024-05-13",
        "gpt-4o-mini-2024-07-18",
        "gpt-4",
        "gpt-4-0613",
        "gpt-4-0125-preview",
        "gpt-4-o-preview",
        # Claude 4 Series
        "claude-opus-4.6",
        "claude-opus-4.6-fast",
        "claude-opus-4.5",
        "claude-sonnet-4.5",
        "claude-sonnet-4",
        "claude-haiku-4.5",
        # Gemini Series
        "gemini-3-pro-preview",
        "gemini-3-flash-preview",
        "gemini-2.5-pro",
        # Grok
        "grok-code-fast-1",
        # Legacy GPT-3.5
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0613",
        # Embeddings
        "text-embedding-3-small",
        "text-embedding-ada-002",
    ]

    # Dead Copilot names resolve to their verified replacements
    # instead of being sent upstream.
    model_aliases = {
        "gpt-5": "gpt-6.2-sol",
        "gpt-5-mini": "gpt-6-luna",
        "gpt-5.1": "gpt-6.2-sol",
        "gpt-5.2": "gpt-6.2-sol",
        "gpt-5-codex": "gpt-5.3-codex",
        "gpt-5.1-codex": "gpt-5.3-codex",
        "gpt-5.1-codex-mini": "gpt-5.3-codex",
        "gpt-5.1-codex-max": "gpt-5.3-codex",
        "gpt-5.2-codex": "gpt-5.3-codex",
        "o3": "gpt-6.2-sol",
    }

    _token_provider: Optional[CopilotTokenProvider] = None

    @classmethod
    def _get_token_provider(cls) -> CopilotTokenProvider:
        if cls._token_provider is None:
            cls._token_provider = CopilotTokenProvider()
        return cls._token_provider

    @classmethod
    async def create_async_generator(
        cls,
        model: str,
        messages: Messages,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        """
        Create an async generator for chat completions.

        If api_key is provided, it will be used directly.
        Otherwise, OAuth credentials will be used.
        """
        # If no API key provided, use OAuth token
        if not api_key:
            try:
                token_provider = cls._get_token_provider()
                creds = await token_provider.get_valid_token()
                api_key = creds.get("token")
                if not api_key:
                    raise MissingAuthError(
                        "GitHub Copilot OAuth not configured. "
                        "Please run 'g4f auth github-copilot' to authenticate."
                    )
                if not base_url:
                    base_url = creds.get("endpoint", cls.base_url)
            except TokenManagerError as e:
                if "login" in str(e).lower() or "credentials" in str(e).lower():
                    raise MissingAuthError(
                        "GitHub Copilot OAuth not configured. "
                        "Please run 'g4f auth github-copilot' to authenticate."
                    ) from e
                raise

        base_url = (base_url or cls.base_url).rstrip("/")
        if not cls.models:
            await asyncio.to_thread(cls.get_models, api_key, base_url)
        model = cls.get_model(model, api_key=api_key, base_url=base_url)
        endpoint = cls.model_endpoint(model)

        if endpoint == "/responses":
            async for chunk in cls._create_responses(
                model, messages, api_key, base_url, **kwargs
            ):
                yield chunk
            return

        if endpoint == "/v1/images/generations":
            # The template posts to {base_url}/images/generations.
            base_url = f"{base_url}/v1"

        # Use parent class for actual API calls
        async for chunk in super().create_async_generator(
            model,
            messages,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        ):
            yield chunk

    @classmethod
    def model_endpoint(cls, model: str) -> str:
        """The API path to call for a model, from /models' supported_endpoints.

        Models without the list (older ones) use /chat/completions; newer
        models (GPT-5.x and later, Grok, MAI) are served on /responses only.
        """
        models: Any = cls.models
        info = models.get(model) if isinstance(models, dict) else None
        endpoints: list[str] = (info or {}).get("supported_endpoints") or []
        if not endpoints or "/chat/completions" in endpoints:
            return "/chat/completions"
        for endpoint in ("/responses", "/v1/images/generations"):
            if endpoint in endpoints:
                return endpoint
        return endpoints[0]

    @classmethod
    async def _create_responses(
        cls,
        model: str,
        messages: Messages,
        api_key: str,
        base_url: str,
        media: Optional[MediaListType] = None,
        proxy: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs: Any,
    ) -> AsyncResult:
        data = build_responses_request(
            model, list(render_messages(messages, media)), **kwargs
        )
        async with StreamSession(
            proxy=proxy,
            headers=cls.get_headers(True, api_key),
            timeout=timeout,
        ) as session:
            async with session.post(f"{base_url}/responses", json=data) as response:
                await raise_for_status(response)
                yield ProviderInfo(**cls.get_dict(), model=model)
                async for chunk in read_responses_stream(response.sse()):
                    yield chunk

    @classmethod
    def get_models(
        cls,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        # If no API key provided, use OAuth token
        if not api_key:
            try:
                token_provider = cls._get_token_provider()
                creds = run_async(token_provider.get_valid_token())
                api_key = creds.get("token")
                if not base_url:
                    base_url = creds.get("endpoint", cls.base_url)
            except TokenManagerError as e:
                if "login" in str(e).lower() or "credentials" in str(e).lower():
                    raise MissingAuthError(
                        "GitHub Copilot OAuth not configured. "
                        "Please run 'g4f auth github-copilot' to authenticate."
                    ) from e
                raise
        response = super().get_models(api_key=api_key, base_url=base_url, timeout=timeout)
        if isinstance(response, dict):
            image_models = []
            for key, info in list(response.items()):
                kind = (info.get("capabilities") or {}).get("type")
                endpoints = info.get("supported_endpoints") or []
                if (
                    key.startswith("accounts/")
                    or key.startswith("text-embedding-")
                    or key in ("minimax-m2.5", "goldeneye-free-auto")
                    # Embeddings and the decision models (/v1/decisions,
                    # /v1/systemone) are no chat models.
                    or kind not in (None, "chat", "image")
                    or (endpoints and not {"/chat/completions", "/responses",
                                           "/v1/images/generations"} & set(endpoints))
                    # /models also lists models the account may not call: a
                    # disabled policy, or an Experimental alias. Both answer
                    # the request with 400 "model_not_supported", so they must
                    # not be advertised. `model_picker_enabled` is no filter:
                    # gpt-5.4-nano and copilot-search-a/b are hidden there yet
                    # do respond.
                    or (info.get("policy") or {}).get("state") == "disabled"
                    or info.get("vendor") == "Experimental"
                ):
                    del response[key]
                elif kind == "image" or "/v1/images/generations" in endpoints:
                    image_models.append(key)
            cls.image_models = image_models
            # The template returns a copy so pruning cannot corrupt its
            # cache; publish the pruned catalogue as cls.models as well.
            cls.models = dict(response)  # type: ignore[assignment]  # catalogue dict
        return response

    @classmethod
    def get_headers(
        cls,
        stream: bool,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        headers_result = super().get_headers(stream, api_key or "", headers or {})
        # Add required Copilot headers
        copilot_headers: dict[str, str] = {
            "Editor-Version": EDITOR_VERSION,
            "Editor-Plugin-Version": EDITOR_PLUGIN_VERSION,
            "Openai-Organization": "github-copilot",
            "Copilot-Integration-Id": "vscode-chat",
            "X-GitHub-Api-Version": "2024-12-15",
        }
        if headers_result:
            copilot_headers.update(headers_result)
        return copilot_headers

    @classmethod
    async def login(cls, credentials_path: Optional[Path] = None) -> SharedTokenManager:
        """
        Perform interactive OAuth login and save credentials.

        Args:
            credentials_path: Path to save credentials (default: g4f cache)

        Returns:
            SharedTokenManager with active credentials

        Example:
            >>> import asyncio
            >>> from g4f.Provider.github import GithubCopilot
            >>> asyncio.run(GithubCopilot.login())
        """
        print("\n" + "=" * 60)
        print("GitHub Copilot OAuth Login")
        print("=" * 60)

        await launch_browser_for_oauth()

        shared_manager = SharedTokenManager.getInstance()
        print("=" * 60 + "\n")

        return shared_manager

    @classmethod
    async def oauth_start(cls) -> dict[str, Any]:
        """Initiate Copilot device code flow and return code/url to client."""
        client = GithubOAuth2Client()
        device_auth = await client.requestDeviceAuthorization(
            {"scope": GITHUB_COPILOT_SCOPE}
        )

        verification_uri = device_auth.get(
            "verification_uri", "https://github.com/login/device"
        )
        user_code = device_auth.get("user_code")
        device_code = device_auth.get("device_code")

        return {
            "status": "pending",
            "verification_uri": verification_uri,
            "user_code": user_code,
            "device_code": device_code,
            "expires_in": device_auth.get("expires_in"),
            "interval": device_auth.get("interval", 5),
        }

    @classmethod
    async def oauth_poll(cls, device_code: str) -> dict[str, Any]:
        """Poll GitHub token endpoint; save credentials once access_token is available."""
        if not device_code:
            raise ValueError("device_code is required for polling")

        client = GithubOAuth2Client()
        token_response = await client.pollDeviceToken({"device_code": device_code})

        if token_response.get("status") == "pending":
            return {"status": "pending", "message": "Authorization pending"}

        if token_response.get("access_token"):
            credentials = {
                "access_token": token_response["access_token"],
                "token_type": token_response.get("token_type", "bearer"),
                "scope": token_response.get("scope", ""),
                "expiry_date": int(time.time() * 1000) + (365 * 24 * 60 * 60 * 1000),
            }
            await client.sharedManager.saveCredentialsToFile(credentials)
            return {"status": "success", "message": "GitHub Copilot OAuth successful"}

        return {
            "status": "error",
            "message": "Unexpected token response",
            "detail": token_response,
        }

    @classmethod
    def has_credentials(cls) -> bool:
        """Check if valid credentials exist."""
        shared_manager = SharedTokenManager.getInstance()
        try:
            path = shared_manager.getCredentialFilePath()
            return path.exists()
        except Exception:
            return False

    @classmethod
    def get_credentials_path(cls) -> Optional[Path]:
        """Get path to credentials file if it exists."""
        shared_manager = SharedTokenManager.getInstance()
        try:
            path = shared_manager.getCredentialFilePath()
            if path.exists():
                return path
        except Exception:
            pass
        return None

    @classmethod
    async def get_quota(cls, api_key: Optional[str] = None, **kwargs: Any) -> dict[str, Any]:
        """
        Fetch and summarize current GitHub Copilot usage/quota information.
        Returns a dictionary with usage details or raises an exception on failure.
        """
        client = GithubOAuth2Client()
        github_creds = await client.sharedManager.getValidCredentials(client)
        if not github_creds or not github_creds.get("access_token"):
            raise MissingAuthError(
                "GitHub Copilot OAuth not configured. "
                "Please run 'g4f auth github-copilot' to authenticate."
            )

        github_token = github_creds["access_token"]
        url = f"https://api.github.com/copilot_internal/user"
        headers = {
            "accept": "application/json",
            "authorization": f"token {github_token}",
            "editor-version": EDITOR_VERSION,
            "editor-plugin-version": EDITOR_PLUGIN_VERSION,
            "user-agent": USER_AGENT,
            "x-github-api-version": API_VERSION,
            "x-vscode-user-agent-library-version": "electron-fetch",
        }
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(
                        f"Failed to fetch Copilot usage: {resp.status} {text}"
                    )
                usage: dict[str, Any] = await resp.json()
        return usage


async def main(args: Optional[list[str]] = None) -> None:
    """CLI entry point for GitHub Copilot OAuth authentication."""
    import argparse

    parser = argparse.ArgumentParser(
        description="GitHub Copilot OAuth Authentication for gpt4free",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s login                    # Interactive device code login
  %(prog)s status                   # Check authentication status
  %(prog)s logout                   # Remove saved credentials
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Login command
    subparsers.add_parser("login", help="Authenticate with GitHub Copilot")

    # Status command
    subparsers.add_parser("status", help="Check authentication status")

    # Logout command
    subparsers.add_parser("logout", help="Remove saved credentials")

    parsed = parser.parse_args(args)

    if parsed.command == "login":
        try:
            await GithubCopilot.login()
        except KeyboardInterrupt:
            print("\n\nLogin cancelled.")
            sys.exit(1)
        except Exception as e:
            print(f"\n❌ Login failed: {e}")
            sys.exit(1)

    elif parsed.command == "status":
        print("\nGitHub Copilot OAuth Status")
        print("=" * 40)

        if GithubCopilot.has_credentials():
            creds_path = GithubCopilot.get_credentials_path()
            print(f"✓ Credentials found at: {creds_path}")

            try:
                assert creds_path is not None
                with creds_path.open() as f:
                    creds = json.load(f)

                expiry = creds.get("expiry_date")
                if expiry:
                    expiry_time = time.strftime(
                        "%Y-%m-%d %H:%M:%S", time.localtime(expiry / 1000)
                    )
                    if expiry / 1000 > time.time():
                        print(f"  Token expires: {expiry_time}")
                    else:
                        print(f"  Token expired: {expiry_time}")

                if creds.get("scope"):
                    print(f"  Scope: {creds['scope']}")
            except Exception as e:
                print(f"  (Could not read credential details: {e})")
        else:
            print("✗ No credentials found")
            print(f"\nRun 'g4f auth github-copilot' to authenticate.")

        print()

    elif parsed.command == "logout":
        print("\nGitHub Copilot OAuth Logout")
        print("=" * 40)

        removed = False

        shared_manager = SharedTokenManager.getInstance()
        path = shared_manager.getCredentialFilePath()

        if path.exists():
            path.unlink()
            print(f"✓ Removed: {path}")
            removed = True

        # Also try the default location
        default_path = Path.home() / ".github-copilot" / "oauth_creds.json"
        if default_path.exists() and default_path != path:
            default_path.unlink()
            print(f"✓ Removed: {default_path}")
            removed = True

        if removed:
            print("\n✓ Credentials removed successfully.")
        else:
            print("No credentials found to remove.")

        print()

    else:
        parser.print_help()


def cli_main(args: Optional[list[str]] = None) -> None:
    """Synchronous CLI entry point for setup.py console_scripts."""
    asyncio.run(main(args))


if __name__ == "__main__":
    cli_main()
