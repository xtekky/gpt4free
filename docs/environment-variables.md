# Environment variables

Every environment variable read by the Python package, the bundled projects
and tools, the Rust launcher/CLI (`g4f-go`) and the shell scripts in `bin/`.
Defaults below are the values used when the variable is unset; `—` means
"unset / no default" (the feature stays off or falls back to another source).
Boolean parsing is not uniform: most flags accept `1`/`true`/`yes` (some also
`on`), and a few are opt-out flags where `0`/`false`/`no`/`off` disables a
default-on feature. The tables note which is which.

## How variables are loaded

- Real environment variables always work.
- A `.env` file in the cookies directory is loaded with `python-dotenv`
  (`override=False`, so the real environment wins) when cookie files are read
  (`g4f/cookies.py: read_cookie_files`). Copy `example.env` there as `.env`.
  That same step calls `AppConfig.load_from_env()` (`g4f/config.py`) and
  `BrowserConfig.load_from_env()` (`g4f/cookies.py`), which snapshot the
  `G4F_API_KEY`/`G4F_TIMEOUT`/`G4F_PROXY`/… and `G4F_BROWSER_*` values into
  config classes; changing those variables after startup has no effect.
  Most other variables are read at call time, but a few are read once at
  import time (the `G4F_AGENT_*` limits, `G4F_PROVIDER_MODELS_*`,
  `G4F_LATELY_USED_FILE`, the local-gateway base URLs, the Discord bot's
  whole configuration).
- The Discord bot (`projects/discord-bot/bot.py`) and the ws-bridge
  (`projects/ws-bridge/`) load their own `.env` from the working directory.
- Dynamic names exist and are documented where they occur:
  `<PROVIDER>_API_KEY` for provider keys, `G4F_CLAUDE_<TIER>_MODEL` /
  `G4F_CLAUDE_<TIER>_PROVIDER` for Claude tiers, and
  `<APP>_BASE_URL` / `<APP>_HOST` / `<APP>_PORT` for sandbox apps.

## API / server

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_API_KEY` | Key clients must present to the API (`Authorization: Bearer …`); empty disables auth. Also the default key for `g4f harness` and the Discord bot's log feed | — | `g4f/config.py`, `g4f/harness.py`, `projects/discord-bot/bot.py` |
| `G4F_SPACE_API_KEY` | Key used for the g4f.space backup endpoint of OpenAI-template providers | — | `g4f/config.py` |
| `G4F_DISABLE_CUSTOM_API_KEY` | `1`/`true`/`yes`: ignore client-supplied provider keys, use only server-configured ones | off | `g4f/config.py` |
| `G4F_MODEL` | Default model when a request names none (Discord bot: chat model) | — (bot: `auto`) | `g4f/config.py`, `projects/discord-bot/bot.py`, `etc/tool/copilot.py` |
| `G4F_PROVIDER` | Default provider when a request names none | — | `g4f/config.py`, `etc/tool/copilot.py` |
| `G4F_MEDIA_PROVIDER` | Default provider for image/media generation (Discord bot) | `AnyProvider` | `projects/discord-bot/bot.py` |
| `G4F_TIMEOUT` | Request timeout, seconds | `600` | `g4f/config.py` |
| `G4F_STREAM_TIMEOUT` | Idle timeout between streamed chunks, seconds | `600` | `g4f/config.py` |
| `G4F_PROXY` | Proxy URL for provider requests (also used by the PA downloader and the Discord bot) | — | `g4f/config.py`, `g4f/__init__.py`, `g4f/gui/server/api.py`, `g4f/mcp/pa_downloader.py` |
| `G4F_CA_BUNDLE` | Custom CA bundle path for outbound HTTPS; checked before `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE`, which are honoured too | — | `g4f/config.py`, `g4f/requests/aiohttp.py` |
| `G4F_CONFIG_DIR` | Config directory (cookies, cache, secrets) | `~/.g4f` if it exists, else platform config dir (`%APPDATA%/g4f`, `~/Library/Application Support/g4f`, `~/.config/g4f`) | `g4f/config.py` |
| `G4F_CACHE_DIR` | Central cache directory (model lists, scrape caches, usage logs) | `<config dir>/cache` | `g4f/config.py` |
| `G4F_IGNORED_PROVIDERS` | Comma-separated providers `AnyProvider` must skip | — | `g4f/api/__init__.py` |
| `G4F_CORS_ORIGINS` | Comma-separated CORS origins, replacing the built-in list (`https://g4f.dev`, `https://g4f.space`, sandbox `*.g4f.local`) | built-in list | `g4f/api/__init__.py` |
| `G4F_BACKEND_URL` | Fallback backend that missing media files are fetched from (`<url>/media/<file>`) | — | `g4f/api/__init__.py` |
| `G4F_PROXY_ALLOWED_HOSTS` | Extra hosts (comma-separated) the API's media proxy may fetch from, on top of the built-in allowlist | — | `g4f/api/__init__.py` |
| `G4F_ENABLE_AUDIT_LOG` | `1`/`true`/`yes`: log incoming request/response bodies in `/api/logs` (secret fields redacted, `/v1/secret/*` bodies never logged). Outgoing textual request bodies are logged by default, up to 1 MB; JSON and form secret fields are redacted, but unstructured text may contain sensitive data. Limit access to `/logs`. | off | `g4f/api/__init__.py` |
| `G4F_HAR_LOG_DIR` | Directory for HAR request logs (debug mode) | `<cache>/request_logs` | `g4f/api/__init__.py` |
| `G4F_HAR_LOG_MIN_STATUS` | Minimum response status saved as HAR; overrides the debug default | `400`, or `0` (all) in debug mode | `g4f/api/__init__.py` |
| `G4F_STORE_REQUESTS` | `1`/`true`/`yes`/`on`: store every finished request+response as JSONL under `<cookies>/.requests/` (credentials are never written) | off | `g4f/tools/request_store.py` |
| `G4F_LITELLM` | Mount the LiteLLM proxy (`g4f[litellm]`) on the API port, at `/litellm` and `/v1`; `0`/`false`/`no`/`off` keeps it off even when a config file exists | on if a config file is set or found, else off | `g4f/api/litellm_proxy.py` |
| `G4F_LITELLM_CONFIG` | Path of the LiteLLM proxy YAML config; checked before `LITELLM_CONFIG` | `<config dir>/litellm.yaml` if it exists | `g4f/api/litellm_proxy.py` |
| `G4F_MODEL_ALIASES` | JSON object mapping incoming model names to `model`, `Provider:model` or `{"provider": …, "model": …}` | — | `g4f/api/model_routing.py` |
| `G4F_CLAUDE_FABLE_MODEL`, `G4F_CLAUDE_OPUS_MODEL`, `G4F_CLAUDE_SONNET_MODEL`, `G4F_CLAUDE_HAIKU_MODEL` | Model a Claude-Code tier name (fable/opus/sonnet/haiku) is routed to | — (config.yaml `claude_code:`) | `g4f/api/model_routing.py` |
| `G4F_CLAUDE_FABLE_PROVIDER`, `G4F_CLAUDE_OPUS_PROVIDER`, `G4F_CLAUDE_SONNET_PROVIDER`, `G4F_CLAUDE_HAIKU_PROVIDER` | Provider for the matching tier model above | — | `g4f/api/model_routing.py` |
| `G4F_PROVIDER_MODELS_TTL` | Seconds a discovered provider model list stays cached (read at import) | `300` | `g4f/providers/provider_router.py` |
| `G4F_PROVIDER_MODELS_CACHE_FILE` | File the provider model-list cache is persisted to | `~/.g4f/cache/provider_models_cache.json` | `g4f/providers/provider_router.py` |
| `G4F_LATELY_USED_FILE` | File recording lately used provider/model pairs | `~/.g4f/cache/lately_used.json` | `g4f/providers/provider_router.py` |
| `G4F_MODELS_CACHE_TTL` | Seconds an OpenAI-template provider's model catalogue stays cached (read at import; invalid values fall back to the default, empty catalogues expire after 300s) | `3600` | `g4f/Provider/template/OpenaiTemplate.py` |
| `G4F_MODELS_CACHE_FILE` | File that catalogue cache is persisted to; empty string keeps it in memory only | `<cache dir>/models_cache.json` | `g4f/Provider/template/OpenaiTemplate.py` |
| `G4F_DISABLE_CIRCUIT_BREAKER` | `1`/`true`: never skip a provider for repeated failures | off | `g4f/providers/retry_provider.py` |
| `G4F_DISABLE_TRACING` | `1`/`true`: disable the in-process trace buffer (provider and sandbox spans are not recorded; `/health/traces` stays empty) | off | `g4f/observability.py` |
| `G4F_TRACE_BUFFER` | Maximum number of trace spans kept in the in-process ring buffer exposed via `/health/traces`, clamped to `10`-`10000`; invalid values fall back to the default | `500` | `g4f/observability.py` |
| `G4F_DISABLE_HEALTH_SCORING` | `1`/`true`: disable provider health scoring (providers keep the neutral score and are not reordered by health) | off | `g4f/providers/provider_health.py` |
| `G4F_HEALTH_ALPHA` | EWMA smoothing factor for provider health scores, clamped to `0.01`-`1.0`; invalid values fall back to the default | `0.3` | `g4f/providers/provider_health.py` |
| `G4F_HEALTH_HALF_LIFE` | Seconds after which a bad provider health score is halfway back to neutral, so the provider is tried again; `0` turns this off | `1800` | `g4f/providers/provider_health.py` |
| `G4F_RETRY_FAILED_REQUESTS` | `1`/`true`/`yes`: turn **off** the fail-fast memory of recently failed identical requests (Retry-After handling) | memory on | `g4f/providers/retry_after.py` |
| `G4F_TOOL_EMULATION` | `1`/`true`/`yes`: emulate tool calls in text for providers without native tools | off | `g4f/tools/run_tools.py` |
| `G4F_HEADROOM` | `0`/`false`/`no`/`off` disables the optional Headroom prompt compression (when the package is installed) | on if installed | `g4f/tools/headroom.py` |
| `G4F_TOKEN_OPTIMIZER` | `0`/`false`/`no`/`off` disables the optional token-optimizer prompt compression (when installed) | on if installed | `g4f/tools/token_optimizer.py` |
| `G4F_LANGFUSE_TRACING` | `0`/`false`/`no`/`off` stops Langfuse tracing even when credentials are set | on if credentials set | `g4f/tracing.py` |
| `G4F_LANGFUSE_TAGS` | Extra comma-separated tags added to every Langfuse trace | — | `g4f/tracing.py` |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Langfuse credentials; both required (plus the `langfuse` package) for tracing | — | `g4f/tracing.py` |
| `G4F_RSA_KEY_SIZE` | RSA key size for the GUI server's proof-of-work keys | `1024` | `g4f/gui/server/crypto.py` |
| `G4F_NO_VERSION_CHECK` | Any value except ``, `0`, `false`, `no`: skip the latest-version network lookup | check on | `g4f/version.py` |
| `G4F_VERSION` | Version string reported instead of package metadata (Docker/Android builds set it) | package metadata | `g4f/version.py`, `etc/native/build.py` |
| `G4F_API_HOST`, `G4F_API_PORT` | **Written by the server** at startup with the actual bind address so in-process components (CDP extension relay) can find it; a preset value is overwritten by `run_api` | `127.0.0.1` / `1337` when read | `g4f/api/__init__.py`, `g4f/requests/cdp.py` |
| `G4F_API_SSL` | **Written by the server** (`1` when served with `--ssl-certfile`, removed otherwise); read to build `https://` origins | — | `g4f/api/__init__.py` |

## Browser / CDP / login

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_BROWSER_PORT` | CDP port of an already-running Chrome to attach to; also disables Lightpanda auto-start | — (start own browser) | `g4f/cookies.py`, `g4f/requests/cdp.py` |
| `G4F_BROWSER_HOST` | Host of that CDP endpoint | `127.0.0.1` | `g4f/cookies.py` |
| `G4F_BROWSER_HEADLESS` | `1`/`true`/`yes`: run the browser headless | `True` | `g4f/cookies.py` |
| `G4F_BROWSER_WINDOW` | Where a visible (non-headless) browser window opens: `normal`, or `offscreen` to place it outside the screen. Providers that need a real window (OpenaiChat, ChatGPT, Copilot...) keep working without Chrome popping up; switch back to `normal` when you have to log in | `normal` | `g4f/cookies.py`, `g4f/requests/cdp.py` |
| `G4F_BROWSER_MODE` | `cdp` (default transport), `extension` (CDP through the browser-extension relay) or `webview` (Android app WebView) | — (`cdp`) | `g4f/cookies.py`, `g4f/requests/cdp.py`, `g4f/Provider/needs_auth/Gemini.py` |
| `G4F_BROWSER_EXECUTABLE_PATH` | Browser executable to launch | auto-detected | `g4f/cookies.py` |
| `G4F_BROWSER_CONNECTION_TIMEOUT` | Seconds to wait when probing the CDP endpoint | `0.25` | `g4f/cookies.py` |
| `G4F_BROWSER_DISABLE_WEB_SECURITY` | `1`/`true`/`yes`: launch Chrome with web security disabled | `False` | `g4f/cookies.py` |
| `G4F_BROWSER_IMPERSONATE` | Browser profile to impersonate | `chrome` | `g4f/cookies.py` |
| `G4F_BROWSER_IDLE_TIMEOUT` | Seconds to keep the shared browser open with zero tabs (`0` closes immediately; a configured `G4F_BROWSER_PORT` browser is external and never closed) | `60` | `g4f/requests/cdp.py` |
| `G4F_BROWSER_LIGHTPANDA_PATH` | Path to a Lightpanda binary | `<config dir>/browser/lightpanda`, else `lightpanda` on `PATH` | `g4f/requests/cdp.py` |
| `G4F_LOGIN_URL` | Login URL handed to the client in `RequestLogin` chunks instead of the provider's own | `""` (provider default) | several providers, e.g. `g4f/Provider/free/CopilotLeagcy.py`, `g4f/Provider/needs_auth/Gemini.py` |
| `G4F_LOGIN_TIMEOUT` | Seconds to wait for a browser login (OpenAI account; `0` gives up immediately, invalid/negative/`nan`/`inf` fall back to the default) | `300` | `g4f/Provider/needs_auth/OpenaiChat.py` |
| `G4F_GEMINI_LOGIN` | `1`/`true`/`yes`: ask for a Google login even on a first Gemini turn | off | `g4f/Provider/needs_auth/Gemini.py` |
| `G4F_GEMINI_CDP_LOGIN` | `1`/`true`/`yes`: force "a visible CDP browser is available for Gemini login" | auto-detected | `g4f/Provider/needs_auth/Gemini.py` |
| `G4F_CONTAINER` | `1`: running inside the Android app's container (set by the app) | — | `g4f/requests/cdp.py`, `g4f/cli/agent.py` |
| `G4F_WEBVIEW_DEVTOOLS_SOCKET` | Android WebView DevTools socket name handed over by the app (set by the app) | auto-detected | `g4f/requests/cdp.py` |
| `G4F_WEBVIEW_PID` | Android app pid, used to derive the WebView socket name (older launchers) | own pid | `g4f/requests/cdp.py` |
| `DBUS_SESSION_BUS_ADDRESS` | Presence check only: `/dev/null` (or unset) disables the Linux password-manager cookie backend | `/dev/null` | `g4f/cookies.py` |

## Agent / MCP / harness

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_DIR` | Workspace directory of the MCP tools and the PA provider loader | `~/.g4f/workspace` | `g4f/mcp/pa_provider.py` |
| `G4F_SANDBOX` | `1`/`0` (also `true`/`yes`/`on`, `false`/`no`/`off`): force the sandbox/container detection result | auto-detected | `g4f/mcp/sandbox.py` |
| `G4F_MCP_SAFE_MODE` | Force MCP safe mode on/off with the same boolean values; `1` also disables `shell_execute` | on (everywhere; container detection never disables it) | `g4f/mcp/sandbox.py` |
| `G4F_MCP_SHELL` | Explicit opt-in to the MCP `shell_execute` tool (`1` registers it; container detection alone never does). Over HTTP, privileged exec/write tools also require a valid `G4F_API_KEY` or a loopback connection — set `G4F_API_KEY` before exposing the server on a network | off | `g4f/mcp/sandbox.py`, `g4f/mcp/server.py` |
| `G4F_SANDBOX_BACKEND` | Shell sandbox backend: `boxlite` runs `shell_execute` in a BoxLite micro-VM (optional `g4f[boxlite]` extra, KVM/Hypervisor.framework, workspace mounted at `/workspace`); any other value — including the Rust launcher's container-engine names — or any BoxLite failure falls back to the local hardened subprocess executor (`backend_fallback` in the result) | local executor | `g4f/mcp/sandbox.py`, Rust launcher |
| `G4F_BOXLITE_IMAGE` | OCI image for the BoxLite sandbox box | `python:slim` | `g4f/mcp/sandbox.py` |
| `BOXLITE_TELEMETRY` | BoxLite usage reporting; g4f defaults it to `off` before importing `boxlite` unless already set | `off` (set by g4f) | `g4f/mcp/sandbox.py` |
| `G4F_MCP_BROWSER_IDLE_TIMEOUT` | Seconds the MCP browser tools keep their shared CDP tab open (`0` disables auto-close; invalid/negative/`nan`/`inf` fall back to the default) | `300` | `g4f/mcp/tools.py` |
| `G4F_MOBILE_MCP` | `1`/`true`/`yes`/`on`: bridge the Android app's native MobileActions MCP server (set by the app) | off | `g4f/mcp/mobile.py`, `g4f/gui/server/mobile_bootstrap.py` |
| `G4F_MOBILE_MCP_URL` | Endpoint of that native MCP server | `http://127.0.0.1:1338/mcp` | `g4f/mcp/mobile.py`, `g4f/gui/server/mobile_bootstrap.py` |
| `G4F_DISABLE_PA_AUTO_DOWNLOAD` | `1`/`true`/`yes`: don't auto-download PA providers at startup | download on | `g4f/mcp/pa_downloader.py` |
| `HTTPS_PROXY`, `HTTP_PROXY` | Proxy fallback for the PA downloader when `G4F_PROXY` is unset (`HTTP_PROXY` is only set, via `setdefault`, for its urllib calls) | — | `g4f/mcp/pa_downloader.py` |
| `GITHUB_TOKEN` | Token for the MCP server's GitHub tools and for browsing-API GitHub requests | — | `g4f/mcp/server.py`, `g4f/api/__init__.py`, `g4f/browsing/browse.py`, `etc/tool/copilot.py`, `etc/tool/md2html.py` |
| `POLLI_BIN` | Path to the `polli` CLI used by the MCP publish tool | `polli` on `PATH` | `g4f/mcp/tools.py` |
| `G4F_AGENT_MODEL` | Inner model of the AgentTools provider | `auto` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_API_KEY` | API key passed to the AgentTools inner model when the request carries none | — | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_TIMEOUT` | Time budget of one agent request, seconds (read at import) | `30` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_MAX_STEPS` | Max model↔tool round trips per agent request | `8` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_BACKGROUND` | `0`/`false`/`no`/`off` stops the agent at the time budget instead of continuing in the background | on | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_BACKGROUND_TIMEOUT` | Extra time budget of a background agent run, seconds (`0`/negative = no limit) | `0` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_BACKGROUND_MAX_STEPS` | Max model↔tool round trips of a background run | `32` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_TOOL_RESULT_CHARS` | Max chars of one tool result kept in the agent history | `20000` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_CONTEXT_BUDGET` | Soft context budget per agent step, chars | `600000` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_ACTIVITY_WINDOW` | Seconds a background session may stay quiet before consumers stop waiting | `300` | `g4f/Provider/free/AgentTools.py` |
| `G4F_AGENT_ORIGIN` | Origin string recorded on background agent sessions | — | `g4f/Provider/free/AgentTools.py` |
| `G4F_SERVER` | g4f server URL for `g4f harness` | `http://localhost:1337` | `g4f/harness.py` |

Sandbox detection also treats the *presence* of `container`,
`KUBERNETES_SERVICE_HOST`, `SNAP`, `SNAP_NAME` or `FLATPAK_ID` as a sandbox
marker (`g4f/mcp/sandbox.py`); these are set by the container runtime, not by
the user.

## Providers and API keys

### `<PROVIDER>_API_KEY` (dynamic)

`AuthManager.load_api_key` (`g4f/tools/auth.py`) reads
`<PARENT>_API_KEY` from the environment for every provider that needs auth,
has auth-gated models, or has a `login_url`. `<PARENT>` is the provider's
`parent` attribute (or class name) upper-cased, so e.g. `GROQ_API_KEY`,
`OPENROUTER_API_KEY`, `NVIDIA_API_KEY`, `HUGGINGFACE_API_KEY`,
`POLLINATIONS_API_KEY`, `DEEPINFRA_API_KEY`, `TOGETHER_API_KEY`,
`CHEAPERINFERENCE_API_KEY`, `APIROUTE_API_KEY`, `AINESTRACLOUD_API_KEY`, `ORCAROUTER_API_KEY`,
`REQUESTY_API_KEY`, `BLAZEAPI_API_KEY`, `AIHUBMIX_API_KEY`,
`ZENMUX_API_KEY`, `VOIDAI_API_KEY`, `MUSE_API_KEY`
(the Muse provider also falls back to Meta's documented `MODEL_API_KEY`),
`OLLAMA_API_KEY` and `OPENROUTERFREE_API_KEY` all work without being named
in code. Aliases are special-cased: `GeminiPro` falls back to
`GEMINI_API_KEY`, `OpenaiAPI` to `OPENAI_API_KEY`, and `Muse` to
`MODEL_API_KEY`. A key
passed in the request wins over the environment; a stored key (provider
login) is used when neither is present. `example.env` lists the common ones.

### Provider-specific variables

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `AZURE_API_KEYS` | JSON object of Azure API keys | — | `g4f/Provider/needs_auth/Azure.py` |
| `AZURE_ROUTES` | JSON object mapping Azure model names to endpoints | — | `g4f/Provider/needs_auth/Azure.py` |
| `AZURE_API_ENDPOINT` | Azure endpoint when no route matches | — | `g4f/Provider/needs_auth/Azure.py` |
| `AZURE_DEFAULT_MODEL` | Azure model when the request names none | provider default | `g4f/Provider/needs_auth/Azure.py` |
| `CLAUDE_COOKIE` | Claude session cookie (used as the API key) | cookie files | `g4f/Provider/needs_auth/Claude.py` |
| `CLAUDE_ORGANIZATION_ID` | Claude organization id | `lastActiveOrg` cookie | `g4f/Provider/needs_auth/Claude.py` |
| `CLAUDE_CLI_PATH` | Path to the `claude` CLI (ClaudePlan provider) | `claude` on `PATH` | `g4f/Provider/needs_auth/ClaudePlan.py` |
| `POLLINATIONS_ENV` | `staging` reads the Pollinations CLI key from `~/.pollinations/credentials.staging.json` instead of `credentials.json` | production file | `g4f/Provider/free/Pollinations.py` |
| `ANTIGRAVITY_SERVICE_ACCOUNT` | Antigravity credentials as JSON (object, list, or `{"accounts": [...]}`) | credential files | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_ACCOUNTS_DIR` | Directory of per-account Antigravity credential JSON files | platform default | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_CLIENT_ID`, `ANTIGRAVITY_CLIENT_SECRET` | OAuth client credentials overriding the built-in ones | built-in | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_PROJECT_ID` | Google Cloud project id, skipping discovery/onboarding project selection | discovered | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_TIER_ID` | Onboarding tier id | `free-tier` | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_ONBOARD_ATTEMPTS` | Project-onboarding attempts | `10` | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_ONBOARD_DELAY_S` | Delay between onboarding attempts, seconds | `5` | `g4f/Provider/needs_auth/Antigravity.py` |
| `ANTIGRAVITY_QUOTA_COOLDOWN` | Seconds an account is skipped after a quota error | `3600` | `g4f/Provider/needs_auth/Antigravity.py` |
| `GCP_SERVICE_ACCOUNT` | GeminiCLI OAuth credentials as JSON (`access_token`, `expiry_date`, `refresh_token`) | credential files | `g4f/Provider/needs_auth/GeminiCLI.py` |
| `GEMINICLI_CLIENT_ID`, `GEMINICLI_CLIENT_SECRET` | GeminiCLI OAuth client credentials; fall back to `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | `""` | `g4f/Provider/needs_auth/GeminiCLI.py` |
| `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` | Fallback OAuth client credentials for GeminiCLI | `""` | `g4f/Provider/needs_auth/GeminiCLI.py` |
| `GEMINI_PROJECT_ID` | Google Cloud project id for GeminiCLI, skipping discovery | discovered | `g4f/Provider/needs_auth/GeminiCLI.py` |

### Browsing / search APIs

Keys for the web-search/browse APIs (`g4f/browsing/`). A keyed API is only
offered when its variable is set; keyless APIs need nothing.

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_SEARCH_APIS` | Comma-separated search API ids to prefer, e.g. `exa,wikipedia` | built-in preference order | `g4f/browsing/catalog.py` |
| `G4F_SEARXNG_URL` | Base URL of a SearXNG instance for browsing search | — (API unavailable) | `g4f/browsing/browse.py`, `g4f/browsing/catalog.py` |
| `SEARXNG_URL` | Base URL of the SearXNG search provider | `http://searxng:8080` | `g4f/Provider/search/SearXNG.py` |
| `G4F_BROWSING_USER_AGENT` | User-Agent for browsing/feed requests | `g4f-browsing/1.0 (+https://g4f.dev)` | `g4f/browsing/browse.py`, `g4f/browsing/feeds.py` |
| `G4F_BROWSING_ALLOW_LOCAL` | `1`/`true`/`yes`: allow feed URLs on local addresses | off | `g4f/browsing/feeds.py` |
| `G4F_BROWSING_STORE` | Path of the browsing-triggers store file | `<cache>/browsing/triggers.json` | `g4f/browsing/triggers.py` |
| `BRAVE_API_KEY` | Brave Search API key | — | `g4f/browsing/browse.py` |
| `TAVILY_API_KEY` | Tavily API key | — | `g4f/browsing/browse.py` |
| `EXA_API_KEY` | Exa API key | — | `g4f/browsing/browse.py` |
| `SERPER_API_KEY` | Serper API key | — | `g4f/browsing/browse.py` |
| `PARALLEL_API_KEY` | Parallel API key | — | `g4f/browsing/browse.py` |
| `FIRECRAWL_API_KEY` | Firecrawl API key (search and fetch) | — | `g4f/browsing/browse.py` |
| `TINYFISH_API_KEY` | TinyFish API key | — | `g4f/browsing/browse.py` |
| `KEENABLE_API_KEY` | Keenable API key | — | `g4f/browsing/browse.py` |
| `SPECSTREAM_API_KEY` | SpecStream API key | — | `g4f/browsing/browse.py` |
| `SEARCHAPI_API_KEY` | SearchApi API key | — | `g4f/browsing/browse.py` |
| `JINA_API_KEY` | Jina API key (availability check in the catalog) | — | `g4f/browsing/catalog.py` |
| `NEWSAPI_KEY` | NewsAPI key; `NEWS_API_KEY` is accepted as an alias | — | `g4f/browsing/browse.py` |
| `NEWS_API_KEY` | Alias of `NEWSAPI_KEY` | — | `g4f/browsing/browse.py` |

## Local models and gateways

Each local gateway takes a full base URL, or host+port; the base URL wins.
These are read at import time by the provider classes, and again at call
time by the domain router (see sandbox section).

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `OLLAMA_BASE_URL` | Ollama base URL (domain-router target) | `http://localhost:11434` | `g4f/api/domain_router.py` |
| `OLLAMA_HOST` | Ollama host; may be a bare host or a full URL (Ollama convention) | `localhost` | `g4f/Provider/local/Ollama.py`, `g4f/api/domain_router.py` |
| `OLLAMA_PORT` | Ollama port | `11434` | `g4f/Provider/local/Ollama.py`, `g4f/api/domain_router.py` |
| `OMNIROUTE_BASE_URL` | OmniRoute gateway base URL | `http://localhost:20128/v1` | `g4f/Provider/local/OmniRoute.py` |
| `OMNIROUTE_HOST` | OmniRoute host | `localhost` | `g4f/Provider/local/OmniRoute.py` |
| `OMNIROUTE_PORT` | OmniRoute port | `20128` | `g4f/Provider/local/OmniRoute.py` |
| `LLAMACPP_BASE_URL` | llama.cpp `llama-server` base URL | `http://127.0.0.1:11435/v1` | `g4f/Provider/local/LlamaCpp.py` |
| `LLAMACPP_HOST` | llama.cpp host | `127.0.0.1` | `g4f/Provider/local/LlamaCpp.py` |
| `LLAMACPP_PORT` | llama.cpp port | `11435` | `g4f/Provider/local/LlamaCpp.py` |
| `PI_FREEFLOW_BASE_URL` | pi-freeflow proxy base URL; `FREEFLOW_BASE_URL` is accepted as an alias | `http://127.0.0.1:28180/v1` | `g4f/Provider/local/PiFreeflow.py` |
| `FREEFLOW_BASE_URL` | Alias of `PI_FREEFLOW_BASE_URL` | — | `g4f/Provider/local/PiFreeflow.py` |
| `PI_FREEFLOW_HOST` | pi-freeflow host | `127.0.0.1` | `g4f/Provider/local/PiFreeflow.py` |
| `PI_FREEFLOW_PORT` | pi-freeflow port | `28180` | `g4f/Provider/local/PiFreeflow.py` |
| `PI_FREEFLOW_TOKEN_FILE` | File holding the pi-freeflow bearer token | `~/.pi/agent/token` | `g4f/Provider/local/PiFreeflow.py` |
| `FREEFLOW_TOKEN`, `FREEFLOW_API_KEY`, `G4F_FREEFLOW_TOKEN`, `PI_FREEFLOW_API_KEY` | pi-freeflow bearer token, checked in this order before the token file | token file | `g4f/Provider/local/PiFreeflow.py` |
| `OPENCODE_CLI_PATH` | Path to the `opencode` CLI (OpenCodeFree provider) | `opencode` on `PATH`, else `~/.opencode/bin/opencode` | `g4f/Provider/local/OpenCodeFree.py` |
| `OPENCODE_CONFIG_CONTENT` | JSON merged into the opencode CLI config passed to the subprocess | built-in config | `g4f/Provider/local/OpenCodeFree.py` |
| `G4F_LLAMA` | `0` skips building llama-server in the Android prepare script | build | `projects/android/prepare_llama.py` |
| `G4F_CMD_PROVIDER` | Provider `g4f cmd` / `g4f agent` asks (`--provider` wins) | `Local` | `g4f/cli/cmd.py`, `g4f/cli/agent.py` |
| `G4F_CMD_MODEL` | Model `g4f cmd` / `g4f agent` asks (`--model` wins) | Llama 3.2 3B for `Local`, else the provider default | `g4f/cli/cmd.py`, `g4f/cli/agent.py` |

## Sandbox / domain routing / desktop

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_DOMAIN_ROUTER` | `0`/`false`/`no`/`off` disables `<app>.g4f.local` host routing | on | `g4f/api/domain_router.py` |
| `G4F_DOMAIN_SUFFIX` | Host-routing suffix | `g4f.local` | `g4f/api/domain_router.py` |
| `G4F_DOMAIN_AUTOSTART` | `0`/`false`/`no`/`off` disables installing/starting a routed app on demand via `sandbox-cli` | on | `g4f/api/sandbox_apps.py` |
| `G4F_VNC_PORT` | VNC server TCP port; setting it enables the `/desktop` noVNC relay | — (relay off) | `g4f/api/vnc_relay.py`, `g4f/cli/agent.py` |
| `G4F_VNC_HOST` | VNC server host | `127.0.0.1` | `g4f/api/vnc_relay.py`, `g4f/cli/agent.py` |
| `G4F_NOVNC_DIR` | Directory with the noVNC web client | `/usr/share/novnc` | `g4f/api/vnc_relay.py`, `g4f/cli/agent.py` |
| `DISPLAY` | Presence check: auto-started GUI apps open in a desktop terminal only when an X display exists | — | `g4f/api/sandbox_apps.py` |
| `SANDBOX_BIND_ADDR` | Interface the sandbox desktop/API ports are published on | `127.0.0.1` | `bin/start-sandbox-desktop.sh`, Rust launcher |
| `SANDBOX_BLOCK_LOCAL_NETWORK` | `0` disables the sandbox egress filter for local networks | `1` (filter on) | `bin/sandbox-entrypoint.sh`, `bin/sandbox-firewall.sh`, Rust launcher |
| `SANDBOX_FIREWALL_STRICT` | `1` stops startup when the egress filter cannot be applied | `0` (warn and continue) | `bin/sandbox-entrypoint.sh`, Rust launcher |
| `SANDBOX_NO_FIREWALL` | Skip the sandbox firewall entirely | off | Rust launcher (`rust/crates/g4f-launcher/src/sandbox.rs`) |
| `PORT`, `VNC_PORT` | Sandbox API / VNC ports in the Rust launcher | launcher defaults | Rust launcher |
| `G4F_USER_ID` | User id inside the sandbox container | `1000` | `bin/start-sandbox-desktop.sh`, Rust launcher |
| `G4F_USER` | User name inside the slim/armv7 Docker images (build arg, exported in the image) | `g4f` | `docker/Dockerfile-slim`, `docker/Dockerfile-armv7` |
| `G4F_APP_DIR` | App directory mounted into the sandbox | repo root | `bin/start-sandbox-desktop.sh`, Rust launcher |
| `G4F_INSTALL_LOCAL` | `1` installs the local checkout into the sandbox instead of the published build | `0` | `bin/start-sandbox-desktop.sh` |
| `G4F_DESKTOP_APP` | App the sandbox entrypoint opens on the desktop at startup | — | `bin/sandbox-entrypoint.sh` |
| `G4F_WALLPAPER` | `1` opens the animated g4f wallpaper when the desktop starts | `0` | `bin/sandbox-entrypoint.sh` |
| `G4F_DESKTOP_PACKAGES` | Packages `bin/install-desktop.sh` installs | built-in list | `bin/install-desktop.sh` |
| `G4F_DESKTOP_BINARIES` | Executables that must exist after the desktop install (space-separated) | built-in desktop list | `bin/install-desktop.sh`, `projects/android/app/src/main/assets/container/scripts/provision-desktop.sh` |
| `G4F_DESKTOP_REPAIR` | `1` repairs an existing desktop install | `0` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_NOVNC_ASSETS` | Directory with noVNC assets for the desktop install | — | `bin/install-desktop.sh` |
| `G4F_DESKTOP_UPDATE_ATTEMPTS` | apt update attempts during desktop install | `3` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_INSTALL_ATTEMPTS` | apt install attempts during desktop install | `2` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_LOG_PREFIX` | Log line prefix of the desktop installer | `[g4f-desktop]` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_LOCK_FILE` | Provisioning flock serializing desktop/base installs | `/var/lock/g4f-provision.lock` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_ETC_DIR` | Account database directory (tests) | `/etc` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_VAR_DIR` | dpkg/apt state root (tests) | `/var` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_RETRY_SLEEP` | Seconds between desktop install retries | `5` | `bin/install-desktop.sh` |
| `G4F_DESKTOP_ACCOUNT_LOCK_WAIT` | Seconds to wait for a live account-lock holder before clearing it as stale | `5` | `bin/install-desktop.sh` |
| `G4F_SANDBOX_DISPLAY` | X display of the Polli sandbox bootstrap | `:1` | `bin/polli-sandbox-bootstrap.sh` |
| `G4F_SANDBOX_VNC_PORT` | VNC port of the Polli sandbox bootstrap | `5900` | `bin/polli-sandbox-bootstrap.sh` |
| `G4F_SANDBOX_API_PORT` | API port of the Polli sandbox bootstrap | `8080` | `bin/polli-sandbox-bootstrap.sh` |
| `G4F_SANDBOX_GEOMETRY` | Desktop geometry of the Polli sandbox bootstrap | `1280x800` | `bin/polli-sandbox-bootstrap.sh` |
| `G4F_SVG` | Path to the g4f SVG logo `bin/novnc-brand.sh` brands noVNC with (required) | — | `bin/novnc-brand.sh` |

Routed sandbox apps each take `<APP>_BASE_URL` / `<APP>_HOST` /
`<APP>_PORT` (base URL wins; host defaults to `127.0.0.1`), read through
`env_root_url` in `g4f/api/local_gateway_proxy.py` with the registry in
`g4f/api/domain_router.py`:

| App | Variables | Default port |
| --- | --- | --- |
| LiteLLM | `LITELLM_BASE_URL`, `LITELLM_HOST`, `LITELLM_PORT` | `4000` |
| LibreChat | `LIBRECHAT_BASE_URL`, `LIBRECHAT_HOST`, `LIBRECHAT_PORT` | `3080` |
| SillyTavern | `SILLYTAVERN_BASE_URL`, `SILLYTAVERN_HOST`, `SILLYTAVERN_PORT` | `8601` |
| Open WebUI Computer | `CPTR_BASE_URL`, `CPTR_HOST`, `CPTR_PORT` | `8000` |
| Open WebUI | `OPEN_WEBUI_BASE_URL`, `OPEN_WEBUI_HOST`, `OPEN_WEBUI_PORT` | `8603` |
| TubeHaus | `TUBEHAUS_BASE_URL`, `TUBEHAUS_HOST`, `TUBEHAUS_PORT` | `8604` |
| code-server | `CODE_SERVER_BASE_URL`, `CODE_SERVER_HOST`, `CODE_SERVER_PORT` | `8602` |
| OpenCode server | `OPENCODE_BASE_URL`, `OPENCODE_HOST`, `OPENCODE_PORT` | `4096` |
| assistant-ui | `ASSISTANT_UI_BASE_URL`, `ASSISTANT_UI_HOST`, `ASSISTANT_UI_PORT` | `3000` |
| LM Studio | `LMSTUDIO_BASE_URL`, `LMSTUDIO_HOST`, `LMSTUDIO_PORT` | `1234` |
| Remote desktop | `REMOTE_DESKTOP_BASE_URL`, `REMOTE_DESKTOP_HOST`, `REMOTE_DESKTOP_PORT` | `8765` |

(OmniRoute, Ollama, llama.cpp and pi-freeflow use the same pattern; see
"Local models and gateways".)

### Sandbox menu launchers (`bin/sandbox-cli` and friends)

The explicit `G4F_SANDBOX_*` overrides win over the saved Sandbox
Settings file, which wins over the shared `G4F_MODEL`/`G4F_PROVIDER`/
`G4F_PROXY`/`$HOME` values (see `docker/sandbox-menu/README.md`).

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_SANDBOX_MODEL` | Model the launchers register as the tools' default | saved setting, else `G4F_MODEL` | `bin/sandbox-cli`, `bin/sandbox-settings`, `bin/sandbox-tray` |
| `G4F_SANDBOX_PROVIDER` | Provider pinned by prefixing the chosen model | saved setting, else `G4F_PROVIDER` | `bin/sandbox-cli`, `bin/sandbox-settings`, `bin/sandbox-tray` |
| `G4F_SANDBOX_API_KEY` | API key shared by the tray-started server and the launchers; set-but-empty clears it | saved setting, else `G4F_API_KEY` | `bin/sandbox-cli`, `bin/sandbox-settings`, `bin/sandbox-tray` |
| `G4F_SANDBOX_PROXY` | Proxy exported to launched tools | saved setting, else `G4F_PROXY` | `bin/sandbox-cli`, `bin/sandbox-settings`, `bin/sandbox-tray` |
| `G4F_SANDBOX_HOME` | Scratch `HOME` applied to launched tools | saved setting, else real `HOME` | `bin/sandbox-cli`, `bin/sandbox-settings` |
| `G4F_SANDBOX_ENV` | Sandbox Settings env file | `~/.config/g4f-sandbox/env` | `bin/sandbox-cli`, `bin/sandbox-settings`, `bin/sandbox-tray` |
| `G4F_SANDBOX_MITM_DIR` | mitmproxy CA/state directory for the sandbox proxy | `~/.config/g4f-sandbox/mitmproxy` | `bin/sandbox-cli` |
| `G4F_SANDBOX_SETTINGS_BIN` | Path of the `sandbox-settings` editor script | next to `sandbox-cli`, else `PATH` | `bin/sandbox-cli` |
| `G4F_API_BASE_URL` | g4f API base URL (with `/v1`) the launchers point tools at | detected `http://127.0.0.1:{8080,9090}/v1`, else `http://127.0.0.1:8080/v1` | `bin/sandbox-cli`, `bin/sandbox-settings` |
| `G4F_BIN_DIR` | Directory whose commands make up the container command inventory | `/g4f-bin` | `bin/sandbox-cli` |
| `G4F_DOCS_DIR` | Cache directory of the `sandbox-docs` page renderer | `~/.cache/g4f-docs` | `bin/sandbox-docs` |
| `G4F_DOCS_TTL` | Seconds before a cached docs page is fetched again (`0` always refreshes) | `86400` | `bin/sandbox-docs` |
| `G4F_TRAY_SERVER_COMMAND` | Command `sandbox-tray` launches as the API server (shell-split) | `g4f-go api`, else `python -m g4f api` | `bin/sandbox-tray` |
| `G4F_SANDBOX_CLI_DIR` | Directory `g4f-go` writes its embedded `sandbox-cli` script to | `<user cache dir>/g4f-go` | `g4f-go/polli/localcli.go` |
| `G4F_ANDROID_FILES_DIR` | Writable directory for `g4f-go` stamps/caches on Android/Termux | `~/g4f-go-runtime` | `g4f-go/runtime_android.go` |
| `G4F_WINDOW_BROWSER` | Browser executable for `g4f-go` window mode | auto-detected | `g4f-go/window.go` |

## Discord bot

All read once at import in `projects/discord-bot/bot.py` (its own `.env` is
loaded from the working directory). `G4F_MODEL`, `G4F_PROXY`, `G4F_API_KEY`
and `G4F_MEDIA_PROVIDER` are documented above.

| Variable | Purpose | Default |
| --- | --- | --- |
| `DISCORD_TOKEN` | Bot token (required) | — |
| `G4F_IMAGE_MODEL` | Image model | `flux` |
| `G4F_SYSTEM_PROMPT` | System prompt | built-in Discord-assistant prompt |
| `G4F_MAX_HISTORY` | Messages of per-user history kept | `12` |
| `G4F_MAX_TOOL_LOOPS` | Safety cap on tool loops per reply | `4` |
| `G4F_ENABLED_TOOLS` | Comma-separated MCP tools to enable | safe default set |
| `G4F_IMAGE_CHANNELS` | Comma-separated channel ids with auto image generation | — (off) |
| `G4F_TRANSLATE_CHANNELS` | Comma-separated channel ids auto-translated to English | — (off) |
| `G4F_HONEYPOT_CHANNELS` | Comma-separated honeypot channel ids (posters are ignored) | — |
| `G4F_ANNOUNCEMENTS_CHANNEL` | Announcements channel id(s) synced to Buffer; `G4F_ANNOUNCEMENTS_CHANNELS` is the fallback name | — |
| `G4F_ANNOUNCEMENTS_CHANNELS` | Fallback for `G4F_ANNOUNCEMENTS_CHANNEL` | `""` |
| `BUFFER_API_KEY` | Buffer.com API key; `BUFFER_ACCESS_TOKEN` is accepted as an alias | — |
| `BUFFER_ACCESS_TOKEN` | Alias of `BUFFER_API_KEY` | — |
| `BUFFER_CHANNEL_IDS` | Comma-separated Buffer channel ids | auto-discovered |
| `BUFFER_MODE` | Buffer queue mode (`addToQueue`, `shareNow`, `shareNext`) | `addToQueue` |
| `G4F_LIVE_FEED_CHANNEL` | Channel id for the live activity feed (`0` = off) | `0` |
| `G4F_API_BASE` | g4f API base URL for the feed | `http://localhost:8080` |
| `G4F_PUBLIC_BASE` | Public base URL used in feed links | `G4F_API_BASE` |
| `G4F_PUBLIC_API_KEY` | Backwards-compatible alias key for reading `/api/logs` (`G4F_API_KEY` preferred) | — |
| `G4F_MEMBERS_BASE` | Members/auth service base URL for tier-upgrade feed events | `https://auth.g4f.space` |
| `G4F_ERRORS_URL` | URL server errors are read from for the feed | `""` |
| `G4F_MODELS_URL` | Models endpoint polled for new-model feed events | `https://g4f.space/v1/models` |
| `G4F_FEED_POLL_INTERVAL` | Feed poll interval, seconds | `30` |
| `G4F_FEED_SUMMARY_INTERVAL` | Feed summary interval, seconds | `3600` |
| `G4F_FEED_MAX_POSTS_PER_CYCLE` | Max feed posts per poll cycle | `2` |
| `G4F_HEAVY_TOKEN_THRESHOLD` | Token count that counts as "heavy usage" in the feed | `10000` |
| `G4F_POST_SERVER_ERRORS` | `1`/`true`/`yes`: post server errors to the feed | off |
| `G4F_MIN_MODEL_REQUESTS` | Minimum requests before a model appears in summaries | `5` |

## Tools, tests and misc

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_SPEECH_ENGINE` | Speech recognition for audio files and videos: `whisper` (local, needs `faster-whisper`), `google` (sends the audio to Google) or `none` | `whisper` if installed, else `google` | `g4f/tools/markitdown/speech.py` |
| `G4F_WHISPER_MODEL` | Model for `faster-whisper` | `base` | `g4f/tools/markitdown/speech.py` |
| `GOOGLE_SPEECH_API_KEY` | Own key for the Google speech service | public Chromium key | `g4f/tools/markitdown/speech.py` |
| `ANONDROP_URL` | AnonDrop base URL | `https://anondrop.io` | `tools/anondrop.py` |
| `ANONDROP_KEY` | AnonDrop account key (explicit argument wins, then this, then the key file) | key file | `tools/anondrop.py` |
| `ANONDROP_KEY_FILE` | Path of the stored AnonDrop account key | `$XDG_CONFIG_HOME/anondrop/key` or `~/.config/anondrop/key` | `tools/anondrop.py` |
| `XDG_CONFIG_HOME` | Config home for the AnonDrop key file | `~/.config` | `tools/anondrop.py` |
| `APPDATA` | Windows config-dir base when `~/.g4f` does not exist | `~/AppData/Roaming` | `g4f/config.py` |
| `G4F_DEBUG` | `1`/`true`/`yes`/`on`: debug logging for the API/GUI server (same as `--debug`, incl. uvicorn log level); any value: debug output in the Rust bridge's Python worker. Colored logs: `FORCE_COLOR=1` forces, `NO_COLOR` disables, otherwise TTY detection | off | `g4f/api/__init__.py`, `rust/crates/g4f-bridge/python/g4f_bridge_worker.py` |
| `G4F_BRIDGE_BENCH` | Any value: enables the bridge worker's `bench_stream` op | off | `rust/crates/g4f-bridge/python/g4f_bridge_worker.py` |
| `G4F_TEST_WORKERS` | pytest-xdist worker count for the unit-test runner | `auto` | `etc/unittest/run.py` |
| `G4F_LIVE` | Any value: enables the live update script (git fetch/reset/pull) | off (exits) | `etc/tool/update.py` |
| `EDITOR` | Editor for the commit helper | `vim` | `tools/commit.py` |
| `GITHUB_REPOSITORY` | Repository for the copilot helper | — | `etc/tool/copilot.py` |
| `FOFA_TOKEN` | FOFA API token for the Ollama-parser tool | — | `etc/tool/fofa_ollama_parser.py` |
| `DEEPSEEK_API_KEY` | Key for the manual DeepSeek tools test script (also matches the dynamic `<PROVIDER>_API_KEY` pattern) | — | `etc/testing/test_deepseek_tools_simple.py` |
| `GOOGLE_API_KEYS` | Comma-separated Google keys for the manual key test script | — | `etc/testing/test_google_keys.py` |
| `PYAOT_DIR` | Path of the pyaot checkout for the native build | `../pyaot` | `etc/native/build.py` |
| `PYAOT_EXTRA_LDFLAGS` | Extra linker flags appended by the native build | `""` | `etc/native/build.py` |
| `PYAOT_BUNDLE_CACHE` | Bundle cache directory for the native build (only defaulted, via `setdefault`, when unset) | `<exe dir>/.bundle-cache` | `etc/native/build.py` |
| `G4F_KEYSTORE`, `G4F_KEYSTORE_PASSWORD`, `G4F_KEY_ALIAS`, `G4F_KEY_PASSWORD` | Android release signing keystore, its password, key alias and key password | alias `g4f`, rest — | `bin/build-android.sh`, `projects/android/create-keystore.sh` |
| `G4F_GO_VERSION` | Version `bin/install.sh` installs | latest | `bin/install.sh` |
| `G4F_WEB_DIR` | g4f.dev checkout used as web source by the Pake build | auto-detected | `g4f-go/pake.sh` |

## Rust launcher / CLI (`g4f-go`)

Variables only the Rust binaries read (shared ones like `G4F_API_KEY`,
`G4F_MODEL`, `G4F_PROVIDER`, `G4F_PROXY`, `G4F_MEDIA_PROVIDER`,
`G4F_CONFIG_DIR`, `G4F_CACHE_DIR`, `G4F_BROWSER_*`, `G4F_DOMAIN_*` and
`G4F_PROXY_ALLOWED_HOSTS` behave as documented above; CLI flags win over
the environment).

| Variable | Purpose | Default | Read in |
| --- | --- | --- | --- |
| `G4F_BIND` | API bind address (`host:port`) | `0.0.0.0:1337` | `rust/crates/g4f-cli/src/main.rs` |
| `G4F_BASE_URL` | Running server the Rust `chat` command talks to | in-process server | `rust/crates/g4f-cli/src/main.rs` |
| `G4F_LEGACY_UPSTREAM` | Python g4f API that not-yet-ported routes are forwarded to | — | `rust/crates/g4f-cli/src/main.rs` |
| `G4F_PYTHON` | Python interpreter for the bridge/launcher | auto-detected | `rust/crates/g4f-bridge/src/lib.rs`, `rust/crates/g4f-launcher/src/python.rs` |
| `G4F_PATH` | Path of the g4f Python package for the bridge | auto-detected | `rust/crates/g4f-bridge/src/lib.rs`, `rust/crates/g4f-launcher/src/python.rs` |
| `G4F_PYTHON_ONLY` | `1`: dispatch straight to Python, skipping the Rust implementation | off | `rust/crates/g4f-launcher/src/dispatch.rs` |
| `G4F_PORTABLE`, `G4F_GO_PORTABLE` | Truthy (`1`/`true`/`yes`/`on`): portable mode, launcher data next to the executable (`G4FGO_PORTABLE` and `PORTABLE` are also accepted) | off (or marker file) | `rust/crates/g4f-launcher/src/paths.rs` |
| `G4F_GO_PREFIX` | Install prefix for `g4f-go` | platform default | `rust/crates/g4f-launcher/src/install.rs`, `bin/install.sh` |
| `G4F_COLOR` | Non-empty and not `0`: force coloured logo output (`FORCE_COLOR` works too; `NO_COLOR` disables) | TTY detection | `rust/crates/g4f-launcher/src/logo.rs` |
| `G4F_FREEFLOW_HOME` | Where g4f keeps the standalone pi-freeflow npm install | launcher data dir | `rust/crates/g4f-launcher/src/freeflow.rs` |
| `PI_FREEFLOW_DATA_DIR`, `PI_CODING_AGENT_DIR` | pi-freeflow/Pi agent data directory (token and log), checked in this order | `~/.pi/agent` | `rust/crates/g4f-launcher/src/freeflow.rs` |
| `PI_FREEFLOW_DAEMON_GRACE_MS` | Grace period passed to the pi-freeflow daemon when not already set | built-in | `rust/crates/g4f-launcher/src/freeflow.rs` |
| `G4F_POLLI_ASSETS` | Directory with the Polli sandbox assets; must exist when set | auto-detected | `rust/crates/g4f-launcher/src/polli.rs` |
| `G4F_SANDBOX_MODE` | `desktop`/`gui` for the desktop sandbox, anything else is API mode | API mode | `rust/crates/g4f-launcher/src/sandbox.rs` |
| `G4F_SANDBOX_ENGINE`, `G4F_SANDBOX_BACKEND` | Container engine/backend for the sandbox | auto-detected | `rust/crates/g4f-launcher/src/sandbox.rs` |
| `G4F_SANDBOX_DATA_DIR` | Sandbox data directory | `~/.g4f-sandbox` | `rust/crates/g4f-launcher/src/sandbox.rs` |
| `G4F_SANDBOX_IMAGE` | Sandbox container image | built-in API/desktop image | `bin/start-sandbox-desktop.sh`, Rust launcher |
| `G4F_SANDBOX_NAME` | Sandbox container name | built-in name | Rust launcher |
| `G4F_SANDBOX_NO_OPEN` | Truthy: don't open the browser after sandbox start | open | Rust launcher |
| `G4F_SANDBOX_TERMUX` | `1`: force the Termux/udocker sandbox path | auto-detected | Rust launcher |
| `G4F_SANDBOX_INSTALL_PODMAN`, `G4F_SANDBOX_INSTALL_UDOCKER`, `G4F_SANDBOX_INSTALL_KIRI` | Opt-in switches for installing the respective sandbox runtime | — | Rust launcher |
| `G4F_SANDBOX_UDOCKER_DIR` | udocker directory for the sandbox | default | Rust launcher |
| `G4F_SANDBOX_UDOCKER_EXECMODE` | udocker execution mode | default | Rust launcher |
| `G4F_TURN_PUBLIC_IP` | Public IP the embedded TURN server advertises | auto-detected | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_BIND` | TURN bind IP | all interfaces | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_PORT` | TURN/STUN port | `3478` | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_TLS_PORT` | TURN TLS port | `5349` | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_REALM` | TURN realm | public IP | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_SECRET` | TURN shared secret | persisted secret | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_MIN_PORT`, `G4F_TURN_MAX_PORT` | TURN relay port range | `49160`–`49200` | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_CERT`, `G4F_TURN_KEY` | TURN TLS certificate / private-key files | — | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_TTL` | TURN credential lifetime (`1h`, `600s`, `600`) | `1h` | `rust/crates/g4f-launcher/src/turn.rs` |
| `G4F_TURN_AUTOSTART` | `0`/`false`/`no`/`off` disables auto-starting the embedded TURN server for remote desktop | on | `rust/crates/g4f-launcher/src/turn.rs` |

## ws-bridge (WhatsApp)

`projects/ws-bridge/` is configured entirely through `WS_BRIDGE_*`
variables (128 of them), read in `projects/ws-bridge/src/config.js`, which
is the authoritative list with defaults and validation ranges; a `.env`
next to `package.json` and/or in the working directory is loaded first and
real environment variables win (`WS_BRIDGE_ENV_FILE` adds another file).
A few fall back to the shared names: `WS_BRIDGE_G4F_BASE_URL` →
`G4F_API_BASE`, `WS_BRIDGE_G4F_MODEL` → `G4F_MODEL`,
`WS_BRIDGE_G4F_SYSTEM_PROMPT` → `G4F_SYSTEM_PROMPT`,
`WS_BRIDGE_G4F_API_KEY` → `G4F_API_KEY`. The Android app itself reads no
environment variables; it *sets* `G4F_CONTAINER`, `G4F_WEBVIEW_*`,
`G4F_VERSION`, `G4F_NO_VERSION_CHECK`, `G4F_MOBILE_MCP(_URL)`,
`G4F_VNC_PORT` and `G4F_NOVNC_DIR` for the Python process it hosts
(`projects/android/.../ContainerManager.java`,
`projects/android/app/src/main/python/bootstrap.py`).

## Not user configuration

- Written by g4f itself: `G4F_API_HOST`, `G4F_API_PORT`, `G4F_API_SSL`
  (above); the sandbox launchers' internal `G4F_AUTO_MODEL`,
  `G4F_PROVIDER_MODEL`, `G4F_DOCS_URL` and `G4F_HARNESS` (assigned and
  exported by `bin/sandbox-cli` for the tools it launches — setting them
  beforehand has no effect); plus the variables the harness exports to the coding-agent
  processes it launches (`ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`,
  `ANTHROPIC_DEFAULT_<TIER>_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`,
  `DEEPSEEK_MODEL`, `GROK_MODEL`, `MUSE_MODEL`, `GEMINI_MODEL`,
  `GEMINI_API_KEY`, `<PREFIX>_BASE_URL` / `<PREFIX>_API_KEY` in
  `g4f/harness.py`) — setting them in g4f's own environment has no effect.
- Standard variables read as-is: `HOME`, `PATH`, `PYTHONPATH`, `DISPLAY`,
  `APPDATA`, `XDG_CONFIG_HOME`, `EDITOR`, `HTTP_PROXY`/`HTTPS_PROXY`.
- Known dead ends: `G4F_TURN_QUOTA` is mentioned in the TURN server's
  `--help` text but never read (only the `--max-allocations` flag works).
  Every variable in `example.env` is live: the provider keys resolve
  through the dynamic `<PROVIDER>_API_KEY` lookup described above.


## Sandbox executor and provider health

| Variable | Meaning | Default | Read in |
|---|---|---|---|
| `G4F_SANDBOX_ALLOW_NETWORK` | `0` forbids network access in the sandbox executor (proxy blackhole, plus `unshare -rn` network namespace where available) | allowed | `g4f/mcp/sandbox.py` |
| `G4F_SANDBOX_CPU_SECONDS` | CPU-time limit (`RLIMIT_CPU`) per sandbox command, clamped to 1–300 | `35` | `g4f/mcp/sandbox.py` |
| `G4F_SANDBOX_MAX_OUTPUT_BYTES` | Cap on captured stdout/stderr per sandbox command, clamped to 256–1000000 | `40000` | `g4f/mcp/sandbox.py` |
| `G4F_SANDBOX_MEMORY_MB` | Address-space limit (`RLIMIT_AS`) per sandbox command in MiB, clamped to 32–8192 | `512` | `g4f/mcp/sandbox.py` |
| `G4F_SANDBOX_UNSHARE` | `0` disables the `unshare -rn` network-namespace isolation probe/use | enabled | `g4f/mcp/sandbox.py` |
