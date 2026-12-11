# gpt4free - Rust edition

This directory contains the Rust rewrite of gpt4free. The server, CLI, response
formatting, the web-GUI backend and the new mobile/desktop app are now Rust. Two
things stay as they were, on purpose:

* **Providers** (`g4f/Provider/`, `g4f/providers/`) are untouched Python. A
  small worker process (`crates/g4f-bridge/python/g4f_bridge_worker.py`, built
  into the binary) runs them, and Rust talks to it over JSON lines.
* **The website** (g4f.dev, served at `/chat/`) is not rewritten. The Rust
  server serves it the same way the Flask app did.

```
client ──HTTP──► g4f (Rust: axum server, auth, formatting, streaming, GUI backend, static site)
                    │  g4f-bridge: multiplexed NDJSON pipe, cancel on disconnect, restart on crash
                    ▼
              python worker ──► g4f/Provider/* (unchanged)
```

## Crates

| Crate | What it does |
| --- | --- |
| `g4f-core` | Chunk types, OpenAI chat-completion formatting, GUI event mapping, error→HTTP status, helpers. No I/O; unit tested. |
| `g4f-bridge` | Starts and supervises the Python provider worker and runs many concurrent requests over one pipe. |
| `g4f-server` | The HTTP server (axum), replacing `g4f/api` (FastAPI) and `g4f/gui/server` (Flask). |
| `g4f-client` | Async OpenAI-compatible client with an SSE parser. Used by the CLI and the app. |
| `g4f-launcher` | The `g4f-go` command surface: browser, TURN, sandbox, Polli, freeflow, install/update/uninstall and the Python fall-through. |
| `g4f-cli` | The `g4f` binary: the Rust-native `api`/`chat`/`models`/`providers` commands plus every launcher command. |
| `apps/g4f-app` | Tauri 2 app for **Android (APK)** and desktop. The core is Rust, the UI is plain HTML/CSS/JS with animations. |

## Quick start

```bash
pip install -r requirements-min.txt      # what the providers need
pip install orjson                       # optional: ~3x faster provider bridge
cd rust
cargo run --release -p g4f-cli -- api    # http://localhost:1337/chat/ and /v1/*
```

```bash
# Terminal chat (starts an in-process server when --base-url is not given)
cargo run --release -p g4f-cli -- chat "Explain Rust lifetimes in two sentences"
cargo run --release -p g4f-cli -- chat            # interactive, /clear and /exit
```

```bash
curl http://localhost:1337/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

### Options (`g4f api --help`)

| Flag / env | Meaning |
| --- | --- |
| `--bind` / `G4F_BIND` | Address to listen on (default `0.0.0.0:1337`) |
| `--port`, `-p` | Port shorthand (also `--host`, the Python CLI spelling) |
| `--api-key`, `--g4f-api-key` / `G4F_API_KEY` | Require `Authorization: Bearer <key>` on `/v1` and `/api` (checked in constant time) |
| `--model`, `--provider` | Defaults used when a request leaves them out |
| `--media-provider` / `G4F_MEDIA_PROVIDER` | Default provider for image/media generation |
| `--proxy` / `G4F_PROXY` | Proxy handed to the providers |
| `--ignore-cookie-files`, `--cookies-dir` | Cookie/HAR loading for the provider worker |
| `--demo`, `--cookie-browsers`, `--workers`, `--reload`, `--disable-colors` | Accepted for Python CLI compatibility |
| `--timeout`, `--stream-timeout` | Total timeout, and idle timeout between streamed chunks |
| `--ignored-providers a,b` | Providers that AnyProvider skips |
| `--no-gui` | API only |
| `--legacy-upstream URL` | Send routes that are not ported yet to a running Python `g4f api` |
| `--python` / `G4F_PYTHON`, `--g4f-path` / `G4F_PATH` | Which interpreter and `g4f` checkout run the providers (found automatically) |

## Launcher commands

`g4f` accepts the same launcher commands as `g4f-go`:

| Command | What it does |
| --- | --- |
| `browser install/serve/status/path/uninstall` | Lightpanda CDP browser management |
| `sandbox [command]`, `g4f-sandbox`, `start-desktop-sandbox` | Docker/Podman/Kiri/udocker/Termux sandbox; API and desktop images, on-demand tools, build support |
| `sandbox-cli ...` | run `sandbox-cli` inside the desktop container |
| `polli-sandbox [create/install/install-menu/...]` | hosted Polli (E2B) sandbox over the Pollinations CLI and SSH |
| `freeflow [serve/status/install]` | pi-freeflow proxy without Pi/OMP |
| `turn serve/status/env/secret/credentials/path` | embedded STUN/TURN relay with TURN REST credentials |
| `cache [clear]`, `status`, `logo`, `--version` | runtime and cache inspection |
| `install`, `update`, `uninstall` | launcher installation and self-update |
| `upgrade`, `bootstrap`, `install/uninstall <pip args>` | Python package management |
| `-v <version> ...` | pin the Python `g4f` package |
| `-m <module> [args...]`, `script.py`, anything else | forwarded to the interpreter (`-m g4f` by default) |

Notes compared with `g4f-go`:

* The Rust launcher uses `G4F_PYTHON`, an existing launcher-managed runtime, or
  system Python. It never downloads CPython.
* The embedded TURN server serves UDP (`turn:` + `stun:`) with the same TURN
  REST secret and state file. The Rust `turn` crate has no TCP/TLS listener
  yet, so `--cert`/`--key`/`--tls-self-signed` are accepted but reported as
  unavailable; use coturn with `--legacy-upstream` if you need `turns:`.
* `polli-sandbox` embeds the generated assets from `g4f-go/polli/assets/` (or
  `bin/`) at build time, so an installed binary works without the checkout.
  `G4F_POLLI_ASSETS` overrides them for development.
* `g4f -m remote_desktop` adds `g4f-go/bundle` to `PYTHONPATH` and starts the
  embedded TURN relay automatically, just like `g4f-go`.

## Ported routes

| Route | Status |
| --- | --- |
| `GET /v1/models`, `GET /api/{provider}/models` | ✅ (cached for 5 min) |
| `GET /v1/providers`, `GET /v1/providers/{id}` | ✅ |
| `POST /v1/chat/completions`, `/api/{provider}/chat/completions`, `/api/{provider}/{model}/chat/completions`, `/raw/{p}/...`, `/custom/{p}/...` | ✅ streaming and non-streaming |
| `POST /v1/images/generations` (+ `/v1/images/generate`, `/v1/media/generate`, `/api/{p}/images/generations`) | ✅ |
| `POST /v1/responses`, `/api/{p}/responses` | ✅ non-streaming transform and streaming pass-through |
| `POST /v1/messages`, `/api/{p}/messages` | ✅ Anthropic-shaped response, streaming pass-through |
| `GET/POST /v1/models/{model}` | ✅ |
| `GET /api/{p}/quota`, `GET /api/{p}/health` | ✅ when the provider implements them |
| `POST /v1/audio/transcriptions`, `/api/{p}/audio/transcriptions`, `/api/markitdown` | ✅ MarkItDown and provider media paths |
| `POST /v1/audio/speech`, `/api/{p}/audio/speech` | ✅ base64/audio-file responses |
| `GET /text/{url}`, `GET /markitdown/{url}` | ✅ (needs the Python `markitdown` package) |
| `POST /v1/upload_cookies` | ✅ loopback-only when no API key is set |
| `GET /screenshot`, `GET /screenshot/{name}` | ✅ via the Python CDP session |
| `GET /api/logs`, `DELETE /api/logs`, `GET /api/logs/{id}/request-body`, `GET /logs` | ✅ bounded in-process request log |
| `GET/POST /mcp` | ✅ JSON-RPC MCP server from `g4f.mcp.server` |
| `/pa/providers`, `/pa/providers/{id}`, `/pa/files/{path}` | ✅ |
| `/v1/secret/conversations*`, `/v1/secret/request*` | ✅ per-user secret workspace |
| `/api/https://{url}` and `/api/http://{url}` | ✅ JSON-only CORS proxy with an allowlist |
| `/backend-api/v2/{version,models,models/{p},providers,conversation}` | ✅ the web GUI works, including file uploads |
| `/media/*`, `/images/*`, `/thumbnail/*` | ✅ |
| `/`, `/chat/*`, `/dist/*`, `/*.html` | ✅ |
| `/openapi.json`, `/docs`, `/api-docs`, `/redoc` | ✅ |
| `/health` | ✅ new |
| Sandbox/desktop domain-router and noVNC/remote-desktop WebSocket routes | ⏳ these belong to the sandbox image; the Rust launcher starts the same container, and `--legacy-upstream` forwards them to a Python server when needed |

## Bugs fixed during the port

The Rust version fixes these bugs from the Python version. The first two are also fixed in the Python code:

1. **Stop sequences leaked into streams.** When a stop word was found in the
   accumulated text but not in the current chunk, `find_stop` set the index to 0
   and sent the whole chunk. It also used the first stop in the list instead of
   the earliest match. Fixed in `g4f/client/helper.py` (with tests in
   `etc/unittest/test_find_stop.py`). The Rust stream also holds back
   `len(longest stop) - 1` bytes, so a stop word split across two chunks is
   never sent.
2. **GUI conversations were saved under the wrong provider.** The code read
   `ProviderInfo.provider`, which does not exist (the field is `name`), so
   retry/any providers saved conversation state under the wrong key. Fixed in
   `g4f/gui/server/api.py`, together with a mutable default argument
   (`tempfiles=[]`).
3. **`max_tokens` and the fallback usage counted chunks, not tokens.** A
   provider that streams one word per chunk was cut off at `max_tokens` words,
   and usage showed the number of chunks. Rust estimates tokens instead, and
   numbers the provider reports are always used when present.
4. **Provider finish reasons were lost** whenever tool calls were present (they
   were always replaced with `tool_calls`). Rust keeps `length` and other
   provider reasons.
5. **Stray `print()` calls in providers could corrupt output.** The worker sends
   its protocol on a private file descriptor, and `stdout` goes to `stderr`.
6. **Client disconnects did not cancel provider work.** Closing an SSE stream
   now cancels the Python task right away.
7. **API-key length checks were inconsistent** (`> 7` on one route, `> 8` on
   another). There is now one rule, and the server key is compared in constant
   time.
8. **SSRF via `media_url` uploads.** Private, loopback, link-local and
   `.local`/`.internal` hosts are rejected.
9. **The GUI cache could serve half-written files** when two first requests
   arrived at the same moment. Cache files are now written atomically, and an
   offline host falls back to the newest cached copy.

## The app (Android APK + desktop)

`apps/g4f-app` is a Tauri 2 app:

* **Rust core** (`src-tauri/src/lib.rs`): settings, chat history (saved
  atomically), networking, SSE streaming and cancellation, using `g4f-client`.
* **UI** (`ui/`): no framework and no build step. It has:
  * smooth message entrance animations, a typing indicator and a streaming cursor
  * a collapsible "Thinking..." panel with a shimmer while the model reasons
  * a drawer with swipe gestures, a searchable chat history and date groups
  * bottom sheets (drag to dismiss) for the model picker and settings
  * a send button that morphs into a stop button
  * syntax-highlighted code blocks with a copy button
  * dark, light and system themes, safe-area insets, `prefers-reduced-motion` support and haptics

The app connects to any gpt4free server, for example `g4f api` on your PC, the
existing G4F container app or a remote instance. Set the server under
**Settings → Server**.

```bash
cargo install tauri-cli --version "^2"
cd rust/apps/g4f-app/src-tauri
cargo tauri icon icons/g4f-icon.json   # desktop/bundle icons from ui/g4f.svg
cargo tauri dev                        # desktop
cargo tauri android init
cargo tauri icon icons/g4f-icon.json   # also writes the launcher icons into gen/android
cargo tauri android build --apk        # needs the Android SDK and NDK (NDK_HOME)
```

The icon source is `ui/g4f.svg`; `icons/g4f-icon.json` adds the padded Android
adaptive-icon foreground so the same mark is not clipped by the launcher mask.

CI (`.github/workflows/rust.yml`) builds and signs the APK and uploads it as the
`g4f-app-android` artifact. Set `ANDROID_KEYSTORE_BASE64`,
`ANDROID_KEYSTORE_PASSWORD` and `ANDROID_KEY_ALIAS` to sign with your own key.
Without them, CI signs with a throw-away key.

The older Java container app in `projects/android` is still there. It runs a
full Debian/PRoot environment, which the new app does not try to replace.

## Performance

The request path was profiled and optimised end to end:

| Area | Change |
| --- | --- |
| Bridge writes | One writer task per worker; callers push bytes into a channel (no lock held across I/O) and queued lines are coalesced into a single write + flush |
| Bridge hot path | The current writer is cached behind a plain mutex, so `request`/`cancel` never touch the async start-up lock, and cancelling never spawns a task |
| Bridge reads | 256 KiB read buffer, one reused line buffer, envelope parsed straight from bytes (borrowed `type` field) |
| Request encoding | Request lines are serialised directly instead of wrapping params in a new `Value` |
| Python worker | `orjson` when installed (falls back to `json`), output buffered and flushed once per event-loop iteration, stdin read by an asyncio pipe reader instead of a thread hop per line, cached MRO lookups |
| Formatter | `max_tokens` checks use an incremental char count (was O(n) per chunk, O(n²) per stream); chunks are moved instead of cloned; the completion id is built once; options are read without cloning the request body |
| Caches | Model/provider data is shared via `Arc`, cache misses are single-flight, and the final JSON of list endpoints is cached as bytes |
| Server | `TCP_NODELAY` on accepted sockets (streamed tokens are not delayed by Nagle), SSE frames serialised straight into a buffer, std mutexes instead of async ones for short critical sections |
| Build | fat LTO, and mimalloc as the global allocator for the `g4f` binary (not on Android/musl) |
| Providers | `OpenaiTemplate` fetches its model list in a thread on first use instead of blocking the worker's event loop |

Measured on the same machine before and after (release builds; load generator on the same host):

| Benchmark | Before | After |
| --- | --- | --- |
| Bridge round trips (`ping`, 64 concurrent) | 5.5k req/s | 75k req/s (`json`) / 116-145k req/s (`orjson`) |
| Bridge streaming (32 streams) | 57k chunks/s | 350k chunks/s (`json`) / 1.2M chunks/s (`orjson`) |
| Formatter, streaming with `max_tokens` (50k chunks) | 440 ms | 38 ms |
| Formatter, non-streaming with `max_tokens` (50k chunks) | 345 ms | 1.9 ms |
| `GET /v1/models` (64 concurrent) | 4.1k req/s | 66k req/s |
| `GET /v1/providers` | 6.0k req/s | 44k req/s |
| `GET /backend-api/v2/models` | 6.8k req/s | 30k req/s |
| `GET /health` | 56k req/s | 73k req/s |

Reproduce with:

```bash
pip install orjson                       # optional, recommended
cargo run --release -p g4f-bridge --example bridge_bench
cargo run --release -p g4f-core --example completion_bench
cargo run --release -p g4f-server --example http_bench -- http://127.0.0.1:1337/v1/models 20000 64
```

## Development

```bash
cd rust
cargo test --workspace     # unit tests + a bridge test against the real worker
cargo clippy --workspace --all-targets -- -D warnings
```
