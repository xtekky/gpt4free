# gpt4free documentation

The public documentation is served from the **g4f.dev** checkout at
<https://g4f.dev/docs/>. The Markdown files in this directory are the source of
truth; `bin/publish-docs` copies them into `../g4f.dev/docs` and generates the
matching `.html` pages with the website's `docs/template.html`.

## Publishing

```bash
# Check whether the website checkout is up to date
bin/publish-docs --check

# Copy Markdown and render HTML into ../g4f.dev/docs
bin/publish-docs

# Remove pages that were published earlier but no longer exist here
bin/publish-docs --clean
```

The publisher is standard-library only and works offline. `README.md` is not
copied by default because the website owns its documentation hub; use
`--include-readme` to publish it as `index.html`. If the optional `g4f.dev`
checkout is not present, clone it first:

```bash
git clone --depth 1 https://github.com/gpt4free/g4f.dev.git ../g4f.dev
```

## Guides

- [Sandbox desktop](sandbox-desktop.md) — `g4f-go sandbox` launcher, start script,
  clipboard, scaling, app volume, user id, `G4F_API_KEY`, domain routing, tray
  and Polli install
- [Qwen Chat sessions and automatic token refresh](qwen-sessions.md)
- [API Route authenticated provider](api-route.md)
- [Ainestra Cloud authenticated provider](ainestra-cloud.md)
- [Browsing APIs, live feeds, triggers and notifications](browsing.md)
- [Custom model routing with `config.yaml`](config-yaml-routing.md)
- [Coding-agent harnesses & native APIs (Claude Code, Codex, Gemini, ...)](harnesses.md)
- [AnonDrop file drops (`bin/anondrop`)](anondrop.md)
- [Media provider (yt-dlp)](media-provider.md) — search, stream candidates with exact headers, download metadata
- [MarkItDown lite](markitdown-lite.md) — web pages, PDF, Office files, audio and videos to Markdown without `markitdown[all]`
- [Conversation export & usage stats (optional addon)](conversation-export.md) — `g4f[export]`, `g4f export` (md/txt/json/html), `g4f stats`
- [Prompt templates (optional addon)](prompt-templates.md) — `g4f[prompts]`, `g4f prompt list/show/render`, user templates in `~/.g4f/prompts/`
- [Installation diagnostics](doctor.md) — `g4f doctor`, `--json`, `--providers`, `--strict`
- `g4f tool` — helper scripts: `g4f tool commit` (AI commit message for the staged changes), `improve_code`, `md2html`; more in a source checkout
- [Provider health and fallback chain](provider-health.md) — health scoring, `GET /v1/providers/health`, `GET /v1/models/{model}/fallback`
- [Reasoning standardization](reasoning-standardization.md)
- [Android container app](android-container.md) — rootless Debian, optional desktop, in-app PTY terminal
- [Build workflow](build-workflow.md)
- [Environment variables](environment-variables.md) — every variable the
  Python package, Rust launcher and shell scripts read, with defaults
- [ARM64 build plan](arm64-build-plan.md)
- [AArch64 compatibility](aarch64-compatibility.md)
