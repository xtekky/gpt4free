# Coding-agent harnesses & native APIs

Point any supported coding agent ("harness") at a g4f server and route it to
models from **any** g4f provider. g4f speaks each harness's native wire format,
so streaming, tool use and interleaved thinking keep working end to end.

## Supported harnesses

| Harness | id | API used | How it is wired |
|---------|----|----------|-----------------|
| Claude Code | `claude` (alias `claude-code`) | Anthropic Messages | `ANTHROPIC_BASE_URL`, `ANTHROPIC_DEFAULT_*_MODEL` |
| Codex | `codex` | OpenAI Responses | `-c model_providers.g4f={... wire_api="responses"}` / `~/.codex/config.toml` |
| Pi | `pi` | OpenAI Chat Completions | `~/.pi/agent/models.json` |
| OpenCode | `opencode` | OpenAI Chat Completions | `OPENCODE_CONFIG_CONTENT` / `opencode.json`, tools from the g4f MCP server |
| Cline | `cline` | OpenAI Chat Completions | "OpenAI Compatible" provider settings |
| Hermes | `hermes` | OpenAI Chat Completions | `~/.hermes/config.yaml`, `OPENAI_BASE_URL` |
| DeepSeek Harness | `deepseek` | OpenAI Chat Completions | `DEEPSEEK_BASE_URL`, `OPENAI_BASE_URL` |
| Grok Build | `grok-build` | OpenAI Chat Completions | `GROK_BASE_URL`, `XAI_BASE_URL` |
| Muse Code | `muse-code` | OpenAI Chat Completions | `MUSE_BASE_URL`, `OPENAI_BASE_URL` |
| Aider | `aider` | OpenAI Chat Completions | `--openai-api-base`, `--model openai/<model>` |
| Antigravity CLI | `antigravity` | Gemini generateContent | `GOOGLE_GEMINI_BASE_URL`, `GEMINI_API_KEY` |
| VS Code Chat | `vscode` | OpenAI Chat Completions | `github.copilot.chat.customOAIModels` in settings.json |

## Quick start

```bash
# 1. Start the server
g4f api --port 1337

# 2. List harnesses
g4f harness list

# 3. Print the setup for a harness (env vars, command, config files)
g4f harness codex --model GeminiCLI:gemini-3-pro-preview

# 4. ...or launch it directly with everything wired up
g4f harness claude --opus Pollinations:openai --haiku Ollama:qwen3 --run
g4f harness aider --model Ollama:qwen3-coder --run -- --no-auto-commits
```

Options:

| Option | Description |
|--------|-------------|
| `--server URL` | g4f server (default `http://localhost:1337`, or `$G4F_SERVER`) |
| `--model / -m` | Model, optionally `Provider:model` |
| `--provider / -p` | Pin every request to one provider (uses `/api/{provider}/...`) |
| `--fable/--opus/--sonnet/--haiku` | Claude Code tier routes |
| `--api-key` | g4f server key (`$G4F_API_KEY`) |
| `--tools g4f\|sandbox\|native` | OpenCode: where the agent's tools come from (see below; `$G4F_HARNESS_TOOLS`) |
| `--print` (default), `--json`, `--run` | Print setup, print JSON plan, or launch |
| `--write-config` | Write the harness config files (existing files are backed up to `*.bak`) |
| `--shell powershell` | Print `$env:` assignments instead of `export` |
| `-- ARGS` | Everything after `--` is passed to the harness |

## OpenCode: tools from the g4f MCP server

`g4f harness opencode` replaces OpenCode's built-in tools with the g4f MCP
server's (`g4f_*` tools: `file_read`, `file_write`, `replace_string_in_file`,
`apply_patch`, `file_search_glob`, `grep_search`, `file_list`,
`fetch_webpage`, `web_search`, plus search, browser, image and Python tools).

| `--tools` | MCP server | Shell |
|-----------|------------|-------|
| `g4f` (default) | `g4f mcp` over stdio, working in the directory OpenCode was opened in (`G4F_DIR={env:PWD}`) | OpenCode's own on a normal host; g4f `shell_execute` in a sandbox (the harness writes the explicit `G4F_MCP_SHELL=1` opt-in into the local MCP server's environment) or when `G4F_MCP_SHELL=1` is set |
| `sandbox` | The server's `/mcp` (`--server`), e.g. the sandbox container: tools run there, in its workspace | g4f `shell_execute` when that server offers it (`GET /mcp`), else OpenCode's own |
| `native` | none | OpenCode's own tools, unchanged |

OpenCode 2 gets the server under `mcp.servers` with `codemode: false` (the
tools are called directly) and `permissions` rules that deny the replaced
built-ins (`read`, `write`, `edit`, `patch`, `glob`, `grep`, `list`,
`webfetch`, `websearch`, and `shell` when replaced). OpenCode 1 gets the flat
`mcp` map and a `tools` on/off map instead; the installed version is detected
with `opencode --version`.

Inside the sandbox, `sandbox-cli opencode` sets the same configuration up
(`G4F_OPENCODE_TOOLS=native` keeps OpenCode's own tools). Permission rules of
your own in `OPENCODE_CONFIG_CONTENT` are kept after these and still win.

## Choosing models and providers

Any model name a harness sends is resolved in this order:

1. **Aliases** – `G4F_MODEL_ALIASES` (JSON object) or `model_aliases:` in `config.yaml`.
2. **Claude Code tiers** – names containing `fable`, `opus`, `sonnet` or `haiku`
   use `G4F_CLAUDE_<TIER>_MODEL` (+ optional `G4F_CLAUDE_<TIER>_PROVIDER`) or
   the `claude_code:` section of `config.yaml`.
3. **`Provider:model`** – e.g. `Pollinations:openai`, `GeminiCLI:gemini-3-pro-preview`.
   The prefix is only treated as a provider when it is a known g4f provider,
   so model ids such as `llama3:8b` pass through unchanged.
4. Anything else is routed by g4f's normal model resolution (`config.yaml`
   `models:` routes, `auto`, etc.).

A provider in the URL (`/api/{provider}/...`), the request body (`"provider"`)
or the `X-Provider` header always wins over a provider from a route.

### Claude Code: route Fable, Opus, Sonnet and Haiku

Client side (what Claude Code requests):

```bash
export ANTHROPIC_BASE_URL=http://localhost:1337
export ANTHROPIC_AUTH_TOKEN=g4f
export ANTHROPIC_DEFAULT_OPUS_MODEL=GeminiCLI:gemini-3-pro-preview
export ANTHROPIC_DEFAULT_SONNET_MODEL=Pollinations:openai
export ANTHROPIC_DEFAULT_HAIKU_MODEL=Ollama:qwen3
claude
```

Server side (Claude Code keeps sending its own model names):

```yaml
# ~/.config/g4f/cookies/config.yaml
claude_code:
  fable:  "GeminiCLI:gemini-3-pro-preview"
  opus:   { provider: "Antigravity", model: "claude-opus-4-5" }
  sonnet: "Pollinations:openai"
  haiku:  "my-fast-route"           # a route defined under models:

model_aliases:
  gpt-5-codex: "Ollama:qwen3-coder"
```

or with environment variables: `G4F_CLAUDE_OPUS_MODEL=gemini-3-pro-preview G4F_CLAUDE_OPUS_PROVIDER=GeminiCLI`.
Inspect the effective routes at `GET /v1/harness/routes`.

## Use The API Directly

The same server exposes four APIs. Each one accepts models from any provider
and streams in its own native format.

| API | Endpoint | Streaming format |
|-----|----------|------------------|
| Anthropic Messages | `POST /v1/messages` (+ `/v1/messages/count_tokens`) | `message_start`, `content_block_*` (`thinking_delta`, `text_delta`, `input_json_delta`), `message_delta`, `message_stop` |
| OpenAI Chat Completions | `POST /v1/chat/completions` | `chat.completion.chunk` |
| OpenAI Responses | `POST /v1/responses` (`previous_response_id`, `DELETE /v1/responses/{id}`) | `response.created`, `response.output_item.*`, `response.output_text.delta`, `response.reasoning_summary_text.delta`, `response.function_call_arguments.delta`, `response.completed` |
| Gemini | `POST /v1beta/models/{model}:generateContent`, `:streamGenerateContent` (`?alt=sse` or JSON array), `:countTokens`, `GET /v1beta/models` | `GenerateContentResponse` chunks with `thought` and `functionCall` parts |

Prefix any path with `/api/{provider}` to pin a provider, e.g.
`/api/GeminiCLI/v1/messages` or `/api/Ollama/v1beta/models/qwen3:generateContent`.

Authentication: when the server runs with `--g4f-api-key`, send the key as
`Authorization: Bearer`, `g4f-api-key`, `x-api-key` (Anthropic),
`x-goog-api-key` or `?key=` (Gemini). Other tokens longer than 8 characters
are forwarded to the provider as its API key.

### Anthropic Messages

```bash
curl -N http://localhost:1337/v1/messages \\
  -H 'content-type: application/json' \\
  -d '{"model": "GeminiCLI:gemini-3-pro-preview", "max_tokens": 1024, "stream": true,
       "thinking": {"type": "enabled", "budget_tokens": 4000},
       "tools": [{"name": "get_weather", "input_schema": {"type": "object",
                  "properties": {"city": {"type": "string"}}}}],
       "messages": [{"role": "user", "content": "Weather in Kyiv?"}]}'
```

```python
import anthropic
client = anthropic.Anthropic(base_url="http://localhost:1337", api_key="g4f")
msg = client.messages.create(model="Pollinations:openai", max_tokens=512,
                             messages=[{"role": "user", "content": "Hello"}])
print(msg.content[-1].text)
```

### OpenAI Chat Completions

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:1337/v1", api_key="g4f")
print(client.chat.completions.create(model="auto",
      messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)
```

### OpenAI Responses

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:1337/v1", api_key="g4f")
first = client.responses.create(model="auto", input="Pick a number")
second = client.responses.create(model="auto", input="Double it",
                                 previous_response_id=first.id)
print(second.output_text)
```

### Gemini

```bash
curl -N "http://localhost:1337/v1beta/models/auto:streamGenerateContent?alt=sse" \\
  -H 'content-type: application/json' \\
  -d '{"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}'
```

```python
from google import genai
client = genai.Client(api_key="g4f", http_options={"base_url": "http://localhost:1337"})
print(client.models.generate_content(model="auto", contents="Hello").text)
```

## Translation details

- **Tools**: Anthropic `tools`/`tool_use`/`tool_result`, Responses
  `function`/`function_call`/`function_call_output` (and `custom` tools) and Gemini
  `functionDeclarations`/`functionCall`/`functionResponse` are mapped to OpenAI
  tool calls and back. Streamed argument fragments are re-emitted as
  `input_json_delta` / `function_call_arguments.delta`; Gemini receives whole
  `functionCall` parts once the arguments are complete. Providers without native
  tool support fall back to g4f tool emulation automatically.
- **Thinking**: provider reasoning is emitted as Anthropic `thinking` blocks,
  Responses `reasoning` items or Gemini `thought` parts. When reasoning arrives
  between text or tool calls, a new block/item is opened in order (interleaved
  thinking). Anthropic `thinking.budget_tokens`, Responses `reasoning.effort` and
  Gemini `thinkingConfig` map to g4f `reasoning_effort`.
- **Usage**: provider usage is reported when available, otherwise estimated.
- **Errors** are returned in each API's native error shape, also mid-stream
  (`event: error`, `response.failed`, Gemini `error` chunk).
