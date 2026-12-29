# LiteLLM proxy service (optional, same port)

g4f can run the [LiteLLM](https://docs.litellm.ai/) proxy **in-process**,
mounted at `/litellm` on the g4f API port — no second process, no extra
port (not LiteLLM's usual 4000). It is an optional extra and off by
default; the g4f API works exactly as before without it.

## Install

```sh
pip install "g4f[litellm]"        # or: pip install "litellm[proxy]"
```

## Enable

```sh
G4F_LITELLM=1 g4f-api            # any truthy value; 0/false/no/off disables
```

Or name a standard LiteLLM proxy config (setting the path enables the
service on its own):

```sh
G4F_LITELLM_CONFIG=./litellm.yaml g4f-api
```

`LITELLM_CONFIG` is honoured as a fallback, and a `litellm.yaml` in the
g4f config directory (`~/.g4f` / `%APPDATA%\g4f`) is picked up when one
exists. Without a config file LiteLLM serves an empty model list and
routes by provider-prefixed model names using the usual provider
API-key environment variables (e.g. `OPENAI_API_KEY`).

Example `litellm.yaml`:

```yaml
model_list:
  - model_name: fast
    litellm_params:
      model: openai/gpt-4o-mini
  - model_name: private
    litellm_params:
      model: ollama/llama3.2
      api_base: http://localhost:11434

general_settings:
  master_key: sk-g4f-litellm        # clients send this key to /litellm

litellm_settings:
  drop_params: true
```

## Use (same port as g4f)

LiteLLM owns the public `/v1/*` routes on the g4f port; g4f is routed
through LiteLLM as its `g4f` custom provider, so any g4f model is
addressable as `g4f/<model>` (a `g4f/*` wildcard entry is added to the
config automatically unless yours already routes a `g4f/` model):

```sh
curl http://127.0.0.1:1337/v1/models \
  -H "Authorization: Bearer sk-g4f-litellm"

# a model from your litellm.yaml:
curl http://127.0.0.1:1337/v1/chat/completions \
  -H "Authorization: Bearer sk-g4f-litellm" -H "Content-Type: application/json" \
  -d '{"model": "fast", "messages": [{"role": "user", "content": "hi"}]}'

# any g4f model, answered by g4f itself behind LiteLLM:
curl http://127.0.0.1:1337/v1/chat/completions \
  -H "Authorization: Bearer sk-g4f-litellm" -H "Content-Type: application/json" \
  -d '{"model": "g4f/openai/gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]}'
```

The same routes also remain available under the `/litellm` prefix, and
LiteLLM's management paths (`/key/*`, `/user/*`, `/team/*`,
`/model/info`, `/spend/*`, …) are served at the root of the same port.
In the sandbox the hostname reaches LiteLLM at those same paths, on the
g4f port, instead of a separate LiteLLM process:

```
http://litellm.g4f.local/v1/models   ->  LiteLLM on http://127.0.0.1:<g4f-port>/v1/models
http://127.0.0.1:<g4f-port>/key/generate  ->  LiteLLM (management API, same route root)
```

Notes:

- While enabled, `/v1/*` on the plain host is LiteLLM (its model list,
  validation and keys), not g4f's own `/v1` API; g4f's non-`/v1` surface
  (GUI, `/api/*`, …) is unaffected. Disable the proxy to get g4f's `/v1`
  back.
- Requests are authenticated once. With a LiteLLM `master_key`, LiteLLM
  alone checks the requests it serves (master key and virtual keys), and
  `G4F_API_KEY` is neither needed nor accepted there; it keeps protecting
  the rest of g4f. LiteLLM's own public paths (e.g. its health checks)
  are then public. Without a `master_key` LiteLLM accepts anyone, so
  `G4F_API_KEY`, when set, protects its routes too.
- Virtual keys, users and budgets need PostgreSQL: set `DATABASE_URL`
  (`postgresql://user:password@host:5432/litellm`) or
  `general_settings.database_url`. g4f generates the Prisma client and
  creates the tables at the first start. If the database does not work,
  LiteLLM answers 503. Use Python 3.13 or older: on 3.14 importing the
  Prisma client takes minutes at every start.
- A `master_key` in the config file wins over `LITELLM_MASTER_KEY`.
- Paths that the g4f GUI or API also uses (`/chat/*`, `/files/*`, …) stay
  g4f's at the root; reach LiteLLM's under `/litellm` or `/v1`.
- The mounted surface is LiteLLM's proxy API (`/v1/chat/completions`,
  `/v1/models`, `/key/*`, `/user/*`, … under the `/litellm` prefix). The
  LiteLLM admin UI is served at the root, at `/ui/` (not under the
  `/litellm` prefix); signing in needs a `master_key`.
- A missing package or a broken config logs a warning and leaves the
  g4f API untouched; `/litellm/*` then answers 503
  (`litellm_unavailable`) instead of breaking startup.
- Without `G4F_LITELLM`, `litellm.g4f.local` keeps forwarding to a
  separate LiteLLM process on port 4000, as before.
