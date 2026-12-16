# Providers from issue #3547

Six of the services requested in
[#3547](https://github.com/xtekky/gpt4free/issues/3547) have a public,
documented API and are implemented as OpenAI-compatible providers.
The rest are login-walled chat UIs, paid-only gateways without a free
tier, or already covered (DuckDuckGo for duck.ai, MiniMax/HailuoAI,
GLM); see the issue discussion for the per-service assessment.

## AIHorde (no signup)

[AI Horde](https://aihorde.net) is crowdsourced inference on volunteer
workers. Its OpenAI-compatible front at `https://oai.aihorde.net/v1`
accepts the documented anonymous key `0000000000` (lowest queue
priority); a registered key raises priority. **Prompts are processed
on community members' machines** — do not send private content. The
provider is not active by default, so it is never picked automatically.
The model catalogue is whatever workers currently host and is fetched
live.

```python
from g4f.client import Client
from g4f.Provider import AIHorde

client = Client(provider=AIHorde)  # anonymous; or api_key="<your horde key>"
response = client.chat.completions.create(
    model=AIHorde.default_model,
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

## Requesty, BlazeAPI, AIHubMix, ZenMux, VoidAI (API key, free tier)

OpenAI-compatible gateways that need a user API key; each has a free
tier at the time of writing (Requesty: zero-priced models, 200
requests/day; BlazeAPI: daily credits on the free endpoint; AIHubMix:
account credits; ZenMux: zero-priced models in its public catalogue,
the default is one of them; VoidAI: 125,000 free credits/day, and its
public catalogue marks the models the free plan may use). Their model
catalogues are public, so `get_models()` works without a key;
generation requires one, passed to the client or set as
`REQUESTY_API_KEY`, `BLAZEAPI_API_KEY`, `AIHUBMIX_API_KEY`,
`ZENMUX_API_KEY` or `VOIDAI_API_KEY`.

```python
import os
from g4f.client import Client
from g4f.Provider import Requesty

client = Client(provider=Requesty, api_key=os.environ["REQUESTY_API_KEY"])
response = client.chat.completions.create(
    model=Requesty.default_model,  # a zero-priced route
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

`BlazeAPI` targets the free base URL `https://api.blazeapi.org/free/v1`
(not the paid catalogue); `AIHubMix` uses `https://aihubmix.com/v1`
with the provider's `auto` route as default model.

`ZenMux` uses `https://zenmux.ai/api/v1`; `VoidAI` uses
`https://api.voidai.app/v1` with `gpt-4o-mini` (a free-plan model) as
default.
