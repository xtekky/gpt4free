# Ainestra Cloud

Ainestra Cloud requires an API key. Create one at [Ainestra Cloud](https://ainestracloud.com),
then pass it to the client or set `AINESTRACLOUD_API_KEY` (the g4f provider-name convention).

```python
import os

from g4f.client import Client
from g4f.Provider import AinestraCloud

key = os.environ["AINESTRACLOUD_API_KEY"]
models = AinestraCloud.get_models(api_key=key, timeout=20)
print(list(models))

client = Client(provider=AinestraCloud, api_key=key)
response = client.chat.completions.create(
    model="deepseek-v4-pro",  # Example: choose an available OpenAI-compatible chat model from your catalog.
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

Use bare OpenAI-compatible chat model IDs (such as `deepseek-v4-pro`, `gpt-5.6-sol`, `glm-5.2`,
or `kimi-k3`) or multi-group `<route_slug>/<model>` IDs returned by your authenticated catalog.
Streaming uses `stream=True` with the standard client interface.

The authenticated `/v1/models` catalog depends on your key's group permissions and can include
non-chat media models, so pick a chat model for `chat.completions`. You can also inspect public
reference pricing without a key at `https://api.ainestracloud.com/api/v1/pricing/public`.

Requests and prompts are sent to `https://api.ainestracloud.com/v1`.
See the [Ainestra Cloud documentation](https://docs.ainestracloud.com/en/getting-started/overview/)
for endpoint, authentication, and multi-group routing details.

## Homepage checks

Run the live homepage test without an API key:

```bash
python -m etc.testing.test_provider_urls AinestraCloud
```
