# Conversation export & usage stats (optional addon)

Export stored conversations and see local usage stats. Opt-in and
disabled by default: nothing is recorded, exported or sent anywhere by
this addon; it only reads files when you run it. No API key, no
network, no paid model involved.

## Install

```bash
pip install "g4f[export]"   # adds rich, only for `g4f stats --format rich`
```

Export (all formats) and text/JSON stats are standard-library only and
work without the extra.

## Input

By default both commands read the existing opt-in request store
(`.requests/*.jsonl` in the cache dir), which only contains requests
you explicitly stored with `store_request=True` or
`G4F_STORE_REQUESTS=1`. You can also pass JSONL/JSON files or
directories — plain conversation JSON (a list of messages, or
`{"messages": [...]}`) is accepted too.

## Export

```bash
g4f export --format md --out chats.md
g4f export --format html --out chats.html
g4f export path/to/2026-12-27.jsonl --format json
g4f export --format txt --no-reasoning
```

Formats: `md`, `txt`, `json`, `html` (standalone file, no scripts or
external assets; message content is escaped). Each record becomes one
conversation: its messages plus the stored response.

## Usage stats

```bash
g4f stats
g4f stats --format json
g4f stats --format rich     # needs the g4f[export] extra
g4f stats ~/.g4f/cache/.requests/
```

Aggregates request/error counts, prompt/completion/total tokens (from
the stored `usage`, when present), duration, and a per-provider /
per-model breakdown. Records without usage still count as requests.

## Python API

```python
from pathlib import Path
from g4f.conversation_export import export_records, load_records, usage_stats

result = load_records([Path("~/.g4f/cache/.requests").expanduser()])
print(export_records(result.records, format="md"))
print(usage_stats(result.records)["by_model"])
```
