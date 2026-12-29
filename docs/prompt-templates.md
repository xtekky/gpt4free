# Prompt templates (optional addon)

Reusable prompt templates, opt-in and disabled by default. Nothing in
g4f imports this addon at startup and no template is ever applied to a
request automatically; it only runs when you render a template
explicitly. No API key, no network, no paid model involved.

## Install

```bash
pip install "g4f[prompts]"   # adds jinja2, imported lazily on render
```

Listing and showing templates also works without the extra; rendering
without it fails with the install hint above instead of a traceback.

## CLI

```bash
g4f prompt list
g4f prompt list --json
g4f prompt show summarize
g4f prompt render summarize --var text="Long text ..."
g4f prompt render translate --var language=German --var text="Hello"
g4f prompt render explain --var topic=DNS --var level=expert --out prompt.txt
g4f prompt render brainstorm --var-file vars.json   # {"topic": "...", "count": 5}
```

`--var KEY=VALUE` is repeatable and wins over `--var-file` on conflicts.
Variables are strict: a missing variable is an error, not an empty
string (variables with a `| default(...)` in the template are optional).

Built-in templates: `summarize`, `translate`, `explain`, `rewrite`,
`code-review`, `brainstorm`.

## Your own templates

Put files in `~/.g4f/prompts/` (or pass `--dir`): `<name>.md`,
`<name>.txt`, `<name>.j2` or `<name>.md.j2`. The file name is the
template name; a user file overrides a built-in of the same name.

```jinja
{# ~/.g4f/prompts/standup.md #}
Write my standup update from these notes.
Yesterday: {{ yesterday }}
Today: {{ today }}
{% if blockers is defined %}Blockers: {{ blockers }}{% endif %}
```

Templates use Jinja2 syntax (`{{ variable }}`, `{% if %}`, `{% for %}`)
rendered in Jinja's sandboxed environment, so templates cannot reach
Python internals (no dunder/attribute escapes).

## Python API

```python
from g4f.prompt_templates import list_templates, render_template

print([t.name for t in list_templates()])
prompt = render_template("summarize", {"text": long_text})
```
