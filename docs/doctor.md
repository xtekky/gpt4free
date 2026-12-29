# `g4f doctor` — installation diagnostics

Read-only health check for a g4f installation. Standard-library only,
so it also runs when the problem is a missing dependency; it creates
no directories, writes no files and makes no network requests.
Environment variables are reported by presence only — values, API keys
and proxy credentials never appear in the output.

## CLI

```bash
g4f doctor              # human-readable report
g4f doctor --json       # machine-readable report (same checks)
g4f doctor --providers  # also import every registered provider (slow)
g4f doctor --strict     # warnings also fail
```

Exit codes: `0` = no errors, `1` = errors found (or warnings with
`--strict`), `2` = invalid arguments. That makes it usable as a
preflight check in scripts and container health checks.

## What it checks

- **python** — Python version (g4f needs ≥ 3.10), implementation,
  executable, platform, and the resolved g4f version.
- **dependencies** — the core dependencies (`requests`, `aiohttp`,
  `brotli`, `pycryptodome`, `nest-asyncio2`) with installed versions.
  A missing core dependency is an error.
- **extras** — each optional extra (`api`, `gui`, `search`, `image`,
  `files`, `local`, `media`, `prompts`, `export`, `tray`, `tracing`,
  `wasmtime`, `duckduckgo`): installed, not installed (fine, info), or
  partially installed (warning, with the `pip install "g4f[<extra>]"` hint).
- **providers** — provider-registry sanity: count, duplicates, names
  colliding after normalization, overlap between the main and extra
  lists. With `--providers` every registered provider is imported and
  failures are listed (warning; some providers need optional deps).
- **environment** — presence (`set` / `empty` / `unset`) of the known
  `G4F_*` variables, including secrets such as `G4F_API_KEY` — presence
  only, never the value. See
  [environment-variables.md](environment-variables.md).
- **network** — proxy configuration presence (`G4F_PROXY`,
  `HTTP(S)_PROXY`, `ALL_PROXY`, `NO_PROXY`, both cases): scheme and
  whether credentials are embedded, never host or credentials.
  `G4F_CA_BUNDLE` / `SSL_CERT_FILE` are checked for file existence
  without printing the path. Also reports `node` / `git` on `PATH`.
- **paths** — config, cookies, cache, prompt-template and workspace
  (`G4F_DIR`) directories: existence and writability, plus free disk
  space on the config filesystem. Missing directories are info (they
  are created on first use), unwritable ones are warnings.

## JSON form

```json
{
  "ok": true,
  "summary": {"ok": 21, "info": 30, "warn": 0, "error": 0},
  "checks": [
    {"id": "python.version", "category": "python", "status": "ok",
     "message": "Python 3.12.3 (CPython)", "details": {"version": "3.12.3"}}
  ]
}
```

Each check has a stable `id`, a `category`, a `status`
(`ok` / `info` / `warn` / `error`), a human `message` and structured
`details`.
