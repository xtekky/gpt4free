# Provider health and fallback chain

The auto router scores every provider attempt (success/failure and
latency) with an exponentially weighted moving average, so a provider
that just started failing sinks in the ranking immediately and a
recovered one climbs back after a few good calls. The score is
0–100 (higher is better); unmeasured providers score a neutral 50.
The circuit breaker still handles hard cooldowns after repeated
failures.

Tuning (see [environment variables](environment-variables.md)):

- `G4F_HEALTH_ALPHA` — EWMA smoothing factor, clamped to 0.01–1
  (default `0.3`); higher reacts faster to recent results.
- `G4F_HEALTH_HALF_LIFE` — seconds after which a bad score is halfway back
  to neutral, so the provider is tried again (default 1800, `0` turns it off)
- `G4F_DISABLE_HEALTH_SCORING` — disable scoring (every provider
  scores neutral).

## API endpoints

Both endpoints are read-only and offline: they report in-memory state
from attempts this process has served and never probe an upstream, so
they are empty/neutral until traffic has run.

### `GET /v1/providers/health`

Aggregate health per measured provider (best score first): attempts,
successes/failures, raw `success_rate`, EWMA `latency_ms` and
`error_rate`, the computed `score`, and the circuit-breaker state.
Providers with breaker failures but no health samples (for example
auth failures) are included with `measured: false`. For a live
upstream probe of one provider use `GET /api/{provider}/health`
instead.

### `GET /v1/models/{model}/fallback`

Why a model would pick or skip each provider: the ordered
auto-fallback chain from the static model map, ranked by the same
router logic a request uses (breaker availability, health bucket,
auth readiness, tool support), with a human-readable reason per
provider. `chain[0]` has `status: "selected"`, the rest are
fallbacks in try order; filtered-out candidates (not working,
ignored, duplicate, load failure) are listed under `skipped` with
their reason. Cooling-down providers stay in the chain, last.

Query parameters:

- `tools=true` — rank as a request with native tool support would.
- `ignored=Foo,Bar` — provider names to treat as ignored
  (whitespace around names is tolerated).

`auto`/`default` use the default provider set, and model aliases are
resolved (`resolved_model`). A model outside the static map returns
404 with `found: false` and an explanation — a real request may
still find providers via live catalogue discovery, which this
endpoint deliberately does not perform. Only the auth *source* is
reported, never a key.
