from __future__ import annotations

"""Provider health scoring for the auto router.

Every provider attempt (success or failure, with its latency) feeds an
exponentially weighted moving average (EWMA), so recent behaviour counts
more than old behaviour and a provider that just started failing sinks in
the ranking immediately, while a recovered provider climbs back after a
few good calls.  The router (``ProviderRouter.rank``) uses the resulting
score as an ordering signal; the circuit breaker still handles hard
cooldowns.

Score is 0..100, higher is better.  Unknown providers score
``NEUTRAL_SCORE`` so they neither win nor lose against measured ones by
default.  Latency is scored on a log scale: ~200 ms is excellent, ~2 s is
mediocre, >= 20 s is terrible.  Error rate dominates: a provider failing
half its calls can never outrank a reliable one just by being fast.

Set ``G4F_DISABLE_HEALTH_SCORING`` to ``1``, ``true``, ``yes`` or ``on``
(case-insensitive) to disable scoring (score always neutral).
Tune responsiveness with ``G4F_HEALTH_ALPHA`` (0..1, default 0.3).
Bad scores go back to neutral with time, so the provider is tried again:
``G4F_HEALTH_HALF_LIFE`` is the time for half of the way in seconds
(default 1800, ``0`` turns this off).
"""

import math
import os
import threading
import time
from typing import Any, Iterable, Optional

NEUTRAL_SCORE = 50.0
#: Seconds after which a bad score is halfway back to neutral.
DEFAULT_HALF_LIFE = 1800.0


def _alpha() -> float:
    try:
        alpha = float(os.environ.get("G4F_HEALTH_ALPHA", "0.3"))
    except ValueError:
        return 0.3
    if not math.isfinite(alpha):
        return 0.3
    return min(1.0, max(0.01, alpha))


def _half_life() -> float:
    try:
        seconds = float(os.environ.get("G4F_HEALTH_HALF_LIFE", DEFAULT_HALF_LIFE))
    except ValueError:
        return DEFAULT_HALF_LIFE
    return seconds if math.isfinite(seconds) else DEFAULT_HALF_LIFE


def _disabled() -> bool:
    return os.environ.get("G4F_DISABLE_HEALTH_SCORING", "").lower() in (
        "1", "true", "yes", "on"
    )


class ProviderHealth:
    """EWMA latency/error stats per provider name.

    ``_stats[name]`` is a dict with ``latency_ms`` (EWMA, None until a
    timed sample), ``error_rate`` (EWMA 0..1), ``successes``, ``failures``
    and ``updated`` (wall clock of the last sample).
    """

    _stats: dict[str, dict[str, Any]] = {}
    _lock = threading.Lock()

    @classmethod
    def _entry(cls, name: str) -> dict[str, Any]:
        return cls._stats.setdefault(
            name,
            {
                "latency_ms": None,
                "error_rate": 0.0,
                "successes": 0,
                "failures": 0,
                "updated": 0.0,
            },
        )

    @classmethod
    def _record(
        cls, name: str, ok: bool, latency: Optional[float] = None
    ) -> None:
        if not name or _disabled():
            return
        alpha = _alpha()
        with cls._lock:
            entry = cls._entry(name)
            first = entry["successes"] + entry["failures"] == 0
            error = 0.0 if ok else 1.0
            entry["error_rate"] = (
                error if first else alpha * error + (1 - alpha) * entry["error_rate"]
            )
            # Non-finite latency would poison the EWMA and make the
            # stats payload invalid strict JSON (Infinity/NaN).
            if latency is not None and math.isfinite(latency) and latency >= 0:
                ms = latency * 1000.0
                entry["latency_ms"] = (
                    ms
                    if entry["latency_ms"] is None
                    else alpha * ms + (1 - alpha) * entry["latency_ms"]
                )
            entry["successes" if ok else "failures"] += 1
            entry["updated"] = time.time()

    @classmethod
    def record_success(cls, name: str, latency: Optional[float] = None) -> None:
        """Record a successful attempt; *latency* in seconds."""
        cls._record(name, True, latency)

    @classmethod
    def record_failure(cls, name: str, latency: Optional[float] = None) -> None:
        """Record a failed attempt; *latency* in seconds (time to fail)."""
        cls._record(name, False, latency)

    @classmethod
    def score(cls, name: str) -> float:
        """Health score 0..100 for *name* (neutral when unmeasured)."""
        if _disabled():
            return NEUTRAL_SCORE
        with cls._lock:
            entry = cls._stats.get(name)
            if entry is None or entry["successes"] + entry["failures"] == 0:
                return NEUTRAL_SCORE
            error_rate: float = entry["error_rate"]
            latency_ms: Optional[float] = entry["latency_ms"]
            age = max(0.0, time.time() - entry["updated"])
        # Reliability: 100 at 0% errors, 0 at 100% errors (quadratic so a
        # few percent of errors barely hurt but 50% is already bad).
        reliability = 100.0 * (1.0 - error_rate) ** 2
        if latency_ms is None:
            latency_score = NEUTRAL_SCORE
        else:
            # Log scale: 200ms -> 100, 2s -> 50, 20s -> 0.
            latency_score = 100.0 - 50.0 * math.log10(max(latency_ms, 1.0) / 200.0)
            latency_score = max(0.0, min(100.0, latency_score))
        # Latency only modulates reliability: failing fast is not healthy.
        score = reliability * (0.7 + 0.3 * latency_score / 100.0)
        half_life = _half_life()
        if score < NEUTRAL_SCORE and half_life > 0:
            # A provider with a bad score gets no more requests, so it could
            # never show that it works again: one failure was enough for that.
            score = NEUTRAL_SCORE - (NEUTRAL_SCORE - score) * 0.5 ** (age / half_life)
        return float(round(score, 2))

    @classmethod
    def order(cls, names: Iterable[str]) -> list[str]:
        """*names* sorted best-health first (stable for equal scores)."""
        return sorted(names, key=cls.score, reverse=True)

    @classmethod
    def _decorate(cls, name: str, entry: dict[str, Any]) -> dict[str, Any]:
        attempts = int(entry["successes"]) + int(entry["failures"])
        entry["attempts"] = attempts
        # Raw success share over all recorded attempts (the EWMA
        # ``error_rate`` is the recency-weighted counterpart).
        entry["success_rate"] = (
            round(entry["successes"] / attempts, 4) if attempts else None
        )
        if entry["latency_ms"] is not None:
            entry["latency_ms"] = round(float(entry["latency_ms"]), 1)
        entry["score"] = cls.score(name)
        return entry

    @classmethod
    def stats(cls, name: str) -> dict[str, Any]:
        """Stats for one provider; unmeasured providers report neutral.

        Always returns the same shape so API/debug callers do not need a
        special case for "no samples yet" (``measured`` says which).
        """
        with cls._lock:
            raw = cls._stats.get(name)
            entry = dict(raw) if raw is not None else None
        if entry is None:
            entry = {
                "latency_ms": None,
                "error_rate": 0.0,
                "successes": 0,
                "failures": 0,
                "updated": 0.0,
            }
        entry = cls._decorate(name, entry)
        entry["measured"] = entry["attempts"] > 0
        return entry

    @classmethod
    def snapshot(cls) -> dict[str, dict[str, Any]]:
        """Copy of all stats plus the computed score, for APIs/dashboards."""
        with cls._lock:
            stats = {name: dict(entry) for name, entry in cls._stats.items()}
        for name, entry in stats.items():
            cls._decorate(name, entry)
            entry["measured"] = entry["attempts"] > 0
        return stats

    @classmethod
    def stats_list(cls) -> list[dict[str, Any]]:
        """Measured providers as a list, best health score first."""
        rows = [
            {"provider": name, **entry} for name, entry in cls.snapshot().items()
        ]
        rows.sort(key=lambda row: (-float(row["score"]), str(row["provider"])))
        return rows

    @classmethod
    def reset(cls) -> None:
        with cls._lock:
            cls._stats.clear()
