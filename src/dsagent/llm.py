"""LLM layer: every model call in the project goes through LLMClient.

- Provider-neutral (LiteLLM), so switching from free APIs to Claude is a config change.
- Falls back to the next model on rate limits / outages (free tiers hit these often).
- Counts calls and tokens per run and stops at the budget (plan: "cost and step budgets").
- When every model is rate-limited at once (free tiers limit tokens per minute), waits for
  the window to reset and tries again, a bounded number of times.
- A model that answers with an auth / not-found / permission error is skipped for the rest
  of the run (a bad key on a fallback must not crash the run).
- Keeps a transcript of every call (messages, reply, finish reason) for the run record, and
  caps the reply length (`max_output_tokens`) so a model's default cap can't silently cut a
  script in half (credit-g, 2026-12-04: qwen stopped at exactly 2,048 tokens).
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import litellm

from dsagent.config import Budgets, ModelRoute

log = logging.getLogger(__name__)

# Errors that mean "this provider can't serve us right now, try the next one".
FALLBACK_ERRORS: tuple[type[Exception], ...] = (
    litellm.RateLimitError,
    litellm.ServiceUnavailableError,
    litellm.InternalServerError,
    litellm.APIConnectionError,
    litellm.Timeout,
)

# Errors that mean "this model will never work in this run": skip it from now on.
UNUSABLE_ERRORS: tuple[type[Exception], ...] = (
    litellm.AuthenticationError,
    litellm.NotFoundError,
    litellm.PermissionDeniedError,
)

RATE_LIMIT_WAITS = 4          # times to wait for a rate-limit window before giving up
MAX_WAIT_S = 65.0             # free tiers reset per minute
_RETRY_IN = re.compile(r"try again in (?:(\d+)m)?([\d.]+)s", re.IGNORECASE)


def suggested_wait(exc: Exception, attempt: int) -> float:
    """Seconds to wait after a rate limit: the provider's hint if it gives one, else backoff."""
    m = _RETRY_IN.search(str(exc))
    if m:
        wait = float(m.group(1) or 0) * 60 + float(m.group(2)) + 1.0
    else:
        wait = 10.0 * 2 ** attempt
    return min(wait, MAX_WAIT_S)


class BudgetExceeded(RuntimeError):
    """Raised before a call that would go over the run's LLM budget."""


class AllModelsFailed(RuntimeError):
    """Every model in the route failed with a fallback-able error."""


@dataclass
class CallRecord:
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    role: str | None = None
    truncated: bool = False  # the model stopped at the length limit


@dataclass
class UsageTracker:
    max_calls: int
    max_tokens: int
    calls: list[CallRecord] = field(default_factory=list)
    rate_limit_wait_s: float = 0.0
    skipped_models: dict[str, str] = field(default_factory=dict)  # model -> reason
    transcript: list[dict[str, Any]] = field(default_factory=list)  # every call, in full

    @property
    def total_tokens(self) -> int:
        return sum(c.prompt_tokens + c.completion_tokens for c in self.calls)

    def check(self) -> None:
        if len(self.calls) >= self.max_calls:
            raise BudgetExceeded(f"LLM call budget reached ({self.max_calls} calls)")
        if self.total_tokens >= self.max_tokens:
            raise BudgetExceeded(f"Token budget reached ({self.total_tokens}/{self.max_tokens})")

    def summary(self) -> dict[str, Any]:
        by_model: dict[str, int] = {}
        for c in self.calls:
            by_model[c.model] = by_model.get(c.model, 0) + 1
        return {
            "calls": len(self.calls),
            "total_tokens": self.total_tokens,
            "calls_by_model": by_model,
            "rate_limit_wait_s": round(self.rate_limit_wait_s, 1),
            "skipped_models": self.skipped_models,
            "truncated_replies": sum(c.truncated for c in self.calls),
        }


class LLMClient:
    def __init__(self, route: ModelRoute, budgets: Budgets, *,
                 sleep: Callable[[float], None] = time.sleep, **default_kwargs: Any) -> None:
        self.route = route
        self.usage = UsageTracker(budgets.max_llm_calls_per_run, budgets.max_tokens_per_run)
        self.sleep = sleep  # injectable so tests don't wait
        # e.g. mock_response="..." in tests, temperature, num_retries
        self.default_kwargs = {"max_tokens": budgets.max_output_tokens, **default_kwargs}

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        role: str | None = None,
        route: ModelRoute | None = None,
        **kwargs: Any,
    ) -> litellm.ModelResponse:
        """One chat completion, trying each model in the route in order."""
        self.usage.check()
        errors: list[str] = []
        for wait_round in range(RATE_LIMIT_WAITS + 1):
            rate_limited: list[Exception] = []
            for model in (route or self.route).chain:
                if model in self.usage.skipped_models:
                    continue
                start = time.monotonic()
                try:
                    response = litellm.completion(
                        model=model,
                        messages=messages,
                        tools=tools,
                        **{**self.default_kwargs, **kwargs},
                    )
                except UNUSABLE_ERRORS as exc:
                    log.warning("Model %s unusable (%s); skipping it for this run", model,
                                type(exc).__name__)
                    self.usage.skipped_models[model] = f"{type(exc).__name__}: {str(exc)[:200]}"
                    errors.append(f"{model}: {type(exc).__name__}")
                    continue
                except FALLBACK_ERRORS as exc:
                    log.warning("Model %s unavailable (%s); trying next", model,
                                type(exc).__name__)
                    errors.append(f"{model}: {type(exc).__name__}: {str(exc)[:300]}")
                    if isinstance(exc, litellm.RateLimitError):
                        rate_limited.append(exc)
                    continue
                usage = getattr(response, "usage", None)
                choice = response.choices[0]
                finish = getattr(choice, "finish_reason", None)
                if finish == "length":
                    log.warning("Model %s stopped at the length limit (role %s)", model, role)
                self.usage.calls.append(
                    CallRecord(
                        model=model,
                        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                        completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                        latency_s=round(time.monotonic() - start, 3),
                        role=role,
                        truncated=finish == "length",
                    )
                )
                self.usage.transcript.append({
                    "call": len(self.usage.calls), "role": role, "model": model,
                    "finish_reason": finish, "messages": messages,
                    "reply": getattr(choice.message, "content", None) or "",
                })
                return response
            # nothing answered: wait only if a usable model was rate-limited
            if not rate_limited or wait_round == RATE_LIMIT_WAITS:
                break
            wait = min(suggested_wait(e, wait_round) for e in rate_limited)
            log.warning("All models busy; waiting %.0fs for the rate limit to reset", wait)
            self.usage.rate_limit_wait_s += wait
            self.sleep(wait)
        raise AllModelsFailed("; ".join(errors[-6:]))
