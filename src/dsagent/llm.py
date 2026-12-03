"""LLM layer: every model call in the project goes through LLMClient.

- Provider-neutral (LiteLLM), so switching from free APIs to Claude is a config change.
- Falls back to the next model on rate limits / outages (free tiers hit these often).
- Counts calls and tokens per run and stops at the budget (plan: "cost and step budgets").
"""

from __future__ import annotations

import logging
import time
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


@dataclass
class UsageTracker:
    max_calls: int
    max_tokens: int
    calls: list[CallRecord] = field(default_factory=list)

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
        }


class LLMClient:
    def __init__(self, route: ModelRoute, budgets: Budgets, **default_kwargs: Any) -> None:
        self.route = route
        self.usage = UsageTracker(budgets.max_llm_calls_per_run, budgets.max_tokens_per_run)
        # e.g. mock_response="..." in tests, temperature, num_retries
        self.default_kwargs = default_kwargs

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
        for model in (route or self.route).chain:
            start = time.monotonic()
            try:
                response = litellm.completion(
                    model=model,
                    messages=messages,
                    tools=tools,
                    **{**self.default_kwargs, **kwargs},
                )
            except FALLBACK_ERRORS as exc:
                log.warning("Model %s unavailable (%s); trying next", model, type(exc).__name__)
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
                continue
            usage = getattr(response, "usage", None)
            self.usage.calls.append(
                CallRecord(
                    model=model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    latency_s=round(time.monotonic() - start, 3),
                    role=role,
                )
            )
            return response
        raise AllModelsFailed("; ".join(errors))
