"""LLM layer tests. No network and no API quota: LiteLLM mock responses / monkeypatching."""

import litellm
import pytest

from dsagent.config import Budgets, ModelRoute, load_config
from dsagent.llm import AllModelsFailed, BudgetExceeded, LLMClient

ROUTE = ModelRoute(primary="gemini/primary-model", fallbacks=["groq/fallback-model"])
MSG = [{"role": "user", "content": "hi"}]


def test_config_loads():
    cfg = load_config()
    assert cfg.default.primary.split("/")[0] in {"gemini", "groq", "anthropic"}
    assert cfg.budgets.max_critic_rounds >= 1
    assert cfg.route_for("critic") == cfg.default  # no role override yet


def test_mock_completion_records_usage():
    client = LLMClient(ROUTE, Budgets(), mock_response="hello")
    resp = client.complete(MSG, role="profiler")
    assert resp.choices[0].message.content == "hello"
    assert client.usage.summary()["calls_by_model"] == {"gemini/primary-model": 1}


def test_falls_back_on_rate_limit(monkeypatch):
    real = litellm.completion

    def fake(model, **kw):
        if model.startswith("gemini/"):
            raise litellm.RateLimitError("quota", llm_provider="gemini", model=model)
        return real(model=model, mock_response="from groq", **kw)

    monkeypatch.setattr(litellm, "completion", fake)
    client = LLMClient(ROUTE, Budgets())
    resp = client.complete(MSG)
    assert resp.choices[0].message.content == "from groq"
    assert client.usage.calls[0].model == "groq/fallback-model"


def test_all_models_failed(monkeypatch):
    def fake(model, **kw):
        raise litellm.RateLimitError("quota", llm_provider="x", model=model)

    monkeypatch.setattr(litellm, "completion", fake)
    waits = []
    client = LLMClient(ROUTE, Budgets(), sleep=waits.append)
    with pytest.raises(AllModelsFailed):
        client.complete(MSG)
    assert len(waits) == 4  # waited for the rate limit a bounded number of times
    assert client.usage.summary()["rate_limit_wait_s"] == sum(waits)


def test_waits_for_rate_limit_then_succeeds(monkeypatch):
    real, calls = litellm.completion, []

    def fake(model, **kw):
        calls.append(model)
        if len(calls) <= 2:  # both models busy on the first pass
            raise litellm.RateLimitError("Rate limit reached. Please try again in 7.5s.",
                                         llm_provider="groq", model=model)
        return real(model=model, mock_response="ok", **kw)

    monkeypatch.setattr(litellm, "completion", fake)
    waits = []
    client = LLMClient(ROUTE, Budgets(), sleep=waits.append)
    assert client.complete(MSG).choices[0].message.content == "ok"
    assert waits == [8.5] and calls == ["gemini/primary-model", "groq/fallback-model",
                                        "gemini/primary-model"]


def test_bad_key_model_is_skipped_for_the_run(monkeypatch):
    real, calls = litellm.completion, []

    def fake(model, **kw):
        calls.append(model)
        if model.startswith("gemini/"):
            raise litellm.AuthenticationError("API key not valid", llm_provider="gemini",
                                              model=model)
        return real(model=model, mock_response="from groq", **kw)

    monkeypatch.setattr(litellm, "completion", fake)
    client = LLMClient(ROUTE, Budgets())
    client.complete(MSG)
    client.complete(MSG)
    assert calls == ["gemini/primary-model", "groq/fallback-model", "groq/fallback-model"]
    assert "gemini/primary-model" in client.usage.summary()["skipped_models"]


def test_suggested_wait():
    from dsagent.llm import suggested_wait

    assert suggested_wait(Exception("Please try again in 1m2.5s."), 0) == 63.5
    assert suggested_wait(Exception("slow down"), 1) == 20.0
    assert suggested_wait(Exception("try again in 10m0s"), 0) == 65.0


def test_call_budget_stops_run():
    client = LLMClient(ROUTE, Budgets(max_llm_calls_per_run=2), mock_response="ok")
    client.complete(MSG)
    client.complete(MSG)
    with pytest.raises(BudgetExceeded):
        client.complete(MSG)


def test_transcript_and_output_cap(monkeypatch):
    real, seen = litellm.completion, {}

    def fake(model, **kw):
        seen.update(kw)
        resp = real(model=model, mock_response="half a scr", **kw)
        resp.choices[0].finish_reason = "length"
        return resp

    monkeypatch.setattr(litellm, "completion", fake)
    client = LLMClient(ROUTE, Budgets(max_output_tokens=1234))
    client.complete(MSG, role="coder")
    assert seen["max_tokens"] == 1234  # a model's own (lower) default can't cut the reply
    entry = client.usage.transcript[0]
    assert entry["role"] == "coder" and entry["messages"] == MSG
    assert entry["reply"] == "half a scr" and entry["finish_reason"] == "length"
    assert client.usage.calls[0].truncated
    assert client.usage.summary()["truncated_replies"] == 1
