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
    with pytest.raises(AllModelsFailed):
        LLMClient(ROUTE, Budgets()).complete(MSG)


def test_call_budget_stops_run():
    client = LLMClient(ROUTE, Budgets(max_llm_calls_per_run=2), mock_response="ok")
    client.complete(MSG)
    client.complete(MSG)
    with pytest.raises(BudgetExceeded):
        client.complete(MSG)
