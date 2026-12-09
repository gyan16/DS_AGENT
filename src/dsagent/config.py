"""Project configuration: model routing and budgets from config/models.yaml, keys from .env."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "models.yaml"


class ModelRoute(BaseModel):
    primary: str
    fallbacks: list[str] = Field(default_factory=list)

    @property
    def chain(self) -> list[str]:
        return [self.primary, *self.fallbacks]


class Budgets(BaseModel):
    max_llm_calls_per_run: int = 40
    max_tokens_per_run: int = 400_000
    max_code_retries: int = 3
    max_critic_rounds: int = 2      # times the Critic may send work back to Modeling
    max_output_tokens: int = 8192   # per LLM reply; long scripts must not be cut off
    sandbox_timeout_seconds: int = 120
    sandbox_memory: str = "2g"
    sandbox_cpus: float = 2


class AutoMLSettings(BaseModel):
    """AutoGluon reference baseline (automl.py)."""
    time_limit_s: int = 60          # AutoGluon fit time per CV fold
    presets: str = "medium_quality"
    memory: str = "4g"
    cpus: float = 2
    cache_dir: str = "runs/.automl_cache"


class TrackingSettings(BaseModel):
    """MLflow tracking (tracking.py). Empty uri = off."""
    mlflow_uri: str = "sqlite:///mlflow.db"
    experiment: str = "dsagent"


class AppConfig(BaseModel):
    default: ModelRoute
    roles: dict[str, ModelRoute] = Field(default_factory=dict)
    budgets: Budgets = Field(default_factory=Budgets)
    automl: AutoMLSettings = Field(default_factory=AutoMLSettings)
    tracking: TrackingSettings = Field(default_factory=TrackingSettings)

    def route_for(self, role: str | None = None) -> ModelRoute:
        """Model route for an agent role (e.g. "critic"); falls back to the default route."""
        return self.roles.get(role or "", self.default)


class Secrets(BaseSettings):
    """API keys. LiteLLM reads them from the environment; this only checks they exist."""

    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    gemini_api_key: str | None = None
    groq_api_key: str | None = None
    anthropic_api_key: str | None = None


def load_config(path: Path = DEFAULT_CONFIG) -> AppConfig:
    raw = yaml.safe_load(path.read_text())
    cfg = AppConfig(**raw)
    # e.g. tests and CI point tracking elsewhere (or turn it off with an empty value)
    if "DSAGENT_MLFLOW_URI" in os.environ:
        cfg.tracking.mlflow_uri = os.environ["DSAGENT_MLFLOW_URI"]
    return cfg
