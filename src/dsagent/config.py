"""Project configuration: model routing and budgets from config/models.yaml, keys from .env."""

from __future__ import annotations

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
    sandbox_timeout_seconds: int = 120
    sandbox_memory: str = "2g"
    sandbox_cpus: float = 2


class AppConfig(BaseModel):
    default: ModelRoute
    roles: dict[str, ModelRoute] = Field(default_factory=dict)
    budgets: Budgets = Field(default_factory=Budgets)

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
    return AppConfig(**raw)
