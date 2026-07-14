"""
Central configuration for AgentDesk.

BYOK (Bring Your Own Key): every value here is read from the environment /
.env file at runtime. No API key is ever hardcoded or committed. If a key
required by the selected LLM_PROVIDER is missing, `get_settings()` raises a
clear error rather than silently failing later inside an LLM call.
"""
from functools import lru_cache
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",
                                       extra="ignore")

    # --- LLM (BYOK) ---
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    llm_model: str = "claude-sonnet-4-5"
    anthropic_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None

    # --- Database ---
    database_url: str = "postgresql://agentdesk:agentdesk@localhost:5432/agentdesk"

    # --- Retrieval ---
    embedding_model: str = "all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    hybrid_alpha: float = 0.6   # weight on vector score vs. keyword score
    top_k: int = 8              # candidates pulled per retrieval path
    rerank_top_n: int = 4       # final chunks kept after reranking

    def validate_llm_key(self) -> None:
        """Raise a clear, actionable error if the BYOK key is missing."""
        if self.llm_provider == "anthropic" and not self.anthropic_api_key:
            raise RuntimeError(
                "LLM_PROVIDER is 'anthropic' but ANTHROPIC_API_KEY is not set. "
                "Add your own key to .env (see .env.example). AgentDesk does "
                "not ship or store any API key on your behalf."
            )
        if self.llm_provider == "openai" and not self.openai_api_key:
            raise RuntimeError(
                "LLM_PROVIDER is 'openai' but OPENAI_API_KEY is not set. "
                "Add your own key to .env (see .env.example)."
            )


@lru_cache
def get_settings() -> Settings:
    return Settings()
