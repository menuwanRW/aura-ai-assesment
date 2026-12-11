"""Central configuration (12-factor: everything overridable via environment / .env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()  # LangSmith SDK reads os.environ directly, so .env must be exported


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    bank_name: str = "Aurora Commercial Bank"
    assistant_name: str = "Aura"

    # LLM
    llm_provider: str = "anthropic"  # anthropic | openai | mock
    llm_model: str = "claude-sonnet-5-5"  # reasoning-heavy steps (answering, planning)
    llm_fast_model: str = "claude-haiku-5-5"  # routing, tool selection, RLM sub-calls
    llm_timeout_s: float = 45.0
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "" 

    # Retrieval
    pinecone_api_key: str = ""
    pinecone_index: str = "aurora-kb"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    embed_model: str = "multilingual-e5-large"
    hybrid_alpha: float = 0.6  # 1.0 = dense only, 0.0 = sparse only
    retrieval_timeout_s: float = 12.0

    # Security / limits
    jwt_secret: str = "change-me"
    jwt_ttl_s: int = 3600
    rate_limit_capacity: int = 10
    rate_limit_refill_per_s: float = 0.2
    tool_timeout_s: float = 15.0

    # RLM budgets
    rlm_max_depth: int = 2
    rlm_max_llm_calls: int = 12
    rlm_max_searches: int = 10
    rlm_batch_size: int = 4
    rlm_plan_timeout_s: float = 120.0

    data_dir: str = "data"

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p


@lru_cache
def get_settings() -> Settings:
    return Settings()
