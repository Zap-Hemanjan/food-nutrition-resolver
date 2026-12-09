from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    usda_api_key: str = "DEMO_KEY"
    usda_cache_path: str | None = "data/usda_cache.json"
    usda_offline: bool = False
    usda_max_calls: int = 300
    usda_quota_reserve: int = 25
    fatsecret_client_id: str | None = None
    fatsecret_client_secret: str | None = None
    fatsecret_scope: str = "basic"
    nutritionix_app_id: str | None = None
    nutritionix_app_key: str | None = None
    spoonacular_api_key: str | None = None
    edamam_app_id: str | None = None
    edamam_app_key: str | None = None
    edamam_account_user: str | None = None
    chain_provider_order: list[str] = field(
        default_factory=lambda: ["fatsecret", "nutritionix", "spoonacular", "edamam"]
    )
    local_db_path: str = "data/chain_items.db"
    chain_data_dir: str = "data/chains"
    llm_provider: str = "auto"  # auto | anthropic | bedrock | finetuned | local | none
    llm_model: str = "claude-sonnet-5-5"
    local_model_path: str = "models/decomposer.joblib"
    training_data_dir: str = "data/training"
    anthropic_key_set: bool = False
    finetuned_backend: str = "transformers"  # transformers | openai
    finetuned_model: str | None = None  # model dir (transformers) or served model name (openai)
    finetuned_base_url: str | None = None  # OpenAI-compatible server, e.g. vLLM http://localhost:8001/v1
    finetuned_api_key: str | None = None
    retrieval_first_min_similarity: float = 0.6
    aws_region: str = "us-east-1"
    http_timeout: float = 10.0

    @classmethod
    def from_env(cls) -> Settings:
        load_dotenv()
        order = _env("CHAIN_PROVIDER_ORDER")
        llm_provider = (_env("LLM_PROVIDER", "auto") or "auto").lower()
        return cls(
            usda_api_key=_env("USDA_API_KEY", "DEMO_KEY") or "DEMO_KEY",
            usda_cache_path=_env("USDA_CACHE_PATH", "data/usda_cache.json"),
            usda_offline=(_env("USDA_OFFLINE", "0") or "0").lower() in ("1", "true", "yes"),
            usda_max_calls=int(_env("USDA_MAX_CALLS", "300") or 300),
            usda_quota_reserve=int(_env("USDA_QUOTA_RESERVE", "25") or 25),
            fatsecret_client_id=_env("FATSECRET_CLIENT_ID"),
            fatsecret_client_secret=_env("FATSECRET_CLIENT_SECRET"),
            fatsecret_scope=_env("FATSECRET_SCOPE", "basic") or "basic",
            nutritionix_app_id=_env("NUTRITIONIX_APP_ID"),
            nutritionix_app_key=_env("NUTRITIONIX_APP_KEY"),
            spoonacular_api_key=_env("SPOONACULAR_API_KEY"),
            edamam_app_id=_env("EDAMAM_APP_ID"),
            edamam_app_key=_env("EDAMAM_APP_KEY"),
            edamam_account_user=_env("EDAMAM_ACCOUNT_USER"),
            chain_provider_order=[p.strip().lower() for p in order.split(",") if p.strip()]
            if order
            else cls().chain_provider_order,
            local_db_path=_env("LOCAL_DB_PATH", "data/chain_items.db") or "data/chain_items.db",
            chain_data_dir=_env("CHAIN_DATA_DIR", "data/chains") or "data/chains",
            llm_provider=llm_provider,
            llm_model=_env("LLM_MODEL", "claude-sonnet-5-5") or "claude-sonnet-5-5",
            local_model_path=_env("LOCAL_MODEL_PATH", "models/decomposer.joblib") or "models/decomposer.joblib",
            training_data_dir=_env("TRAINING_DATA_DIR", "data/training") or "data/training",
            anthropic_key_set=bool(_env("ANTHROPIC_API_KEY")),
            finetuned_backend=(_env("FINETUNED_BACKEND", "transformers") or "transformers").lower(),
            finetuned_model=_env("FINETUNED_MODEL"),
            finetuned_base_url=_env("FINETUNED_BASE_URL"),
            finetuned_api_key=_env("FINETUNED_API_KEY"),
            retrieval_first_min_similarity=float(_env("RETRIEVAL_FIRST_MIN_SIMILARITY", "0.6") or 0.6),
            aws_region=_env("AWS_REGION", "us-east-1") or "us-east-1",
            http_timeout=float(_env("HTTP_TIMEOUT", "10") or 10),
        )
