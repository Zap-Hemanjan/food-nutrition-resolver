"""Build a Resolver from Settings. Providers without credentials are skipped."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from .config import Settings
from .decomposer import ClaudeDecomposer
from .providers import (
    EdamamProvider,
    FatSecretProvider,
    LocalChainDB,
    NutritionixProvider,
    SpoonacularProvider,
    USDAProvider,
)
from .resolver import Resolver

log = logging.getLogger(__name__)


def build_chain_providers(settings: Settings, client: httpx.Client) -> list:
    available = {}
    if settings.fatsecret_client_id and settings.fatsecret_client_secret:
        available["fatsecret"] = FatSecretProvider(
            settings.fatsecret_client_id, settings.fatsecret_client_secret, settings.fatsecret_scope, client
        )
    if settings.nutritionix_app_id and settings.nutritionix_app_key:
        available["nutritionix"] = NutritionixProvider(
            settings.nutritionix_app_id, settings.nutritionix_app_key, client
        )
    if settings.spoonacular_api_key:
        available["spoonacular"] = SpoonacularProvider(settings.spoonacular_api_key, client)
    if settings.edamam_app_id and settings.edamam_app_key:
        available["edamam"] = EdamamProvider(
            settings.edamam_app_id, settings.edamam_app_key, settings.edamam_account_user, client
        )
    ordered = [available[name] for name in settings.chain_provider_order if name in available]
    log.info("chain providers enabled: %s", [p.name for p in ordered] or "none")
    return ordered


def _ensure_local_model(settings: Settings) -> Path | None:
    """Return the trained model path, training it from data/training/*.jsonl on first use if needed."""
    path = Path(settings.local_model_path)
    if path.exists():
        return path
    data = sorted(Path(settings.training_data_dir).glob("*.jsonl"))
    if not data:
        return None
    from .local_model import RecipeRetrievalModel, load_recipes

    recipes = load_recipes(data)
    if not recipes:
        return None
    RecipeRetrievalModel().fit(recipes).save(path)
    log.info("trained local model on %d dishes -> %s", len(recipes), path)
    return path


def build_decomposer(settings: Settings):
    """auto: Claude if ANTHROPIC_API_KEY is set, else the local model (trained on first use), else none."""
    provider = settings.llm_provider
    if provider == "auto":
        provider = "anthropic" if settings.anthropic_key_set else "local"
    if provider in ("anthropic", "bedrock"):
        log.info("decomposer: Claude via %s", provider)
        return ClaudeDecomposer(settings.llm_model, provider, settings.aws_region)
    if provider == "local":
        path = _ensure_local_model(settings)
        if path is None:
            if settings.llm_provider == "local":
                raise RuntimeError(
                    f"LLM_PROVIDER=local but there is no model at {settings.local_model_path} "
                    f"and no training data in {settings.training_data_dir}"
                )
            log.info("decomposer: none (no local model or training data)")
            return None
        from .local_model import LocalModelDecomposer

        log.info("decomposer: local model %s", path)
        return LocalModelDecomposer(path)
    log.info("decomposer: none")
    return None


def build_resolver(settings: Settings | None = None) -> Resolver:
    settings = settings or Settings.from_env()
    client = httpx.Client(timeout=settings.http_timeout)
    decomposer = build_decomposer(settings)
    return Resolver(
        usda=USDAProvider(
            settings.usda_api_key,
            client,
            disk_cache=settings.usda_cache_path,
            offline=settings.usda_offline,
            max_calls=settings.usda_max_calls,
            quota_reserve=settings.usda_quota_reserve,
        ),
        chain_providers=build_chain_providers(settings, client),
        local_db=LocalChainDB(settings.local_db_path),
        decomposer=decomposer,
    )
