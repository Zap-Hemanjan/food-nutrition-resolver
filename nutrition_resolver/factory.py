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


def build_finetuned(settings: Settings):
    from .finetuned import FinetunedDecomposer, OpenAICompatibleBackend, TransformersBackend

    if settings.finetuned_backend == "openai":
        if not settings.finetuned_base_url:
            raise RuntimeError("FINETUNED_BACKEND=openai needs FINETUNED_BASE_URL (e.g. http://localhost:8001/v1)")
        backend = OpenAICompatibleBackend(
            settings.finetuned_base_url, settings.finetuned_model or "dish", settings.finetuned_api_key
        )
    elif settings.finetuned_backend == "transformers":
        if not settings.finetuned_model:
            raise RuntimeError("FINETUNED_BACKEND=transformers needs FINETUNED_MODEL (the trained model directory)")
        backend = TransformersBackend(settings.finetuned_model)
    else:
        raise RuntimeError(f"unknown FINETUNED_BACKEND {settings.finetuned_backend!r}")
    return FinetunedDecomposer(backend)


def build_decomposer(settings: Settings):
    """auto: Claude if ANTHROPIC_API_KEY is set; else the fine-tuned model (behind retrieval) if configured;
    else the local retrieval model (trained on first use); else none."""
    provider = settings.llm_provider
    if provider == "auto":
        if settings.anthropic_key_set:
            provider = "anthropic"
        elif settings.finetuned_model or settings.finetuned_base_url:
            provider = "finetuned"
        else:
            provider = "local"
    if provider in ("anthropic", "bedrock"):
        log.info("decomposer: Claude via %s", provider)
        return ClaudeDecomposer(settings.llm_model, provider, settings.aws_region)
    if provider == "finetuned":
        from .finetuned import CascadeDecomposer
        from .local_model import LocalModelDecomposer

        finetuned = build_finetuned(settings)
        path = _ensure_local_model(settings)
        if path is None:
            log.info("decomposer: fine-tuned model only")
            return finetuned
        # Known dishes: reuse their exact recipe. New dishes: generate with the fine-tuned model.
        log.info("decomposer: retrieval (>= %.2f) then fine-tuned model", settings.retrieval_first_min_similarity)
        return CascadeDecomposer(
            [LocalModelDecomposer(path, min_similarity=settings.retrieval_first_min_similarity), finetuned]
        )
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


def build_local_db(settings: Settings) -> LocalChainDB:
    """Open the chain database; on first use, load every CSV in CHAIN_DATA_DIR (default data/chains)."""
    db = LocalChainDB(settings.local_db_path)
    if db.count() == 0:
        for path in sorted(Path(settings.chain_data_dir).glob("*.csv")):
            n = db.load_csv(path)
            log.info("loaded %d chain items from %s", n, path)
    return db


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
        local_db=build_local_db(settings),
        decomposer=decomposer,
    )
