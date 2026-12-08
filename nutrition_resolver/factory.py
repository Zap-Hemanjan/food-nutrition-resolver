"""Build a Resolver from Settings. Providers without credentials are skipped."""

from __future__ import annotations

import logging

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


def build_resolver(settings: Settings | None = None) -> Resolver:
    settings = settings or Settings.from_env()
    client = httpx.Client(timeout=settings.http_timeout)
    decomposer = None
    if settings.llm_provider in ("anthropic", "bedrock"):
        decomposer = ClaudeDecomposer(settings.llm_model, settings.llm_provider, settings.aws_region)
    return Resolver(
        usda=USDAProvider(settings.usda_api_key, client),
        chain_providers=build_chain_providers(settings, client),
        local_db=LocalChainDB(settings.local_db_path),
        decomposer=decomposer,
    )
