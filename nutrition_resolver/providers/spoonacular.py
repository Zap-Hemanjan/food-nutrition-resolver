"""Spoonacular menu items (115K+ items from 800+ US chains; cheapest paid chain option).

Docs: https://spoonacular.com/food-api/docs#Search-Menu-Items
Notes: points-based quota; the free plan requires a backlink. Check the terms for caching limits.
"""

from __future__ import annotations

import httpx

from ..matching import MATCH_THRESHOLD, score_candidate, search_expression
from ..models import Candidate, Nutrients, Source
from .base import now_iso, request_json, to_float

BASE_URL = "https://api.spoonacular.com"

NAME_MAP = {
    "calories": "calories",
    "fat": "total_fat_g",
    "saturated fat": "saturated_fat_g",
    "trans fat": "trans_fat_g",
    "cholesterol": "cholesterol_mg",
    "sodium": "sodium_mg",
    "carbohydrates": "total_carbs_g",
    "sugar": "sugars_g",
    "fiber": "fiber_g",
    "protein": "protein_g",
}


class SpoonacularProvider:
    name = "spoonacular"
    attribution = "Powered by spoonacular"

    def __init__(self, api_key: str, client: httpx.Client | None = None):
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=10.0)

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None:
        data = request_json(
            self.client,
            "GET",
            f"{BASE_URL}/food/menuItems/search",
            self.name,
            params={"query": search_expression(query, restaurant), "number": 10, "apiKey": self.api_key},
        )
        best, best_score = None, 0.0
        for item in data.get("menuItems") or []:
            score = score_candidate(query, restaurant, item.get("title", ""), item.get("restaurantChain"))
            if score > best_score:
                best, best_score = item, score
        if best is None or best_score < MATCH_THRESHOLD:
            return None

        detail = request_json(
            self.client,
            "GET",
            f"{BASE_URL}/food/menuItems/{best['id']}",
            self.name,
            params={"apiKey": self.api_key},
        )
        values = {}
        for n in (detail.get("nutrition") or {}).get("nutrients") or []:
            field = NAME_MAP.get(str(n.get("name", "")).lower())
            if field:
                values[field] = to_float(n.get("amount"))
        servings = detail.get("servings") or {}
        grams = to_float(servings.get("size")) if str(servings.get("unit", "")).lower() == "g" else None
        serving = None
        if servings.get("size") and servings.get("unit"):
            serving = f"{servings['size']} {servings['unit']}"
        return Candidate(
            name=detail.get("title", best.get("title", "")),
            restaurant=detail.get("restaurantChain", best.get("restaurantChain")),
            serving=serving,
            grams=grams,
            nutrients=Nutrients(**values),
            source=Source(
                provider=self.name,
                reference=str(best["id"]),
                retrieved_at=now_iso(),
                attribution=self.attribution,
            ),
            score=best_score,
        )
