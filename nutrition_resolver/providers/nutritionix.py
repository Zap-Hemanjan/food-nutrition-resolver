"""Nutritionix Track API v2 (strongest US restaurant coverage; paid, billed by monthly active users).

Docs: https://developer.nutritionix.com/docs/v2
Notes:
- Restaurant items are branded items with brand_type == 1 (2 is grocery).
- "Powered by Nutritionix" attribution is required on Trial, Starter and MVP plans.
- Brand list for coverage checks: scripts/check_nutritionix_brands.py
"""

from __future__ import annotations

import httpx

from ..matching import MATCH_THRESHOLD, score_candidate, search_expression
from ..models import Candidate, Nutrients, Source
from .base import now_iso, request_json, to_float

BASE_URL = "https://trackapi.nutritionix.com/v2"
RESTAURANT_BRAND_TYPE = 1
TRANS_FAT_ATTR = 605


class NutritionixProvider:
    name = "nutritionix"
    attribution = "Powered by Nutritionix"

    def __init__(self, app_id: str, app_key: str, client: httpx.Client | None = None):
        self.client = client or httpx.Client(timeout=10.0)
        self.headers = {"x-app-id": app_id, "x-app-key": app_key}

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None:
        data = request_json(
            self.client,
            "GET",
            f"{BASE_URL}/search/instant",
            self.name,
            headers=self.headers,
            params={"query": search_expression(query, restaurant), "branded": "true", "common": "false"},
        )
        best, best_score = None, 0.0
        for item in data.get("branded") or []:
            brand_type = item.get("brand_type")
            if brand_type is not None and int(brand_type) != RESTAURANT_BRAND_TYPE:
                continue
            score = score_candidate(query, restaurant, item.get("food_name", ""), item.get("brand_name"))
            if score > best_score:
                best, best_score = item, score
        if best is None or best_score < MATCH_THRESHOLD:
            return None

        detail = request_json(
            self.client,
            "GET",
            f"{BASE_URL}/search/item",
            self.name,
            headers=self.headers,
            params={"nix_item_id": best["nix_item_id"]},
        )
        foods = detail.get("foods") or []
        if not foods:
            return None
        f = foods[0]
        trans = next(
            (to_float(n.get("value")) for n in f.get("full_nutrients") or [] if n.get("attr_id") == TRANS_FAT_ATTR),
            None,
        )
        qty, unit = f.get("serving_qty"), f.get("serving_unit")
        return Candidate(
            name=f.get("food_name", best.get("food_name", "")),
            restaurant=f.get("brand_name", best.get("brand_name")),
            serving=f"{qty} {unit}".strip() if qty or unit else None,
            grams=to_float(f.get("serving_weight_grams")),
            nutrients=Nutrients(
                calories=to_float(f.get("nf_calories")),
                total_fat_g=to_float(f.get("nf_total_fat")),
                saturated_fat_g=to_float(f.get("nf_saturated_fat")),
                trans_fat_g=trans,
                cholesterol_mg=to_float(f.get("nf_cholesterol")),
                sodium_mg=to_float(f.get("nf_sodium")),
                total_carbs_g=to_float(f.get("nf_total_carbohydrate")),
                sugars_g=to_float(f.get("nf_sugars")),
                fiber_g=to_float(f.get("nf_dietary_fiber")),
                protein_g=to_float(f.get("nf_protein")),
            ),
            source=Source(
                provider=self.name,
                reference=str(best.get("nix_item_id")),
                retrieved_at=now_iso(),
                attribution=self.attribution,
            ),
            score=best_score,
        )
