"""Edamam Food Database API (130K branded restaurant items).

Docs: https://developer.edamam.com/food-database-api-docs
Terms that shape this adapter:
- No storing or caching of results beyond what the plan allows (at most kcal/protein/fat/net carbs,
  inside the end user's account). Never write Edamam results into your own database.
- Attribution is required on every plan.
- The parser returns 5 nutrients per 100 g; the full panel needs the /nutrients endpoint (not used here).
"""

from __future__ import annotations

import httpx

from ..matching import MATCH_THRESHOLD, score_candidate, search_expression
from ..models import Candidate, Nutrients, Source
from .base import now_iso, request_json, to_float

PARSER_URL = "https://api.edamam.com/api/food-database/v2/parser"


class EdamamProvider:
    name = "edamam"
    attribution = "Powered by Edamam"
    storable = False  # terms forbid building a copy of Edamam data

    def __init__(self, app_id: str, app_key: str, account_user: str | None = None, client: httpx.Client | None = None):
        self.app_id = app_id
        self.app_key = app_key
        self.account_user = account_user
        self.client = client or httpx.Client(timeout=10.0)

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None:
        headers = {"Edamam-Account-User": self.account_user} if self.account_user else {}
        data = request_json(
            self.client,
            "GET",
            PARSER_URL,
            self.name,
            headers=headers,
            params={
                "app_id": self.app_id,
                "app_key": self.app_key,
                "ingr": search_expression(query, restaurant),
                "category": "fast-foods",
                "nutrition-type": "logging",
            },
        )
        best, best_score = None, 0.0
        for hint in data.get("hints") or []:
            food = hint.get("food") or {}
            score = score_candidate(query, restaurant, food.get("label", ""), food.get("brand"))
            if score > best_score:
                best, best_score = hint, score
        if best is None or best_score < MATCH_THRESHOLD:
            return None

        food = best["food"]
        per_100g = food.get("nutrients") or {}
        measures = best.get("measures") or []
        measure = next((m for m in measures if str(m.get("label", "")).lower() == "serving"), None)
        measure = measure or (measures[0] if measures else None)
        grams = to_float(measure.get("weight")) if measure else None
        factor = (grams or 100.0) / 100.0

        def scaled(key: str) -> float | None:
            v = to_float(per_100g.get(key))
            return round(v * factor, 2) if v is not None else None

        return Candidate(
            name=food.get("label", ""),
            restaurant=food.get("brand"),
            serving=measure.get("label") if measure else "100 g",
            grams=grams or 100.0,
            nutrients=Nutrients(
                calories=scaled("ENERC_KCAL"),
                total_fat_g=scaled("FAT"),
                total_carbs_g=scaled("CHOCDF"),
                fiber_g=scaled("FIBTG"),
                protein_g=scaled("PROCNT"),
            ),
            source=Source(
                provider=self.name,
                reference=food.get("foodId"),
                retrieved_at=now_iso(),
                attribution=self.attribution,
            ),
            score=best_score,
        )
