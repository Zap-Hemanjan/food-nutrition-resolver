"""FatSecret Platform API (generic, branded and restaurant foods).

Docs: https://platform.fatsecret.com/docs/guides
Notes:
- OAuth 2.0 client credentials; the calling server's IP must be allow-listed in the FatSecret dashboard.
- Basic and Premier Free tiers require "Powered by fatsecret" attribution. Premier Free covers the US dataset.
- Method names below follow the documented server.api style; check the current versions in the docs.
"""

from __future__ import annotations

import time

import httpx

from ..matching import MATCH_THRESHOLD, score_candidate, search_expression
from ..models import Candidate, Nutrients, Source
from .base import ProviderError, now_iso, request_json, to_float

TOKEN_URL = "https://oauth.fatsecret.com/connect/token"
API_URL = "https://platform.fatsecret.com/rest/server.api"
SEARCH_METHOD = "foods.search"
GET_METHOD = "food.get.v2"


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


class FatSecretProvider:
    name = "fatsecret"
    attribution = "Powered by fatsecret"

    def __init__(self, client_id: str, client_secret: str, scope: str = "basic", client: httpx.Client | None = None):
        self.client_id = client_id
        self.client_secret = client_secret
        self.scope = scope
        self.client = client or httpx.Client(timeout=10.0)
        self._token: str | None = None
        self._token_expiry = 0.0

    def _auth_header(self) -> dict:
        if not self._token or time.time() > self._token_expiry - 60:
            data = request_json(
                self.client,
                "POST",
                TOKEN_URL,
                self.name,
                auth=(self.client_id, self.client_secret),
                data={"grant_type": "client_credentials", "scope": self.scope},
            )
            if "access_token" not in data:
                raise ProviderError(f"{self.name}: no access token in response")
            self._token = data["access_token"]
            self._token_expiry = time.time() + float(data.get("expires_in", 3600))
        return {"Authorization": f"Bearer {self._token}"}

    def _call(self, params: dict) -> dict:
        data = request_json(
            self.client, "GET", API_URL, self.name, headers=self._auth_header(), params={**params, "format": "json"}
        )
        if "error" in data:
            err = data["error"]
            raise ProviderError(f"{self.name}: API error {err.get('code')}: {err.get('message')}")
        return data

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None:
        data = self._call(
            {"method": SEARCH_METHOD, "search_expression": search_expression(query, restaurant), "max_results": 20}
        )
        best, best_score = None, 0.0
        for food in _as_list((data.get("foods") or {}).get("food")):
            if food.get("food_type") != "Brand" or not food.get("brand_name"):
                continue
            score = score_candidate(query, restaurant, food.get("food_name", ""), food.get("brand_name"))
            if score > best_score:
                best, best_score = food, score
        if best is None or best_score < MATCH_THRESHOLD:
            return None

        detail = self._call({"method": GET_METHOD, "food_id": best["food_id"]}).get("food") or {}
        servings = _as_list((detail.get("servings") or {}).get("serving"))
        if not servings:
            return None
        serving = next((s for s in servings if str(s.get("is_default")) == "1"), servings[0])
        grams = None
        if str(serving.get("metric_serving_unit", "")).lower() == "g":
            grams = to_float(serving.get("metric_serving_amount"))
        return Candidate(
            name=detail.get("food_name", best.get("food_name", "")),
            restaurant=detail.get("brand_name", best.get("brand_name")),
            serving=serving.get("serving_description"),
            grams=grams,
            nutrients=Nutrients(
                calories=to_float(serving.get("calories")),
                total_fat_g=to_float(serving.get("fat")),
                saturated_fat_g=to_float(serving.get("saturated_fat")),
                trans_fat_g=to_float(serving.get("trans_fat")),
                cholesterol_mg=to_float(serving.get("cholesterol")),
                sodium_mg=to_float(serving.get("sodium")),
                total_carbs_g=to_float(serving.get("carbohydrate")),
                sugars_g=to_float(serving.get("sugar")),
                fiber_g=to_float(serving.get("fiber")),
                protein_g=to_float(serving.get("protein")),
            ),
            source=Source(
                provider=self.name,
                reference=detail.get("food_url") or str(best.get("food_id")),
                retrieved_at=now_iso(),
                attribution=self.attribution,
            ),
            score=best_score,
        )
