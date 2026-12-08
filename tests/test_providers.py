"""Parsing tests for each provider against response shapes from their docs (synthetic values)."""

import httpx

from nutrition_resolver.models import Portion
from nutrition_resolver.providers import (
    EdamamProvider,
    FatSecretProvider,
    NutritionixProvider,
    SpoonacularProvider,
)
from nutrition_resolver.providers.usda import choose_portion, parse_nutrients


def client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_usda_energy_fallbacks():
    n = parse_nutrients(
        [
            {"nutrientNumber": "268", "value": 900, "unitName": "kJ"},
            {"nutrientNumber": "958", "value": 215, "unitName": "KCAL"},
            {"nutrientNumber": "269.3", "value": 4, "unitName": "G"},
        ]
    )
    assert n.calories == 215
    assert n.sugars_g == 4


def test_choose_portion_prefers_named_unit():
    portions = [Portion(description="Quantity not specified", grams=150), Portion(description="1 slice", grams=100)]
    assert choose_portion("2 slices of pizza", portions).grams == 100
    assert choose_portion("pizza", portions).grams == 150


def test_fatsecret_lookup():
    def handler(req: httpx.Request):
        if req.url.host == "oauth.fatsecret.com":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 86400})
        assert req.headers["Authorization"] == "Bearer tok"
        method = req.url.params["method"]
        if method == "foods.search":
            return httpx.Response(
                200,
                json={
                    "foods": {
                        "food": [
                            {"food_id": "1", "food_name": "Chicken", "food_type": "Generic"},
                            {
                                "food_id": "2",
                                "food_name": "Chicken Bowl",
                                "brand_name": "Bowlhouse",
                                "food_type": "Brand",
                            },
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "food": {
                    "food_id": "2",
                    "food_name": "Chicken Bowl",
                    "brand_name": "Bowlhouse",
                    "food_url": "https://www.fatsecret.com/x",
                    "servings": {
                        "serving": {
                            "serving_description": "1 bowl",
                            "metric_serving_amount": "450.000",
                            "metric_serving_unit": "g",
                            "calories": "640",
                            "fat": "22.00",
                            "protein": "40.00",
                            "carbohydrate": "70.00",
                            "sodium": "1500",
                        }
                    },
                }
            },
        )

    p = FatSecretProvider("id", "secret", client=client(handler))
    c = p.lookup("chicken bowl", "Bowlhouse")
    assert c and c.nutrients.calories == 640 and c.grams == 450
    assert c.source.attribution == "Powered by fatsecret"


def test_nutritionix_filters_to_restaurants():
    def handler(req: httpx.Request):
        if req.url.path.endswith("/search/instant"):
            return httpx.Response(
                200,
                json={
                    "branded": [
                        {"food_name": "Chicken Bowl", "brand_name": "Bowlhouse", "nix_item_id": "g1", "brand_type": 2},
                        {"food_name": "Chicken Bowl", "brand_name": "Bowlhouse", "nix_item_id": "r1", "brand_type": 1},
                    ]
                },
            )
        assert req.url.params["nix_item_id"] == "r1"
        return httpx.Response(
            200,
            json={
                "foods": [
                    {
                        "food_name": "Chicken Bowl",
                        "brand_name": "Bowlhouse",
                        "serving_qty": 1,
                        "serving_unit": "bowl",
                        "serving_weight_grams": 450,
                        "nf_calories": 640,
                        "nf_protein": 40,
                        "full_nutrients": [{"attr_id": 605, "value": 0.5}],
                    }
                ]
            },
        )

    c = NutritionixProvider("id", "key", client=client(handler)).lookup("bowlhouse chicken bowl", None)
    assert c and c.nutrients.calories == 640 and c.nutrients.trans_fat_g == 0.5 and c.serving == "1 bowl"


def test_spoonacular_lookup():
    def handler(req: httpx.Request):
        if req.url.path.endswith("/search"):
            return httpx.Response(
                200, json={"menuItems": [{"id": 42, "title": "Chicken Bowl", "restaurantChain": "Bowlhouse"}]}
            )
        return httpx.Response(
            200,
            json={
                "title": "Chicken Bowl",
                "restaurantChain": "Bowlhouse",
                "servings": {"number": 1, "size": 450, "unit": "g"},
                "nutrition": {
                    "nutrients": [
                        {"name": "Calories", "amount": 640, "unit": "kcal"},
                        {"name": "Protein", "amount": 40, "unit": "g"},
                        {"name": "Saturated Fat", "amount": 6, "unit": "g"},
                    ]
                },
            },
        )

    c = SpoonacularProvider("key", client=client(handler)).lookup("chicken bowl", "Bowlhouse")
    assert c and c.nutrients.calories == 640 and c.nutrients.saturated_fat_g == 6 and c.grams == 450


def test_edamam_scales_per_100g_to_serving():
    def handler(req: httpx.Request):
        return httpx.Response(
            200,
            json={
                "hints": [
                    {
                        "food": {
                            "foodId": "food_x",
                            "label": "Chicken Bowl",
                            "brand": "Bowlhouse",
                            "nutrients": {"ENERC_KCAL": 150, "PROCNT": 10, "FAT": 5, "CHOCDF": 15, "FIBTG": 2},
                        },
                        "measures": [{"label": "Gram", "weight": 1}, {"label": "Serving", "weight": 400}],
                    }
                ]
            },
        )

    c = EdamamProvider("id", "key", client=client(handler)).lookup("chicken bowl", "Bowlhouse")
    assert c and c.nutrients.calories == 600 and c.grams == 400
    assert c.nutrients.sodium_mg is None  # parser does not return it


def test_provider_errors_are_wrapped():
    import pytest

    from nutrition_resolver.providers.base import ProviderError

    p = SpoonacularProvider("key", client=client(lambda req: httpx.Response(402, json={})))
    with pytest.raises(ProviderError, match="quota"):
        p.lookup("chicken bowl", "Bowlhouse")
