"""Shared fixtures. All nutrient numbers in tests are synthetic, chosen to make the math easy to check.
They are NOT real values for any restaurant item."""

from __future__ import annotations

import httpx
import pytest

from nutrition_resolver.models import Decomposition, Ingredient
from nutrition_resolver.providers.local_db import LocalChainDB
from nutrition_resolver.providers.usda import USDAProvider


def usda_food(fdc_id, description, data_type, kcal, protein, fat, carbs, measures=None):
    return {
        "fdcId": fdc_id,
        "description": description,
        "dataType": data_type,
        "foodNutrients": [
            {"nutrientNumber": "208", "value": kcal, "unitName": "KCAL"},
            {"nutrientNumber": "203", "value": protein, "unitName": "G"},
            {"nutrientNumber": "204", "value": fat, "unitName": "G"},
            {"nutrientNumber": "205", "value": carbs, "unitName": "G"},
            {"nutrientNumber": "307", "value": 100, "unitName": "MG"},
        ],
        "foodMeasures": measures or [],
    }


# query (lowercased) -> list of USDA foods returned by the fake search endpoint
USDA_FIXTURES = {
    "pizza, cheese, regular crust": [
        usda_food(
            1,
            "Pizza, cheese, regular crust",
            "Survey (FNDDS)",
            200,
            10,
            8,
            25,
            [
                {"disseminationText": "1 slice", "gramWeight": 100},
                {"disseminationText": "Quantity not specified", "gramWeight": 150},
            ],
        )
    ],
    "pizza slice cheese": [
        usda_food(
            1,
            "Pizza, cheese, regular crust",
            "Survey (FNDDS)",
            200,
            10,
            8,
            25,
            [{"disseminationText": "1 slice", "gramWeight": 100}],
        )
    ],
    # Portion words are stripped before the generic search: "pizza slice cheese" is sent as "pizza cheese".
    "pizza cheese": [
        usda_food(
            1,
            "Pizza, cheese, regular crust",
            "Survey (FNDDS)",
            200,
            10,
            8,
            25,
            [{"disseminationText": "1 slice", "gramWeight": 100}],
        )
    ],
    "rice, white, cooked": [usda_food(2, "Rice, white, cooked", "SR Legacy", 130, 2.7, 0.3, 28)],
    "chicken breast, grilled": [usda_food(3, "Chicken breast, grilled", "Foundation", 160, 31, 3.5, 0)],
    "unobtainium sauce": [],
}


def usda_handler(request: httpx.Request) -> httpx.Response:
    import json

    body = json.loads(request.content)
    foods = USDA_FIXTURES.get(body["query"].lower(), [])
    return httpx.Response(200, json={"foods": foods})


@pytest.fixture
def usda() -> USDAProvider:
    return USDAProvider("TEST", client=httpx.Client(transport=httpx.MockTransport(usda_handler)))


@pytest.fixture
def local_db() -> LocalChainDB:
    db = LocalChainDB(":memory:")
    db.upsert_items(
        [
            {
                "restaurant": "Testburger Co",
                "item": "Double Stack Burger",
                "serving": "1 burger",
                "grams": 250,
                "calories": 600,
                "protein_g": 30,
                "total_fat_g": 30,
                "total_carbs_g": 50,
                "source_url": "https://example.com/nutrition.pdf",
                "source_name": "chain_site",
                "data_year": 2026,
                "retrieved_at": "2026-12-01",
            },
            {
                "restaurant": "Testburger Co",
                "item": "Small Fries",
                "serving": "1 order",
                "grams": 80,
                "calories": 250,
                "source_name": "chain_site",
                "data_year": 2026,
            },
            {
                "restaurant": "Old Taco Shack",
                "item": "Crunchy Taco",
                "calories": 170,
                "source_name": "menustat",
                "data_year": 2018,
            },
        ]
    )
    return db


class FakeDecomposer:
    def __init__(self, decomposition: Decomposition | None = None):
        self.calls = []
        self.decomposition = decomposition or Decomposition(
            dish_name="Grilled chicken rice bowl",
            serving_description="1 bowl (~350 g)",
            portion_uncertainty="medium",
            ingredients=[
                Ingredient(name="white rice", grams=200, usda_query="rice, white, cooked"),
                Ingredient(name="grilled chicken", grams=150, usda_query="chicken breast, grilled"),
            ],
            assumptions=["standard bowl size"],
        )

    def decompose(self, query, restaurant=None, image_base64=None, media_type=None):
        self.calls.append((query, restaurant, image_base64 is not None))
        return self.decomposition
