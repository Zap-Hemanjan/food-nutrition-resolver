"""One prompt/answer format shared by fine-tuning data, training and inference.

Training rows and live requests must use exactly the same system prompt and user text; any drift
silently degrades a fine-tuned model. Bump PROMPT_VERSION whenever SYSTEM_PROMPT or user_text change,
and retrain.
"""

from __future__ import annotations

import json

from pydantic import ValidationError

from .models import Decomposition

PROMPT_VERSION = 1

SYSTEM_PROMPT = (
    "You convert a restaurant or takeout dish into its ingredients for ONE serving as typically sold in the US. "
    "Reply with JSON only, no prose, in this shape: "
    '{"dish_name": str, "serving_description": str, "portion_uncertainty": "low"|"medium"|"high", '
    '"ingredients": [{"name": str, "grams": number, "usda_query": str}]}. '
    "usda_query is a USDA FoodData Central food name. Never output calories or nutrient values."
)


def user_text(query: str, restaurant: str | None = None) -> str:
    text = f"Dish: {query.strip()}"
    if restaurant:
        text += f"\nRestaurant: {restaurant.strip()}"
    return text


def prompt_messages(query: str, restaurant: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text(query, restaurant)},
    ]


def target_json(recipe: dict, portion_uncertainty: str = "medium") -> str:
    """The answer the model is trained to produce for a recipe row from data/training/*.jsonl."""
    return json.dumps(
        {
            "dish_name": recipe["dish"],
            "serving_description": recipe.get("serving") or "1 serving",
            "portion_uncertainty": portion_uncertainty,
            "ingredients": [
                {
                    "name": i["name"],
                    "grams": round(float(i["grams"]), 1),
                    "usda_query": i.get("usda_query") or i["name"],
                }
                for i in recipe["ingredients"]
            ],
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )


def extract_json(text: str) -> dict:
    """Pull the first complete JSON object out of model output (tolerates code fences and trailing text)."""
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model output")
    depth, in_str, escaped = 0, False, False
    for pos in range(start, len(text)):
        ch = text[pos]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : pos + 1])
    raise ValueError("model output has an unterminated JSON object")


def parse_output(text: str) -> Decomposition:
    try:
        data = extract_json(text)
        return Decomposition.model_validate(data)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"invalid model output: {exc}") from exc
