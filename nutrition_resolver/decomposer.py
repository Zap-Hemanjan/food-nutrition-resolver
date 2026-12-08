"""LLM dish decomposition: dish text (and optional photo) -> ingredients with gram weights.

The LLM never outputs nutrient values. Nutrients come from USDA per ingredient, so every
number is traceable to a database row. Studies of LLM calorie estimates from photos report
roughly 35% mean error, mostly from portion size, which is why each result carries a range.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import ValidationError

from .models import Decomposition

MAX_INGREDIENTS = 20
MAX_INGREDIENT_GRAMS = 1500.0
MAX_DISH_GRAMS = 3000.0

SYSTEM_PROMPT = """You are a food decomposition engine for a nutrition app.
Break the dish into its ingredients with estimated edible gram weights for ONE serving as typically
sold by US restaurants (or as shown in the photo, if one is given).
Rules:
- Do NOT output calories or any nutrient values. Only ingredients and grams.
- Use plain ingredient names that match USDA FoodData Central, including the cooking state,
  e.g. "rice, white, cooked", "chicken breast, grilled", "cheese, mozzarella", "oil, olive".
- Include cooking fats, sauces and dressings, since they carry much of the calories.
- If the description is vague, assume the most common restaurant version and say so in assumptions.
- portion_uncertainty: low if the serving size is standard and stated, medium if typical but unstated,
  high if it could plausibly vary by 50% or more.
Report the result with the report_decomposition tool."""

TOOL = {
    "name": "report_decomposition",
    "description": "Report the ingredient breakdown of one serving of the dish.",
    "input_schema": {
        "type": "object",
        "properties": {
            "dish_name": {"type": "string"},
            "serving_description": {"type": "string", "description": "e.g. '1 bowl (~550 g)'"},
            "portion_uncertainty": {"type": "string", "enum": ["low", "medium", "high"]},
            "ingredients": {
                "type": "array",
                "maxItems": MAX_INGREDIENTS,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "grams": {"type": "number", "exclusiveMinimum": 0},
                        "usda_query": {"type": "string", "description": "Search text for USDA FoodData Central"},
                    },
                    "required": ["name", "grams", "usda_query"],
                },
            },
            "assumptions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["dish_name", "serving_description", "portion_uncertainty", "ingredients"],
    },
}


class DecomposerError(RuntimeError):
    pass


class Decomposer(Protocol):
    def decompose(
        self, query: str, restaurant: str | None = None, image_base64: str | None = None, media_type: str | None = None
    ) -> Decomposition: ...


def sanitize(decomp: Decomposition) -> tuple[Decomposition, list[str]]:
    """Clamp implausible output instead of trusting it blindly."""
    warnings = []
    ingredients = decomp.ingredients[:MAX_INGREDIENTS]
    if len(decomp.ingredients) > MAX_INGREDIENTS:
        warnings.append(f"decomposition truncated to {MAX_INGREDIENTS} ingredients")
    for ing in ingredients:
        if ing.grams > MAX_INGREDIENT_GRAMS:
            warnings.append(f"'{ing.name}' clamped from {ing.grams:.0f} g to {MAX_INGREDIENT_GRAMS:.0f} g")
            ing.grams = MAX_INGREDIENT_GRAMS
    total = sum(i.grams for i in ingredients)
    if total > MAX_DISH_GRAMS:
        factor = MAX_DISH_GRAMS / total
        for ing in ingredients:
            ing.grams = round(ing.grams * factor, 1)
        warnings.append(f"total weight {total:.0f} g scaled down to {MAX_DISH_GRAMS:.0f} g")
    return decomp.model_copy(update={"ingredients": ingredients}), warnings


class ClaudeDecomposer:
    """Claude via the Anthropic API, or via Amazon Bedrock (set provider='bedrock')."""

    def __init__(self, model: str, provider: str = "anthropic", aws_region: str = "us-east-1", client=None):
        self.model = model
        if client is not None:
            self.client = client
        elif provider == "bedrock":
            from anthropic import AnthropicBedrock

            self.client = AnthropicBedrock(aws_region=aws_region)
        else:
            from anthropic import Anthropic

            self.client = Anthropic()

    def decompose(
        self, query: str, restaurant: str | None = None, image_base64: str | None = None, media_type: str | None = None
    ) -> Decomposition:
        text = f"Dish: {query}"
        if restaurant:
            text += f"\nRestaurant: {restaurant}"
        content: list[dict] = []
        if image_base64:
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type or "image/jpeg", "data": image_base64},
                }
            )
            text += "\nA photo of the meal is attached. Estimate portions from it."
        content.append({"type": "text", "text": text})
        try:
            msg = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=SYSTEM_PROMPT,
                tools=[TOOL],
                tool_choice={"type": "tool", "name": TOOL["name"]},
                messages=[{"role": "user", "content": content}],
            )
        except Exception as exc:  # SDK raises several error types; the resolver only needs to know it failed
            raise DecomposerError(f"LLM call failed: {exc}") from exc
        block = next((b for b in msg.content if getattr(b, "type", None) == "tool_use"), None)
        if block is None:
            raise DecomposerError("LLM returned no tool call")
        try:
            return Decomposition.model_validate(block.input)
        except ValidationError as exc:
            raise DecomposerError(f"LLM output failed validation: {exc}") from exc
