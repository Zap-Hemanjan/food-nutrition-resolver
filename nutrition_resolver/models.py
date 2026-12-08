from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

# The 10 nutrients US chains (20+ locations) must provide in writing under 21 CFR 101.11.
NUTRIENT_FIELDS: tuple[str, ...] = (
    "calories",
    "total_fat_g",
    "saturated_fat_g",
    "trans_fat_g",
    "cholesterol_mg",
    "sodium_mg",
    "total_carbs_g",
    "sugars_g",
    "fiber_g",
    "protein_g",
)


class Nutrients(BaseModel):
    calories: float | None = None
    total_fat_g: float | None = None
    saturated_fat_g: float | None = None
    trans_fat_g: float | None = None
    cholesterol_mg: float | None = None
    sodium_mg: float | None = None
    total_carbs_g: float | None = None
    sugars_g: float | None = None
    fiber_g: float | None = None
    protein_g: float | None = None

    def scaled(self, factor: float) -> Nutrients:
        return Nutrients(**{k: (round(v * factor, 2) if v is not None else None) for k, v in self.model_dump().items()})

    def __add__(self, other: Nutrients) -> Nutrients:
        out = {}
        for k in NUTRIENT_FIELDS:
            a, b = getattr(self, k), getattr(other, k)
            out[k] = None if a is None and b is None else round((a or 0) + (b or 0), 2)
        return Nutrients(**out)

    def missing(self) -> list[str]:
        return [k for k in NUTRIENT_FIELDS if getattr(self, k) is None]


class Tier(StrEnum):
    CHAIN_LOCAL = "chain_local"  # your own chain database (published chain nutrition)
    CHAIN_API = "chain_api"  # licensed chain data (FatSecret, Nutritionix, Spoonacular, Edamam)
    GENERIC = "generic"  # USDA FoodData Central generic dish + standard portion
    DECOMPOSED = "decomposed"  # LLM ingredient breakdown + USDA per-ingredient math


class Source(BaseModel):
    provider: str
    reference: str | None = None  # provider item id or URL
    retrieved_at: str | None = None
    attribution: str | None = None  # display text the provider's terms require


class Portion(BaseModel):
    description: str
    grams: float


class Candidate(BaseModel):
    """A chain menu item returned by a chain provider."""

    name: str
    restaurant: str | None = None
    serving: str | None = None
    grams: float | None = None
    nutrients: Nutrients
    source: Source
    score: float = 0.0
    data_year: int | None = None


class GenericFood(BaseModel):
    """A USDA food with nutrients per 100 g."""

    name: str
    data_type: str
    per_100g: Nutrients
    portions: list[Portion] = Field(default_factory=list)
    source: Source
    score: float = 0.0


class Ingredient(BaseModel):
    name: str
    grams: float = Field(gt=0)
    usda_query: str


class Decomposition(BaseModel):
    dish_name: str
    serving_description: str
    portion_uncertainty: str = Field(pattern="^(low|medium|high)$")
    ingredients: list[Ingredient]
    assumptions: list[str] = Field(default_factory=list)
    # Set by the local model: similarity (0-1) of the query to the recipe it reused.
    match_score: float | None = Field(default=None, ge=0, le=1)


class Component(BaseModel):
    name: str
    grams: float
    matched_food: str | None = None
    nutrients: Nutrients | None = None
    source: Source | None = None


class CalorieRange(BaseModel):
    low: float
    high: float


class ResolveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300, examples=["Chipotle chicken burrito bowl"])
    restaurant: str | None = Field(default=None, max_length=120, examples=["Chipotle"])
    quantity: float = Field(default=1, gt=0, le=20)
    image_base64: str | None = Field(default=None, description="Optional meal photo, base64 without data: prefix")
    image_media_type: str | None = Field(default=None, examples=["image/jpeg"])


class NutritionResult(BaseModel):
    query: str
    matched_name: str
    restaurant: str | None = None
    serving: str | None = None
    grams: float | None = None
    quantity: float = 1
    nutrients: Nutrients
    tier: Tier
    confidence: float = Field(ge=0, le=1)
    calorie_range: CalorieRange | None = None
    sources: list[Source] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
