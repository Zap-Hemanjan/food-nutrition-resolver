"""USDA FoodData Central (public domain, CC0). Base nutrient layer for generic dishes and ingredients.

Docs: https://fdc.nal.usda.gov/api-guide.html
Values in search results for Foundation, SR Legacy and Survey (FNDDS) foods are per 100 g.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path

import httpx
from rapidfuzz import fuzz

from ..matching import normalize
from ..models import GenericFood, Nutrients, Portion, Source
from .base import ProviderError, now_iso, request_json, to_float

BASE_URL = "https://api.nal.usda.gov/fdc/v1"

# nutrientNumber -> our field. Several numbers can feed one field; the first one present wins.
NUTRIENT_NUMBERS: dict[str, list[str]] = {
    "calories": ["208", "958", "957"],  # Energy kcal; Atwater specific/general for Foundation foods
    "total_fat_g": ["204"],
    "saturated_fat_g": ["606"],
    "trans_fat_g": ["605"],
    "cholesterol_mg": ["601"],
    "sodium_mg": ["307"],
    "total_carbs_g": ["205", "205.2"],
    "sugars_g": ["269", "269.3"],
    "fiber_g": ["291"],
    "protein_g": ["203"],
}

# Generic dishes ("slice of pepperoni pizza") live mostly in FNDDS; single ingredients in Foundation/SR.
DISH_TYPES = ["Survey (FNDDS)", "SR Legacy", "Foundation"]
INGREDIENT_TYPES = ["Foundation", "SR Legacy", "Survey (FNDDS)"]

PORTION_WORDS = ("slice", "cup", "bowl", "sandwich", "burger", "piece", "taco", "burrito", "wrap", "order")


def parse_nutrients(food_nutrients: list[dict]) -> Nutrients:
    by_number: dict[str, float] = {}
    for n in food_nutrients or []:
        number = str(n.get("nutrientNumber") or n.get("number") or "")
        value = to_float(n.get("value", n.get("amount")))
        unit = str(n.get("unitName") or "").upper()
        if not number or value is None:
            continue
        if number in ("208", "957", "958") and unit and unit != "KCAL":
            continue
        by_number.setdefault(number, value)
    out = {}
    for field, numbers in NUTRIENT_NUMBERS.items():
        out[field] = next((by_number[n] for n in numbers if n in by_number), None)
    return Nutrients(**out)


def parse_portions(food: dict) -> list[Portion]:
    portions = []
    for m in food.get("foodMeasures") or []:
        grams = to_float(m.get("gramWeight"))
        desc = m.get("disseminationText") or m.get("measureUnitName")
        if grams and grams > 0 and desc:
            portions.append(Portion(description=str(desc), grams=grams))
    return portions


_PORTION_TOKENS = set(PORTION_WORDS) | {"slices", "cups", "pieces", "tacos", "of", "large", "small", "medium"}


def generic_similarity(query: str, description: str) -> float:
    """USDA names carry extra qualifiers ("Pizza, cheese, regular crust"), so reward covering the
    query's words more than matching the full description. Portion words are ignored."""
    q = " ".join(w for w in normalize(query).split() if w not in _PORTION_TOKENS and not w.isdigit())
    d = normalize(description)
    if not q or not d:
        return 0.0
    return 0.7 * fuzz.token_set_ratio(q, d) + 0.3 * fuzz.token_sort_ratio(q, d)


def choose_portion(query: str, portions: list[Portion]) -> Portion | None:
    """Prefer a portion whose unit the user named, then FNDDS 'Quantity not specified', then the first."""
    if not portions:
        return None
    nq = normalize(query)
    for word in PORTION_WORDS:
        if word in nq:
            for p in portions:
                if word in normalize(p.description):
                    return p
    for p in portions:
        if "quantity not specified" in p.description.lower():
            return p
    return portions[0]


class USDAProvider:
    name = "usda_fdc"

    def __init__(
        self,
        api_key: str = "DEMO_KEY",
        client: httpx.Client | None = None,
        cache_size: int = 2048,
        disk_cache: str | Path | None = None,
        offline: bool = False,
    ):
        """disk_cache: JSON file of past answers (USDA data is public domain, so storing it is fine).
        offline: answer only from the disk cache; never call the API (for demos without network)."""
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=10.0)
        self._cache: OrderedDict[tuple, list[GenericFood]] = OrderedDict()
        self._cache_size = cache_size
        self.disk_cache = Path(disk_cache) if disk_cache else None
        self.offline = offline
        self._disk: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        if self.disk_cache and self.disk_cache.exists():
            self._disk = json.loads(self.disk_cache.read_text(encoding="utf-8"))

    @staticmethod
    def _disk_key(key: tuple) -> str:
        return f"{key[0]}|{','.join(key[1])}|{key[2]}"

    def _save_disk(self) -> None:
        if not self.disk_cache:
            return
        self.disk_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.disk_cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._disk, indent=0, sort_keys=True), encoding="utf-8")
        tmp.replace(self.disk_cache)

    def search(self, query: str, data_types: list[str], page_size: int = 10) -> list[GenericFood]:
        key = (normalize(query), tuple(data_types), page_size)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        disk_key = self._disk_key(key)
        if disk_key in self._disk:
            foods = [GenericFood.model_validate(f) for f in self._disk[disk_key]]
            self._cache[key] = foods
            return foods
        if self.offline:
            raise ProviderError(f"{self.name}: offline mode and '{query}' is not in the saved USDA data")
        data = request_json(
            self.client,
            "POST",
            f"{BASE_URL}/foods/search",
            self.name,
            params={"api_key": self.api_key},
            json={"query": query, "dataType": data_types, "pageSize": page_size},
        )
        retrieved = now_iso()
        foods = []
        for f in data.get("foods") or []:
            per_100g = parse_nutrients(f.get("foodNutrients") or [])
            if per_100g.calories is None:
                continue
            foods.append(
                GenericFood(
                    name=f.get("description", ""),
                    data_type=f.get("dataType", ""),
                    per_100g=per_100g,
                    portions=parse_portions(f),
                    source=Source(
                        provider=self.name,
                        reference=f"https://fdc.nal.usda.gov/food-details/{f.get('fdcId')}/nutrients",
                        retrieved_at=retrieved,
                    ),
                )
            )
        self._cache[key] = foods
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        if self.disk_cache:
            with self._lock:
                self._disk[disk_key] = [f.model_dump(exclude={"score"}) for f in foods]
                self._save_disk()
        return foods

    def best_match(self, query: str, data_types: list[str] | None = None) -> GenericFood | None:
        data_types = data_types or DISH_TYPES
        foods = self.search(query, data_types)
        best: GenericFood | None = None
        for rank, food in enumerate(foods):
            # Text similarity, a small bonus for the preferred data type, a small one for USDA's own ranking.
            type_bonus = (len(data_types) - data_types.index(food.data_type)) * 2 if food.data_type in data_types else 0
            score = generic_similarity(query, food.name) + type_bonus + max(0, 5 - rank)
            food.score = min(score, 100.0)
            if best is None or food.score > best.score:
                best = food
        return best
