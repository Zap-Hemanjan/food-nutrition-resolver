"""USDA FoodData Central (public domain, CC0). Base nutrient layer for generic dishes and ingredients.

Docs: https://fdc.nal.usda.gov/api-guide.html
Values in search results for Foundation, SR Legacy and Survey (FNDDS) foods are per 100 g.
"""

from __future__ import annotations

import json
import re
import threading
from collections import OrderedDict
from pathlib import Path

import httpx
from rapidfuzz import fuzz

from ..matching import normalize
from ..models import GenericFood, Nutrients, Portion, Source
from .base import ProviderError, now_iso, request_json_with_headers, to_float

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
# One fixed set for every live search, so dish and ingredient lookups of the same text share one call.
SEARCH_TYPES = sorted(set(DISH_TYPES))
# 25 candidates per call: more choice for the same single request.
PAGE_SIZE = 25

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


# Pure units only. Dish nouns that double as portions (burger, burrito, bowl, taco) must stay in the query.
_UNIT_WORDS = {"slice", "slices", "piece", "pieces", "cup", "cups", "order", "orders", "of", "serving", "servings"}
_PORTION_TOKENS = set(PORTION_WORDS) | {"slices", "cups", "pieces", "tacos", "of", "large", "small", "medium"}


def generic_similarity(query: str, description: str) -> float:
    """USDA names carry extra qualifiers ("Pizza, cheese, regular crust"), so reward covering the
    query's words more than matching the full description. Portion words are ignored."""
    q = " ".join(w for w in normalize(query).split() if w not in _UNIT_WORDS and not w.isdigit())
    d = normalize(description)
    if not q or not d:
        return 0.0
    return 0.7 * fuzz.token_set_ratio(q, d) + 0.3 * fuzz.token_sort_ratio(q, d)


# Bought-outside context: prefer restaurant versions; avoid variants the user did not ask for.
_PREFER = ("restaurant", "fast food")
_AVOID = (
    "school",
    "frozen",
    "baby",
    "infant",
    "toddler",
    "home recipe",
    "dry mix",
    "canned",
    "diet",
    "reduced",
    "stuffed",
    "lunchable",
    "topping",
    "extra",
)
_ADDITION = re.compile(r"\bwith ([a-z]+)")
_DEFAULT_VARIANT = ("regular", "medium")  # when the user names no variant
_BRAND = re.compile(r"\b[A-Z][A-Z'&.]{2,}(?:\s+[A-Z][A-Z'&.]{1,})+\b")  # e.g. "PIZZA HUT", "MCDONALD'S BIG"


_NEGATION = re.compile(r"\b(?:no|without|non)[\s-]+(\w+)")


def strip_portion_words(query: str) -> str:
    """'slices pepperoni pizza' -> 'pepperoni pizza' (keeps the query if nothing would remain)."""
    words = [w for w in query.split() if w.lower().strip(",.") not in _UNIT_WORDS and not w.isdigit()]
    return " ".join(words) or query


def search_text(query: str) -> str:
    """USDA's search rejects some characters (e.g. "/" and "%"): send words only."""
    return " ".join(re.sub(r"[^\w\s,'-]+", " ", query).split())


def context_adjustment(query: str, description: str, is_dish: bool = True) -> float:
    """Score tweaks on top of text similarity (each worth a few points)."""
    q, d = normalize(query), description.lower()
    adj = 0.0
    d_tokens = set(normalize(description).split())
    covers_query = all(w in d_tokens or w.rstrip("s") in d_tokens for w in q.split() if w not in _UNIT_WORDS)
    if is_dish and covers_query and any(w in d for w in _PREFER) and not any(w in q for w in _PREFER):
        adj += 10  # the restaurant version of exactly what was asked for
    if any(w in d for w in _DEFAULT_VARIANT) and not any(w in q for w in ("thin", "thick", "deep", "large", "small")):
        adj += 2
    adj -= 12 * sum(1 for w in _AVOID if w in d and w not in q)
    # "Pizza, cheese, with fruit": an addition the user did not mention
    adj -= 4 * sum(1 for w in _ADDITION.findall(d) if w not in q.split())
    for negated in _NEGATION.findall(d):  # "Pizza, no cheese" must not match "cheese pizza"
        if negated in q.split():
            adj -= 20
    brand = _BRAND.search(description)
    if brand and not set(normalize(brand.group()).split()) <= set(q.split()):
        adj -= 5  # chain-branded SR Legacy entry ("PIZZA HUT ...") the user did not ask for
    q_tokens = {w for w in q.split() if w not in _UNIT_WORDS}
    extra = [w for w in normalize(description).split() if w not in q_tokens]
    adj -= min(len(extra), 6) * 0.5
    return adj


def choose_portion(query: str, portions: list[Portion]) -> Portion | None:
    """Prefer a portion whose unit the user named, then FNDDS 'Quantity not specified', then the first."""
    if not portions:
        return None
    nq = normalize(query)
    synonyms = {"slice": ("slice", "piece")}  # USDA calls a pizza slice "1 piece"
    for word in PORTION_WORDS:
        if word in nq:
            for alias in synonyms.get(word, (word,)):
                for p in portions:
                    if alias in normalize(p.description):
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
        max_calls: int = 300,
        quota_reserve: int = 25,
    ):
        """Call-saving rules:
        - disk_cache: every answer is saved to a JSON file (USDA data is public domain) and reused forever.
        - Cache keys ignore word order and case, and every search asks for the same 3 data types, so
          "cheese pizza" for a dish and "pizza, cheese" for an ingredient share one call.
        - Empty results are cached too, so a miss is never retried.
        - max_calls: hard cap on live calls per process.
        - quota_reserve: stop calling when USDA reports this many or fewer requests left this hour.
        - After a 429 (rate limit), no more calls for the rest of the process.
        offline: answer only from the disk cache; never call the API.
        The key is sent in the X-Api-Key header, never in the URL, so it cannot leak into error messages."""
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=10.0)
        self._cache: OrderedDict[tuple, list[GenericFood]] = OrderedDict()
        self._cache_size = cache_size
        self.disk_cache = Path(disk_cache) if disk_cache else None
        self.offline = offline
        self._disk: dict[str, list[dict]] = {}
        self._lock = threading.Lock()
        self.max_calls = max_calls
        self.quota_reserve = quota_reserve
        self.stats = {"live_calls": 0, "memory_hits": 0, "disk_hits": 0, "quota_remaining": None, "blocked": None}
        if self.disk_cache and self.disk_cache.exists():
            self._disk = json.loads(self.disk_cache.read_text(encoding="utf-8"))

    @staticmethod
    def _normalize_for_key(query: str) -> list[str]:
        return normalize(query).split()

    @staticmethod
    def _disk_key(key: tuple) -> str:
        return f"{key[0]}|{key[1]}"

    def _check_budget(self) -> None:
        if self.stats["blocked"]:
            raise ProviderError(f"{self.name}: live calls stopped ({self.stats['blocked']})")
        if self.stats["live_calls"] >= self.max_calls:
            self.stats["blocked"] = f"reached max_calls={self.max_calls} for this run"
            raise ProviderError(f"{self.name}: live calls stopped ({self.stats['blocked']})")
        remaining = self.stats["quota_remaining"]
        if remaining is not None and remaining <= self.quota_reserve:
            self.stats["blocked"] = f"only {remaining} USDA requests left this hour (reserve {self.quota_reserve})"
            raise ProviderError(f"{self.name}: live calls stopped ({self.stats['blocked']})")

    def _save_disk(self) -> None:
        if not self.disk_cache:
            return
        self.disk_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.disk_cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._disk, indent=0, sort_keys=True), encoding="utf-8")
        tmp.replace(self.disk_cache)

    def search(self, query: str, data_types: list[str] | None = None, page_size: int = PAGE_SIZE) -> list[GenericFood]:
        """data_types is accepted for compatibility; every search covers all generic USDA data types
        (one shared cache entry per text), and best_match applies the preference order locally."""
        key = (" ".join(sorted(self._normalize_for_key(query))), page_size)
        if key in self._cache:
            self._cache.move_to_end(key)
            self.stats["memory_hits"] += 1
            return [f.model_copy() for f in self._cache[key]]
        disk_key = self._disk_key(key)
        if disk_key in self._disk:
            foods = [GenericFood.model_validate(f) for f in self._disk[disk_key]]
            self._cache[key] = foods
            self.stats["disk_hits"] += 1
            return [f.model_copy() for f in foods]
        if self.offline:
            raise ProviderError(f"{self.name}: offline mode and '{query}' is not in the saved USDA data")
        self._check_budget()
        self.stats["live_calls"] += 1
        try:
            data, headers = request_json_with_headers(
                self.client,
                "POST",
                f"{BASE_URL}/foods/search",
                self.name,
                headers={"X-Api-Key": self.api_key},
                json={"query": search_text(query), "dataType": SEARCH_TYPES, "pageSize": page_size},
            )
        except ProviderError as exc:
            if "rate limit" in str(exc):
                self.stats["blocked"] = "USDA rate limit hit (HTTP 429)"
            elif "HTTP 400" in str(exc):
                # USDA rejected this text; remember it as "no result" so it is never sent again.
                self._remember(key, disk_key, [])
            raise
        remaining = headers.get("x-ratelimit-remaining")
        if remaining is not None and remaining.isdigit():
            self.stats["quota_remaining"] = int(remaining)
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
        self._remember(key, disk_key, foods)
        return [f.model_copy() for f in foods]

    def _remember(self, key: tuple, disk_key: str, foods: list[GenericFood]) -> None:
        self._cache[key] = foods
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        if self.disk_cache:
            with self._lock:
                self._disk[disk_key] = [f.model_dump(exclude={"score"}) for f in foods]
                self._save_disk()

    def best_match(self, query: str, data_types: list[str] | None = None) -> GenericFood | None:
        data_types = data_types or DISH_TYPES
        is_dish = data_types[0] == DISH_TYPES[0]
        ranked = list(enumerate(self.search(query, data_types)))
        if is_dish and ranked and not any(any(w in f.name.lower() for w in _PREFER) for _, f in ranked):
            # USDA's ranking often leaves out the "from restaurant or fast food" version of a dish, which is
            # the one that fits food bought outside. One extra search (saved like any other) brings it in.
            seen = {f.name for _, f in ranked}
            try:
                extra = self.search(f"{strip_portion_words(query)} from restaurant or fast food", data_types)
            except ProviderError:
                extra = []
            ranked += [(rank, f) for rank, f in enumerate(extra) if f.name not in seen]
        best: GenericFood | None = None
        best_raw = float("-inf")
        for rank, food in ranked:
            # Text similarity, a small bonus for the preferred data type, a small one for USDA's own ranking.
            type_bonus = (len(data_types) - data_types.index(food.data_type)) * 2 if food.data_type in data_types else 0
            raw = generic_similarity(query, food.name) + type_bonus + max(0, 5 - rank)
            raw += context_adjustment(query, food.name, is_dish=is_dish)
            food.score = max(0.0, min(raw, 100.0))
            if best is None or raw > best_raw:
                best, best_raw = food, raw
        return best
