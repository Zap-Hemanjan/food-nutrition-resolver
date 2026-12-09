"""The resolver cascade.

1. CHAIN_LOCAL  your own chain database (chain-published nutrition)
2. CHAIN_API    licensed chain data, providers tried in configured order
3. GENERIC      USDA generic dish with a standard portion, if the match is strong
4. DECOMPOSED   LLM ingredient breakdown (text or photo) + USDA per-ingredient math
Weak generic match is the last resort, returned with low confidence.
"""

from __future__ import annotations

import re
from datetime import date

from .decomposer import Decomposer, DecomposerError, sanitize
from .models import (
    CalorieRange,
    Candidate,
    Component,
    GenericFood,
    Nutrients,
    NutritionResult,
    ResolveRequest,
    Tier,
)
from .providers.base import ChainProvider, ProviderError
from .providers.local_db import LocalChainDB
from .providers.usda import DISH_TYPES, INGREDIENT_TYPES, USDAProvider, choose_portion

GENERIC_THRESHOLD = 85.0
INGREDIENT_THRESHOLD = 55.0
STALE_YEARS = 2

# +/- spread applied to calories. Chains: FDA expects published values to have a "reasonable basis";
# lab tests of chain items have found most within 20%. Decomposed: literature shows ~35% mean error.
CHAIN_SPREAD = 0.20
GENERIC_SPREAD = 0.25
UNCERTAINTY_SPREAD = {"low": 0.20, "medium": 0.35, "high": 0.50}


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "half": 0.5, "a": 1, "an": 1}
# Units whose standard serving is one of them. Multi-count servings (tacos, wings, pancakes, pieces)
# are left alone, since "3 tacos" is already the serving.
_SINGLE_UNITS = "slice|bowl|burger|sandwich|sub|burrito|plate|order|roll|cup|serving|quesadilla|salad|bagel|wrap"
_QTY_RE = re.compile(
    rf"^\s*(?P<n>\d+(?:\.\d+)?|{'|'.join(_NUMBER_WORDS)})\s*(?:x\s*)?(?P<unit>(?:{_SINGLE_UNITS})(?:e?s)?)\b(?:\s+of)?\s*",
    re.IGNORECASE,
)


_MULTI_COUNT = re.compile(r"\b(tacos?|wings?|tenders?|strips?|nuggets?|pancakes?|pieces?|pcs?|rolls? of)\b", re.I)
_LEADING_NUMBER = re.compile(r"^\s*(?P<n>\d+|two|three|four|five|six)\s+(?P<rest>\S.*)$", re.IGNORECASE)


def quantity_from_text(query: str) -> tuple[float | None, str]:
    """'2 slices of pepperoni pizza' -> (2, 'slices pepperoni pizza'); '2 big macs' -> (2, 'big macs').
    Returns (None, query) if no quantity is found."""
    m = _QTY_RE.match(query)
    if not m:
        lead = _LEADING_NUMBER.match(query)
        if not lead or _MULTI_COUNT.search(lead.group("rest")):
            return None, query
        raw = lead.group("n").lower()
        n = float(raw) if raw.isdigit() else float(_NUMBER_WORDS[raw])
        return (n, lead.group("rest").strip()) if 0 < n <= 20 else (None, query)
    raw = m.group("n").lower()
    n = float(raw) if raw[0].isdigit() else float(_NUMBER_WORDS[raw])
    if not 0 < n <= 20:
        return None, query
    rest = query[m.end() :].strip()
    return n, f"{m.group('unit')} {rest}".strip()


class NotResolved(LookupError):
    def __init__(self, message: str, warnings: list[str]):
        super().__init__(message)
        self.warnings = warnings


def _range(calories: float | None, spread: float) -> CalorieRange | None:
    if calories is None:
        return None
    return CalorieRange(low=round(calories * (1 - spread)), high=round(calories * (1 + spread)))


class Resolver:
    def __init__(
        self,
        usda: USDAProvider | None,
        chain_providers: list[ChainProvider] | None = None,
        local_db: LocalChainDB | None = None,
        decomposer: Decomposer | None = None,
    ):
        self.usda = usda
        self.chain_providers = chain_providers or []
        self.local_db = local_db
        self.decomposer = decomposer

    def enabled_sources(self) -> dict:
        return {
            "local_chain_db": self.local_db.count() if self.local_db else None,
            "chain_apis": [p.name for p in self.chain_providers],
            "usda": self.usda is not None,
            "decomposer": type(self.decomposer).__name__ if self.decomposer else None,
        }

    def resolve(self, req: ResolveRequest) -> NutritionResult:
        warnings: list[str] = []
        if req.quantity == 1:
            qty, cleaned = quantity_from_text(req.query)
            if qty is not None and qty != 1:
                warnings.append(f"quantity {qty:g} read from the text")
                original = req.query
                req = req.model_copy(update={"quantity": qty, "query": cleaned})
                result = self._resolve(req, warnings)
                return result.model_copy(update={"query": original})
        return self._resolve(req, warnings)

    def _resolve(self, req: ResolveRequest, warnings: list[str]) -> NutritionResult:

        # Tier 1: own chain database.
        if self.local_db:
            cand = self.local_db.lookup(req.query, req.restaurant)
            if cand:
                return self._from_candidate(req, cand, Tier.CHAIN_LOCAL, warnings)

        # Tier 2: licensed chain APIs.
        for provider in self.chain_providers:
            try:
                cand = provider.lookup(req.query, req.restaurant)
            except ProviderError as exc:
                warnings.append(str(exc))
                continue
            if cand:
                return self._from_candidate(req, cand, Tier.CHAIN_API, warnings)

        if req.restaurant:
            warnings.append(f"'{req.query}' not found for {req.restaurant} in chain sources; estimating instead")

        # Tier 3: strong generic USDA match (skipped for photos: the photo is the better evidence).
        generic: GenericFood | None = None
        if self.usda and not req.image_base64:
            try:
                generic = self.usda.best_match(req.query, DISH_TYPES)
            except ProviderError as exc:
                warnings.append(str(exc))
            if generic and generic.score >= GENERIC_THRESHOLD:
                return self._from_generic(req, generic, warnings, confidence=0.6)

        # Tier 4: LLM decomposition + USDA ingredient math.
        if self.decomposer and self.usda:
            try:
                return self._decompose(req, warnings)
            except (DecomposerError, ProviderError) as exc:
                warnings.append(f"decomposition failed: {exc}")

        if generic:
            warnings.append(f"weak match: '{generic.name}' (score {generic.score:.0f}); verify before relying on it")
            return self._from_generic(req, generic, warnings, confidence=0.3)

        raise NotResolved(f"no nutrition source could resolve '{req.query}'", warnings)

    # Builders -----------------------------------------------------------------------------------

    def _from_candidate(self, req: ResolveRequest, cand: Candidate, tier: Tier, warnings: list[str]) -> NutritionResult:
        confidence = 0.9 if tier == Tier.CHAIN_LOCAL else 0.85
        if cand.data_year and date.today().year - cand.data_year > STALE_YEARS:
            confidence -= 0.2
            warnings.append(f"chain data is from {cand.data_year}; the menu item may have changed")
        missing = cand.nutrients.missing()
        if missing:
            warnings.append(f"{cand.source.provider} did not provide: {', '.join(missing)}")
        nutrients = cand.nutrients.scaled(req.quantity)
        return NutritionResult(
            query=req.query,
            matched_name=cand.name,
            restaurant=cand.restaurant,
            serving=cand.serving,
            grams=round(cand.grams * req.quantity, 1) if cand.grams else None,
            quantity=req.quantity,
            nutrients=nutrients,
            tier=tier,
            confidence=round(confidence * min(1.0, cand.score / 100 + 0.1), 2),
            calorie_range=_range(nutrients.calories, CHAIN_SPREAD),
            sources=[cand.source],
            warnings=warnings,
        )

    def _from_generic(
        self, req: ResolveRequest, food: GenericFood, warnings: list[str], confidence: float
    ) -> NutritionResult:
        portion = choose_portion(req.query, food.portions)
        if portion is None:
            grams, serving = 100.0, "100 g (no standard portion in USDA)"
            warnings.append("no standard portion found; showing per 100 g")
            confidence -= 0.1
        else:
            grams, serving = portion.grams, portion.description
            if "quantity not specified" in serving.lower():
                confidence -= 0.05
        total_grams = grams * req.quantity
        nutrients = food.per_100g.scaled(total_grams / 100)
        return NutritionResult(
            query=req.query,
            matched_name=food.name,
            serving=serving,
            grams=round(total_grams, 1),
            quantity=req.quantity,
            nutrients=nutrients,
            tier=Tier.GENERIC,
            confidence=round(max(confidence, 0.1), 2),
            calorie_range=_range(nutrients.calories, GENERIC_SPREAD),
            sources=[food.source],
            warnings=warnings,
        )

    def _decompose(self, req: ResolveRequest, outer_warnings: list[str]) -> NutritionResult:
        assert self.decomposer and self.usda
        decomp = self.decomposer.decompose(req.query, req.restaurant, req.image_base64, req.image_media_type)
        decomp, clamp_warnings = sanitize(decomp)
        # Notes stay local until the decomposition succeeds, so a failed attempt leaves no stray notes.
        warnings = [*outer_warnings, *clamp_warnings, *(f"assumption: {a}" for a in decomp.assumptions)]

        total = Nutrients()
        components: list[Component] = []
        matched_grams = 0.0
        all_grams = sum(i.grams for i in decomp.ingredients) or 1.0
        for ing in decomp.ingredients:
            food = self.usda.best_match(ing.usda_query, INGREDIENT_TYPES)
            if food is None or food.score < INGREDIENT_THRESHOLD:
                warnings.append(f"no USDA match for ingredient '{ing.name}'; excluded from totals")
                components.append(Component(name=ing.name, grams=ing.grams))
                continue
            n = food.per_100g.scaled(ing.grams / 100)
            total = total + n
            matched_grams += ing.grams
            components.append(
                Component(name=ing.name, grams=ing.grams, matched_food=food.name, nutrients=n, source=food.source)
            )
        if matched_grams == 0:
            raise DecomposerError("none of the ingredients matched USDA foods")

        coverage = matched_grams / all_grams
        base = 0.35 if req.image_base64 else 0.45
        if decomp.match_score is not None:  # local model: scale by how close the reused recipe is
            base *= min(1.0, decomp.match_score + 0.2)
        spread = UNCERTAINTY_SPREAD[decomp.portion_uncertainty]
        nutrients = total.scaled(req.quantity)
        sources = [c.source for c in components if c.source]
        return NutritionResult(
            query=req.query,
            matched_name=decomp.dish_name,
            restaurant=req.restaurant,
            serving=decomp.serving_description,
            grams=round(all_grams * req.quantity, 1),
            quantity=req.quantity,
            nutrients=nutrients,
            tier=Tier.DECOMPOSED,
            confidence=round(base * coverage, 2),
            calorie_range=_range(nutrients.calories, spread),
            sources=list({s.reference: s for s in sources}.values()),
            components=components,
            warnings=warnings,
        )
