import json

import httpx
import pytest

from nutrition_resolver.models import ResolveRequest, Tier
from nutrition_resolver.providers.base import ProviderError
from nutrition_resolver.providers.usda import USDAProvider
from nutrition_resolver.resolver import Resolver, quantity_from_text

from .conftest import USDA_FIXTURES, usda_handler


@pytest.mark.parametrize(
    "text, qty, rest",
    [
        ("2 slices of pepperoni pizza", 2, "slices pepperoni pizza"),
        ("two bowls chicken burrito bowl", 2, "bowls chicken burrito bowl"),
        ("half order fries", 0.5, "order fries"),
        ("2 big macs", 2, "big macs"),
        ("3 tacos", None, "3 tacos"),  # the serving is already "3 tacos"
        ("10 wings", None, "10 wings"),
        ("4 chicken tenders", None, "4 chicken tenders"),
        ("chicken biryani", None, "chicken biryani"),
        ("50 burgers", None, "50 burgers"),  # out of range
    ],
)
def test_quantity_from_text(text, qty, rest):
    assert quantity_from_text(text) == (qty, rest)


@pytest.fixture
def pizza_queries(monkeypatch):
    for q in ("slices pizza slice cheese", "2 slices of pizza slice cheese"):
        monkeypatch.setitem(USDA_FIXTURES, q, USDA_FIXTURES["pizza slice cheese"])


def test_resolver_applies_text_quantity(usda, pizza_queries):
    res = Resolver(usda=usda).resolve(ResolveRequest(query="2 slices of pizza slice cheese"))
    assert res.tier == Tier.GENERIC
    assert res.quantity == 2 and res.nutrients.calories == 400  # 200 kcal per 100 g slice x 2
    assert res.query == "2 slices of pizza slice cheese"
    assert "quantity 2 read from the text" in res.warnings


def test_explicit_quantity_wins_over_text(usda, pizza_queries):
    res = Resolver(usda=usda).resolve(ResolveRequest(query="2 slices of pizza slice cheese", quantity=3))
    assert res.quantity == 3


def test_disk_cache_round_trip_and_offline(tmp_path):
    cache = tmp_path / "usda_cache.json"
    calls = []

    def counting(request):
        calls.append(1)
        return usda_handler(request)

    online = USDAProvider("K", client=httpx.Client(transport=httpx.MockTransport(counting)), disk_cache=cache)
    first = online.best_match("pizza slice cheese")
    # dish search + one restaurant-version search (no restaurant entry in the first results)
    assert first and len(calls) == 2 and cache.exists()
    assert json.loads(cache.read_text())  # saved

    def no_network(request):
        raise AssertionError("offline mode must not call the API")

    offline = USDAProvider(
        "K", client=httpx.Client(transport=httpx.MockTransport(no_network)), disk_cache=cache, offline=True
    )
    again = offline.best_match("pizza slice cheese")
    assert again.name == first.name and again.per_100g == first.per_100g
    assert again.portions == first.portions
    with pytest.raises(ProviderError, match="offline"):
        offline.best_match("something never saved")


def test_fixture_queries_unchanged():
    assert "pizza slice cheese" in USDA_FIXTURES


def _counting_client(responses: list, seen: list):
    def handler(request: httpx.Request):
        seen.append(request)
        status, body, headers = responses.pop(0) if responses else (200, {"foods": []}, {})
        return httpx.Response(status, json=body, headers=headers)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_word_order_and_dish_vs_ingredient_share_one_call():
    seen = []
    usda = USDAProvider("SECRET", client=_counting_client([(200, {"foods": []}, {})], seen))
    usda.best_match("cheese pizza")  # dish preference
    usda.best_match("Pizza, Cheese", ["Foundation", "SR Legacy", "Survey (FNDDS)"])  # ingredient preference
    usda.best_match("pizza cheese")
    assert len(seen) == 1
    assert usda.stats["live_calls"] == 1 and usda.stats["memory_hits"] == 2


def test_key_sent_in_header_not_url():
    seen = []
    USDAProvider("SECRET", client=_counting_client([], seen)).search("rice")
    assert seen[0].headers["X-Api-Key"] == "SECRET"
    assert "SECRET" not in str(seen[0].url)


def test_stops_at_quota_reserve_and_max_calls():
    seen = []
    low = [(200, {"foods": []}, {"X-RateLimit-Remaining": "20"})]
    usda = USDAProvider("K", client=_counting_client(low, seen), quota_reserve=25)
    usda.search("rice")  # allowed; response says 20 left
    with pytest.raises(ProviderError, match="requests left"):
        usda.search("beans")
    assert len(seen) == 1

    seen2 = []
    capped = USDAProvider("K", client=_counting_client([], seen2), max_calls=2)
    capped.search("a1")
    capped.search("b2")
    with pytest.raises(ProviderError, match="max_calls"):
        capped.search("c3")
    assert len(seen2) == 2


def test_rate_limit_blocks_further_calls():
    seen = []
    usda = USDAProvider("K", client=_counting_client([(429, {}, {})], seen))
    with pytest.raises(ProviderError, match="rate limit"):
        usda.search("rice")
    with pytest.raises(ProviderError, match="stopped"):
        usda.search("beans")
    assert len(seen) == 1


def test_network_error_message_hides_url():
    def boom(request):
        raise httpx.ConnectError(f"failed to reach {request.url}")

    usda = USDAProvider("SECRET", client=httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(ProviderError) as exc:
        usda.search("rice")
    assert "SECRET" not in str(exc.value) and "nal.usda.gov" not in str(exc.value)


def test_cross_check_flags_disagreement(usda):
    from nutrition_resolver.models import Decomposition, Ingredient

    from .conftest import FakeDecomposer

    # USDA "pizza" = 200 kcal and 10 g protein per 100 g; this "recipe" is plain chicken (31 g protein per 100 g)
    cheap = FakeDecomposer(
        Decomposition(
            dish_name="Chicken plate",
            serving_description="1 plate",
            portion_uncertainty="medium",
            ingredients=[Ingredient(name="chicken", grams=300, usda_query="chicken breast, grilled")],
            match_score=0.5,  # a loose match: enough to warn, not enough to replace USDA
        )
    )
    cheap.cheap = True
    res = Resolver(usda=usda, decomposer=cheap).resolve(ResolveRequest(query="pizza slice cheese"))
    # Protein differs by 21 g per 100 g, but the recipe match is weak (no match_score boost): keep USDA, warn
    assert res.tier == Tier.GENERIC and res.nutrients.calories == 200
    assert any("cross-check" in w for w in res.warnings)
    assert res.calorie_range.low <= 160  # covers the recipe's 160 kcal per 100 g at this 100 g portion
    assert res.confidence < 0.6


def test_cross_check_prefers_strong_recipe_over_mismatched_usda(usda):
    from nutrition_resolver.models import Decomposition, Ingredient

    from .conftest import FakeDecomposer

    cheap = FakeDecomposer(
        Decomposition(
            dish_name="Chicken plate",
            serving_description="1 plate",
            portion_uncertainty="low",
            ingredients=[Ingredient(name="chicken", grams=300, usda_query="chicken breast, grilled")],
            match_score=1.0,
        )
    )
    cheap.cheap = True
    res = Resolver(usda=usda, decomposer=cheap).resolve(ResolveRequest(query="pizza slice cheese", quantity=2))
    assert res.tier == Tier.DECOMPOSED and res.nutrients.calories == 960  # 160 kcal/100 g x 300 g x 2
    assert any("using the recipe estimate" in w for w in res.warnings)
    assert any("food-details/1/" in (s.reference or "") for s in res.sources)  # USDA entry still cited


def test_cross_check_quiet_when_recipe_serving_is_smaller(usda):
    from nutrition_resolver.models import Decomposition, Ingredient

    from .conftest import FakeDecomposer

    # Same food as USDA's (pizza, 200 kcal/100 g), recipe serving not bigger: no cross-check, no portion note.
    cheap = FakeDecomposer(
        Decomposition(
            dish_name="Big pizza",
            serving_description="1 slice",
            portion_uncertainty="medium",
            ingredients=[Ingredient(name="pizza", grams=100, usda_query="pizza slice cheese")],
        )
    )
    cheap.cheap = True
    res = Resolver(usda=usda, decomposer=cheap).resolve(ResolveRequest(query="pizza slice cheese"))
    assert not any("cross-check" in w or w.startswith("portion:") for w in res.warnings)


def test_cross_check_skipped_for_costly_decomposers(usda):
    from .conftest import FakeDecomposer

    llm = FakeDecomposer()  # not marked cheap, like Claude: must not be called for a generic answer
    res = Resolver(usda=usda, decomposer=llm).resolve(ResolveRequest(query="pizza slice cheese"))
    assert res.tier == Tier.GENERIC and not llm.calls


def test_portion_warning_when_restaurant_serving_is_larger(usda):
    from nutrition_resolver.models import Decomposition, Ingredient

    from .conftest import FakeDecomposer

    # Same food density as USDA's (pizza 200 kcal/100 g) but a 300 g serving vs USDA's 100 g slice
    cheap = FakeDecomposer(
        Decomposition(
            dish_name="Restaurant pizza plate",
            serving_description="1 plate",
            portion_uncertainty="medium",
            ingredients=[Ingredient(name="pizza", grams=300, usda_query="pizza slice cheese")],
        )
    )
    cheap.cheap = True
    res = Resolver(usda=usda, decomposer=cheap).resolve(ResolveRequest(query="pizza slice cheese"))
    assert res.tier == Tier.GENERIC and res.nutrients.calories == 200
    assert any(w.startswith("portion:") for w in res.warnings)
    assert res.calorie_range.high >= 600
