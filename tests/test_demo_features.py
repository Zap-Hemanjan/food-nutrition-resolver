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
    assert first and len(calls) == 1 and cache.exists()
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
