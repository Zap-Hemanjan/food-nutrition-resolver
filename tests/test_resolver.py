import pytest

from nutrition_resolver.models import Candidate, Nutrients, ResolveRequest, Source, Tier
from nutrition_resolver.providers.base import ProviderError
from nutrition_resolver.resolver import NotResolved, Resolver

from .conftest import FakeDecomposer


class FakeChain:
    def __init__(self, name, candidate=None, error=None):
        self.name = name
        self.candidate = candidate
        self.error = error
        self.calls = 0

    def lookup(self, query, restaurant):
        self.calls += 1
        if self.error:
            raise ProviderError(self.error)
        return self.candidate


def chain_candidate(provider="fake_api"):
    return Candidate(
        name="Spicy Bowl",
        restaurant="Bowlhouse",
        serving="1 bowl",
        grams=400,
        nutrients=Nutrients(calories=500, protein_g=25, total_fat_g=20, total_carbs_g=55),
        source=Source(provider=provider, attribution="Powered by Fake"),
        score=95,
    )


def test_local_db_wins_first(local_db, usda):
    api = FakeChain("fake_api", chain_candidate())
    r = Resolver(usda=usda, chain_providers=[api], local_db=local_db)
    res = r.resolve(ResolveRequest(query="testburger co double stack burger"))
    assert res.tier == Tier.CHAIN_LOCAL
    assert res.nutrients.calories == 600
    assert res.calorie_range.low == 480 and res.calorie_range.high == 720
    assert api.calls == 0


def test_restaurant_param_and_quantity(local_db, usda):
    r = Resolver(usda=usda, local_db=local_db)
    res = r.resolve(ResolveRequest(query="double stack burger", restaurant="Testburger", quantity=2))
    assert res.nutrients.calories == 1200
    assert res.grams == 500
    assert "did not provide" in " ".join(res.warnings)  # sugars, fiber, etc. are missing in the fixture


def test_stale_chain_data_is_flagged(local_db, usda):
    r = Resolver(usda=usda, local_db=local_db)
    res = r.resolve(ResolveRequest(query="crunchy taco", restaurant="Old Taco Shack"))
    assert res.tier == Tier.CHAIN_LOCAL
    assert any("2018" in w for w in res.warnings)
    assert res.confidence < 0.8


def test_chain_api_fallthrough_on_error(usda):
    broken = FakeChain("broken", error="broken: quota hit")
    working = FakeChain("fake_api", chain_candidate())
    r = Resolver(usda=usda, chain_providers=[broken, working])
    res = r.resolve(ResolveRequest(query="spicy bowl", restaurant="Bowlhouse"))
    assert res.tier == Tier.CHAIN_API
    assert res.sources[0].attribution == "Powered by Fake"
    assert any("quota" in w for w in res.warnings)


def test_generic_tier_uses_named_portion(usda):
    r = Resolver(usda=usda, decomposer=FakeDecomposer())
    res = r.resolve(ResolveRequest(query="pizza slice cheese"))
    assert res.tier == Tier.GENERIC
    assert res.serving == "1 slice"
    assert res.nutrients.calories == 200  # 200 kcal/100 g x 100 g


def test_decomposition_when_no_strong_generic_match(usda):
    dec = FakeDecomposer()
    r = Resolver(usda=usda, decomposer=dec)
    res = r.resolve(ResolveRequest(query="grilled chicken rice bowl from a local spot"))
    assert res.tier == Tier.DECOMPOSED
    # rice 130 kcal/100 g x 200 g = 260; chicken 160 x 1.5 = 240
    assert res.nutrients.calories == 500
    assert res.nutrients.protein_g == pytest.approx(2.7 * 2 + 31 * 1.5)
    assert len(res.components) == 2
    assert res.calorie_range.low == 325 and res.calorie_range.high == 675  # medium = +/-35%
    assert dec.calls and dec.calls[0][2] is False


def test_photo_goes_straight_to_decomposition(usda):
    dec = FakeDecomposer()
    r = Resolver(usda=usda, decomposer=dec)
    res = r.resolve(ResolveRequest(query="pizza slice cheese", image_base64="aGVsbG8="))
    assert res.tier == Tier.DECOMPOSED
    assert dec.calls[0][2] is True


def test_unmatched_ingredient_lowers_confidence(usda):
    from nutrition_resolver.models import Decomposition, Ingredient

    dec = FakeDecomposer(
        Decomposition(
            dish_name="Mystery bowl",
            serving_description="1 bowl",
            portion_uncertainty="high",
            ingredients=[
                Ingredient(name="rice", grams=200, usda_query="rice, white, cooked"),
                Ingredient(name="mystery sauce", grams=200, usda_query="unobtainium sauce"),
            ],
        )
    )
    res = Resolver(usda=usda, decomposer=dec).resolve(ResolveRequest(query="mystery bowl"))
    assert res.nutrients.calories == 260
    assert res.confidence == pytest.approx(0.45 * 0.5, abs=0.01)
    assert any("mystery sauce" in w for w in res.warnings)


def test_not_resolved_raises(usda):
    with pytest.raises(NotResolved):
        Resolver(usda=usda).resolve(ResolveRequest(query="unobtainium sauce"))
