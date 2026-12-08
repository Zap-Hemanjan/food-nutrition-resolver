import json
from pathlib import Path

import pytest

from nutrition_resolver.config import Settings
from nutrition_resolver.decomposer import DecomposerError
from nutrition_resolver.factory import build_decomposer
from nutrition_resolver.local_model import (
    LocalModelDecomposer,
    RecipeRetrievalModel,
    load_recipes,
    weighted_ingredient_overlap,
)
from nutrition_resolver.models import ResolveRequest, Tier
from nutrition_resolver.resolver import Resolver

SEED = Path(__file__).resolve().parents[1] / "data" / "training" / "seed_recipes.jsonl"


@pytest.fixture(scope="module")
def model() -> RecipeRetrievalModel:
    return RecipeRetrievalModel().fit(load_recipes([SEED]))


def test_seed_data_is_valid():
    recipes = load_recipes([SEED])
    assert len(recipes) >= 40
    for r in recipes:
        assert r.ingredients and all(i["grams"] > 0 and i["usda_query"] for i in r.ingredients)
        assert 50 <= r.total_grams <= 1200, r.dish


@pytest.mark.parametrize(
    "query, dish",
    [
        ("chicken bowl from a local mexican place", "Chicken burrito bowl"),
        ("slice of pepperoni pizza", "Pepperoni pizza slice"),
        ("chiken tikka masala", "Chicken tikka masala with rice"),  # typo
        ("pho with beef", "Beef pho"),
        ("wings", "Buffalo wings"),
    ],
)
def test_predicts_known_dishes(model, query, dish):
    recipe, score = model.predict(query, k=1)[0]
    assert recipe.dish == dish
    assert score >= 0.35


@pytest.mark.parametrize("query", ["lamb vindaloo", "mango lassi", "veggie burger"])
def test_unknown_dishes_score_low(model, query):
    assert model.predict(query, k=1)[0][1] < 0.35


def test_decomposer_rejects_unknown_and_photos(model):
    dec = LocalModelDecomposer(model)
    with pytest.raises(DecomposerError, match="no similar dish"):
        dec.decompose("lamb vindaloo")
    with pytest.raises(DecomposerError, match="text only"):
        dec.decompose("pizza", image_base64="aGk=")
    out = dec.decompose("pepperoni pizza slice")
    assert out.match_score and out.match_score > 0.8 and out.portion_uncertainty == "medium"


def test_save_load_roundtrip(model, tmp_path):
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = RecipeRetrievalModel.load(path)
    assert loaded.predict("burrito bowl", k=1)[0][0].dish == model.predict("burrito bowl", k=1)[0][0].dish


def test_overlap_metric():
    a = [{"usda_query": "rice", "grams": 100}, {"usda_query": "beans", "grams": 100}]
    assert weighted_ingredient_overlap(a, a) == 1
    assert weighted_ingredient_overlap(a[:1], a) == 0.5


def test_resolver_uses_local_model_end_to_end(model, usda):
    # The conftest USDA fake knows "rice, white, cooked" and "chicken breast, grilled" only,
    # so use a tiny custom recipe whose usda_query values it can answer.
    tiny = RecipeRetrievalModel().fit(
        load_recipes(
            [
                _write_jsonl(
                    [
                        {
                            "dish": "Chicken and rice plate",
                            "ingredients": [
                                {"name": "rice", "grams": 200, "usda_query": "rice, white, cooked"},
                                {"name": "chicken", "grams": 150, "usda_query": "chicken breast, grilled"},
                            ],
                        }
                    ]
                )
            ]
        )
    )
    res = Resolver(usda=usda, decomposer=LocalModelDecomposer(tiny)).resolve(
        ResolveRequest(query="chicken and rice plate from the halal cart")
    )
    assert res.tier == Tier.DECOMPOSED
    assert res.nutrients.calories == 500  # 130 x 2 + 160 x 1.5
    assert any("local model matched" in w for w in res.warnings)


def test_factory_auto_trains_local_model(tmp_path, monkeypatch):
    settings = Settings(
        llm_provider="auto",
        anthropic_key_set=False,
        local_model_path=str(tmp_path / "models" / "m.joblib"),
        training_data_dir=str(SEED.parent),
    )
    dec = build_decomposer(settings)
    assert isinstance(dec, LocalModelDecomposer)
    assert (tmp_path / "models" / "m.joblib").exists()


def test_factory_none_without_data(tmp_path):
    settings = Settings(
        llm_provider="auto", local_model_path=str(tmp_path / "x.joblib"), training_data_dir=str(tmp_path)
    )
    assert build_decomposer(settings) is None


_counter = iter(range(10_000))


def _write_jsonl(rows) -> Path:
    import tempfile

    path = Path(tempfile.gettempdir()) / f"nr_test_{next(_counter)}.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    return path
