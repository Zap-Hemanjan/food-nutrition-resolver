import csv
import importlib.util
from pathlib import Path

import pytest

from nutrition_resolver.config import Settings
from nutrition_resolver.factory import build_local_db
from nutrition_resolver.matching import MATCH_THRESHOLD, score_candidate
from nutrition_resolver.models import ResolveRequest, Tier
from nutrition_resolver.providers.local_db import LocalChainDB
from nutrition_resolver.resolver import Resolver, quantity_from_text

ROOT = Path(__file__).resolve().parents[1]
CHAINS = ROOT / "data" / "chains" / "usda_chain_items.csv"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "description, chain, expected",
    [
        ("McDONALD'S, Big Mac", "McDonald's", "Big Mac"),
        ("Cheeseburger (McDonalds)", "McDonald's", "Cheeseburger"),
        ("DOMINO'S 14\" Cheese Pizza, Crunchy Thin Crust", "Domino's", '14" Cheese Pizza, Crunchy Thin Crust'),
        ("Beverages, WENDY'S, tea, ready-to-drink", "Wendy's", "Beverages, tea, ready-to-drink"),
        ("CHICK-FIL-A, chicken sandwich", "Chick-fil-A", "Chicken sandwich"),
    ],
)
def test_item_name_strips_brand(description, chain, expected):
    imp = _script("import_usda_chains")
    assert imp.item_name(description, imp.chain_keys(chain)) == expected


def test_chain_keys_avoid_generic_words():
    imp = _script("import_usda_chains")
    assert not imp.mentions("Noodles, egg, cooked", imp.chain_keys("Noodles & Company"))
    assert not imp.mentions("Dressing, chipotle, light", imp.chain_keys("Chipotle Mexican Grill"))
    assert imp.mentions("McDONALD'S, Big Mac", imp.chain_keys("McDonald's"))


def test_pick_portion_prefers_slice_over_whole_pizza():
    imp = _script("import_usda_chains")
    portions = [{"description": "1.0 pizza", "grams": 900}, {"description": "1.0 slice", "grams": 110}]
    assert imp.pick_portion(portions)["grams"] == 110


@pytest.mark.parametrize("text", ["6 inch subway meatball marinara", "12 oz latte", "1 lb wings"])
def test_sizes_are_not_quantities(text):
    assert quantity_from_text(text) == (None, text)


def test_coverage_matching_for_long_chain_names():
    long_name = '14" Pepperoni Pizza, Classic Hand-Tossed Crust'
    assert score_candidate("2 slices dominos pepperoni pizza", None, long_name, "Domino's") >= MATCH_THRESHOLD
    # regular crust wins when none is named
    thin = score_candidate("dominos pepperoni pizza", None, '14" Pepperoni Pizza, Crunchy Thin Crust', "Domino's")
    assert score_candidate("dominos pepperoni pizza", None, long_name, "Domino's") > thin
    # a vaguer item never covers a more specific order
    assert score_candidate("chicken burrito bowl", "Chipotle", "Chicken", "Chipotle") < MATCH_THRESHOLD


def test_committed_chain_csv_is_valid():
    rows = list(csv.DictReader(CHAINS.open()))
    assert len(rows) >= 150
    assert {"McDonald's", "Burger King", "Taco Bell", "Subway"} <= {r["restaurant"] for r in rows}
    for r in rows:
        assert r["source_url"].startswith("https://fdc.nal.usda.gov/") and float(r["calories"]) >= 0
        assert r["data_year"] and float(r["grams"]) > 0


def test_auto_load_and_resolve_chain_items(tmp_path, usda):
    settings = Settings(local_db_path=str(tmp_path / "chains.db"), chain_data_dir=str(CHAINS.parent))
    db = build_local_db(settings)
    assert db.count() >= 150
    build_local_db(settings)  # second start does not duplicate
    assert LocalChainDB(settings.local_db_path).count() == db.count()

    res = Resolver(usda=usda, local_db=db).resolve(ResolveRequest(query="2 slices of dominos pepperoni pizza"))
    assert res.tier == Tier.CHAIN_LOCAL and res.quantity == 2
    assert "Pepperoni" in res.matched_name and "Hand-Tossed" in res.matched_name
    assert res.sources[0].reference.startswith("https://fdc.nal.usda.gov/")
