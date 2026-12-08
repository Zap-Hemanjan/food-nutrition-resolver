import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from nutrition_resolver.decomposer import ClaudeDecomposer, DecomposerError, sanitize
from nutrition_resolver.models import Decomposition, Ingredient
from nutrition_resolver.providers.local_db import LocalChainDB


class FakeMessages:
    def __init__(self, content):
        self.content = content
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(content=self.content)


def test_claude_decomposer_parses_tool_call_and_sends_image():
    payload = {
        "dish_name": "Pad thai",
        "serving_description": "1 plate",
        "portion_uncertainty": "medium",
        "ingredients": [{"name": "rice noodles", "grams": 200, "usda_query": "rice noodles, cooked"}],
    }
    messages = FakeMessages([SimpleNamespace(type="tool_use", input=payload)])
    dec = ClaudeDecomposer("test-model", client=SimpleNamespace(messages=messages))
    out = dec.decompose("pad thai", "Thai Place", image_base64="aGk=", media_type="image/png")
    assert out.dish_name == "Pad thai"
    sent = messages.kwargs
    assert sent["tool_choice"]["name"] == "report_decomposition"
    assert sent["messages"][0]["content"][0]["type"] == "image"


def test_claude_decomposer_rejects_bad_output():
    messages = FakeMessages([SimpleNamespace(type="tool_use", input={"dish_name": "x"})])
    dec = ClaudeDecomposer("m", client=SimpleNamespace(messages=messages))
    with pytest.raises(DecomposerError):
        dec.decompose("x")


def test_sanitize_clamps_implausible_weights():
    d = Decomposition(
        dish_name="x",
        serving_description="1",
        portion_uncertainty="low",
        ingredients=[Ingredient(name=f"i{n}", grams=1400, usda_query="q") for n in range(3)],
    )
    clean, warnings = sanitize(d)
    assert sum(i.grams for i in clean.ingredients) == pytest.approx(3000, abs=1)
    assert warnings


def _load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_menustat_loader_keeps_latest_year(tmp_path):
    csv_path = tmp_path / "menustat.csv"
    csv_path.write_text(
        "Restaurant,Item_Name,Serving_Size,Serving_Size_Unit,Calories,Total_Fat,Protein,Year\n"
        "Testburger Co,Classic Burger,200,g,500,25,25,2016\n"
        "Testburger Co,Classic Burger,200,g,520,26,25,2018\n"
    )
    rows = _load_script("load_chain_csv").read_menustat(csv_path)
    assert len(rows) == 1
    assert rows[0]["calories"] == 520 and rows[0]["grams"] == 200 and rows[0]["data_year"] == 2018

    db = LocalChainDB(":memory:")
    db.upsert_items(rows)
    db.upsert_items(rows)  # idempotent
    assert db.count() == 1
