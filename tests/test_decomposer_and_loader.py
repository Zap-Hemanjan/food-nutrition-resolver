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


def test_fndds_builder_scales_recipe_to_portion(tmp_path):
    (tmp_path / "food.csv").write_text('fdc_id,data_type,description\n"10","survey_fndds_food","Test stew"\n')
    (tmp_path / "input_food.csv").write_text(
        "id,fdc_id,fdc_id_of_input_food,seq_num,amount,sr_code,sr_description,unit,gram_weight\n"
        '1,10,,1,1,1,"Beef, cooked",,300\n'
        '2,10,,2,1,2,"Potatoes, boiled",,700\n'
    )
    (tmp_path / "food_portion.csv").write_text(
        "id,fdc_id,seq_num,amount,measure_unit_id,portion_description,modifier,gram_weight\n"
        "1,10,1,1,9999,1 cup,,250\n"
        "2,10,2,1,9999,Quantity not specified,,500\n"
    )
    rows = _load_script("build_training_data").build(tmp_path, min_ingredients=2)
    assert len(rows) == 1
    r = rows[0]
    assert r["dish"] == "Test stew" and r["source"] == "fndds"
    assert [i["grams"] for i in r["ingredients"]] == [150.0, 350.0]  # 1000 g recipe -> 500 g portion
    assert "Quantity not specified" in r["serving"]
