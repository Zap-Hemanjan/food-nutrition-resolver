"""Fine-tuned decomposer: prompt format, data prep, serving backends and cascade. No torch needed."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from nutrition_resolver.config import Settings
from nutrition_resolver.decomposer import DecomposerError
from nutrition_resolver.factory import build_decomposer
from nutrition_resolver.finetuned import CascadeDecomposer, FinetunedDecomposer, OpenAICompatibleBackend
from nutrition_resolver.local_model import LocalModelDecomposer, RecipeRetrievalModel, load_recipes
from nutrition_resolver.sft_format import (
    SYSTEM_PROMPT,
    extract_json,
    parse_output,
    prompt_messages,
    target_json,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "training" / "seed_recipes.jsonl"

GOOD = {
    "dish_name": "Lamb vindaloo",
    "serving_description": "1 plate (~450 g)",
    "portion_uncertainty": "high",
    "ingredients": [
        {"name": "lamb", "grams": 180, "usda_query": "lamb, leg, cooked"},
        {"name": "rice", "grams": 200, "usda_query": "rice, white, long-grain, cooked"},
    ],
}


def test_target_json_roundtrips_through_parser():
    recipe = json.loads(SEED.read_text().splitlines()[0])
    decomp = parse_output(target_json(recipe))
    assert decomp.dish_name == recipe["dish"]
    assert len(decomp.ingredients) == len(recipe["ingredients"])


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(GOOD),
        "```json\n" + json.dumps(GOOD) + "\n```",
        "Sure! " + json.dumps(GOOD) + " Hope that helps {not json}",
    ],
)
def test_extract_json_tolerates_wrappers(text):
    assert extract_json(text)["dish_name"] == "Lamb vindaloo"


def test_extract_json_handles_braces_inside_strings():
    data = dict(GOOD, serving_description="1 plate {large}")
    assert extract_json(json.dumps(data))["serving_description"] == "1 plate {large}"


@pytest.mark.parametrize("text", ["no json here", '{"dish_name": "x"', '{"dish_name": "x"}'])
def test_parse_output_rejects_bad_output(text):
    with pytest.raises(ValueError):
        parse_output(text)


def test_prompt_messages_shape():
    msgs = prompt_messages("pad thai", "Thai Place")
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1]["content"] == "Dish: pad thai\nRestaurant: Thai Place"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prepare_sft_split_has_no_dish_leakage(tmp_path, monkeypatch):
    prep = _script("prepare_sft_data")
    monkeypatch.setattr(
        "sys.argv", ["prepare_sft_data.py", "--data", str(SEED), "--out-dir", str(tmp_path), "--val-share", "0.2"]
    )
    assert prep.main() == 0
    rows = lambda name: [json.loads(x) for x in (tmp_path / name).read_text().splitlines()]  # noqa: E731
    train, val = rows("train.jsonl"), rows("val.jsonl")
    assert {r["dish"] for r in train}.isdisjoint({r["dish"] for r in val})
    assert len(val) == len(rows("val_recipes.jsonl"))  # one plain phrasing per val dish
    assert len(train) > len(rows("train_recipes.jsonl"))  # augmented
    for r in train[:5]:
        roles = [m["role"] for m in r["messages"]]
        assert roles == ["system", "user", "assistant"]
        parse_output(r["messages"][-1]["content"])  # every target is valid


def _server(replies: list[str], seen: list):
    def handler(req: httpx.Request):
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": replies.pop(0)}}]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_openai_backend_and_retry_on_bad_output():
    seen = []
    backend = OpenAICompatibleBackend(
        "http://vllm:8001/v1/", "dish", api_key="k", client=_server(["oops, not json", json.dumps(GOOD)], seen)
    )
    decomp = FinetunedDecomposer(backend, retries=1).decompose("lamb vindaloo")
    assert decomp.dish_name == "Lamb vindaloo"
    assert "fine-tuned" in decomp.assumptions[-1]
    assert len(seen) == 2 and seen[0]["temperature"] == 0 and seen[0]["model"] == "dish"
    assert seen[0]["messages"] == prompt_messages("lamb vindaloo")  # same prompt as training


def test_finetuned_gives_up_after_retries():
    backend = OpenAICompatibleBackend("http://x/v1", "dish", client=_server(["bad", "worse"], []))
    with pytest.raises(DecomposerError, match="unusable output"):
        FinetunedDecomposer(backend, retries=1).decompose("x")


def test_server_error_becomes_decomposer_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(DecomposerError, match="server error"):
        FinetunedDecomposer(OpenAICompatibleBackend("http://x/v1", "dish", client=client)).decompose("x")


def test_cascade_prefers_known_recipe_then_generates():
    retrieval = LocalModelDecomposer(RecipeRetrievalModel().fit(load_recipes([SEED])), min_similarity=0.6)
    seen = []
    finetuned = FinetunedDecomposer(
        OpenAICompatibleBackend("http://x/v1", "dish", client=_server([json.dumps(GOOD)], seen))
    )
    cascade = CascadeDecomposer([retrieval, finetuned])

    known = cascade.decompose("slice of pepperoni pizza")
    assert known.dish_name == "Pepperoni pizza slice" and not seen  # retrieval answered; model not called

    new = cascade.decompose("lamb vindaloo")
    assert new.dish_name == "Lamb vindaloo" and len(seen) == 1


def test_cascade_reports_all_errors():
    class Fails:
        def decompose(self, *a, **k):
            raise DecomposerError("nope")

    with pytest.raises(DecomposerError, match="Fails: nope; Fails: nope"):
        CascadeDecomposer([Fails(), Fails()]).decompose("x")


def test_factory_auto_picks_finetuned_cascade(tmp_path):
    settings = Settings(
        llm_provider="auto",
        finetuned_backend="openai",
        finetuned_base_url="http://localhost:8001/v1",
        finetuned_model="dish",
        local_model_path=str(tmp_path / "m.joblib"),
        training_data_dir=str(SEED.parent),
    )
    dec = build_decomposer(settings)
    assert isinstance(dec, CascadeDecomposer)
    assert isinstance(dec.decomposers[0], LocalModelDecomposer)
    assert isinstance(dec.decomposers[1], FinetunedDecomposer)


def test_factory_finetuned_requires_settings():
    with pytest.raises(RuntimeError, match="FINETUNED_BASE_URL"):
        build_decomposer(Settings(llm_provider="finetuned", finetuned_backend="openai"))
