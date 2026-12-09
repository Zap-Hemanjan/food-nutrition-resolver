"""End-to-end smoke test of the fine-tuning pipeline on CPU with a tiny offline model.

Skipped unless the training extras are installed (pip install -r training/requirements.txt).
prepare data -> build tiny model -> LoRA fine-tune -> load in the service -> generate.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True, text=True)


def test_pipeline_end_to_end(tmp_path):
    sft, base, out = tmp_path / "sft", tmp_path / "tiny", tmp_path / "ft"
    run("scripts/prepare_sft_data.py", "--data", "data/training/seed_recipes.jsonl", "--out-dir", str(sft))
    run("training/make_tiny_model.py", "--out", str(base), "--corpus", str(sft / "train.jsonl"), "--hidden", "64")
    run(
        "training/finetune_lora.py",
        "--base-model", str(base),
        "--train", str(sft / "train.jsonl"),
        "--val", str(sft / "val.jsonl"),
        "--out", str(out),
        "--max-steps", "5",
        "--batch-size", "4",
        "--grad-accum", "1",
    )  # fmt: skip
    meta = json.loads((out / "decomposer_meta.json").read_text())
    assert meta["metrics"]["steps"] == 5 and meta["prompt_version"] == 1
    assert (out / "adapter_config.json").exists()

    from nutrition_resolver.finetuned import TransformersBackend
    from nutrition_resolver.sft_format import prompt_messages

    text = TransformersBackend(out, max_new_tokens=8).generate(prompt_messages("pizza"))
    assert isinstance(text, str)
