"""Compare dish decomposers on held-out dishes from scripts/prepare_sft_data.py.

  # retrieval only
  python scripts/eval_decomposer.py
  # + fine-tuned model loaded in-process
  python scripts/eval_decomposer.py --finetuned-dir models/finetuned-decomposer
  # + fine-tuned model behind an OpenAI-compatible server (vLLM, Ollama)
  python scripts/eval_decomposer.py --base-url http://localhost:8001/v1 --served-model dish

Metrics per decomposer (on data/sft/val_recipes.jsonl, dishes never seen in training):
- answered: share of dishes it returned a valid decomposition for
- ingredient_overlap: share of the true recipe's weight whose ingredients it also listed (exact usda_query)
- portion_weight_mape: error in total grams per serving
- median_ms: latency
The retrieval model is trained on train_recipes.jsonl only, so the comparison is fair.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.decomposer import DecomposerError  # noqa: E402
from nutrition_resolver.finetuned import (  # noqa: E402
    CascadeDecomposer,
    FinetunedDecomposer,
    OpenAICompatibleBackend,
    TransformersBackend,
)
from nutrition_resolver.local_model import (  # noqa: E402
    LocalModelDecomposer,
    RecipeRetrievalModel,
    load_recipes,
    weighted_ingredient_overlap,
)


def evaluate(name, decomposer, val) -> dict:
    overlaps, weight_errors, latencies, answered = [], [], [], 0
    examples = []
    for r in val:
        start = time.perf_counter()
        try:
            d = decomposer.decompose(r.dish)
            pred = [i.model_dump() for i in d.ingredients]
            answered += 1
            overlap = weighted_ingredient_overlap(pred, r.ingredients)
            total = sum(i["grams"] for i in pred)
            overlaps.append(overlap)
            weight_errors.append(abs(total - r.total_grams) / r.total_grams * 100)
            if len(examples) < 3:
                examples.append(f"{r.dish!r} -> {d.dish_name!r}, overlap {overlap:.2f}")
        except DecomposerError:
            overlaps.append(0.0)  # an unanswered dish counts as zero overlap
        latencies.append((time.perf_counter() - start) * 1000)
    return {
        "decomposer": name,
        "answered": round(answered / len(val), 3),
        "ingredient_overlap": round(statistics.mean(overlaps), 3),
        "portion_weight_mape": round(statistics.mean(weight_errors), 1) if weight_errors else None,
        "median_ms": round(statistics.median(latencies)),
        "examples": examples,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft-dir", type=Path, default=Path("data/sft"))
    ap.add_argument("--finetuned-dir", type=Path)
    ap.add_argument("--base-url")
    ap.add_argument("--served-model", default="dish")
    ap.add_argument("--min-similarity", type=float, default=0.35, help="retrieval-only threshold")
    ap.add_argument("--cascade-min-similarity", type=float, default=0.6)
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args()

    train = load_recipes([args.sft_dir / "train_recipes.jsonl"])
    val = load_recipes([args.sft_dir / "val_recipes.jsonl"])
    print(f"{len(train)} training dishes, {len(val)} held-out dishes")
    retrieval_model = RecipeRetrievalModel().fit(train)

    candidates = {"retrieval": LocalModelDecomposer(retrieval_model, args.min_similarity)}
    finetuned = None
    if args.finetuned_dir:
        finetuned = FinetunedDecomposer(TransformersBackend(args.finetuned_dir))
    elif args.base_url:
        finetuned = FinetunedDecomposer(OpenAICompatibleBackend(args.base_url, args.served_model))
    if finetuned:
        candidates["finetuned"] = finetuned
        candidates["cascade"] = CascadeDecomposer(
            [LocalModelDecomposer(retrieval_model, args.cascade_min_similarity), finetuned]
        )

    results = [evaluate(name, dec, val) for name, dec in candidates.items()]
    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    cols = ["decomposer", "answered", "ingredient_overlap", "portion_weight_mape", "median_ms"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in results:
        print("| " + " | ".join("" if r[c] is None else str(r[c]) for c in cols) + " |")
    for r in results:
        for ex in r["examples"]:
            print(f"  {r['decomposer']}: {ex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
