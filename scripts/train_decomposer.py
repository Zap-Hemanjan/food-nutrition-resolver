"""Train the local dish model and report how well it does.

  python scripts/train_decomposer.py                       # all data/training/*.jsonl
  python scripts/train_decomposer.py --data data/training/fndds_recipes.jsonl --data data/training/seed_recipes.jsonl

Evaluation (before the final fit on all data):
- alias recall: query each dish by its aliases; how often does the model return that dish?
- hold-out: hide 10% of dishes, query each by name, and measure how much of its true recipe weight the
  nearest known recipe shares (weighted ingredient overlap) and the error in total portion weight.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.local_model import (  # noqa: E402
    RecipeRetrievalModel,
    load_recipes,
    weighted_ingredient_overlap,
)


def evaluate(recipes, holdout_share: float, seed: int) -> dict:
    report: dict = {}

    model = RecipeRetrievalModel().fit(recipes)
    alias_hits = [
        model.predict(alias, k=1)[0][0].dish == r.dish for r in recipes for alias in r.aliases if alias.strip()
    ]
    if alias_hits:
        report["alias_recall"] = round(sum(alias_hits) / len(alias_hits), 3)
        report["alias_queries"] = len(alias_hits)

    if len(recipes) >= 10:
        rng = random.Random(seed)
        shuffled = recipes[:]
        rng.shuffle(shuffled)
        n_test = max(1, int(len(shuffled) * holdout_share))
        test, train = shuffled[:n_test], shuffled[n_test:]
        held_model = RecipeRetrievalModel().fit(train)
        overlaps, weight_errors, sims = [], [], []
        for r in test:
            pred, sim = held_model.predict(r.dish, k=1)[0]
            overlaps.append(weighted_ingredient_overlap(pred.ingredients, r.ingredients))
            weight_errors.append(abs(pred.total_grams - r.total_grams) / r.total_grams * 100)
            sims.append(sim)
        report["holdout_dishes"] = len(test)
        report["holdout_ingredient_overlap"] = round(statistics.mean(overlaps), 3)
        report["holdout_portion_weight_mape"] = round(statistics.mean(weight_errors), 1)
        report["holdout_mean_similarity"] = round(statistics.mean(sims), 3)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", type=Path, help="JSONL file(s); default: data/training/*.jsonl")
    ap.add_argument("--out", type=Path, default=Path("models/decomposer.joblib"))
    ap.add_argument("--holdout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    paths = args.data or sorted(Path("data/training").glob("*.jsonl"))
    if not paths:
        print("no training data found in data/training/", file=sys.stderr)
        return 1
    recipes = load_recipes(paths)
    print(f"training on {len(recipes)} dishes from {', '.join(str(p) for p in paths)}")

    for key, value in evaluate(recipes, args.holdout, args.seed).items():
        print(f"  {key}: {value}")

    model = RecipeRetrievalModel().fit(recipes)
    model.save(args.out)
    print(f"saved {args.out} ({model.metadata})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
