"""Turn USDA FNDDS (public domain) into training data for the local dish model.

FNDDS lists, for each of ~5,000+ survey dishes, its ingredients and their gram weights. This script
converts it into the JSONL format the model trains on, scaled to one standard portion.

1. Download "Survey (FNDDS)" as CSV from https://fdc.nal.usda.gov/download-datasets and unzip it.
2. python scripts/build_training_data.py --fdc-dir ~/Downloads/FoodData_Central_survey_food_csv_<date>
3. python scripts/train_decomposer.py   (picks up every data/training/*.jsonl)

Files used from the download: food.csv, input_food.csv, food_portion.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def _rows(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as fh:
        yield from csv.DictReader(fh)


def _f(value) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _require(path: Path, columns: list[str]) -> None:
    if not path.exists():
        raise SystemExit(f"missing {path.name} in {path.parent}; is this the unzipped Survey (FNDDS) CSV folder?")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        header = next(csv.reader(fh))
    missing = [c for c in columns if c not in header]
    if missing:
        raise SystemExit(f"{path.name} lacks columns {missing}; found {header}")


def choose_portion(portions: list[tuple[str, float]]) -> tuple[str, float] | None:
    for desc, grams in portions:
        if "quantity not specified" in desc.lower():
            return desc, grams
    return portions[0] if portions else None


def build(fdc_dir: Path, min_ingredients: int) -> list[dict]:
    food_csv, input_csv, portion_csv = fdc_dir / "food.csv", fdc_dir / "input_food.csv", fdc_dir / "food_portion.csv"
    _require(food_csv, ["fdc_id", "description"])
    _require(input_csv, ["fdc_id", "sr_description", "gram_weight"])
    _require(portion_csv, ["fdc_id", "portion_description", "gram_weight"])

    names = {r["fdc_id"]: r["description"] for r in _rows(food_csv)}

    ingredients: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
    for r in _rows(input_csv):
        grams, desc = _f(r.get("gram_weight")), (r.get("sr_description") or "").strip()
        if grams and grams > 0 and desc:
            ingredients[r["fdc_id"]].append((int(_f(r.get("seq_num")) or 0), desc, grams))

    portions: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for r in _rows(portion_csv):
        grams, desc = _f(r.get("gram_weight")), (r.get("portion_description") or "").strip()
        if grams and grams > 0 and desc:
            portions[r["fdc_id"]].append((desc, grams))

    out = []
    for fdc_id, ings in ingredients.items():
        if len(ings) < min_ingredients or fdc_id not in names:
            continue
        ings.sort()
        recipe_total = sum(g for _, _, g in ings)
        portion = choose_portion(portions.get(fdc_id, []))
        serving_desc, serving_grams = portion if portion else ("100 g", 100.0)
        # FNDDS recipe weights are for the whole recipe; rescale them to one portion of the dish.
        scale = serving_grams / recipe_total
        out.append(
            {
                "dish": names[fdc_id],
                "aliases": [],
                "serving": f"{serving_desc} (~{serving_grams:.0f} g)",
                "ingredients": [
                    {"name": desc, "grams": round(g * scale, 1), "usda_query": desc}
                    for _, desc, g in ings
                    if g * scale >= 0.5
                ],
                "source": "fndds",
                "fdc_id": fdc_id,
            }
        )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdc-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/training/fndds_recipes.jsonl"))
    ap.add_argument("--min-ingredients", type=int, default=2, help="skip single-ingredient foods")
    args = ap.parse_args()

    recipes = build(args.fdc_dir.expanduser(), args.min_ingredients)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in recipes:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(recipes)} dish recipes to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
