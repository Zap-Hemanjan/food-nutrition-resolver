"""Run a set of everyday orders through the resolver and print a results table.

  python scripts/demo.py                       # uses USDA_API_KEY; saves USDA answers to data/usda_cache.json
  USDA_OFFLINE=1 python scripts/demo.py        # replay from the saved answers, no network
  python scripts/demo.py "lamb vindaloo" "2 slices of pepperoni pizza"   # your own queries
  python scripts/demo.py --json > demo_results.json

The demo loads data/demo_chain_items.csv (fictional chain, clearly fake numbers) into a temporary
chain database, so the chain tier is visible without any paid API key.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.config import Settings  # noqa: E402
from nutrition_resolver.factory import build_resolver  # noqa: E402
from nutrition_resolver.models import ResolveRequest  # noqa: E402
from nutrition_resolver.resolver import NotResolved  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_QUERIES: list[tuple[str, str | None]] = [
    ("double stack burger", "Testburger Co"),  # chain tier (fictional demo chain)
    ("pepperoni pizza", None),  # generic USDA dish
    ("2 slices of cheese pizza", None),  # quantity read from text
    ("cheeseburger", None),
    ("chicken burrito bowl", None),  # own model -> USDA per ingredient
    ("chicken shawarma bowl from a local place", None),
    ("chiken tikka masala", None),  # typo
    ("beef pho", None),
    ("pad thai", None),
    ("lamb vindaloo", None),  # unknown to the own model
]


def run(queries, settings: Settings) -> list[dict]:
    resolver = build_resolver(settings)
    rows = []
    for query, restaurant in queries:
        try:
            r = resolver.resolve(ResolveRequest(query=query, restaurant=restaurant))
            n = r.nutrients
            rows.append(
                {
                    "query": query + (f" @ {restaurant}" if restaurant else ""),
                    "tier": r.tier.value,
                    "matched": r.matched_name,
                    "serving": f"{r.quantity:g} x {r.serving}" if r.quantity != 1 else r.serving,
                    "grams": r.grams,
                    "kcal": n.calories,
                    "protein_g": n.protein_g,
                    "fat_g": n.total_fat_g,
                    "carbs_g": n.total_carbs_g,
                    "sodium_mg": n.sodium_mg,
                    "kcal_range": f"{r.calorie_range.low:.0f}-{r.calorie_range.high:.0f}" if r.calorie_range else "",
                    "confidence": r.confidence,
                    "components": [
                        {"name": c.name, "grams": c.grams, "usda": c.matched_food, "kcal": c.nutrients.calories}
                        for c in r.components
                        if c.nutrients
                    ],
                    "warnings": r.warnings,
                }
            )
        except NotResolved as exc:
            rows.append({"query": query, "tier": "not resolved", "matched": str(exc), "warnings": exc.warnings})
    return rows


def fmt(v, digits=0):
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}" if v < 1 and v != 0 else f"{v:.{digits}f}"
    return str(v)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("queries", nargs="*")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--details", action="store_true", help="show ingredient breakdowns and warnings")
    args = ap.parse_args()

    settings = Settings.from_env()
    tmp = Path(tempfile.mkdtemp())
    settings.local_db_path = str(tmp / "demo_chain.db")
    from nutrition_resolver.providers.local_db import LocalChainDB

    sys.path.insert(0, str(ROOT / "scripts"))
    from load_chain_csv import read_template

    LocalChainDB(settings.local_db_path).upsert_items(read_template(ROOT / "data" / "demo_chain_items.csv"))

    queries = [(q, None) for q in args.queries] if args.queries else DEFAULT_QUERIES
    rows = run(queries, settings)
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    cols = [
        ("query", 40),
        ("tier", 12),
        ("matched", 34),
        ("serving", 22),
        ("kcal", 6),
        ("protein_g", 9),
        ("fat_g", 6),
        ("carbs_g", 7),
        ("kcal_range", 11),
        ("confidence", 10),
    ]
    print("  ".join(name.ljust(w) for name, w in cols))
    print("  ".join("-" * w for _, w in cols))
    for r in rows:
        print("  ".join(fmt(r.get(name))[:w].ljust(w) for name, w in cols))
        if args.details:
            for c in r.get("components", []):
                print(f"{'':6}- {c['name']} {c['grams']:g} g -> {c['usda']} ({fmt(c['kcal'])} kcal)")
            for w in r.get("warnings", []):
                print(f"{'':6}! {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
