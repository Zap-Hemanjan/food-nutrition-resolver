"""Phase 0 bake-off: score every configured source against your gold set.

  python scripts/bakeoff.py data/gold_set.csv --out bakeoff_results.csv

Gold set columns (see data/gold_set_template.csv):
  query, restaurant, expected_calories, expected_protein_g, expected_total_fat_g, expected_total_carbs_g, source_url
Fill expected values from the chain's official nutrition page, or from weighed recipes for local dishes.

For each source it reports coverage (% of rows answered), mean absolute percentage error (MAPE)
for calories and macros, and median latency. Sources run independently, plus the full cascade.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.config import Settings  # noqa: E402
from nutrition_resolver.factory import build_resolver  # noqa: E402
from nutrition_resolver.models import ResolveRequest  # noqa: E402
from nutrition_resolver.providers.base import ProviderError  # noqa: E402
from nutrition_resolver.providers.usda import DISH_TYPES, choose_portion  # noqa: E402
from nutrition_resolver.resolver import NotResolved  # noqa: E402

METRICS = ["calories", "protein_g", "total_fat_g", "total_carbs_g"]


def ape(expected: float | None, actual: float | None) -> float | None:
    if expected in (None, 0) or actual is None:
        return None
    return abs(actual - expected) / expected * 100


def _num(v):
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path)
    ap.add_argument("--out", type=Path, default=Path("bakeoff_results.csv"))
    args = ap.parse_args()

    with args.gold.open(newline="", encoding="utf-8-sig") as fh:
        gold = [r for r in csv.DictReader(fh) if r.get("query")]
    if not gold:
        print("gold set is empty", file=sys.stderr)
        return 1

    resolver = build_resolver(Settings.from_env())

    def usda_generic(query, restaurant):
        food = resolver.usda.best_match(query, DISH_TYPES) if resolver.usda else None
        if not food:
            return None
        portion = choose_portion(query, food.portions)
        return food.per_100g.scaled((portion.grams if portion else 100) / 100)

    sources = {}
    if resolver.local_db and resolver.local_db.count():
        sources["local_chain_db"] = lambda q, r: c.nutrients if (c := resolver.local_db.lookup(q, r)) else None
    for p in resolver.chain_providers:
        sources[p.name] = lambda q, r, p=p: c.nutrients if (c := p.lookup(q, r)) else None
    sources["usda_generic"] = usda_generic

    def cascade(q, r):
        try:
            return resolver.resolve(ResolveRequest(query=q, restaurant=r or None)).nutrients
        except NotResolved:
            return None

    sources["full_cascade"] = cascade

    detail_rows = []
    summary = []
    for name, fn in sources.items():
        errors = {m: [] for m in METRICS}
        latencies, answered = [], 0
        for row in gold:
            start = time.perf_counter()
            try:
                n = fn(row["query"], row.get("restaurant") or None)
                err = ""
            except ProviderError as exc:
                n, err = None, str(exc)
            latencies.append((time.perf_counter() - start) * 1000)
            answered += n is not None
            rec = {"source": name, "query": row["query"], "restaurant": row.get("restaurant", ""), "error": err}
            for m in METRICS:
                actual = getattr(n, m) if n else None
                e = ape(_num(row.get(f"expected_{m}")), actual)
                rec[f"{m}"] = actual
                rec[f"{m}_ape"] = round(e, 1) if e is not None else None
                if e is not None:
                    errors[m].append(e)
            detail_rows.append(rec)
        summary.append(
            {
                "source": name,
                "coverage_pct": round(answered / len(gold) * 100, 1),
                **{f"{m}_mape": round(statistics.mean(v), 1) if v else None for m, v in errors.items()},
                "median_ms": round(statistics.median(latencies)),
            }
        )

    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    cols = list(summary[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for s in summary:
        print("| " + " | ".join("" if s[c] is None else str(s[c]) for c in cols) + " |")
    print(f"\nper-row results: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
