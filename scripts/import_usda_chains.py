"""Import chain-restaurant items that USDA publishes (public domain) into data/chains/usda_chain_items.csv.

  python scripts/import_usda_chains.py --dry-run     # show what is saved / missing, no calls
  python scripts/import_usda_chains.py               # needs USDA_API_KEY

USDA FoodData Central includes lab-analyzed items for many US chains (e.g. "McDONALD'S, Big Mac" in
SR Legacy and "Cheeseburger (McDonalds)" in FNDDS). Coverage is partial and often several years old,
so each row records its USDA publication year and the resolver flags stale data.

Calls: one search per chain (data/target_chains.txt) plus one details call per 20 matched items
(for serving sizes). Raw answers are saved to data/usda_chain_cache.json and never fetched twice.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.matching import normalize  # noqa: E402
from nutrition_resolver.models import NUTRIENT_FIELDS  # noqa: E402
from nutrition_resolver.providers.local_db import COLUMNS  # noqa: E402
from nutrition_resolver.providers.usda import BASE_URL, parse_nutrients  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "usda_chain_cache.json"
OUT = ROOT / "data" / "chains" / "usda_chain_items.csv"

# Words that are part of a chain's full name but not of how USDA labels it.
GENERIC = {"mexican", "grill", "subs", "drive", "in", "bread", "company", "cafe", "southwest", "steakhouse", "and"}
# Spellings USDA uses that differ from the chain's own name.
# When a chain is listed here, only these spellings are used (no automatic short form).
ALIASES = {
    "Dunkin'": ["dunkin donuts", "dunkin"],
    "KFC": ["kfc", "kentucky fried chicken"],
    "Noodles & Company": ["noodles company", "noodles and company"],  # "noodles" alone matches any noodle dish
    "Chipotle Mexican Grill": ["chipotle mexican grill"],
    "Chick-fil-A": [
        "chick fil a",
        "chick fil",
    ],  # "a" is a filler word elsewhere  # "chipotle" alone is a pepper flavor in USDA names
}


def chain_keys(chain: str) -> list[str]:
    """Normalized spellings to look for in USDA descriptions, e.g. "Chipotle Mexican Grill" -> ["chipotle"]."""
    if chain in ALIASES:
        return ALIASES[chain]
    core = " ".join(w for w in normalize(chain).split() if w not in GENERIC)
    return [k for k in [core, normalize(chain)] if k]


def mentions(description: str, keys: list[str]) -> bool:
    d = f" {normalize(description)} "
    return any(f" {k} " in d for k in keys)


def item_name(description: str, keys: list[str]) -> str:
    """Remove the brand wherever it appears and tidy up:
    "McDONALD'S, Big Mac" -> "Big Mac"; "Cheeseburger (McDonalds)" -> "Cheeseburger";
    'DOMINO'S 14" Cheese Pizza, Crunchy Thin Crust' -> '14" Cheese Pizza, Crunchy Thin Crust';
    "Beverages, WENDY'S, tea" -> "Beverages, tea"."""
    name = description
    for key in keys:
        # letters of the brand, allowing apostrophes, dots, hyphens or spaces between them (WENDY'S, Carl's Jr.)
        pattern = r"[\s'’.\-]*".join(re.escape(ch) for ch in key.replace(" ", ""))
        name = re.sub(rf"\(?\b{pattern}\b\)?", " ", name, flags=re.I)
    parts = [" ".join(p.split()) for p in name.split(",")]
    name = ", ".join(p for p in parts if p) or description
    return name[:1].upper() + name[1:]


class Fetcher:
    def __init__(self, key: str | None, budget: int):
        self.key, self.budget, self.calls = key, budget, 0
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {"search": {}, "details": {}}
        self.client = httpx.Client(timeout=60)

    def _post(self, path: str, body: dict) -> dict | list:
        if not self.key:
            raise SystemExit("set USDA_API_KEY (or use --dry-run)")
        if self.calls >= self.budget:
            raise SystemExit(f"stopping at --budget {self.budget} calls; rerun to continue (saved answers are kept)")
        self.calls += 1
        r = self.client.post(f"{BASE_URL}{path}", headers={"X-Api-Key": self.key}, json=body)
        r.raise_for_status()
        remaining = r.headers.get("x-ratelimit-remaining")
        if remaining and remaining.isdigit() and int(remaining) < 25:
            self.save()
            raise SystemExit(f"USDA reports only {remaining} requests left this hour; stopping")
        return r.json()

    def search(self, chain: str) -> list[dict]:
        if chain not in self.cache["search"]:
            body = {"query": chain, "dataType": ["SR Legacy", "Survey (FNDDS)"], "pageSize": 200}
            foods = self._post("/foods/search", body).get("foods", [])
            # keep only what we use, to keep the cache small
            self.cache["search"][chain] = [
                {k: f.get(k) for k in ("fdcId", "description", "dataType", "publishedDate", "foodNutrients")}
                for f in foods
            ]
            self.save()
        return self.cache["search"][chain]

    def portions(self, fdc_ids: list[int]) -> dict[str, list[dict]]:
        missing = [i for i in fdc_ids if str(i) not in self.cache["details"]]
        for start in range(0, len(missing), 20):
            batch = missing[start : start + 20]
            for food in self._post("/foods", {"fdcIds": batch, "format": "full"}):
                out = []
                for p in food.get("foodPortions") or []:
                    grams = p.get("gramWeight")
                    desc = p.get("portionDescription") or " ".join(
                        str(x) for x in (p.get("amount"), p.get("modifier")) if x not in (None, "")
                    )
                    if grams and desc:
                        out.append({"description": desc.strip(), "grams": float(grams)})
                self.cache["details"][str(food["fdcId"])] = out
            for i in batch:  # foods USDA did not return: remember as "no portions"
                self.cache["details"].setdefault(str(i), [])
            self.save()
        return {str(i): self.cache["details"].get(str(i), []) for i in fdc_ids}

    def save(self) -> None:
        CACHE.write_text(json.dumps(self.cache))


# Preferred serving words, most specific first: a slice beats a whole pizza.
PORTION_PRIORITY = [
    "slice",
    "sandwich",
    "burger",
    "sub",
    "taco",
    "burrito",
    "bowl",
    "item",
    "each",
    "order",
    "serving",
    "piece",
    "pizza",
]


def pick_portion(portions: list[dict]) -> dict | None:
    for word in PORTION_PRIORITY:
        for p in portions:
            if (
                re.search(rf"\b{word}", p["description"], re.I)
                and "quantity not specified" not in p["description"].lower()
            ):
                return p
    for p in portions:
        if "quantity not specified" in p["description"].lower():
            return p
    return portions[0] if portions else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, default=ROOT / "data" / "target_chains.txt")
    ap.add_argument("--budget", type=int, default=120, help="max live USDA calls this run")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    chains = [c.strip() for c in args.targets.read_text().splitlines() if c.strip() and not c.startswith("#")]
    fetcher = Fetcher(os.environ.get("USDA_API_KEY"), args.budget)
    if args.dry_run:
        saved = sum(1 for c in chains if c in fetcher.cache["search"])
        print(f"{len(chains)} chains; {saved} searches saved; {len(chains) - saved} would need a call")
        return 0

    rows, coverage = [], {}
    retrieved = datetime.now(UTC).date().isoformat()
    for chain in chains:
        keys = chain_keys(chain)
        hits = [f for f in fetcher.search(chain) if mentions(f["description"], keys)]
        portions = fetcher.portions([f["fdcId"] for f in hits]) if hits else {}
        seen = set()
        for f in hits:
            per_100g = parse_nutrients(f.get("foodNutrients") or [])
            if per_100g.calories is None:
                continue
            name = item_name(f["description"], keys)
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            portion = pick_portion(portions.get(str(f["fdcId"]), []))
            grams = portion["grams"] if portion else 100.0
            per_serving = per_100g.scaled(grams / 100)
            rows.append(
                {
                    "restaurant": chain,
                    "item": name,
                    "serving": portion["description"] if portion else "100 g",
                    "grams": round(grams, 1),
                    **{k: getattr(per_serving, k) for k in NUTRIENT_FIELDS},
                    "source_url": f"https://fdc.nal.usda.gov/food-details/{f['fdcId']}/nutrients",
                    "source_name": "usda_sr_legacy" if f["dataType"] == "SR Legacy" else "usda_fndds",
                    "data_year": int(str(f.get("publishedDate") or "0000")[:4]) or None,
                    "retrieved_at": retrieved,
                }
            )
        coverage[chain] = len(seen)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)

    covered = {c: n for c, n in coverage.items() if n}
    print(f"{len(rows)} items from {len(covered)} of {len(chains)} chains -> {OUT.relative_to(ROOT)}")
    print("by chain: " + ", ".join(f"{c} {n}" for c, n in sorted(covered.items(), key=lambda x: -x[1])))
    print("not in USDA: " + ", ".join(c for c, n in coverage.items() if not n))
    print(f"live USDA calls this run: {fetcher.calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
