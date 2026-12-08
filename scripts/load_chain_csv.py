"""Load chain nutrition rows into the local chain database.

  # Rows you collected from chains' official nutrition pages/PDFs (see data/chain_items_template.csv)
  python scripts/load_chain_csv.py data/my_chain_items.csv

  # Historical MenuStat export (NYC DOHMH; latest data year is 2018, so rows are flagged as stale)
  python scripts/load_chain_csv.py menustat.csv --format menustat

MenuStat CSV: https://data.cityofnewyork.us/api/views/qgc5-ecnb/rows.csv?accessType=DOWNLOAD
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.models import NUTRIENT_FIELDS  # noqa: E402
from nutrition_resolver.providers.local_db import COLUMNS, LocalChainDB  # noqa: E402

# Our field -> header names seen in MenuStat exports (matched after lowercasing and stripping symbols).
MENUSTAT_HEADERS = {
    "restaurant": ["restaurant"],
    "item": ["item_name", "itemname", "item"],
    "item_description": ["item_description"],
    "serving_size": ["serving_size"],
    "serving_size_unit": ["serving_size_unit"],
    "calories": ["calories"],
    "total_fat_g": ["total_fat"],
    "saturated_fat_g": ["saturated_fat"],
    "trans_fat_g": ["trans_fat"],
    "cholesterol_mg": ["cholesterol"],
    "sodium_mg": ["sodium"],
    "total_carbs_g": ["carbohydrates", "total_carbohydrates"],
    "sugars_g": ["sugar", "sugars"],
    "fiber_g": ["dietary_fiber", "fiber"],
    "protein_g": ["protein"],
    "data_year": ["year"],
}


def _key(header: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", header.strip().lower()).strip("_")


def _num(value) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None


def read_template(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = []
        for r in csv.DictReader(fh):
            row = {c: r.get(c) or None for c in COLUMNS}
            for f in (*NUTRIENT_FIELDS, "grams"):
                row[f] = _num(row[f])
            row["data_year"] = int(row["data_year"]) if row["data_year"] else None
            if row["restaurant"] and row["item"]:
                rows.append(row)
        return rows


def read_menustat(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        lookup = {_key(h): h for h in reader.fieldnames or []}
        cols = {}
        for field, names in MENUSTAT_HEADERS.items():
            cols[field] = next((lookup[n] for n in names if n in lookup), None)
        missing = [f for f in ("restaurant", "item", "calories") if cols[f] is None]
        if missing:
            raise SystemExit(f"MenuStat CSV is missing columns for: {missing}. Headers: {reader.fieldnames}")

        latest: dict[tuple, dict] = {}
        retrieved = datetime.now(UTC).date().isoformat()
        for r in reader:

            def get(field, r=r):
                return r.get(cols[field]) if cols.get(field) else None

            restaurant, item = (get("restaurant") or "").strip(), (get("item") or "").strip()
            if not restaurant or not item:
                continue
            size, unit = _num(get("serving_size")), (get("serving_size_unit") or "").strip()
            year = int(_num(get("data_year")) or 0) or None
            row = {
                "restaurant": restaurant,
                "item": item,
                "serving": f"{size:g} {unit}".strip() if size else None,
                "grams": size if unit.lower() == "g" else None,
                **{f: _num(get(f)) for f in NUTRIENT_FIELDS},
                "source_url": "https://www.menustat.org",
                "source_name": "menustat",
                "data_year": year,
                "retrieved_at": retrieved,
            }
            key = (restaurant.lower(), item.lower(), row["serving"])
            if key not in latest or (year or 0) >= (latest[key]["data_year"] or 0):
                latest[key] = row
        return list(latest.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", type=Path)
    ap.add_argument("--format", choices=["template", "menustat"], default="template")
    ap.add_argument("--db", default="data/chain_items.db")
    args = ap.parse_args()

    rows = read_menustat(args.csv) if args.format == "menustat" else read_template(args.csv)
    db = LocalChainDB(args.db)
    n = db.upsert_items(rows)
    print(f"loaded {n} rows into {args.db}; table now has {db.count()} rows across {len(db.restaurants())} chains")
    return 0


if __name__ == "__main__":
    sys.exit(main())
