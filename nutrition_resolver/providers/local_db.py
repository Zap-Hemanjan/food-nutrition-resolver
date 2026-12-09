"""Your own chain database (SQLite for the POC; Aurora Postgres in production).

Load it from chain-published nutrition pages/PDFs (see data/chain_items_template.csv)
or from the historical MenuStat export (scripts/load_chain_csv.py --format menustat).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable
from pathlib import Path

from ..matching import (
    MATCH_THRESHOLD,
    RESTAURANT_THRESHOLD,
    restaurant_mentioned,
    restaurant_similarity,
    score_candidate,
)
from ..models import NUTRIENT_FIELDS, Candidate, Nutrients, Source

COLUMNS = (
    "restaurant",
    "item",
    "serving",
    "grams",
    *NUTRIENT_FIELDS,
    "source_url",
    "source_name",
    "data_year",
    "retrieved_at",
)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS menu_items (
    id INTEGER PRIMARY KEY,
    restaurant TEXT NOT NULL,
    item TEXT NOT NULL,
    serving TEXT,
    grams REAL,
    {", ".join(f"{f} REAL" for f in NUTRIENT_FIELDS)},
    source_url TEXT,
    source_name TEXT,
    data_year INTEGER,
    retrieved_at TEXT,
    UNIQUE (restaurant, item, serving, source_name)
);
CREATE INDEX IF NOT EXISTS ix_menu_items_restaurant ON menu_items (restaurant);
"""


class LocalChainDB:
    name = "local_chain_db"

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)

    def upsert_items(self, rows: Iterable[dict]) -> int:
        placeholders = ", ".join("?" for _ in COLUMNS)
        sql = (
            f"INSERT INTO menu_items ({', '.join(COLUMNS)}) VALUES ({placeholders}) "
            "ON CONFLICT (restaurant, item, serving, source_name) DO UPDATE SET "
            + ", ".join(f"{c} = excluded.{c}" for c in COLUMNS if c not in ("restaurant", "item", "serving"))
        )
        values = [tuple(row.get(c) for c in COLUMNS) for row in rows]
        with self._lock:
            self._conn.executemany(sql, values)
            self._conn.commit()
        return len(values)

    def load_csv(self, path: str | Path) -> int:
        """Load rows in the data/chain_items_template.csv format (the format every importer writes)."""
        import csv

        def num(v):
            try:
                return float(v) if v not in (None, "") else None
            except ValueError:
                return None

        rows = []
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                if not (r.get("restaurant") and r.get("item")):
                    continue
                row = {c: (r.get(c) or None) for c in COLUMNS}
                for f in (*NUTRIENT_FIELDS, "grams"):
                    row[f] = num(row[f])
                row["data_year"] = int(float(row["data_year"])) if row["data_year"] else None
                rows.append(row)
        return self.upsert_items(rows)

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM menu_items").fetchone()[0]

    def restaurants(self) -> list[str]:
        with self._lock:
            return [r[0] for r in self._conn.execute("SELECT DISTINCT restaurant FROM menu_items")]

    def _rows_for(self, restaurants: list[str]) -> list[sqlite3.Row]:
        if not restaurants:
            return []
        marks = ", ".join("?" for _ in restaurants)
        with self._lock:
            return self._conn.execute(f"SELECT * FROM menu_items WHERE restaurant IN ({marks})", restaurants).fetchall()

    def lookup(self, query: str, restaurant: str | None) -> Candidate | None:
        known = self.restaurants()
        if restaurant:
            chains = [r for r in known if restaurant_similarity(restaurant, r) >= RESTAURANT_THRESHOLD]
        else:
            chains = [r for r in known if restaurant_mentioned(query, r)]
        best: tuple[float, sqlite3.Row] | None = None
        for row in self._rows_for(chains):
            score = score_candidate(query, restaurant, row["item"], row["restaurant"])
            if best is None or score > best[0]:
                best = (score, row)
        if best is None or best[0] < MATCH_THRESHOLD:
            return None
        score, row = best
        return Candidate(
            name=row["item"],
            restaurant=row["restaurant"],
            serving=row["serving"],
            grams=row["grams"],
            nutrients=Nutrients(**{f: row[f] for f in NUTRIENT_FIELDS}),
            source=Source(
                provider=f"{self.name}:{row['source_name'] or 'unknown'}",
                reference=row["source_url"],
                retrieved_at=row["retrieved_at"],
            ),
            score=score,
            data_year=row["data_year"],
        )
