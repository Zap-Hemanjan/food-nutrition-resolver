"""Fetch, once, every USDA food the demo and the dish model need, and save it to data/usda_cache.json.

  python scripts/warm_usda_cache.py --dry-run     # count what is missing; makes no calls
  python scripts/warm_usda_cache.py               # fetch only the missing ones (needs USDA_API_KEY)
  python scripts/warm_usda_cache.py --budget 50   # stop after 50 live calls

After this, USDA_OFFLINE=1 runs the demo and every ingredient lookup with zero API calls.
Sources of queries: every usda_query in data/training/*.jsonl, plus the dish queries in scripts/demo.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.config import Settings  # noqa: E402
from nutrition_resolver.providers.base import ProviderError  # noqa: E402
from nutrition_resolver.providers.usda import PAGE_SIZE, USDAProvider  # noqa: E402
from nutrition_resolver.resolver import quantity_from_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def wanted_queries() -> list[str]:
    queries: list[str] = []
    for path in sorted((ROOT / "data" / "training").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                queries += [i.get("usda_query") or i["name"] for i in json.loads(line)["ingredients"]]
    sys.path.insert(0, str(ROOT / "scripts"))
    from demo import DEFAULT_QUERIES

    for q, restaurant in DEFAULT_QUERIES:
        if not restaurant:
            queries.append(quantity_from_text(q)[1])
    return queries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--budget", type=int, default=200, help="max live calls this run")
    args = ap.parse_args()

    settings = Settings.from_env()
    usda = USDAProvider(
        settings.usda_api_key,
        disk_cache=settings.usda_cache_path,
        max_calls=args.budget,
        quota_reserve=settings.usda_quota_reserve,
    )
    # Deduplicate the same way the provider's cache key does (case, punctuation and word order ignored).
    unique: dict[tuple, str] = {}
    for q in wanted_queries():
        key = (" ".join(sorted(USDAProvider._normalize_for_key(q))), PAGE_SIZE)
        unique.setdefault(key, q)
    missing = [q for key, q in unique.items() if usda._disk_key(key) not in usda._disk]
    print(
        f"{len(unique)} unique USDA lookups needed; {len(unique) - len(missing)} already saved; {len(missing)} missing"
    )
    if args.dry_run or not missing:
        return 0
    if settings.usda_api_key == "DEMO_KEY":
        print("set USDA_API_KEY to your own key first (DEMO_KEY is shared and runs out quickly)", file=sys.stderr)
        return 1

    failed = []
    for n, q in enumerate(missing, 1):
        try:
            foods = usda.search(q)
            print(f"  [{n}/{len(missing)}] {q!r}: {len(foods)} foods")
        except ProviderError as exc:
            failed.append(q)
            print(f"  [{n}/{len(missing)}] {q!r}: {exc}")
            if usda.stats["blocked"]:
                print("stopping: " + usda.stats["blocked"])
                break
    s = usda.stats
    print(
        f"done: {s['live_calls']} live calls, {len(failed)} failed; "
        f"USDA reports {s['quota_remaining']} requests left this hour; saved to {settings.usda_cache_path}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
