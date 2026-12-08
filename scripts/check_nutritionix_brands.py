"""Check which of your target chains Nutritionix covers, before paying for it.

  python scripts/check_nutritionix_brands.py --targets data/target_chains.txt

Uses the public restaurant brand list linked from the Nutritionix (Syndigo) developer FAQ.
If the file's shape changes, the script collects any "name"/"brand_name" values it finds.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.matching import restaurant_similarity  # noqa: E402

BRANDS_URL = "https://d1gvlspmcma3iu.cloudfront.net/restaurants-3d-party.json.gz"


def collect_names(node, out: set[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if k in ("name", "brand_name") and isinstance(v, str):
                out.add(v)
            else:
                collect_names(v, out)
    elif isinstance(node, list):
        for v in node:
            collect_names(v, out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, default=Path("data/target_chains.txt"))
    ap.add_argument("--url", default=BRANDS_URL)
    args = ap.parse_args()

    raw = httpx.get(args.url, timeout=60, follow_redirects=True).content
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass  # already decompressed by the server
    names: set[str] = set()
    collect_names(json.loads(raw), names)
    targets = [t.strip() for t in args.targets.read_text().splitlines() if t.strip() and not t.startswith("#")]

    covered = []
    for t in targets:
        best = max(names, key=lambda n: restaurant_similarity(t, n), default=None)
        ok = best is not None and restaurant_similarity(t, best) >= 90
        covered.append(ok)
        print(f"{'YES' if ok else ' no'}  {t:<32} {best if ok else ''}")
    print(f"\n{sum(covered)}/{len(targets)} target chains found among {len(names)} Nutritionix restaurant brands")
    return 0


if __name__ == "__main__":
    sys.exit(main())
