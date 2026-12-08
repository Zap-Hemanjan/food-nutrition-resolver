"""CLI: python -m nutrition_resolver "chicken burrito bowl" --restaurant Chipotle"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import sys

from .factory import build_resolver
from .models import ResolveRequest
from .resolver import NotResolved


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve nutrition for a food you bought.")
    parser.add_argument("query")
    parser.add_argument("--restaurant")
    parser.add_argument("--quantity", type=float, default=1)
    parser.add_argument("--image", help="path to a meal photo")
    args = parser.parse_args()

    image_b64 = media_type = None
    if args.image:
        with open(args.image, "rb") as fh:
            image_b64 = base64.b64encode(fh.read()).decode()
        media_type = mimetypes.guess_type(args.image)[0] or "image/jpeg"

    req = ResolveRequest(
        query=args.query,
        restaurant=args.restaurant,
        quantity=args.quantity,
        image_base64=image_b64,
        image_media_type=media_type,
    )
    try:
        result = build_resolver().resolve(req)
    except NotResolved as exc:
        print(f"Not resolved: {exc}", file=sys.stderr)
        for w in exc.warnings:
            print(f"  - {w}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2, exclude_none=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
