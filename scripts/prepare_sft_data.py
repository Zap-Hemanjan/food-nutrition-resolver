"""Turn dish recipes (data/training/*.jsonl) into chat-format fine-tuning data.

  python scripts/prepare_sft_data.py                      # -> data/sft/{train,val}.jsonl
  python scripts/prepare_sft_data.py --val-share 0.1 --max-prompts 4

Each output row is {"messages": [system, user, assistant]} using nutrition_resolver.sft_format, the
same format the service sends at inference time. The split is by dish, so a validation dish never
appears in training under another phrasing. Matching recipe files (train_recipes.jsonl,
val_recipes.jsonl) are written too, so scripts/eval_decomposer.py can train the retrieval model on the
same training dishes and compare fairly.

Augmentation: each dish is phrased several ways (its name, aliases, lowercase, and casual
"from a local place" / "takeout" wording) so the model learns to ignore ordering noise.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nutrition_resolver.sft_format import PROMPT_VERSION, prompt_messages, target_json  # noqa: E402

CASUAL = ["{} from a local place", "{} takeout", "I ordered {}", "{} delivery"]


def read_recipes(paths: list[Path]) -> list[dict]:
    seen, out = set(), []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = r["dish"].strip().lower()
            if key in seen or not r.get("ingredients"):
                continue
            seen.add(key)
            out.append(r)
    return out


def phrasings(recipe: dict, rng: random.Random, max_prompts: int) -> list[str]:
    base = [recipe["dish"], *recipe.get("aliases", [])]
    variants = list(dict.fromkeys([*base, recipe["dish"].lower()]))
    casual = [rng.choice(CASUAL).format(rng.choice(base).lower())]
    return list(dict.fromkeys(variants[: max_prompts - 1] + casual))[:max_prompts]


def to_rows(recipes: list[dict], rng: random.Random, max_prompts: int) -> list[dict]:
    rows = []
    for r in recipes:
        answer = target_json(r)
        for prompt in phrasings(r, rng, max_prompts):
            rows.append(
                {
                    "messages": [*prompt_messages(prompt), {"role": "assistant", "content": answer}],
                    "dish": r["dish"],
                    "source": r.get("source", "unknown"),
                    "prompt_version": PROMPT_VERSION,
                }
            )
    rng.shuffle(rows)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", action="append", type=Path, help="recipe JSONL; default: data/training/*.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("data/sft"))
    ap.add_argument("--val-share", type=float, default=0.1)
    ap.add_argument("--max-prompts", type=int, default=4, help="phrasings per dish")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    paths = args.data or sorted(Path("data/training").glob("*.jsonl"))
    recipes = read_recipes(paths)
    if len(recipes) < 2:
        print("need at least 2 recipes", file=sys.stderr)
        return 1
    rng = random.Random(args.seed)
    shuffled = recipes[:]
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * args.val_share))
    val_recipes, train_recipes = shuffled[:n_val], shuffled[n_val:]

    train_rows = to_rows(train_recipes, rng, args.max_prompts)
    # Validation uses one plain phrasing per dish: it measures generalization, not augmentation recall.
    val_rows = to_rows(val_recipes, rng, max_prompts=1)

    write_jsonl(args.out_dir / "train.jsonl", train_rows)
    write_jsonl(args.out_dir / "val.jsonl", val_rows)
    write_jsonl(args.out_dir / "train_recipes.jsonl", train_recipes)
    write_jsonl(args.out_dir / "val_recipes.jsonl", val_recipes)
    print(
        f"{len(train_recipes)} train dishes -> {len(train_rows)} rows; "
        f"{len(val_recipes)} val dishes -> {len(val_rows)} rows; written to {args.out_dir}/"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
