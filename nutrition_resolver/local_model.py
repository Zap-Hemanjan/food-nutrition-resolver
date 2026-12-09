"""A small dish-decomposition model you own and train on a laptop CPU.

How it works: a recipe-retrieval model. Every training dish (name + aliases) is embedded with
TF-IDF over words and character n-grams. For a new query, the model finds the most similar known
dish and returns its ingredient recipe (names + grams per serving). Nutrients still come from USDA
per ingredient, exactly as with the LLM decomposer.

Training data: data/training/*.jsonl, one dish per line:
  {"dish": "...", "aliases": ["..."], "serving": "1 bowl", "ingredients":
   [{"name": "...", "grams": 150, "usda_query": "..."}], "source": "fndds|poc_seed|user_correction"}

Build the large set from USDA FNDDS with scripts/build_training_data.py, then train with
scripts/train_decomposer.py. This is a baseline: the next step is fine-tuning a small open LLM
on the same JSONL (see README).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import normalize as l2_normalize

from .decomposer import DecomposerError
from .models import Decomposition, Ingredient

MODEL_VERSION = 1

# Minimum cosine similarity before the model will answer at all.
DEFAULT_MIN_SIMILARITY = 0.35
# At or above this similarity the portion is treated as "medium" uncertainty, below it "high".
CONFIDENT_SIMILARITY = 0.6

# Words that describe where/how food was bought, not what it is.
_NOISE = re.compile(
    r"\b(from|at|a|an|the|my|local|place|spot|restaurant|takeout|take out|delivery|ordered|order|"
    r"of|with|and|some|one|large|small|medium|regular)\b"
)


def clean_text(text: str) -> str:
    s = text.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = _NOISE.sub(" ", s)
    return " ".join(s.split())


@dataclass
class Recipe:
    dish: str
    serving: str
    ingredients: list[dict]
    aliases: list[str] = field(default_factory=list)
    source: str = "unknown"

    @property
    def total_grams(self) -> float:
        return float(sum(i["grams"] for i in self.ingredients))

    def index_texts(self) -> list[str]:
        return [clean_text(t) for t in [self.dish, *self.aliases] if clean_text(t)]


def load_recipes(paths: list[str | Path]) -> list[Recipe]:
    recipes, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line or line.startswith("//"):
                    continue
                try:
                    r = json.loads(line)
                    ingredients = [
                        {"name": i["name"], "grams": float(i["grams"]), "usda_query": i.get("usda_query") or i["name"]}
                        for i in r["ingredients"]
                        if float(i["grams"]) > 0
                    ]
                except (KeyError, ValueError, TypeError) as exc:
                    raise ValueError(f"{path}:{line_no}: bad training row: {exc}") from exc
                key = clean_text(r["dish"])
                if not ingredients or key in seen:
                    continue
                seen.add(key)
                recipes.append(
                    Recipe(
                        dish=r["dish"],
                        serving=r.get("serving") or f"1 serving (~{sum(i['grams'] for i in ingredients):.0f} g)",
                        ingredients=ingredients,
                        aliases=r.get("aliases") or [],
                        source=r.get("source", "unknown"),
                    )
                )
    return recipes


class RecipeRetrievalModel:
    def __init__(self, word_weight: float = 0.6):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.word_weight = word_weight
        self.word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
        self.recipes: list[Recipe] = []
        self._row_to_recipe: list[int] = []
        self._matrix = None
        self.version = MODEL_VERSION
        self.metadata: dict = {}

    def _embed(self, texts: list[str], fit: bool = False):
        if fit:
            w = self.word_vec.fit_transform(texts)
            c = self.char_vec.fit_transform(texts)
        else:
            w = self.word_vec.transform(texts)
            c = self.char_vec.transform(texts)
        return l2_normalize(hstack([w * self.word_weight, c * (1 - self.word_weight)]).tocsr())

    def fit(self, recipes: list[Recipe]) -> RecipeRetrievalModel:
        if not recipes:
            raise ValueError("no training recipes")
        texts, rows = [], []
        for idx, r in enumerate(recipes):
            for t in r.index_texts():
                texts.append(t)
                rows.append(idx)
        self.recipes = recipes
        self._row_to_recipe = rows
        self._matrix = self._embed(texts, fit=True)
        self.metadata = {
            "dishes": len(recipes),
            "index_rows": len(texts),
            "sources": sorted({r.source for r in recipes}),
        }
        return self

    @staticmethod
    def _coverage(query_tokens: list[str], recipe: Recipe) -> float:
        """Share of query words the recipe's name/aliases contain (typo-tolerant).

        TF-IDF silently ignores words it never saw in training, so "veggie burger" would look identical
        to "burger". Penalizing uncovered words stops confident matches to the wrong dish.
        """
        from rapidfuzz import fuzz

        vocab = {w for t in recipe.index_texts() for w in t.split()}
        covered = sum(1 for q in query_tokens if q in vocab or any(fuzz.ratio(q, v) >= 85 for v in vocab))
        return covered / len(query_tokens)

    def predict(self, query: str, k: int = 3, shortlist: int = 25) -> list[tuple[Recipe, float]]:
        """Return the k most similar dishes with a 0-1 score (cosine similarity x word coverage^1.5)."""
        if self._matrix is None:
            raise RuntimeError("model is not trained")
        text = clean_text(query)
        if not text:
            return []
        tokens = text.split()
        sims = (self._matrix @ self._embed([text]).T).toarray().ravel()
        cosine: dict[int, float] = {}
        for row in np.argsort(-sims):
            idx = self._row_to_recipe[row]
            if idx not in cosine:
                cosine[idx] = float(sims[row])
            if len(cosine) >= max(k, shortlist):
                break
        scored = [(idx, s * self._coverage(tokens, self.recipes[idx]) ** 1.5) for idx, s in cosine.items()]
        scored.sort(key=lambda x: -x[1])
        return [(self.recipes[i], round(min(s, 1.0), 4)) for i, s in scored[:k]]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> RecipeRetrievalModel:
        # joblib uses pickle: only load model files you trained yourself.
        model = joblib.load(path)
        if not isinstance(model, RecipeRetrievalModel) or getattr(model, "version", None) != MODEL_VERSION:
            raise ValueError(f"{path} is not a compatible model file; retrain with scripts/train_decomposer.py")
        return model


def weighted_ingredient_overlap(predicted: list[dict], actual: list[dict]) -> float:
    """Evaluation metric: share of the true recipe's weight whose ingredients the prediction also contains."""
    actual_total = sum(i["grams"] for i in actual) or 1.0
    pred_names = {clean_text(i["usda_query"]) for i in predicted}
    hit = sum(i["grams"] for i in actual if clean_text(i["usda_query"]) in pred_names)
    return hit / actual_total


class LocalModelDecomposer:
    """Plugs the retrieval model into the resolver in place of an LLM. Text only (no photos)."""

    cheap = True  # no API cost, so the resolver may use it to cross-check USDA generic answers

    def __init__(self, model: RecipeRetrievalModel | str | Path, min_similarity: float = DEFAULT_MIN_SIMILARITY):
        self.model = model if isinstance(model, RecipeRetrievalModel) else RecipeRetrievalModel.load(model)
        self.min_similarity = min_similarity

    def decompose(self, query, restaurant=None, image_base64=None, media_type=None) -> Decomposition:
        if image_base64:
            raise DecomposerError("the local model reads text only; photos need the Claude decomposer")
        matches = self.model.predict(query, k=3)
        if not matches or matches[0][1] < self.min_similarity:
            top = f" (closest: '{matches[0][0].dish}', similarity {matches[0][1]:.2f})" if matches else ""
            raise DecomposerError(f"no similar dish in the local model's training data{top}")
        recipe, sim = matches[0]
        alternatives = ", ".join(f"'{r.dish}' {s:.2f}" for r, s in matches[1:])
        assumptions = [f"local model matched '{recipe.dish}' (similarity {sim:.2f}, source: {recipe.source})"]
        if alternatives:
            assumptions.append(f"other close dishes: {alternatives}")
        return Decomposition(
            dish_name=recipe.dish,
            serving_description=recipe.serving,
            portion_uncertainty="medium" if sim >= CONFIDENT_SIMILARITY else "high",
            ingredients=[Ingredient(**i) for i in recipe.ingredients],
            assumptions=assumptions,
            match_score=round(sim, 3),
        )
