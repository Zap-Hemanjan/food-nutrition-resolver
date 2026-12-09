"""Fuzzy matching of user queries to chain menu items."""

from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

_STOP = {"the", "a", "an", "from", "at", "with", "and", "of", "my", "order", "one", "1"}

# Score (0-100) a chain candidate needs before the resolver trusts it.
MATCH_THRESHOLD = 82.0
# Score a restaurant name needs to count as "the same chain".
RESTAURANT_THRESHOLD = 85.0


def normalize(text: str | None) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    s = s.replace("&", " and ")
    s = re.sub(r"'s\b", "s", s)  # McDonald's -> mcdonalds
    s = s.replace("'", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(w for w in s.split() if w not in _STOP)


def restaurant_similarity(a: str | None, b: str | None) -> float:
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    return float(fuzz.token_set_ratio(na, nb))


def restaurant_mentioned(query: str, restaurant: str | None) -> bool:
    """True if the restaurant's name appears in the free-text query."""
    nr = normalize(restaurant)
    if len(nr) < 3:
        return False
    nq = normalize(query)
    if f" {nr} " in f" {nq} ":
        return True
    # Tolerate small spelling differences in the chain name ("chipotles", "mc donalds").
    return fuzz.partial_ratio(nr, nq) >= 92 and len(nr) >= 5


def strip_restaurant(query: str, restaurant: str | None) -> str:
    nq = normalize(query)
    nr = normalize(restaurant)
    if not nr:
        return nq
    tokens = set(nr.split())
    stripped = " ".join(w for w in nq.split() if w not in tokens)
    return stripped or nq


def item_similarity(query_item: str, candidate_name: str) -> float:
    """Blend of set and sort ratios: rewards full matches, penalizes a short name that is merely contained."""
    a, b = normalize(query_item), normalize(candidate_name)
    if not a or not b:
        return 0.0
    return 0.5 * fuzz.token_set_ratio(a, b) + 0.5 * fuzz.token_sort_ratio(a, b)


def score_candidate(
    query: str, restaurant_hint: str | None, candidate_name: str, candidate_restaurant: str | None
) -> float:
    """Score how well a chain item matches the request. 0 means wrong or unknown chain.

    Chain tiers require the chain to be identified, either through `restaurant_hint`
    or by its name appearing in the query. A bare "chicken burrito bowl" is a generic
    dish, not a guess at some chain's item.
    """
    if restaurant_hint:
        if restaurant_similarity(restaurant_hint, candidate_restaurant) < RESTAURANT_THRESHOLD:
            return 0.0
        item_text = strip_restaurant(query, restaurant_hint)
    else:
        if not restaurant_mentioned(query, candidate_restaurant):
            return 0.0
        item_text = strip_restaurant(query, candidate_restaurant)
    name = strip_restaurant(candidate_name, candidate_restaurant)
    return max(item_similarity(item_text, name), coverage_score(item_text, name))


_UNITS = {"slice", "slices", "piece", "pieces", "inch", "in", "oz", "order", "of", "size", "regular"}
_DEFAULT_VARIANT = ("classic", "hand tossed", "original", "regular")
_VARIANT_WORDS = {"thin", "thick", "deep", "pan", "stuffed", "crispy", "crust", "dish", "tossed"}


def coverage_score(query_item: str, candidate_name: str) -> float:
    """Chain item names carry details the user leaves out ('14" Pepperoni Pizza, Classic Hand-Tossed Crust'
    for 'pepperoni pizza'). Score mostly by how many of the user's words the item covers (typo-tolerant),
    a little by how few extra words it has, plus a nudge to the regular variant when none was named."""
    q = [w for w in normalize(query_item).split() if w not in _UNITS and not w.isdigit()]
    c = [w for w in normalize(candidate_name).split() if not w.isdigit()]
    if not q or not c:
        return 0.0

    def found(word: str, pool: list[str]) -> bool:
        return any(word == x or word.rstrip("s") == x.rstrip("s") or fuzz.ratio(word, x) >= 85 for x in pool)

    coverage = sum(found(w, c) for w in q) / len(q)
    precision = sum(found(w, q) for w in c) / len(c)
    score = 85 * coverage + 15 * precision
    name = normalize(candidate_name)
    if coverage == 1 and not set(q) & _VARIANT_WORDS and any(v in name for v in _DEFAULT_VARIANT):
        score += 3
    return min(score, 100.0)


def search_expression(query: str, restaurant: str | None) -> str:
    """Text to send to a provider's search endpoint."""
    if restaurant and not restaurant_mentioned(query, restaurant):
        return f"{restaurant} {query}"
    return query
