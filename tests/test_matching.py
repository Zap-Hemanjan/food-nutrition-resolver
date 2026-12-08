from nutrition_resolver.matching import (
    MATCH_THRESHOLD,
    normalize,
    restaurant_mentioned,
    score_candidate,
    search_expression,
)


def test_normalize_handles_possessives_and_symbols():
    assert normalize("McDonald's") == "mcdonalds"
    assert normalize("Noodles & Company") == "noodles company"  # "and" is a filler word
    assert normalize("Café Rio") == "cafe rio"


def test_restaurant_mentioned():
    assert restaurant_mentioned("chipotle chicken burrito bowl", "Chipotle")
    assert restaurant_mentioned("mcdonalds big mac", "McDonald's")
    assert not restaurant_mentioned("chicken burrito bowl", "Chipotle")


def test_requires_chain_identification():
    # Without a restaurant hint or the chain in the query, a chain item never matches.
    assert score_candidate("chicken burrito bowl", None, "Chicken Burrito Bowl", "Chipotle") == 0
    assert score_candidate("chicken burrito bowl", "Chipotle", "Chicken Burrito Bowl", "Chipotle") >= 95
    assert score_candidate("chipotle chicken burrito bowl", None, "Chicken Burrito Bowl", "Chipotle") >= 95


def test_wrong_chain_scores_zero():
    assert score_candidate("big mac", "Burger King", "Big Mac", "McDonald's") == 0


def test_short_names_are_penalized():
    full = score_candidate("chicken burrito bowl", "Chipotle", "Chicken Burrito Bowl", "Chipotle")
    partial = score_candidate("chicken burrito bowl", "Chipotle", "Chicken", "Chipotle")
    assert full > partial
    assert partial < MATCH_THRESHOLD


def test_search_expression_adds_restaurant_once():
    assert search_expression("big mac", "McDonald's") == "McDonald's big mac"
    assert search_expression("mcdonalds big mac", "McDonald's") == "mcdonalds big mac"
