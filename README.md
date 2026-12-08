# food-nutrition-resolver

POC: give it a food you bought outside ("Chipotle chicken burrito bowl", "pepperoni pizza slice", a photo of your lunch) and get calories and nutrients back, **with the source, a confidence score and a calorie range on every answer**.

No single public API covers every restaurant meal. This service puts the best sources in one cascade and falls back to an LLM ingredient breakdown when nothing matches.

## How it resolves a query

```mermaid
flowchart TD
    Q[query + optional restaurant / photo] --> T1{1. Own chain DB<br/>chain-published nutrition}
    T1 -- match --> R[Result + source + confidence + range]
    T1 -- no --> T2{2. Chain APIs<br/>FatSecret → Nutritionix → Spoonacular → Edamam}
    T2 -- match --> R
    T2 -- no / error --> T3{3. USDA generic dish<br/>strong match + standard portion}
    T3 -- match --> R
    T3 -- no --> T4[4. LLM decomposition<br/>dish/photo → ingredients + grams]
    T4 --> U[USDA per-ingredient lookup + sum] --> R
```

| Tier | Source | Typical confidence | Calorie range |
|---|---|---|---|
| `chain_local` | Your own DB of chain-published nutrition (FDA requires it from chains with 20+ locations) | 0.9 (lower if data is >2 yrs old) | ±20% |
| `chain_api` | FatSecret, Nutritionix, Spoonacular, Edamam | 0.85 | ±20% |
| `generic` | USDA FoodData Central (FNDDS dishes) with a standard portion | 0.5–0.6 | ±25% |
| `decomposed` | Claude breaks the dish into ingredients and grams; nutrients come from USDA per ingredient | 0.35–0.45 × matched share | ±20–50% by portion uncertainty |

Design rules:
- **The LLM never outputs nutrient numbers.** It only identifies ingredients and grams; every number traces to a database row.
- **A chain match requires the chain.** "chicken burrito bowl" alone is a generic dish, not a guess at some chain's item.
- **Provider terms are respected.** Only USDA (public domain) is cached. Edamam results are never stored. Required attribution text is returned in `sources[].attribution`.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env          # add whichever keys you have; all are optional
pytest -q                     # offline, no keys needed

uvicorn nutrition_resolver.api:app --reload
# open http://localhost:8000/docs
```

```bash
curl -s localhost:8000/v1/resolve -H 'content-type: application/json' \
  -d '{"query": "chicken burrito bowl", "restaurant": "Chipotle"}'

curl -s "localhost:8000/v1/resolve?q=pepperoni%20pizza%20slice&quantity=2"

# CLI, including a photo
python -m nutrition_resolver "pad thai from a local place"
python -m nutrition_resolver "my lunch" --image lunch.jpg
```

Docker: `docker build -t food-nutrition-resolver . && docker run --env-file .env -p 8000:8000 food-nutrition-resolver`

### Example response (abridged)

```json
{
  "matched_name": "Double Stack Burger",
  "restaurant": "Testburger Co",
  "serving": "1 burger",
  "tier": "chain_local",
  "confidence": 0.9,
  "nutrients": {"calories": 600, "protein_g": 30, "total_fat_g": 30, "...": "..."},
  "calorie_range": {"low": 480, "high": 720},
  "sources": [{"provider": "local_chain_db:chain_site", "reference": "https://..."}],
  "warnings": []
}
```

## Data sources and keys

| Source | What it adds | Cost to start | Key notes |
|---|---|---|---|
| [USDA FoodData Central](https://fdc.nal.usda.gov/api-key-signup) | Generic dishes + ingredients, 10 FDA nutrients and more | Free (CC0) | `DEMO_KEY` works but is rate-limited |
| [FatSecret Platform](https://platform.fatsecret.com/api-editions) | Restaurant + branded + barcodes | Basic free; Premier Free for startups (US data) | Allow-list your server IP; attribution required |
| [Nutritionix](https://www.nutritionix.com/api) | Strongest US restaurant set (~203K items, 860 restaurants per their database page) | Paid ($499+/mo, billed annually); trial via sales | Natural-language parsing is not on the lowest plan; bulk CSV licensing available |
| [Spoonacular](https://spoonacular.com/food-api/docs#Search-Menu-Items) | 115K+ menu items, 800+ chains | Free plan w/ backlink; paid from $29/mo | Points-based quota |
| [Edamam](https://developer.edamam.com/food-database-api) | 130K restaurant items | $14/mo | No storing results; attribution required; parser gives 5 nutrients |
| Claude (Anthropic API or Amazon Bedrock) | Dish/photo → ingredients | Pay per token | `LLM_PROVIDER=anthropic` or `bedrock` |

Prices are as checked in Dec 2026; confirm with each vendor.

## Building your own chain database

```bash
# 1. Rows you collect from chains' official nutrition pages/PDFs (template: data/chain_items_template.csv)
python scripts/load_chain_csv.py data/my_chain_items.csv

# 2. Historical seed from MenuStat (NYC DOHMH; latest data year 2018, flagged as stale)
curl -L -o menustat.csv "https://data.cityofnewyork.us/api/views/qgc5-ecnb/rows.csv?accessType=DOWNLOAD"
python scripts/load_chain_csv.py menustat.csv --format menustat
```

Collect from chains' own published pages (honor robots.txt and site terms). Don't copy data out of licensed APIs into this table.

## Phase 0: bake-off

Score every configured source against a gold set before paying for anything:

```bash
cp data/gold_set_template.csv data/gold_set.csv   # fill expected values from official chain pages / weighed recipes
python scripts/bakeoff.py data/gold_set.csv
```

Output: coverage %, calorie/macro MAPE and median latency per source, plus a per-row CSV.

Check which of your target chains Nutritionix covers (free brand list, no key needed):

```bash
python scripts/check_nutritionix_brands.py --targets data/target_chains.txt
```

## Layout

```
nutrition_resolver/
  api.py           FastAPI app (/health, /v1/resolve)
  resolver.py      the 4-tier cascade, confidence and ranges
  decomposer.py    Claude tool-call decomposition (text or photo), output sanity clamps
  matching.py      chain/item fuzzy matching
  providers/       usda, fatsecret, nutritionix, spoonacular, edamam, local_db (SQLite)
scripts/           load_chain_csv, bakeoff, check_nutritionix_brands
tests/             offline tests with mocked provider responses (synthetic numbers)
```

## Roadmap

- **Phase 1 (MVP):** top 50 chains in the own DB; component-level builds for bowls/pizzas (base + protein + toppings); Postgres + pgvector for matching.
- **Phase 2:** top ~300 chains, weekly re-crawl with diffs; confidence ranges in the UI.
- **Phase 3:** independent restaurants (DC/Northern Virginia first): menu ingestion → decomposition, user corrections as training data.
- **Phase 4:** portion model from user photos; restaurant partnerships; expose the resolver as an MCP tool.

## Limitations

- Provider adapters are built from the public docs and tested against mocked responses; verify each against a live key (FatSecret method versions in particular).
- Matching is fuzzy text matching; it will miss unusual item names. pgvector embeddings are the next step.
- LLM portion estimates from photos have roughly 35% mean error in published studies; treat `decomposed` results as estimates, which the range and confidence fields reflect.
- Not medical or dietary advice.

MIT License.
