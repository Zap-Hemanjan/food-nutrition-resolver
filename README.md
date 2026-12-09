# food-nutrition-resolver

POC: give it a food you bought outside ("Chipotle chicken burrito bowl", "pepperoni pizza slice", a photo of your lunch) and get calories and nutrients back, **with the source, a confidence score and a calorie range on every answer**.

No single public API covers every restaurant meal. This service puts the best sources in one cascade and falls back to an LLM ingredient breakdown when nothing matches.

## Demo

Runs offline out of the box: every USDA answer the demo needs is saved in `data/usda_cache.json` (USDA data is public domain), so no key and no network are needed.

```bash
pip install -e .
USDA_OFFLINE=1 python scripts/demo.py            # 10 everyday orders, results table
USDA_OFFLINE=1 python scripts/demo.py --details  # + ingredient breakdowns and warnings
python scripts/demo.py "2 slices of pepperoni pizza" "beef pho"   # your own orders (needs USDA_API_KEY for new foods)
```

| Order | How it was answered | kcal | Range |
|---|---|---|---|
| double stack burger @ Testburger Co *(fictional demo chain)* | own chain database | 600 | 480–720 |
| pepperoni pizza | USDA restaurant pizza, standard portion | 699 | 525–874 |
| 2 slices of cheese pizza | USDA restaurant pizza, 2 large slices | 458 | 343–572 |
| cheeseburger | USDA | 488 | 366–610 |
| chicken burrito bowl | own dish model + USDA per ingredient (USDA's own entry lacked the rice, so it was replaced, with a note) | 722 | 469–975 |
| chicken shawarma bowl from a local place | own dish model + USDA per ingredient | 908 | 590–1,225 |
| chiken tikka masala *(typo)* | own dish model + USDA per ingredient | 796 | 517–1,074 |
| beef pho | own dish model + USDA per ingredient | 456 | 296–616 |
| pad thai | USDA, with a note that a restaurant plate is ~2.5× USDA's portion | 308 | 231–762 |
| lamb vindaloo | weak USDA match ("Stew, lamb"), flagged for checking | 298 | 224–373 |

**Checks that run on every generic answer** (free: they use the own dish model and saved USDA data):
- *Make-up check:* if USDA's entry differs from a typical recipe by more than 10 g carbs, protein or fat per 100 g, and the dish model knows the dish well, the recipe is used and the reason is shown.
- *Portion check:* if a typical restaurant serving is 1.5× or more USDA's standard portion, the range is widened and a note says so.
- Quantities in the text ("2 slices of…", "two burritos", "2 big macs") are applied; "3 tacos" and "10 wings" are left as one serving.

### Using your USDA key wisely

The resolver is built to make as few USDA calls as possible:
- Every answer is saved to `data/usda_cache.json` and reused forever; misses and rejected queries are saved too.
- Word order and punctuation don't matter ("cheese pizza" = "Pizza, cheese"), and dish and ingredient lookups of the same text share one call.
- `USDA_MAX_CALLS` (default 300) caps live calls per run; calls stop when USDA reports `USDA_QUOTA_RESERVE` (default 25) or fewer left this hour, and after any rate-limit reply.
- `python scripts/warm_usda_cache.py --dry-run` shows what is missing; without `--dry-run` it fetches only that. The whole demo plus the dish model's 40 recipes took about 120 calls, once.
- The key is sent in a header, never in a URL, and error messages never include URLs, so it can't leak into logs or API responses. Keep it in `.env` (git-ignored) or a GitHub Actions secret named `USDA_API_KEY`; never commit it, since keys found in public repos are deactivated.

## How it resolves a query

```mermaid
flowchart TD
    Q[query + optional restaurant / photo] --> T1{1. Own chain DB<br/>chain-published nutrition}
    T1 -- match --> R[Result + source + confidence + range]
    T1 -- no --> T2{2. Chain APIs<br/>FatSecret → Nutritionix → Spoonacular → Edamam}
    T2 -- match --> R
    T2 -- no / error --> T3{3. USDA generic dish<br/>strong match + standard portion}
    T3 -- match --> R
    T3 -- no --> T4[4. Decomposition<br/>own local model or Claude<br/>dish/photo → ingredients + grams]
    T4 --> U[USDA per-ingredient lookup + sum] --> R
```

| Tier | Source | Typical confidence | Calorie range |
|---|---|---|---|
| `chain_local` | Your own DB of chain-published nutrition (FDA requires it from chains with 20+ locations) | 0.9 (lower if data is >2 yrs old) | ±20% |
| `chain_api` | FatSecret, Nutritionix, Spoonacular, Edamam | 0.85 | ±20% |
| `generic` | USDA FoodData Central (FNDDS dishes) with a standard portion | 0.5–0.6 | ±25% |
| `decomposed` | Your own local model (default, no API key) or Claude breaks the dish into ingredients and grams; nutrients come from USDA per ingredient | 0.35–0.45 × match quality × matched share | ±20–50% by portion uncertainty |

Design rules:
- **No model outputs nutrient numbers.** The local model and Claude only produce ingredients and grams; every number traces to a USDA row.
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
| Own local model (built in) | Dish text → ingredients | Free, runs on CPU | Default when no `ANTHROPIC_API_KEY`; see below |
| Own fine-tuned model | Dish text → ingredients, including new dishes | GPU for training (estimate: 1-2 hrs on one A10G with full FNDDS); self-hosted serving | `LLM_PROVIDER=finetuned`; see below |
| Claude (Anthropic API or Amazon Bedrock) | Dish/photo → ingredients; handles any dish and photos | Pay per token | `LLM_PROVIDER=anthropic` or `bedrock` |

Prices are as checked in Dec 2026; confirm with each vendor.

## Your own dish model (no API key)

`nutrition_resolver/local_model.py` is a small model you own. It trains in seconds on a laptop CPU and replaces Claude for text queries.

**How it works:** a recipe-retrieval model. Each known dish (name and aliases) is embedded with TF-IDF over words and character n-grams, which tolerates typos ("chiken tikka"). A query is matched to the most similar dish, and that dish's ingredient recipe (names and grams per serving) goes to USDA for nutrients. The score is cosine similarity × the share of the query's words the dish covers, so "veggie burger" does not confidently match "hamburger". Below 0.35 the model declines and says so.

**Training data** is JSONL in `data/training/`, one dish per line:

```json
{"dish": "Chicken burrito bowl", "aliases": ["burrito bowl"], "serving": "1 bowl (~550 g)",
 "ingredients": [{"name": "white rice", "grams": 150, "usda_query": "rice, white, long-grain, cooked"}],
 "source": "poc_seed"}
```

- `seed_recipes.jsonl`: 40 common takeout dishes (pizza, burgers, bowls, Indian, Thai, sushi, subs, breakfast). Hand-written for the POC with typical US restaurant gram weights. Not measured; replace or extend.
- `fndds_recipes.jsonl`: generated from USDA FNDDS, the public-domain ingredient recipes behind USDA's ~5,000+ survey dishes. This is the real training set:

```bash
# Download "Survey (FNDDS)" CSV from https://fdc.nal.usda.gov/download-datasets and unzip it
python scripts/build_training_data.py --fdc-dir ~/Downloads/FoodData_Central_survey_food_csv_<date>
python scripts/train_decomposer.py          # trains on every data/training/*.jsonl, prints evaluation
```

The service trains the model automatically on first start if `models/decomposer.joblib` is missing. Retrain after adding data.

**Evaluation** (`train_decomposer.py` prints it): alias recall (does each alias find its dish), and on a 10% hold-out, how much of the true recipe weight the nearest known recipe shares, plus portion-weight error. On the 40-dish seed: alias recall 1.0; the hold-out numbers are not meaningful until FNDDS is added, since 4 held-out dishes have few neighbors.

**Limits:** text only (photos still need Claude), and it can only reuse recipes it has seen. Unknown dishes are declined rather than guessed.

**Next steps for the model:**
1. Add FNDDS (above) and user corrections (`source: "user_correction"`) to the training data.
2. Fine-tune a small open LLM on the same data so it can compose recipes for new dishes (next section).
3. Photo model later: food identification (e.g., trained on Food-101) is easy; portion estimation needs your own photos with corrected weights.

## Fine-tuned model (generates recipes for new dishes)

The retrieval model can only reuse recipes it has seen. A small open chat model fine-tuned with LoRA on the same recipes can write a recipe for a dish it has never seen ("lamb vindaloo"), in the same JSON shape, with no per-request API cost.

```mermaid
flowchart LR
    R[data/training/*.jsonl] --> P[prepare_sft_data.py<br/>chat format, split by dish]
    P --> F[training/finetune_lora.py<br/>LoRA on Qwen2.5-1.5B-Instruct]
    F --> A[adapter + decomposer_meta.json]
    A --> S1[in-process<br/>FINETUNED_BACKEND=transformers]
    A --> S2[vLLM / Ollama server<br/>FINETUNED_BACKEND=openai]
```

**In the service** the fine-tuned model sits behind the retrieval model: a dish that closely matches a known recipe (similarity ≥ 0.6) reuses that exact recipe, and anything else is generated. Output is validated against the same schema as Claude's; malformed output is retried once, then the request falls through to the next tier. The prompt lives in `nutrition_resolver/sft_format.py` and is shared by training and inference, so they cannot drift.

**Train it:**

```bash
python scripts/prepare_sft_data.py                 # data/sft/{train,val}.jsonl + recipe splits

# On a GPU box (1x A10G 24 GB is enough for 1.5B-3B models)
pip install -r training/requirements.txt
python training/finetune_lora.py --base-model Qwen/Qwen2.5-1.5B-Instruct --out models/finetuned-decomposer

# Or as a SageMaker training job (ml.g5.2xlarge; --spot for cheaper)
aws s3 cp data/sft/ s3://<bucket>/food-nutrition/sft/ --recursive
python training/sagemaker_launch.py --role <SageMakerExecutionRole ARN> \
    --train-s3 s3://<bucket>/food-nutrition/sft/ --output-s3 s3://<bucket>/food-nutrition/models/
```

**Compare it** with the retrieval model on held-out dishes it never saw:

```bash
python scripts/eval_decomposer.py --finetuned-dir models/finetuned-decomposer
```

Reports answer rate, ingredient overlap with the true recipe, portion-weight error and latency for `retrieval`, `finetuned` and `cascade`.

**Serve it:**

```bash
# In-process (simple; slow on CPU for 1.5B)
LLM_PROVIDER=finetuned FINETUNED_BACKEND=transformers FINETUNED_MODEL=models/finetuned-decomposer uvicorn nutrition_resolver.api:app

# vLLM with the LoRA adapter (recommended)
vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora --lora-modules dish=models/finetuned-decomposer --port 8001
LLM_PROVIDER=finetuned FINETUNED_BACKEND=openai FINETUNED_BASE_URL=http://localhost:8001/v1 FINETUNED_MODEL=dish \
    uvicorn nutrition_resolver.api:app
```

**Before a GPU:** `training/make_tiny_model.py` builds a ~0.5M-parameter model offline, so the whole pipeline (prepare, fine-tune, load, generate, parse) runs on a laptop in under a minute. It is useless for real answers; it proves the plumbing. CI runs this as the `finetune-smoke` job.

**What to expect:** with only the 40 starter dishes the model will memorize, not generalize. Train on FNDDS (thousands of dishes) plus user corrections before judging quality, and use `eval_decomposer.py` to decide whether it beats retrieval on dishes it has not seen.

## Chain restaurant data (in the box)

`data/chains/usda_chain_items.csv` holds **218 items from 17 of the top 53 US chains**, imported from USDA FoodData Central (public domain, lab-analyzed). The service loads it into the chain database automatically on first start.

| Chain | Items | Chain | Items |
|---|---|---|---|
| McDonald's | 47 | Denny's | 12 |
| Burger King | 22 | Taco Bell | 11 |
| KFC | 22 | Subway | 11 |
| Pizza Hut | 18 | Applebee's | 11 |
| Wendy's | 13 | Domino's | 10 |
| Popeyes | 13 | Cracker Barrel | 10 |
| Little Caesars | 6 | Olive Garden | 5 |
| Papa John's | 4 | Chick-fil-A | 3 |
| Arby's | 1 | | |

- Each row cites its USDA page and publication year. Most chain data is from 2019 (some 2024), so answers say the menu may have changed and confidence drops to 0.7.
- Not in USDA: Starbucks, Dunkin', Chipotle, Panera, Dairy Queen, Panda Express, CAVA, Sweetgreen, Five Guys and 27 more. Those need the chains' own published nutrition (next step).
- A chain item matches only when the chain is named ("mcdonalds big mac", or `restaurant="McDonald's"`); plain "big mac" is treated as a generic dish.
- Refresh or extend: edit `data/target_chains.txt`, then `python scripts/import_usda_chains.py` (about 80 USDA calls for 53 chains, saved and never repeated). To rebuild the database, delete `data/chain_items.db`.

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
  local_model.py   own dish model: TF-IDF recipe retrieval, trains on CPU
  finetuned.py     fine-tuned model serving (in-process or OpenAI-compatible server) + cascade
  sft_format.py    prompt/answer format shared by fine-tuning and inference
  matching.py      chain/item fuzzy matching
  providers/       usda, fatsecret, nutritionix, spoonacular, edamam, local_db (SQLite)
scripts/           load_chain_csv, bakeoff, check_nutritionix_brands, build_training_data, train_decomposer,
                   prepare_sft_data, eval_decomposer
training/          finetune_lora (LoRA), sagemaker_launch, make_tiny_model (CPU smoke test)
data/training/     model training data (JSONL)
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
- The local model's starter recipes are hand-written estimates; its accuracy depends on adding FNDDS and real correction data.
- Not medical or dietary advice.

MIT License.
