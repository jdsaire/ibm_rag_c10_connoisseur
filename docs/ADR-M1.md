# Architecture Decision Record: Module 1 (Structured GenAI & Multimodal Data Layer)

**Milestone:** `M1` (`v0.1.0`) | **Issue:** `#1` | **Scope:** Lessons `L1`, `L2`, `L3` | **Status:** Proposed for PR review

---

## 1. Rubric Checklist Traceability

| Course Lesson & Requirement | Module Implementation | Automated Offline Verification |
|---|---|---|
| **L1 · Load & Split Unstructured Culinary Text** (`California-Culinary-Map.txt`, skip heading, `\n\n` split) | [`load_restaurant_paragraphs`](../src/connoisseur/extraction.py) | `test_load_restaurant_paragraphs_skips_title_header` in `tests/test_models_and_extraction.py` |
| **L1 · One-Shot Prompting & `$` to Integer Price Normalization** (`ibm/granite-4-h-small`) | [`restaurant_data_structure_prompt_generation`](../src/connoisseur/extraction.py) & [`llm_model`](../src/connoisseur/llm.py) | `test_one_shot_prompt_includes_dollar_rule_and_example` |
| **L1 · Pydantic Schema Check & Bounded JSON Auto-Repair Loop** (`itemId >= 1000001`, `structured_restaurant_data.json`) | [`Restaurant`](../src/connoisseur/models.py), [`JSON_auto_repair_prompts`](../src/connoisseur/extraction.py), [`extract_single_restaurant`](../src/connoisseur/extraction.py) | `test_extract_single_restaurant_recovers_via_auto_repair_loop`, `test_extract_single_restaurant_raises_when_repair_budget_exhausted`, `test_structure_restaurant_dataset_assigns_sequential_item_ids_and_saves` |
| **L2 · Recipe Image Base64 Encoding & Vision Captioning** (`meta-llama/llama-4-maverick-17b-128e-instruct-fp8`, `image_description`) | [`encode_image_base64`](../src/connoisseur/llm.py), [`resolve_recipe_image_path`](../src/connoisseur/multimodal.py), [`augment_recipes_with_captions`](../src/connoisseur/multimodal.py) | `test_encode_image_base64_returns_mime_and_payload`, `test_augment_recipes_with_captions_populates_image_description` |
| **L2 · Review URL Parsing, Exponential Backoff Fetch & Contextual Captioning** (`ast.literal_eval`, `tenacity`, `image_captions`) | [`parse_review_image_urls`](../src/connoisseur/multimodal.py), [`get_data_with_retry`](../src/connoisseur/multimodal.py), [`augment_reviews_with_captions`](../src/connoisseur/multimodal.py) | `test_parse_review_image_urls_handles_strings_lists_and_invalid_input`, `test_get_data_with_retry_succeeds_after_transient_error`, `test_augment_reviews_with_captions_handles_partial_fetch_failures` |
| **L3 · Interactive CLI Restaurant Data Manager & Subcommands** (CRUD, multi-criteria filtering, atomic persistence) | [`RestaurantDataStore`](../src/connoisseur/store.py), [`InteractiveDataManager`](../src/connoisseur/cli.py), [`main`](../src/connoisseur/cli.py) | `test_store_crud_search_and_atomic_save`, `test_interactive_cli_manager_full_workflow`, `test_cli_subcommands_run_offline_with_mock_flags` |

---

## 2. Data and Control Flow Diagram

```text
[Raw Inputs (data/raw/, ignored in git)]
  |-- California-Culinary-Map.txt (L1) --> load_restaurant_paragraphs()
  |     --> one-shot prompt + Granite text LLM (or mock_text_llm)
  |     --> Restaurant.model_validate_json() --(ValidationError)--> JSON_auto_repair_prompts (<=3 attempts)
  |     --> assign itemId (1000001 + i) --> data/processed/structured_restaurant_data.json
  |
  |-- Recipes.json + synthetic_recipe_images/ (L2) --> encode_image_base64()
  |     --> image_caption_prompt_template() + LLaMA vision LLM (or mock_vision_llm)
  |     --> data/processed/augmented_food_recipe.json (image_description)
  |
  |-- Synthetic-User-Reviews.json (L2) --> ast.literal_eval(images)
  |     --> tenacity get_data_with_retry() --> scoped tempfile --> review_context captioning
  |     --> data/processed/augmented_user_review.json (image_captions)
  |
  v
[Interactive CLI Data Manager (L3)]
  --> RestaurantDataStore (CRUD + location/style/rating/price filters + linked review captions)
  --> atomic temp-file swap save (.tmp -> os.replace)
```

---

## 3. Key Architectural Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Bounded Pydantic repair loop (`max_repair_attempts=3`)** | Unbounded `while True` repair loop (lab sketch) | Prevents infinite retry loops, runaway token spend, and silent hangs when an LLM emits broken JSON repeatedly. | Raises `ValueError` for damaged paragraphs after 3 repair rounds instead of guessing missing fields. |
| **Protocol-injected `llm_fn` / `vision_fn` + `CONNOISSEUR_MOCK_LLM` flag** | Direct inline `ModelInference` SDK calls inside pipeline loops | Keeps 100% of parsing, validation, retry, and CLI logic testable in offline CI without live cloud keys or network calls. | Requires thin adapter wiring in `llm.py` to convert config objects into callable protocols. |
| **Pre-computed visual captions serialized into JSON** | Live vision inference at CLI query time | Eliminates multi-second image re-encoding and vision latency during user filtering and downstream RAG indexing (M2). | Captions reflect prompt framing chosen at ingestion time; prompt changes require re-running `caption-recipes` or `caption-reviews`. |
| **`ast.literal_eval` + atomic `os.replace` writes** | `eval()` + direct `open(..., "w")` overwrite | `ast.literal_eval` rejects arbitrary code execution on stringified URL lists; temp-file swap protects JSON stores from truncated writes on interrupt. | Requires temp write permission inside the output directory. |

---

## 4. Failure Modes and Guardrails

1. **Malformed LLM Output or Schema Drift:** `strip_json_code_fences` strips markdown wrappers before `Restaurant.model_validate_json`; `ValidationError` triggers `JSON_auto_repair_prompts` capped at `max_repair_attempts` (`ValueError` on exhaustion).
2. **Transient Network & Image CDN Errors:** `get_data_with_retry` wraps HTTP GET with `tenacity` (up to 10 attempts, exponential backoff 1s to 10s, `timeout=5.0`). Permanent URL failures log a warning and skip the broken image while preserving the rest of the review batch.
3. **Corrupt or Missing Local Images:** `encode_image_base64` runs `PIL.Image.verify()` before base64 encoding; `resolve_recipe_image_path` checks `.png`, `.jpg`, `.jpeg`, and `.webp` variants and raises explicit `FileNotFoundError`.
4. **Interactive CLI Interrupts & Partial File Writes:** `InteractiveDataManager` catches `EOFError` and `KeyboardInterrupt` cleanly, rejects invalid menu selections without crashing, and `RestaurantDataStore.save()` swaps a sibling `.tmp` file via `os.replace`.
5. **Upstream Dataset Hygiene:** Raw IBM course datasets are ignored via `.gitignore` and fetched on demand via `scripts/fetch_datasets.py`, keeping repository history lean and free of binary zip archives.

---

## 5. Local Verification Commands

Run these three commands from your local macOS checkout (`~/dev/ibm_rag_c10_connoisseur`, preserving local `.venv`, `.env`, and downloaded `data/raw/`):

```bash
# 1. Sync branch or main cleanly while keeping ignored local artifacts intact
git fetch origin && git status -sb

# 2. Run lint and full offline test suite inside local virtualenv
.venv/bin/ruff check src tests scripts && .venv/bin/pytest -v

# 3. Smoke-test L1 extraction and L3 interactive CLI against sample fixtures in offline mock mode
.venv/bin/connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock && .venv/bin/connoisseur manage --restaurants data/processed/sample_restaurants.json --mock
```

---

## 6. Enterprise Banking Architecture Talking Points

1. **Unstructured Ingestion with Deterministic Schema Contracts:**
   "In Connoisseur Module 1, raw text descriptions pass through one-shot extraction into a strict Pydantic model before hitting downstream search. If a response misses a field or embeds currency symbols instead of integers, a bounded repair loop feeds the exact schema error back to the model up to three times. In financial document workflows such as merchant memos or customer support logs, pairing strict schema checking with a capped repair budget prevents silent schema drift and runaway token retries."
2. **Multimodal Enrichment Offline vs. Query Time:**
   "Food recipe photos and customer review images are converted into structured text captions during batch ingestion rather than calling a vision model during every user query. Pre-computing visual context keeps interactive lookup latency low and lets downstream retrieval index both text and imagery uniformly. For banking operations, separating offline document or receipt parsing from low-latency online retrieval keeps user-facing SLAs predictable and auditable."
3. **Testability & Dependency Boundaries:**
   "Every pipeline function accepts injected text, vision, and HTTP fetcher callables alongside an explicit offline mock mode. That boundary lets the full CI suite verify prompt formatting, schema repair, retry backoff, and CLI persistence without live credentials or external network risk. Regulated enterprise environments benefit from the exact same seam because model upgrades and prompt revisions can run deterministic regression tests before touching cloud endpoints."
