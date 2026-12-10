# Connoisseur Companion (`connoisseur`)

Structured Generative AI, multimodal RAG retrieval, and CLI tooling for culinary discovery and dining recommendations.

[![Version](https://img.shields.io/badge/version-v0.2.0-A100FF)](#milestone-status)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Scope](https://img.shields.io/badge/scope-HOSTED%20LAB%20CAPSTONE-black)](#build-scope-notice-retrospective-and-attribution)
[![Offline Tests](https://img.shields.io/badge/pytest-31%20passed-0E8A16)](#quantified-artifact-scope-and-verification)

---

## 1. Header and Status Badges

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Milestone Release:** `v0.2.0` (Module 2: Multimodal RAG System, Issue [`#2`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/2))
- **Architecture Decision Records:** [`docs/ADR-M1.md`](docs/ADR-M1.md) (`M1`) | [`docs/ADR-M2.md`](docs/ADR-M2.md) (`M2`)
- **Visibility:** Private repository during `v0.x.0` incremental milestones; public portfolio flip scheduled after Pass 2 hardening (`v1.0.0`)

---

## 2. Milestone Status

Connoisseur Companion is delivered iteratively across five tracked backlog milestones plus post-release observability:

| Milestone | Issue | Target SemVer | Status | Scope Summary |
|---|---|---|---|---|
| **M1 · Structured GenAI & CLI** | `#1` | `v0.1.0` | **Merged (`f17c2bb`)** | LLM text extraction + bounded JSON auto-repair (`L1`), multimodal food & review image captioning (`L2`), interactive CLI store & manager (`L3`) |
| **M2 · Multimodal RAG** | `#2` | `v0.2.0` | **Implemented (PR open)** | Multimodal vector index (`L1`), metadata pre-filtering + Chroma `where` export (`L2`), weighted & RRF similarity fusion + cross-modal re-ranking (`L3`) |
| **M3 · Multi-Agent Chatbot** | `#3` | `v0.3.0` | Queued (`backlog`) | Specialized recommendation roles, multi-step orchestration, conversational CLI/chat loop (`ADR-M3.md`) |
| **M4 · MCP Full Integration** | `#4` | `v0.4.0` | Queued (`backlog`) | Model Context Protocol (MCP) server, client transport, unified LLM host (`ADR-M4.md`) |
| **Pass 2 · Hardening & UI** | `#5` | `v1.0.0` | Queued (`backlog`) | Loop stop criteria, circuit breakers, automated evals, FastAPI web UI, desktop/mobile previews, public flip |
| **Observability Dashboard** | `#6` | `v1.1.0` | Deferred (`icebox`) | OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Key Challenge

Coarse 1-to-5 star ratings fail to explain **why** a diner enjoys a restaurant: ambiance, service trade-offs, signature dishes, and visual meal presentation live scattered across raw text files, recipe JSON collections, local JPEG/PNG photographs, and string-encoded review image URLs.

**Single biggest technical challenge across Modules 1 and 2:** Preserving cross-modal retrieval precision when restaurants vary in visual coverage while keeping the entire indexing and search pipeline 100% deterministically testable offline. Module 2 solves this by maintaining decoupled L2-normalized text and visual embeddings per document, enforcing structured `MetadataFilter` pre-filtering prior to similarity ranking, supporting both weighted convex fusion (with unpenalized text fallback when visual captions are absent) and Reciprocal Rank Fusion (RRF), and applying a cross-modal lexical + rating re-ranker before formatting grounded `[doc_id]` context blocks.

---

## 4. System Architecture

```text
+-------------------------------------------------------------------------------+
| 1. CLI & Interactive UI Layer (M1 L3 + M2 CLI)                                |
|    connoisseur CLI (7 subcommands) + InteractiveDataManager (9 menu actions)  |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. Extraction, Multimodal Enrichment & RAG Pipeline (M1 + M2)                 |
|    - extraction.py : one-shot prompts -> Restaurant Pydantic + auto-repair    |
|    - multimodal.py : recipe + review image captioning, ast.literal_eval URLs  |
|    - store.py      : CRUD, filtering, atomic JSON swap (.tmp -> file)         |
|    - rag.py        : MultimodalVectorIndex, MetadataFilter (Chroma export),   |
|                      weighted / RRF similarity fusion, rerank_hits(), context |
+---------------------------------------+---------------------------------------+
                                        |
               +------------------------+------------------------+
               v                                                 v
+-----------------------------------+   +---------------------------------------+
| 3. External Model & Embed Boundary|   | 4. Storage & Local State              |
|    - IBM watsonx.ai SDK (lazy):   |   |    - Structured JSON + Vector Index   |
|      granite-4-h-small (text)     |   |      (atomic .tmp -> os.replace)      |
|      llama-4-maverick (vision)    |   |    - data/raw/ & data/processed/      |
|      slate-125m-rtrvr-v2 (embed)  |   |      (gitignored local artifacts)     |
|    - Offline mock LLM/vision/hash |   |    - tests/fixtures/ (offline mock)   |
+-----------------------------------+   +---------------------------------------+
               |
               v
+-------------------------------------------------------------------------------+
| 5. CI & Governance Layer                                                      |
|    GitHub Actions (.github/workflows/ci.yml -> job: ci)                       |
|    ruff check src tests scripts && pytest -v (100% offline deterministic)     |
+-------------------------------------------------------------------------------+
```

---

## 5. Architecture Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Dual `text_embedding` & `visual_embedding` vectors per document** | Single concatenated text+caption vector | Enables independent query weighting (`alpha`), separate `visual_query` matching, and RRF rank fusion across modalities. | Doubles stored vector payload size when visual evidence exists. |
| **Metadata pre-filtering prior to similarity scoring** | Unfiltered top-K search followed by post-filtering | Ensures `top_k` slots go only to candidates matching location, rating, and price rules; mirrors ChromaDB `where` syntax cleanly. | Narrow filter combinations can return zero hits rather than relaxing bounds automatically. |
| **Weighted convex fusion (unpenalized text fallback) + RRF** | Fixed zero-fill on missing visual vectors | Prevents unphotographed restaurants from receiving artificial zero penalties in weighted mode while supporting rank-based RRF fusion. | Exposes fusion tuning (`weighted` vs. `rrf`, `alpha`) to callers. |
| **Feature-hashed bigram embedder (`DeterministicHashEmbedder`) for `--mock`** | Bundling heavy neural weights in CI | Guarantees L2-normalized semantic similarity tests offline with zero external downloads via the same `EmbeddingProtocol` interface as `ibm/slate-125m-english-rtrvr-v2`. | Offline mock captures lexical/bigram overlap rather than deep neural synonyms. |
| **Bounded auto-repair loop (`<=3` attempts) & atomic JSON writes** | Unbounded retries & direct overwrites | Caps inference retries and protects stores from truncated writes during interrupts. | Raises `ValueError` after 3 invalid repair cycles instead of guessing fields. |

Full traceability, failure modes, and design notes live in [`docs/ADR-M1.md`](docs/ADR-M1.md) and [`docs/ADR-M2.md`](docs/ADR-M2.md).

---

## 6. Quantified Artifact Scope and Verification

All counts below match tracked files on disk for `v0.2.0`:

| Artifact Category | Measured Count | Repository Source |
|---|---|---|
| Core package files | `10` Python files (`models`, `llm`, `embeddings`, `extraction`, `multimodal`, `store`, `rag`, `cli`, `__init__`, `__main__`) | [`src/connoisseur/`](src/connoisseur/) |
| Dataset fetch helper script | `1` script (`fetch_datasets.py`) | [`scripts/fetch_datasets.py`](scripts/fetch_datasets.py) |
| Pydantic schema contracts | `7` models (`Restaurant`, `RecipeRecord`, `UserReviewRecord`, `DocumentMetadata`, `MultimodalDocument`, `MetadataFilter`, `RetrievalHit`) | [`src/connoisseur/models.py`](src/connoisseur/models.py), [`src/connoisseur/rag.py`](src/connoisseur/rag.py) |
| CLI subcommands & menu actions | `7` CLI subcommands (`manage`, `extract-restaurants`, `caption-recipes`, `caption-reviews`, `fetch-data`, `build-index`, `rag-search`) and `9` interactive menu actions | [`src/connoisseur/cli.py`](src/connoisseur/cli.py) |
| Offline test fixtures | `3` clean fixtures (`sample_culinary_map.txt`, `sample_recipes.json`, `sample_user_reviews.json`) | [`tests/fixtures/`](tests/fixtures/) |
| Automated offline test suite | `31` passing `pytest` cases across `5` test modules (`0` live API calls required) | [`tests/`](tests/) |
| Linter, ADRs & CI workflow | `0` Ruff errors (`E`, `F`, `I`, `B`, `UP`); `2` ADR documents (`ADR-M1.md`, `ADR-M2.md`); `1` GitHub Actions workflow (`ci`) | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

Verify locally in offline mode:

```bash
ruff check src tests scripts
pytest -v
```

---

## 7. Quick-Start Reproducibility (`<=5` Steps)

Prerequisites: Python `>=3.11` and `pip` or `uv`.

```bash
# 1. Create a virtual environment and install the package with dev tools
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 2. Configure optional live watsonx.ai credentials (or use --mock offline)
cp .env.example .env

# 3. Verify lint and all 31 offline unit tests
ruff check src tests scripts && pytest -v

# 4. Extract sample restaurants and build the multimodal vector index offline
connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock && \
connoisseur build-index --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --output data/processed/sample_index.json --mock

# 5. Query the multimodal index with metadata filtering and RRF similarity fusion
connoisseur rag-search --index data/processed/sample_index.json --query "coastal seafood tacos" --max-price 2 --fusion rrf --mock
```

To download the full upstream course datasets (`California-Culinary-Map.txt`, `Recipes.json`, `Synthetic-User-Reviews.json`, and optional `synthetic-recipe-images.zip`) into the gitignored `data/raw/` directory:

```bash
python scripts/fetch_datasets.py --output-dir data/raw
```

---

## 8. Repository Layout

```text
ibm_rag_c10_connoisseur/
├── .github/
│   ├── INDEX.md
│   ├── ISSUE_TEMPLATE/user-story.md
│   ├── pull_request_template.md
│   └── workflows/ci.yml
├── docs/
│   ├── ADR-M1.md
│   └── ADR-M2.md
├── scripts/
│   └── fetch_datasets.py
├── src/connoisseur/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── embeddings.py
│   ├── extraction.py
│   ├── llm.py
│   ├── models.py
│   ├── multimodal.py
│   ├── rag.py
│   └── store.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── test_cli_and_store.py
│   ├── test_governance_invariants.py
│   ├── test_models_and_extraction.py
│   ├── test_multimodal.py
│   └── test_rag.py
├── .env.example
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## 9. Build Scope Notice, Retrospective, and Attribution

> **Build Scope Notice (`HOSTED LAB CAPSTONE`):** Self-directed capstone system built within the IBM RAG and Agentic AI Capstone Project curriculum. Architecture, data contracts, bounded error handling, test fixtures, and CI controls are authored and verified in a hosted lab and local environment; this repository is not deployed to public production traffic.

**Module 1 and Module 2 Lessons Learned:**
- Raw course datasets embed markdown fences, inconsistent price symbols, and transient external URLs; normalizing them behind explicit Pydantic contracts and offline test fixtures stabilizes every downstream retrieval and orchestration stage.
- Decoupling text and visual vectors alongside explicit metadata pre-filters avoids sacrificing constraint compliance (`location`, `max_price_range`, `min_rating`) or unfairly penalizing unphotographed entries during weighted fusion.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum; all Python architecture, package design, tests, and documentation in this repository are authored by Juan Diego Saire.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
