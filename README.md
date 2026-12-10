# Connoisseur Companion (`connoisseur`)

Structured Generative AI, multimodal data enrichment, and CLI data management foundation for culinary discovery and dining recommendations.

[![Version](https://img.shields.io/badge/version-v0.1.0-A100FF)](#milestone-status)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Scope](https://img.shields.io/badge/scope-HOSTED%20LAB%20CAPSTONE-black)](#build-scope-notice-retrospective-and-attribution)
[![Offline Tests](https://img.shields.io/badge/pytest-19%20passed-0E8A16)](#quantified-artifact-scope-and-verification)

---

## 1. Header and Status Badges

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Milestone Release:** `v0.1.0` (Module 1: Structured GenAI & Multimodal Data Layer, Issue [`#1`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/1))
- **Architecture Decision Record:** [Module 1 ADR (`docs/ADR-M1.md`)](docs/ADR-M1.md)
- **Visibility:** Private repository during `v0.x.0` incremental milestones; public portfolio flip scheduled after Pass 2 hardening (`v1.0.0`)

---

## 2. Milestone Status

Connoisseur Companion is being delivered iteratively across five tracked backlog milestones plus post-release observability:

| Milestone | Issue | Target SemVer | Status | Scope Summary |
|---|---|---|---|---|
| **M1 · Structured GenAI & CLI** | `#1` | `v0.1.0` | **Implemented (PR open)** | LLM text extraction + bounded JSON auto-repair (`L1`), multimodal food & review image captioning (`L2`), interactive CLI store & manager (`L3`) |
| **M2 · Multimodal RAG** | `#2` | `v0.2.0` | Queued (`backlog`) | Multimodal vector index, metadata filtering, similarity fusion re-ranking (`ADR-M2.md`) |
| **M3 · Multi-Agent Chatbot** | `#3` | `v0.3.0` | Queued (`backlog`) | Specialized recommendation roles, multi-step orchestration, conversational CLI/chat loop (`ADR-M3.md`) |
| **M4 · MCP Full Integration** | `#4` | `v0.4.0` | Queued (`backlog`) | Model Context Protocol (MCP) server, client transport, unified LLM host (`ADR-M4.md`) |
| **Pass 2 · Hardening & UI** | `#5` | `v1.0.0` | Queued (`backlog`) | Loop stop criteria, circuit breakers, automated evals, FastAPI web UI, desktop/mobile previews, public flip |
| **Observability Dashboard** | `#6` | `v1.1.0` | Deferred (`icebox`) | OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Key Challenge

Coarse 1-to-5 star ratings fail to explain **why** a diner enjoys a restaurant: ambiance, service trade-offs, signature dishes, and visual meal presentation live scattered across raw text files, recipe JSON collections, local JPEG/PNG photographs, and string-encoded review image URLs.

**Single biggest technical challenge in Module 1:** Unifying three heterogeneous input modalities into one strictly typed JSON knowledge layer while guaranteeing deterministic offline verification. Large language models occasionally emit markdown-wrapped or schema-invalid JSON, and remote review URLs fail intermittently; Module 1 resolves this through a bounded Pydantic auto-repair loop (`max_repair_attempts=3`), exponential-backoff HTTP retries, and dependency-injected text/vision protocols so the entire workflow verifies offline in CI without live API credentials.

---

## 4. System Architecture

```text
+-----------------------------------------------------------------------------+
| 1. CLI & Interactive UI Layer (L3)                                          |
|    connoisseur CLI (5 subcommands) + InteractiveDataManager (9 menu actions)|
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
| 2. Domain & Pipeline Layer (L1 + L2)                                        |
|    - extraction.py : one-shot prompts -> Restaurant Pydantic + auto-repair  |
|    - multimodal.py : recipe + review image captioning, ast.literal_eval URLs|
|    - store.py      : CRUD, keyword/location/style/rating/price filtering    |
+--------------------------------------+--------------------------------------+
                                       |
              +------------------------+------------------------+
              v                                                 v
+-----------------------------------+   +-------------------------------------+
| 3. External Model & HTTP Boundary |   | 4. Storage & Local State            |
|    - IBM watsonx.ai SDK (lazy):   |   |    - Atomic JSON swap (.tmp -> file)|
|      granite-4-h-small (text)     |   |    - data/raw/ & data/processed/    |
|      llama-4-maverick (vision)    |   |      (gitignored local artifacts)   |
|    - Offline mock_text/vision_llm |   |    - tests/fixtures/ (offline mock) |
|    - tenacity HTTP retry client   |   +-------------------------------------+
+-----------------------------------+
              |
              v
+-----------------------------------------------------------------------------+
| 5. CI & Governance Layer                                                    |
|    GitHub Actions (.github/workflows/ci.yml -> job: ci)                     |
|    ruff check src tests scripts && pytest -v (100% offline deterministic)   |
+-----------------------------------------------------------------------------+
```

---

## 5. Architecture Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Bounded auto-repair loop (`<=3` attempts)** | Unbounded `while True` retry loop | Caps latency and token cost when a model repeatedly outputs malformed JSON. | Fails loudly with `ValueError` after 3 repair attempts instead of guessing fields. |
| **Callable LLM/vision seams + `CONNOISSEUR_MOCK_LLM`** | Hardcoded `ModelInference` SDK calls in loops | Enables 100% deterministic offline CI across extraction, captioning, and CLI flows. | Keeps live IBM watsonx.ai SDK dependencies optional under `[project.optional-dependencies]`. |
| **Batch image captioning into JSON fields** | On-demand vision calls during search | Pre-computed `image_description` and `image_captions` keep interactive lookups instant and index-ready for Module 2. | Requires re-running caption commands when caption prompt templates evolve. |
| **`ast.literal_eval` + atomic `os.replace` writes** | `eval()` + direct file truncation | Prevents code injection on stringified URL lists and avoids half-written JSON stores on interrupt. | Requires write access for a temporary sibling file in the target output directory. |

Full traceability, failure modes, and design notes live in [`docs/ADR-M1.md`](docs/ADR-M1.md).

---

## 6. Quantified Artifact Scope and Verification

All counts below match tracked files on disk for `v0.1.0`:

| Artifact Category | Measured Count | Repository Source |
|---|---|---|
| Core package files | `8` Python files (`models`, `llm`, `extraction`, `multimodal`, `store`, `cli`, `__init__`, `__main__`) | [`src/connoisseur/`](src/connoisseur/) |
| Dataset fetch helper script | `1` script (`fetch_datasets.py`) | [`scripts/fetch_datasets.py`](scripts/fetch_datasets.py) |
| Pydantic schema contracts | `3` models (`Restaurant`, `RecipeRecord`, `UserReviewRecord`) | [`src/connoisseur/models.py`](src/connoisseur/models.py) |
| CLI subcommands & menu actions | `5` CLI subcommands (`manage`, `extract-restaurants`, `caption-recipes`, `caption-reviews`, `fetch-data`) and `9` interactive menu actions | [`src/connoisseur/cli.py`](src/connoisseur/cli.py) |
| Offline test fixtures | `3` clean fixtures (`sample_culinary_map.txt`, `sample_recipes.json`, `sample_user_reviews.json`) | [`tests/fixtures/`](tests/fixtures/) |
| Automated offline test suite | `19` passing `pytest` cases across `4` test modules (`0` live API calls required) | [`tests/`](tests/) |
| Linter & CI workflow | `0` Ruff errors (`E`, `F`, `I`, `B`, `UP`); `1` GitHub Actions workflow (`ci`) | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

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

# 3. Verify lint and all 19 offline unit tests
ruff check src tests scripts && pytest -v

# 4. Extract structured restaurant records from the clean sample fixture in mock mode
connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock

# 5. Launch the interactive CLI data manager
connoisseur manage --restaurants data/processed/sample_restaurants.json --mock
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
│   └── ADR-M1.md
├── scripts/
│   └── fetch_datasets.py
├── src/connoisseur/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── extraction.py
│   ├── llm.py
│   ├── models.py
│   ├── multimodal.py
│   └── store.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── test_cli_and_store.py
│   ├── test_governance_invariants.py
│   ├── test_models_and_extraction.py
│   └── test_multimodal.py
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

**Module 1 Lessons Learned:**
- Raw course datasets often embed markdown fences, inconsistent price symbols, and transient external URLs; normalizing them behind explicit Pydantic contracts and offline test fixtures stabilizes every downstream retrieval and orchestration stage.
- Separating raw upstream downloads (`data/raw/`) from repository-tracked deterministic fixtures keeps CI reproducible without committing 200+ MB of binary archives.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum; all Python architecture, package design, tests, and documentation in this repository are authored by Juan Diego Saire.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
