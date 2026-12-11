# Connoisseur Companion (`connoisseur`)

Structured Generative AI, multimodal RAG retrieval, multi-agent recommendation orchestration, and stateful chatbot CLI for culinary discovery.

[![Version](https://img.shields.io/badge/version-v0.3.0-A100FF)](#milestone-status)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Scope](https://img.shields.io/badge/scope-HOSTED%20LAB%20CAPSTONE-black)](#build-scope-notice-retrospective-and-attribution)
[![Offline Tests](https://img.shields.io/badge/pytest-43%20passed-0E8A16)](#quantified-artifact-scope-and-verification)

---

## 1. Header and Status Badges

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Milestone Release:** `v0.3.0` (Module 3: Multi-Agent Recommendation System & Chatbot, Issue [`#3`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/3))
- **Architecture Decision Records:** [`docs/ADR-M1.md`](docs/ADR-M1.md) (`M1`) | [`docs/ADR-M2.md`](docs/ADR-M2.md) (`M2`) | [`docs/ADR-M3.md`](docs/ADR-M3.md) (`M3`)
- **Visibility:** Private repository during `v0.x.0` incremental milestones; public portfolio flip scheduled after Pass 2 hardening (`v1.0.0`)

---

## 2. Milestone Status

Connoisseur Companion is delivered iteratively across five tracked backlog milestones plus post-release observability:

| Milestone | Issue | Target SemVer | Status | Scope Summary |
|---|---|---|---|---|
| **M1 · Structured GenAI & CLI** | `#1` | `v0.1.0` | **Merged (`f17c2bb`)** | LLM text extraction + bounded JSON auto-repair (`L1`), multimodal food & review image captioning (`L2`), interactive CLI store & manager (`L3`) |
| **M2 · Multimodal RAG** | `#2` | `v0.2.0` | **Merged (`b6b365b`)** | Multimodal vector index (`L1`), metadata pre-filtering + Chroma `where` export (`L2`), weighted & RRF similarity fusion + cross-modal re-ranking (`L3`) |
| **M3 · Multi-Agent Chatbot** | `#3` | `v0.3.0` | **Implemented (PR open)** | Specialized role specs (`L1`), bounded multi-agent recommendation orchestrator (`L2`), stateful conversational chatbot + `chat` CLI (`L3`) |
| **M4 · MCP Full Integration** | `#4` | `v0.4.0` | Queued (`backlog`) | Model Context Protocol (MCP) server, client transport, unified LLM host (`ADR-M4.md`) |
| **Pass 2 · Hardening & UI** | `#5` | `v1.0.0` | Queued (`backlog`) | Loop stop criteria, circuit breakers, automated evals, FastAPI web UI, desktop/mobile previews, public flip |
| **Observability Dashboard** | `#6` | `v1.1.0` | Deferred (`icebox`) | OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Key Challenge

Coarse 1-to-5 star ratings fail to explain **why** a diner enjoys a restaurant: ambiance, dietary suitability, signature dishes, and visual meal presentation live scattered across raw text descriptions, recipe JSON records, food photographs, and multi-turn conversational refinements.

**Single biggest technical challenge across Modules 1 through 3:** Coordinating multi-turn conversational preference tracking and multimodal retrieval without allowing unconstrained prompt loops, ungrounded hallucinations, or silent empty filter failures. Module 3 addresses this through four specialized role contracts (`PreferenceProfilerAgent`, `MultimodalRetrieverAgent`, `CulinaryCriticAgent`, and `ConciergeAdvisorAgent`) inside a bounded orchestrator (`max_retrieval_rounds=2`), typed slot merging (`DinerPreferenceProfile`), dietary caveat auditing, and citation-locked `[doc_id]` synthesis verified 100% offline.

---

## 4. System Architecture

```text
+-------------------------------------------------------------------------------+
| 1. CLI & Conversational UI Layer (M1 L3 + M2 CLI + M3 L3)                     |
|    connoisseur CLI (8 subcommands), InteractiveDataManager (9 actions),       |
|    RecommendationChatbot (/help, /profile, /trace, /reset, sliding window)    |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. Multi-Agent Orchestration & RAG Retrieval Layer (M2 + M3)                  |
|    - orchestration.py : Profiler -> Retriever -> Critic (<=2 rounds) ->       |
|                         Concierge Advisor with AgentStepTrace                 |
|    - rag.py           : MultimodalVectorIndex, MetadataFilter (Chroma export),|
|                         weighted / RRF fusion, rerank_hits(), grounded context|
|    - extraction/multimodal/store : Pydantic schema extraction & image captions|
+---------------------------------------+---------------------------------------+
                                        |
               +------------------------+------------------------+
               v                                                 v
+-----------------------------------+   +---------------------------------------+
| 3. External Model & Embed Boundary|   | 4. Storage & Local State              |
|    - IBM watsonx.ai SDK (lazy):   |   |    - Structured JSON + Vector Index   |
|      granite-4-h-small (text)     |   |      (atomic .tmp -> os.replace)      |
|      llama-4-maverick (vision)    |   |    - ConversationSession slot memory  |
|      slate-125m-rtrvr-v2 (embed)  |   |    - data/raw/ & data/processed/      |
|    - Offline mock LLM/vision/hash |   |      (gitignored local artifacts)     |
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
| **Explicit 4-role pipeline (`Profiler -> Retriever -> Critic -> Concierge`)** | Autonomous peer-to-peer role chat | Eliminates cyclic handoff loops, bounds latency, and emits deterministic `AgentStepTrace` logs. | New specialist branches require explicit orchestrator routing rather than open-ended message passing. |
| **Typed `DinerPreferenceProfile` slot memory** | Raw transcript summarization every turn | Keeps filters (`location`, `max_price_range`, `min_rating`, `dietary_notes`) explicit and inspectable via `/profile`. | Changing an earlier constraint uses explicit slot override or `/reset` rather than implicit transcript inference. |
| **Bounded 2-round filter relaxation & citation lock** | Silent empty failure or unchecked LLM prose | Prevents hallucinated recommendations on zero matches and falls back to cited summaries if `[doc_id]` tags drop. | Broadens filters together in round 2 rather than gradual multi-step relaxation. |
| **Decoupled text/visual vectors + `DeterministicHashEmbedder`** | Single concatenated vector + heavy local weights | Enables `weighted` + `rrf` fusion, `visual_query` matching, and zero-network CI verification. | Offline hash embeddings capture lexical/bigram overlap rather than deep semantic synonyms. |

Full traceability, failure modes, and design notes live in [`docs/ADR-M1.md`](docs/ADR-M1.md), [`docs/ADR-M2.md`](docs/ADR-M2.md), and [`docs/ADR-M3.md`](docs/ADR-M3.md).

---

## 6. Quantified Artifact Scope and Verification

All counts below match tracked files on disk for `v0.3.0`:

| Artifact Category | Measured Count | Repository Source |
|---|---|---|
| Core package files | `12` Python files (`models`, `llm`, `embeddings`, `extraction`, `multimodal`, `store`, `rag`, `orchestration`, `chatbot`, `cli`, `__init__`, `__main__`) | [`src/connoisseur/`](src/connoisseur/) |
| Dataset fetch helper script | `1` script (`fetch_datasets.py`) | [`scripts/fetch_datasets.py`](scripts/fetch_datasets.py) |
| Pydantic schema contracts | `14` models (`3` M1 domain, `4` M2 RAG, `5` M3 orchestration/role contracts, `2` M3 chat session models) | [`src/connoisseur/`](src/connoisseur/) |
| CLI subcommands & menu actions | `8` CLI subcommands (`manage`, `extract-restaurants`, `caption-recipes`, `caption-reviews`, `fetch-data`, `build-index`, `rag-search`, `chat`) and `9` manager menu actions | [`src/connoisseur/cli.py`](src/connoisseur/cli.py) |
| Offline test fixtures | `3` clean fixtures (`sample_culinary_map.txt`, `sample_recipes.json`, `sample_user_reviews.json`) | [`tests/fixtures/`](tests/fixtures/) |
| Automated offline test suite | `43` passing `pytest` cases across `6` test modules (`0` live API calls required) | [`tests/`](tests/) |
| Linter, ADRs & CI workflow | `0` Ruff errors (`E`, `F`, `I`, `B`, `UP`); `3` ADR documents (`ADR-M1.md`–`ADR-M3.md`); `1` GitHub Actions workflow (`ci`) | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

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

# 3. Verify lint and all 43 offline unit tests
ruff check src tests scripts && pytest -v

# 4. Extract sample restaurants and build the multimodal vector index offline
connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock && \
connoisseur build-index --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --output data/processed/sample_index.json --mock

# 5. Launch a cited multi-agent recommendation chat turn with trace output
connoisseur chat --index data/processed/sample_index.json --message "Find a casual seafood restaurant in Santa Monica under $$" --show-trace --mock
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
│   ├── ADR-M2.md
│   └── ADR-M3.md
├── scripts/
│   └── fetch_datasets.py
├── src/connoisseur/
│   ├── __init__.py
│   ├── __main__.py
│   ├── chatbot.py
│   ├── cli.py
│   ├── embeddings.py
│   ├── extraction.py
│   ├── llm.py
│   ├── models.py
│   ├── multimodal.py
│   ├── orchestration.py
│   ├── rag.py
│   └── store.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── test_cli_and_store.py
│   ├── test_governance_invariants.py
│   ├── test_models_and_extraction.py
│   ├── test_multimodal.py
│   ├── test_orchestration_and_chatbot.py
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

**Modules 1–3 Lessons Learned:**
- Normalizing raw inputs behind strict Pydantic schemas and offline fixtures stabilizes downstream indexing and orchestration.
- Decoupling text and visual vectors paired with pre-retrieval metadata filters avoids sacrificing hard constraints (`location`, `max_price_range`, `min_rating`).
- Separating role execution, critic grounding checks, and typed slot memory keeps multi-turn chatbot behavior deterministic and inspectable offline.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum; all Python architecture, package design, tests, and documentation in this repository are authored by Juan Diego Saire.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
