# Connoisseur Companion (`connoisseur`)

Structured Generative AI, multimodal RAG retrieval, multi-agent recommendation orchestration, conversational CLI, and Model Context Protocol (MCP) server/client/host integration for culinary discovery.

[![Version](https://img.shields.io/badge/version-v0.4.0-A100FF)](#milestone-status)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Scope](https://img.shields.io/badge/scope-HOSTED%20LAB%20CAPSTONE-black)](#build-scope-notice-retrospective-and-attribution)
[![Offline Tests](https://img.shields.io/badge/pytest-49%20passed-0E8A16)](#quantified-artifact-scope-and-verification)

---

## 1. Header and Status Badges

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Milestone Release:** `v0.4.0` (Module 4: Integrate Agents, RAG, and Tools with MCP, Issue [`#4`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/4))
- **Architecture Decision Records:** [`docs/ADR-M1.md`](docs/ADR-M1.md) (`M1`) | [`docs/ADR-M2.md`](docs/ADR-M2.md) (`M2`) | [`docs/ADR-M3.md`](docs/ADR-M3.md) (`M3`) | [`docs/ADR-M4.md`](docs/ADR-M4.md) (`M4`)
- **Visibility:** Private repository during `v0.x.0` incremental milestones; public portfolio flip scheduled after Pass 2 hardening (`v1.0.0`)

---

## 2. Milestone Status

Connoisseur Companion is delivered iteratively across five tracked backlog milestones plus post-release observability:

| Milestone | Issue | Target SemVer | Status | Scope Summary |
|---|---|---|---|---|
| **M1 · Structured GenAI & CLI** | `#1` | `v0.1.0` | **Merged (`f17c2bb`)** | LLM text extraction + bounded JSON auto-repair (`L1`), multimodal food & review image captioning (`L2`), interactive CLI store & manager (`L3`) |
| **M2 · Multimodal RAG** | `#2` | `v0.2.0` | **Merged (`b6b365b`)** | Multimodal vector index (`L1`), metadata pre-filtering + Chroma `where` export (`L2`), weighted & RRF similarity fusion + cross-modal re-ranking (`L3`) |
| **M3 · Multi-Agent Chatbot** | `#3` | `v0.3.0` | **Merged (`5efe50e`)** | Specialized role specs (`L1`), bounded multi-agent recommendation orchestrator (`L2`), stateful conversational chatbot + `chat` CLI (`L3`) |
| **M4 · MCP Full Integration** | `#4` | `v0.4.0` | **Implemented (PR open)** | JSON-RPC 2.0 MCP server exposing tools, resources & prompts (`L1`), in-memory & stdio subprocess MCP client (`L2`), bounded LLM MCP host + `mcp-server`/`mcp-ask` CLI (`L3`) |
| **Pass 2 · Hardening & UI** | `#5` | `v1.0.0` | Queued (`backlog`) | Loop stop criteria, circuit breakers, automated evals, FastAPI web UI, desktop/mobile previews, public flip |
| **Observability Dashboard** | `#6` | `v1.1.0` | Deferred (`icebox`) | OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Key Challenge

Coarse 1-to-5 star ratings fail to explain **why** a diner enjoys a restaurant: ambiance, dietary suitability, signature dishes, and visual meal presentation live scattered across raw text descriptions, recipe JSON records, food photographs, multi-turn conversational refinements, and decoupled retrieval vs. recommendation capabilities.

**Single biggest technical challenge across Modules 1 through 4:** Exposing structured extraction, multimodal RAG retrieval, and multi-role recommendation orchestration cleanly over a standardized protocol boundary without leaking unconstrained tool access, malformed inputs, or unbounded planning loops. Module 4 solves this via `ConnoisseurMCPServer` (`initialize` handshake guard, `allowed_tools` allowlist, strict `extra="forbid"` Pydantic argument checks), `ConnoisseurMCPClient` (`InMemoryMCPTransport` and `select()`-bounded `StdioSubprocessMCPTransport`), and `ConnoisseurMCPHost` (`max_tool_calls` cap, deterministic fallback, and citation-locked synthesis verified 100% offline).

---

## 4. System Architecture

```text
+-------------------------------------------------------------------------------+
| 1. CLI, Chatbot & MCP Host Layer (M1 L3 + M3 L3 + M4 L2/L3)                   |
|    connoisseur CLI (10 subcommands), InteractiveDataManager (9 actions),      |
|    RecommendationChatbot (/help, /profile, /trace, /reset),                   |
|    ConnoisseurMCPHost (max_tool_calls cap, tool audit) <--> MCP Client         |
+---------------------------------------+---------------------------------------+
                                        | (JSON-RPC 2.0: In-Memory & Stdio IPC)
                                        v
+-------------------------------------------------------------------------------+
| 2. MCP Server, Orchestration & Multimodal RAG Layer (M2 + M3 + M4 L1)         |
|    - mcp.py           : ConnoisseurMCPServer (5 tools, 4 resources,           |
|                         1 URI template, 2 prompts, allowlist & handshake)     |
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
| **Zero-dependency JSON-RPC 2.0 MCP core** | Heavy framework MCP runtime dependencies | Keeps installation lightweight and preserves Python 3.11+ standard-library portability over in-memory and stdio IPC. | Implements core MCP `initialize`/`ping`/`tools`/`resources`/`prompts` rather than HTTP/SSE transports. |
| **Dual `InMemoryMCPTransport` & `StdioSubprocessMCPTransport`** | Direct Python method calls or subprocess-only execution | Exercises identical JSON serialization paths in-process while verifying true subprocess stdin/stdout isolation via CLI. | Spawning subprocesses incurs Python startup latency compared with in-memory calls. |
| **Server-side `allowed_tools` allowlist + `extra="forbid"` args** | Client-only filtering or permissive `**kwargs` | Rejects pre-handshake (`-32002`), blocked (`-32001`), and malformed (`-32602`) calls directly at the MCP server boundary. | Adding new optional tool parameters updates both tool JSON schemas and Pydantic argument classes. |
| **Explicit 4-role pipeline (`Profiler -> Retriever -> Critic -> Concierge`) & bounded MCP Host** | Unconstrained autonomous role chat or open-ended ReAct loops | Guarantees bounded execution (`max_retrieval_rounds=2`, `max_tool_calls`), traceable audits, and citation-locked `[doc_id]` answers. | Deep multi-hop queries beyond `max_tool_calls` require raising `--max-tool-calls` explicitly. |
| **Decoupled text/visual vectors + `DeterministicHashEmbedder`** | Single concatenated vector + heavy local weights | Enables `weighted` + `rrf` fusion, `visual_query` matching, and zero-network CI verification. | Offline hash embeddings capture lexical/bigram overlap rather than deep semantic synonyms. |

Full traceability, failure modes, and design notes live in [`docs/ADR-M1.md`](docs/ADR-M1.md), [`docs/ADR-M2.md`](docs/ADR-M2.md), [`docs/ADR-M3.md`](docs/ADR-M3.md), and [`docs/ADR-M4.md`](docs/ADR-M4.md).

---

## 6. Quantified Artifact Scope and Verification

All counts below match tracked files on disk for `v0.4.0`:

| Artifact Category | Measured Count | Repository Source |
|---|---|---|
| Core package files | `13` Python files (`models`, `llm`, `embeddings`, `extraction`, `multimodal`, `store`, `rag`, `orchestration`, `chatbot`, `mcp`, `cli`, `__init__`, `__main__`) | [`src/connoisseur/`](src/connoisseur/) |
| Dataset fetch helper script | `1` script (`fetch_datasets.py`) | [`scripts/fetch_datasets.py`](scripts/fetch_datasets.py) |
| Pydantic schema contracts | `27` models (`3` M1 domain, `4` M2 RAG, `5` M3 orchestration, `2` M3 chat session, `8` exported M4 MCP models + `5` strict M4 tool arg schemas) | [`src/connoisseur/`](src/connoisseur/) |
| CLI subcommands & menu actions | `10` CLI subcommands (`manage`, `extract-restaurants`, `caption-recipes`, `caption-reviews`, `fetch-data`, `build-index`, `rag-search`, `chat`, `mcp-server`, `mcp-ask`) and `9` manager menu actions | [`src/connoisseur/cli.py`](src/connoisseur/cli.py) |
| Offline test fixtures | `3` clean fixtures (`sample_culinary_map.txt`, `sample_recipes.json`, `sample_user_reviews.json`) | [`tests/fixtures/`](tests/fixtures/) |
| Automated offline test suite | `49` passing `pytest` cases across `7` test modules (`0` live API calls required) | [`tests/`](tests/) |
| Linter, ADRs & CI workflow | `0` Ruff errors (`E`, `F`, `I`, `B`, `UP`); `4` ADR documents (`ADR-M1.md`–`ADR-M4.md`); `1` GitHub Actions workflow (`ci`) | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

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

# 3. Verify lint and all 49 offline unit, stdio, and governance tests
ruff check src tests scripts && pytest -v

# 4. Extract sample restaurants and build the multimodal vector index offline
connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock && \
connoisseur build-index --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --output data/processed/sample_index.json --mock

# 5. Query capabilities through the MCP host with tool call audit (or launch chat / mcp-server)
connoisseur mcp-ask --index data/processed/sample_index.json --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --query "Recommend a casual seafood restaurant in Santa Monica under $$" --show-tools --mock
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
│   ├── ADR-M3.md
│   └── ADR-M4.md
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
│   ├── mcp.py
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
│   ├── test_mcp.py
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

**Modules 1–4 Lessons Learned:**
- Normalizing raw inputs behind strict Pydantic schemas and offline fixtures stabilizes downstream indexing and orchestration.
- Decoupling text and visual vectors paired with pre-retrieval metadata filters avoids sacrificing hard constraints (`location`, `max_price_range`, `min_rating`).
- Separating role execution, critic grounding checks, and typed slot memory keeps multi-turn chatbot behavior deterministic and inspectable offline.
- Isolating tools, resources, and prompts behind a schema-checked JSON-RPC 2.0 MCP boundary lets the same capabilities serve both in-process hosts and isolated stdio subprocesses cleanly.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum; all Python architecture, package design, tests, and documentation in this repository are authored by Juan Diego Saire.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
