# Connoisseur Companion (`connoisseur`)

Structured Generative AI, multimodal RAG retrieval, bounded multi-agent recommendation orchestration, JSON-RPC 2.0 MCP server/client/host integration, and a FastAPI culinary discovery workspace.

[![Release](https://img.shields.io/badge/release-v1.0.0-9A3412)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/jdsaire/ibm_rag_c10_connoisseur/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Scope](https://img.shields.io/badge/scope-HOSTED%20LAB%20CAPSTONE-black)](#9-build-scope-notice-known-limits-and-attribution)
[![Offline Tests](https://img.shields.io/badge/pytest-58%20passed-0E8A16)](#6-quantified-artifact-scope-and-verification)
[![Offline Evals](https://img.shields.io/badge/evals-15%2F15%20passed-166534)](#6-quantified-artifact-scope-and-verification)

---

## 1. Header, Live Previews, and Governance Links

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`JD·SAIRE AI LAB`](https://jdsaire.com/), an independent product lab)
- **Portfolio Hub:** [`jdsaire.com`](https://jdsaire.com/) · **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
- **Milestone Target:** `v1.0.0` (Pass 2 Hardening, Evals & FastAPI Web UI, Issue [`#5`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/5))
- **Architecture Decision Records:** [`docs/ADR-M1.md`](docs/ADR-M1.md) (`M1`) | [`docs/ADR-M2.md`](docs/ADR-M2.md) (`M2`) | [`docs/ADR-M3.md`](docs/ADR-M3.md) (`M3`) | [`docs/ADR-M4.md`](docs/ADR-M4.md) (`M4`)

| Desktop (`1440px`) | Mobile (`390px`) |
| :---: | :---: |
| ![Connoisseur Companion desktop FastAPI workspace at 1440px showing the Santa Monica grounded recommendation, citation pills, and 4-role trace](docs/media/preview-desktop.webp) | ![Connoisseur Companion mobile FastAPI workspace at 390px showing responsive filter controls, above-the-fold search CTA, and preset triggers](docs/media/preview-mobile.webp) |

---

## 2. Milestone Status

Connoisseur Companion is delivered iteratively across five tracked backlog milestones plus post-release observability:

| Milestone | Issue | Target SemVer | Status | Scope Summary |
|---|---|---|---|---|
| **M1 · Structured GenAI & CLI** | `#1` | `v0.1.0` | **Merged (`f17c2bb`)** | LLM text extraction + bounded JSON auto-repair (`L1`), multimodal food & review image captioning (`L2`), interactive CLI store & manager (`L3`) |
| **M2 · Multimodal RAG** | `#2` | `v0.2.0` | **Merged (`b6b365b`)** | Multimodal vector index (`L1`), metadata pre-filtering + Chroma `where` export (`L2`), weighted & RRF similarity fusion + cross-modal re-ranking (`L3`) |
| **M3 · Multi-Agent Chatbot** | `#3` | `v0.3.0` | **Merged (`5efe50e`)** | Specialized role specs (`L1`), bounded multi-agent recommendation orchestrator (`L2`), stateful conversational chatbot + `chat` CLI (`L3`) |
| **M4 · MCP Full Integration** | `#4` | `v0.4.0` | **Merged (`e8183b1`)** | JSON-RPC 2.0 MCP server exposing tools, resources & prompts (`L1`), in-memory & stdio subprocess MCP client (`L2`), bounded LLM MCP host + `mcp-server`/`mcp-ask` CLI (`L3`) |
| **Pass 2 · Hardening & UI** | `#5` | `v1.0.0` | **Implemented (PR open)** | Three-state `CircuitBreaker`, explicit loop stop criteria, `15`-case offline eval harness (`eval`), self-contained FastAPI web UI (`serve`) + previews |
| **Observability Dashboard** | `#6` | `v1.1.0` | Deferred (`icebox`) | OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Key Challenge

Coarse 1-to-5 star ratings fail to explain **why** a diner chooses a venue: ambiance, dietary caveats, signature plates, and visual plating cues live scattered across prose blurbs, recipe ingredients, diner photo captions, multi-turn chat refinements, and standalone tool endpoints.

* **Who it serves:** Technical reviewers and engineering leads inspecting schema-checked Python pipelines that unify GenAI extraction, multimodal vector retrieval, bounded multi-role orchestration, Model Context Protocol (MCP) tool boundaries, and automated offline evaluations inside a zero-CDN browser workspace.
* **How it works:** Raw paragraphs and captions normalize into strict Pydantic records (`M1`), index into decoupled text and visual vector channels with pre-retrieval metadata filtering and weighted/RRF fusion (`M2`), route through four bounded specialist roles (`M3`) or over JSON-RPC 2.0 MCP transports (`M4`), and execute behind a `CircuitBreaker`, `15`-case eval harness, and FastAPI web server (`Pass 2`).
* **Single biggest technical challenge:** Keeping iterative filter relaxation, MCP tool planning, and optional live model calls strictly bounded and citation-locked so network timeouts, strict queries, or over-eager planners can never spin infinite loops or fabricate recommendations. Connoisseur enforces explicit stop reasons (`OrchestrationStopReason`, `MCPHostStopReason`), duplicate filter/call cycle detection, score floors, `extra="forbid"` MCP schemas, `allowed_tools` allowlists, and deterministic offline fallbacks across every execution boundary.

---

## 4. System Architecture

```text
+-------------------------------------------------------------------------------+
| 1. FastAPI Web Workspace & CLI Layer (M1 L3 + M3 L3 + M4 L2/L3 + Pass 2 UI)  |
|    - web.py (GET /, /ai-lab-favicon.svg, /api/*) | lab-colophon (v1.0.0)      |
|    - connoisseur CLI (12 subcommands), InteractiveDataManager (9 actions)     |
|    - RecommendationChatbot (/help, /profile, /trace, /reset, sliding window)  |
+---------------------------------------+---------------------------------------+
                                        | (In-Process Calls / JSON-RPC 2.0 IPC)
                                        v
+-------------------------------------------------------------------------------+
| 2. Resilience, Orchestration & MCP Layer (M3 + M4 + Pass 2 Hardening)         |
|    - resilience.py    : CircuitBreaker (closed -> open -> half_open)          |
|    - orchestration.py : Profiler -> Retriever -> Critic -> Concierge          |
|                         (stop_reason, min_score_threshold, cycle guard)       |
|    - mcp.py           : ConnoisseurMCPServer (5 tools, 4 resources,           |
|                         1 template, 2 prompts) <-> MCPClient <-> MCPHost      |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 3. Multimodal RAG & Ingestion Layer (M1 + M2)                                 |
|    - rag.py           : MultimodalVectorIndex, MetadataFilter (Chroma export),|
|                         weighted / RRF fusion, rerank_hits(), grounded context|
|    - extraction.py / multimodal.py / store.py : Pydantic schema ingestion     |
+---------------------------------------+---------------------------------------+
                                        |
               +------------------------+------------------------+
               v                                                 v
+-----------------------------------+   +---------------------------------------+
| 4. Model & Embedding Boundary     |   | 5. Storage, Evals & CI Verification   |
|    - IBM watsonx.ai SDK (lazy):   |   |    - Atomic JSON (.tmp -> os.replace) |
|      granite-4-h-small (text)     |   |    - evals.py: 15-case offline suite  |
|      llama-4-maverick (vision)    |   |      (Recall@3, citations, diet, MCP) |
|      slate-125m-rtrvr-v2 (embed)  |   |    - GitHub Actions ci.yml:           |
|    - Offline mock LLM/vision/hash |   |      ruff check && pytest -v (58/58)  |
+-----------------------------------+   +---------------------------------------+
```

---

## 5. Architecture Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Three-state `CircuitBreaker` + typed stop reasons** | Unbounded `tenacity` retries or silent exception swallowing | Short-circuits repeated live-LLM outages into deterministic local fallbacks while recording exact `stop_reason` and `circuit_breaker_state` telemetry. | Probing recovery requires elapsed `recovery_timeout_seconds` (or a new breaker instance) before re-enabling live LLM calls. |
| **Single-origin FastAPI HTML + embedded demo fallback** | Separate Node/React SPA build + external CDN fonts/scripts | Serves desktop (`1440px`) and mobile (`390px`) UI directly via `connoisseur serve` with `0` third-party network failures in offline sandboxes. | Interactive UI state uses plain modular JavaScript rather than client-side routing or TypeScript build tooling. |
| **Zero-dependency JSON-RPC 2.0 MCP core** | Heavy external MCP framework runtime dependencies | Preserves Python 3.11+ portability over `InMemoryMCPTransport` and `StdioSubprocessMCPTransport` with deterministic `-32001`/`-32002`/`-32602` guards. | Targets core stdio and in-process MCP methods rather than multi-tenant HTTP/SSE streaming servers. |
| **Server-side `allowed_tools` allowlist + `extra="forbid"` args** | Client-side filtering or permissive `**kwargs` | Rejects pre-handshake, blocked, and malformed inputs directly at `ConnoisseurMCPServer` regardless of caller behavior. | Extending tool parameters requires updating both JSON schema specs and Pydantic argument models together. |
| **Decoupled text/visual vectors + `DeterministicHashEmbedder`** | Single concatenated embedding + heavy local torch models | Supports `weighted`/`rrf` fusion, visual review captions, and zero-network CI verification without GPU weight downloads. | Offline hash embeddings capture lexical and bigram overlap rather than deep semantic synonyms. |

Full traceability, failure modes, and architecture notes live in [`docs/ADR-M1.md`](docs/ADR-M1.md), [`docs/ADR-M2.md`](docs/ADR-M2.md), [`docs/ADR-M3.md`](docs/ADR-M3.md), and [`docs/ADR-M4.md`](docs/ADR-M4.md).

---

## 6. Quantified Artifact Scope and Verification

All counts below are verified directly against tracked repository files for `v1.0.0`:

| Artifact Category | Measured Count | Repository Source |
|---|---|---|
| Core package files & static assets | `16` Python modules + `1` SVG favicon (`ai-lab-favicon.svg`) | [`src/connoisseur/`](src/connoisseur/) |
| Dataset fetch helper script | `1` script (`fetch_datasets.py`) | [`scripts/fetch_datasets.py`](scripts/fetch_datasets.py) |
| Pydantic schema contracts | `33` `BaseModel` classes (`3` M1 domain, `4` M2 RAG, `5` M3 orchestration, `2` M3 chat, `13` M4 MCP specs & arg schemas, `1` circuit breaker snapshot, `2` eval report models, `3` FastAPI request schemas) | [`src/connoisseur/`](src/connoisseur/) |
| CLI subcommands & web routes | `12` CLI subcommands (`manage`, `extract-restaurants`, `caption-recipes`, `caption-reviews`, `fetch-data`, `build-index`, `rag-search`, `chat`, `mcp-server`, `mcp-ask`, `eval`, `serve`), `9` manager actions, and `9` FastAPI routes | [`src/connoisseur/cli.py`](src/connoisseur/cli.py) |
| Automated offline eval suite | `15/15` passing cases (`1.0` across Recall@3, citation fidelity, dietary compliance, and MCP boundary checks) | [`src/connoisseur/evals.py`](src/connoisseur/evals.py) |
| Offline test fixtures & previews | `3` JSON/text fixtures + `2` WebP UI captures (`113.0 KB` desktop, `42.8 KB` mobile; each `<250 KB`) | [`docs/media/`](docs/media/) |
| Automated offline test suite | `58` passing `pytest` cases across `9` test modules (`0` live API calls required) | [`tests/`](tests/) |
| Linter, ADRs & CI workflow | `0` Ruff errors (`E`, `F`, `I`, `B`, `UP`); `4` ADR documents (`ADR-M1.md`–`ADR-M4.md`); `1` GitHub Actions workflow (`ci`) | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |

Verify locally in offline mode:

```bash
ruff check src tests scripts
pytest -v
connoisseur eval --mock
```

---

## 7. Quick-Start Reproducibility (`<=5` Steps)

Prerequisites: Python `>=3.11` and `pip` or `uv`.

```bash
# 1. Create a virtual environment and install the package with dev & web tools
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 2. Configure optional live watsonx.ai credentials (offline mock mode requires zero keys)
cp .env.example .env

# 3. Run Ruff lint and all 58 offline unit, MCP, API, eval, and governance tests
ruff check src tests scripts && pytest -v

# 4. Run the 15-case deterministic offline evaluation scorecard
connoisseur eval --mock

# 5. Launch the interactive FastAPI workspace locally (desktop & mobile responsive)
connoisseur serve --host 127.0.0.1 --port 8000 --mock
```

Optional MCP host query in CLI mode without starting an HTTP server:

```bash
connoisseur extract-restaurants --input tests/fixtures/sample_culinary_map.txt --output data/processed/sample_restaurants.json --mock && \
connoisseur mcp-ask --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --query "Recommend Baja seafood in Santa Monica" --show-tools --mock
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
│   ├── ADR-M4.md
│   └── media/
│       ├── preview-desktop.webp
│       └── preview-mobile.webp
├── scripts/
│   └── fetch_datasets.py
├── src/connoisseur/
│   ├── __init__.py
│   ├── __main__.py
│   ├── chatbot.py
│   ├── cli.py
│   ├── embeddings.py
│   ├── evals.py
│   ├── extraction.py
│   ├── llm.py
│   ├── mcp.py
│   ├── models.py
│   ├── multimodal.py
│   ├── orchestration.py
│   ├── rag.py
│   ├── resilience.py
│   ├── static/ai-lab-favicon.svg
│   ├── store.py
│   └── web.py
├── tests/
│   ├── conftest.py
│   ├── fixtures/
│   ├── test_cli_and_store.py
│   ├── test_evals.py
│   ├── test_governance_invariants.py
│   ├── test_mcp.py
│   ├── test_models_and_extraction.py
│   ├── test_multimodal.py
│   ├── test_orchestration_and_chatbot.py
│   ├── test_rag.py
│   └── test_web.py
├── .env.example
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## 9. Build Scope Notice, Known Limits, and Attribution

> **Build Scope Notice (`HOSTED LAB CAPSTONE`):** Self-directed capstone system built within the IBM RAG and Agentic AI Capstone Project curriculum. Architecture, data contracts, loop stop guards, offline evaluations, FastAPI UI, test fixtures, and CI controls are authored and verified in a hosted lab and local environment; this repository is not deployed to public production traffic.

**Known Limits:**
- **Vector Store Scale:** `MultimodalVectorIndex` persists embeddings atomically to local JSON for zero-infrastructure reproducibility (suited to small/medium course catalogs rather than distributed approximate-nearest-neighbor shards).
- **Offline Embeddings:** When watsonx.ai credentials are omitted, `DeterministicHashEmbedder` projects unigram and bigram tokens into `128`-dimensional cosine space, capturing lexical overlap rather than deep contextual synonyms.
- **Telemetry Dashboard:** OpenTelemetry trace span export and token-cost dashboards are tracked separately in horizon issue [`#6`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/6) (`v1.1.0`, `icebox`).

**Lessons Learned Across M1 through Pass 2:**
- Separating structured extraction, pre-filtered multimodal retrieval, critic dietary checks, and citation-locked synthesis keeps every failure mode inspectable and reproducible offline.
- Adding a three-state `CircuitBreaker`, explicit loop stop reasons, and a 15-case offline eval suite catches filter cycles, duplicate tool plans, and dropped citations before opening pull requests.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum; all Python architecture, resilience guards, FastAPI workspace, tests, and documentation in this repository are authored by Juan Diego Saire.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com/))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
