# Connoisseur Companion (`connoisseur`)

> **Build Status:** `IN PROGRESS · ACTIVE CAPSTONE BUILD` (`v0.1.0-dev` `S0` repository starter). Modules `M1` through `M4` and `Pass 2` are queued as open backlog issues (`#1`–`#5`) and are not implemented yet.

[![Status](https://img.shields.io/badge/status-IN%20PROGRESS%20%C2%B7%20ACTIVE%20CAPSTONE%20BUILD-B45309)](#2-planned-milestone-roadmap)
[![Version](https://img.shields.io/badge/version-v0.1.0--dev-9A3412)](CHANGELOG.md)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![CI](https://github.com/jdsaire/ibm_rag_c10_connoisseur/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)
[![Smoke Tests](https://img.shields.io/badge/pytest-1%20smoke%20test-0E8A16)](#6-quantified-artifact-scope-and-verification)

---

## 1. Header and Governance Links

- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`JD·SAIRE AI LAB`](https://jdsaire.com/), an independent product lab)
- **Portfolio Hub:** [`jdsaire.com`](https://jdsaire.com/) · **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
- **Current Baseline:** `v0.1.0-dev` (`S0` Repository & Agile Starter)
- **Active Backlog:** [Open Milestones `#1`–`#5` & Icebox `#6`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues)

---

## 2. Planned Milestone Roadmap

Connoisseur Companion is planned across five iterative backlog milestones built step by step, plus one deferred observability story:

| Milestone | Issue | Target SemVer | Current Status | Planned Scope |
|---|---|---|---|---|
| **S0 · Repository & Agile Starter** | `-` | `v0.1.0-dev` | **Active Baseline** | `Apache-2.0` `LICENSE`, `.github/` templates, `ruff` + `pytest` CI workflow, `.gitignore`, `.env.example`, minimal `pyproject.toml`, empty `src/connoisseur/__init__.py`, and `1` smoke test |
| **M1 · Structured GenAI & CLI** | [`#1`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/1) | `v0.1.0` | **Open (`backlog`)** | Planned: structured LLM text extraction, multimodal food and review captioning, interactive CLI data manager, and `docs/ADR-M1.md` |
| **M2 · Multimodal RAG** | [`#2`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/2) | `v0.2.0` | **Open (`backlog`)** | Planned: multimodal vector index, metadata pre-filtering, similarity fusion re-ranking, and `docs/ADR-M2.md` |
| **M3 · Multi-Role Chatbot** | [`#3`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/3) | `v0.3.0` | **Open (`backlog`)** | Planned: specialized recommendation roles, bounded multi-role orchestration, conversational chatbot interface, and `docs/ADR-M3.md` |
| **M4 · MCP Full Integration** | [`#4`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/4) | `v0.4.0` | **Open (`backlog`)** | Planned: Model Context Protocol (MCP) server, client transport, LLM-based MCP host, and `docs/ADR-M4.md` |
| **Pass 2 · Hardening & UI** | [`#5`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/5) | `v1.0.0` | **Open (`backlog`)** | Planned: loop stop criteria, circuit breakers, offline evaluation suite, web UI wrapper, preview media, and `v1.0.0` release readiness |
| **Observability Dashboard** | [`#6`](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/6) | `v1.1.0` | **Open (`icebox`)** | Deferred: OpenTelemetry latency spans and token-cost tracking |

---

## 3. Problem Statement and Target Technical Challenge

Coarse 1-to-5 star ratings rarely explain **why** a diner selects a restaurant or recipe: ambiance, dietary constraints, signature dishes, and visual presentation cues remain scattered across prose descriptions, recipe ingredients, and user reviews.

* **Target users:** Technical reviewers and engineering leads evaluating incremental Python architecture across structured extraction, multimodal retrieval, bounded orchestration, and Model Context Protocol (MCP) tool boundaries.
* **Planned workflow (`M1`–`M4`):** Normalize raw culinary and review records into schema-checked JSON (`M1`), index decoupled text and visual representations with metadata filtering (`M2`), coordinate specialist recommendation roles (`M3`), expose capabilities over MCP boundaries (`M4`), and verify reliability with offline evaluations (`Pass 2`).
* **Primary design challenge to solve:** Keeping iterative retrieval, filter relaxation, and external model or tool calls strictly bounded and testable offline so strict queries or unavailable APIs fail cleanly without infinite loops or ungrounded outputs.

---

## 4. Target System Architecture (Planned)

> **Note:** Only the **S0 Starter Baseline** (`src/connoisseur/__init__.py`, `tests/test_smoke.py`, and `.github/workflows/ci.yml`) exists on disk today. Layers 1 through 4 below describe the planned target architecture for open issues `#1`–`#5`.

```text
+-------------------------------------------------------------------------------+
| 1. Web Workspace & CLI Layer (Planned: M1 L3, M3 L3, M4 L2/L3, Pass 2)        |
|    - Interactive data manager CLI, chatbot loop, MCP host CLI, web UI         |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 2. Orchestration, Resilience & MCP Layer (Planned: M3, M4, Pass 2)            |
|    - Specialist recommendation roles, stop guards, MCP server/client/host       |
+---------------------------------------+---------------------------------------+
                                        |
                                        v
+-------------------------------------------------------------------------------+
| 3. Multimodal RAG & Ingestion Layer (Planned: M1, M2)                         |
|    - Schema extraction, captioning, vector index, metadata filtering, fusion  |
+---------------------------------------+---------------------------------------+
                                        |
               +------------------------+------------------------+
               v                                                 v
+-----------------------------------+   +---------------------------------------+
| 4. Model & Embedding Boundary     |   | 5. Current S0 Starter & CI (Active)   |
|    - Planned: IBM watsonx.ai SDK  |   |    - src/connoisseur/__init__.py      |
|      + offline mock adapters      |   |    - tests/test_smoke.py (1 test)     |
|                                   |   |    - ci.yml: ruff check && pytest -v  |
+-----------------------------------+   +---------------------------------------+
```

---

## 5. Starter Baseline Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Clean `S0` starter before module PRs** | Committing all capstone modules directly to `main` in one pass | Establishes `Apache-2.0`, CI checks, Issue-to-PR traceability, and `main` branch protection before writing domain code. | Delays domain feature availability until issues `#1` through `#5` are delivered sequentially. |
| **`src/connoisseur/` package layout (`pyproject.toml`)** | Flat root scripts without package metadata | Enforces clean editable imports (`pip install -e ".[dev]"`) and avoids accidental root path shadowing during tests. | Requires an initial `pip install -e` step in local virtual environments. |
| **Fenced-Gherkin Issue templates + `ci` status check** | Ad-hoc commits without issue links or automated checks | Ties every upcoming milestone PR to explicit `Given / When / Then` acceptance criteria (`Closes #N`) and passing `ruff` + `pytest`. | Adds lightweight PR template discipline for every module increment. |

---

## 6. Quantified Artifact Scope and Verification

All counts below reflect the current `S0` (`v0.1.0-dev`) files on disk:

| Artifact Category | Measured Count (`S0`) | Repository Source |
|---|---|---|
| Python package modules | `1` empty starter module (`__init__.py`) | [`src/connoisseur/__init__.py`](src/connoisseur/__init__.py) |
| Automated tests | `1` passing smoke test (`test_package_importable`) | [`tests/test_smoke.py`](tests/test_smoke.py) |
| Ruff lint configuration | `5` rule groups (`E`, `F`, `I`, `B`, `UP`), `0` errors | [`pyproject.toml`](pyproject.toml) |
| GitHub governance & CI files | `1` CI workflow (`ci`), `3` `.github/` docs/templates, `1` `LICENSE`, `1` `CHANGELOG.md` | [`.github/INDEX.md`](.github/INDEX.md) |
| Tracked Agile issues | `5` open `backlog` stories (`#1`–`#5`), `1` open `icebox` story (`#6`) | [Issues](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues) |

Verify the `S0` baseline locally:

```bash
ruff check src tests
pytest -v
```

---

## 7. Quick-Start Reproducibility (`<=5` Steps)

Prerequisites: Python `>=3.11` and `pip`.

```bash
# 1. Clone the repository and enter the project directory
git clone https://github.com/jdsaire/ibm_rag_c10_connoisseur.git && cd ibm_rag_c10_connoisseur

# 2. Create a virtual environment and install dev dependencies (pytest + ruff)
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 3. Copy the environment template for future watsonx.ai or offline mock runs
cp .env.example .env

# 4. Run Ruff lint and the starter smoke test suite
ruff check src tests && pytest -v
```

---

## 8. Repository Layout

```text
ibm_rag_c10_connoisseur/
├── .github/
│   ├── INDEX.md
│   ├── ISSUE_TEMPLATE/
│   │   └── user-story.md
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml
├── src/
│   └── connoisseur/
│       └── __init__.py
├── tests/
│   └── test_smoke.py
├── .env.example
├── .gitignore
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## 9. Build Scope Notice, Known Limits, and Attribution

> **Build Scope Notice (`IN PROGRESS · ACTIVE CAPSTONE BUILD` · `HOSTED LAB CAPSTONE`):** This repository is currently at its `S0` (`v0.1.0-dev`) starter baseline within the IBM RAG and Agentic AI Capstone Project curriculum. Modules `M1` through `M4` and `Pass 2` hardening (`#1`–`#5`) are open backlog items awaiting incremental implementation via pull requests; no domain pipeline or web UI is claimed as complete in this commit.

**Known Limits (`S0`):**
- **Starter Scope Only:** Only package scaffolding, governance templates, and `1` smoke test exist today; extraction, RAG, orchestration, MCP, and UI capabilities are tracked in open issues `#1`–`#5`.
- **Optional Live Credentials:** `.env.example` documents future `IBM watsonx.ai` environment variables; no external credentials or network calls are required for `S0` verification.

**License:** Licensed under the [Apache License, Version 2.0](LICENSE) (`Copyright 2026 Juan Diego Saire`). Domain problem specifications and course dataset schemas originate from the IBM Skills Network RAG and Agentic AI Capstone curriculum.

**Lab Attribution (`JD·SAIRE AI LAB`):**
- **Author:** Juan Diego Saire, AI Product & Experience Engineer ([`jdsaire.com`](https://jdsaire.com/))
- **Release Ledger:** [`CHANGELOG.md`](CHANGELOG.md)
