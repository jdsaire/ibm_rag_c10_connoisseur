# Changelog

All notable milestone releases for `jdsaire/ibm_rag_c10_connoisseur` are recorded below.

| PR | Issue | Version | Merged | Summary of Changes |
|---|---|---|---|---|
| [#8](https://github.com/jdsaire/ibm_rag_c10_connoisseur/pull/8) | [#2](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/2) | `v0.2.0` | Pending merge | Module 2 Multimodal RAG (`src/connoisseur/embeddings.py`, `src/connoisseur/rag.py`): deterministic hash + watsonx embedding adapters, `MultimodalVectorIndex` with atomic JSON persistence (`L1`), pre-retrieval `MetadataFilter` + Chroma `where` export (`L2`), weighted & RRF similarity fusion + cross-modal re-ranking (`L3`), `build-index` / `rag-search` CLI subcommands, `docs/ADR-M2.md`, and 31 passing offline tests. |
| [#7](https://github.com/jdsaire/ibm_rag_c10_connoisseur/pull/7) | [#1](https://github.com/jdsaire/ibm_rag_c10_connoisseur/issues/1) | `v0.1.0` | 2026-12-10 (`f17c2bb`) | Day-1 bootstrap (`Apache-2.0`, `.github/` templates, offline `ci` workflow, `pyproject.toml`) + Module 1 (`L1` LLM text extraction + bounded auto-repair, `L2` multimodal recipe/review captioning, `L3` interactive CLI data manager, `docs/ADR-M1.md`, 19 offline tests). |
