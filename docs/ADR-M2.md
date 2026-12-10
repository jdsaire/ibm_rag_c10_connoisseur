# Architecture Decision Record: Module 2 (Multimodal RAG System)

**Milestone:** `M2` (`v0.2.0`) | **Issue:** `#2` | **Scope:** Lessons `L1`, `L2`, `L3` | **Status:** Proposed for PR review

---

## 1. Rubric Checklist Traceability

| Course Lesson & Requirement | Module Implementation | Automated Offline Verification |
|---|---|---|
| **L1 · Multimodal Vector Index Construction** (embed text descriptions + visual captions into persistent index) | [`DeterministicHashEmbedder`](../src/connoisseur/embeddings.py), [`watsonx_embed_texts`](../src/connoisseur/embeddings.py), [`build_multimodal_documents`](../src/connoisseur/rag.py), [`MultimodalVectorIndex`](../src/connoisseur/rag.py) | `test_deterministic_hash_embedder_normalization_and_semantic_ordering`, `test_watsonx_embed_texts_uses_mock_mode_and_normalizes`, `test_build_multimodal_index_from_store_and_atomic_save_load` |
| **L2 · Similarity Retrieval with Metadata Filtering** (structured predicates across source type, location, style, rating, price, visual presence + Chroma `where` export) | [`DocumentMetadata`](../src/connoisseur/rag.py), [`MetadataFilter`](../src/connoisseur/rag.py), [`MultimodalVectorIndex.retrieve`](../src/connoisseur/rag.py) | `test_metadata_filter_predicates_and_chroma_where_export`, `test_similarity_retrieval_respects_metadata_pre_filtering` |
| **L3 · Multimodal Similarity Fusion and Re-ranking** (weighted convex fusion, RRF, cross-modal re-ranking, grounded context formatting & CLI commands) | [`MultimodalVectorIndex.search_multimodal`](../src/connoisseur/rag.py), [`rerank_hits`](../src/connoisseur/rag.py), [`format_rag_context`](../src/connoisseur/rag.py), [`main`](../src/connoisseur/cli.py) | `test_multimodal_weighted_fusion_boosts_visual_caption_match`, `test_multimodal_rrf_fusion_and_missing_visual_fallback`, `test_rerank_hits_reorders_candidates_and_attaches_explanation`, `test_cli_build_index_and_rag_search_subcommands_offline` |

---

## 2. Data and Control Flow Diagram

```text
[Module 1 Stores: restaurants + recipes + user reviews]
  |
  v  build_multimodal_documents()
[MultimodalDocument]
  |-- text_content  --> embed_fn() --> text_embedding   (L2-normalized vector)
  |-- visual_content -> embed_fn() --> visual_embedding (optional caption vector)
  |-- DocumentMetadata (source_type, location, cuisine_or_style, rating, price_range, has_visual_evidence)
  v
[MultimodalVectorIndex (JSON atomic save/load)]
  |
  |  User Query (+ optional Visual Query) + MetadataFilter
  v
[1. Pre-Filter] MetadataFilter.matches()  (exportable via to_chroma_where())
  |
  v
[2. Dual Scoring] text cosine similarity + visual cosine similarity
  |
  v
[3. Multimodal Fusion] weighted (alpha * text + (1 - alpha) * visual, text fallback if visual empty)
  |                    or Reciprocal Rank Fusion (alpha / (k + r_t) + (1 - alpha) / (k + r_v))
  v
[4. Re-Ranking & Context] rerank_hits() (0.75 * norm_fusion + 0.25 * cross-modal overlap + rating)
  |
  v
[format_rag_context()] --> Grounded numbered citations [restaurant:ID] / [recipe:ID]
```

---

## 3. Key Architectural Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Separate `text_embedding` and `visual_embedding` per document** | Single concatenated text+caption embedding | Preserves independent query weighting (`alpha`), separate `visual_query` matching, and clean Reciprocal Rank Fusion across modalities. | Stores two vectors per document when visual captions are present, doubling per-item vector payload size. |
| **Metadata pre-filtering before cosine similarity scoring** | Unfiltered top-K retrieval followed by post-filtering | Guarantees `top_k` capacity is not consumed by wrong-city or over-budget items and enforces hard constraints (`min_rating`, `max_price_range`, `source_type`) before ranking. | Strict filter combinations can return zero candidates instead of relaxed fallback suggestions unless the caller widens filters. |
| **Weighted convex fusion with unpenalized text fallback + optional RRF** | Naive zero-fill `visual_score = 0.0` inside weighted average | Prevents unphotographed restaurants (no `visual_embedding`) from dropping artificially against lower-relevance photographed items, while keeping RRF available when raw cosine ranges differ across modalities. | Weighted vs. RRF selection exposes one extra fusion parameter (`alpha`, `rrf_k`) to tune per query workload. |
| **Feature-hashed unigram+bigram offline embedder (`DeterministicHashEmbedder`)** | Downloading local neural embedding weights into CI runners | Delivers genuine semantic overlap ordering (`cosine_similarity`, L2 norm `1.0`) with zero network downloads, zero model cache bloat, and identical `EmbeddingProtocol` interface as `ibm/slate-125m-english-rtrvr-v2`. | Captures lexical and phrase overlap rather than deep synonym associations when running in `--mock` offline mode. |

---

## 4. Failure Modes and Guardrails

1. **Missing Visual Evidence on Records:** Restaurants without `image_captions` or recipes without `image_description` carry an empty `visual_embedding`. Weighted fusion falls back to `text_score`, and RRF omits the missing modality term rather than inserting synthetic zero ranks.
2. **Invalid Search Bounds:** `search_multimodal` and `retrieve` reject empty queries, `top_k < 1`, `alpha` outside `[0.0, 1.0]`, `rrf_k < 1`, and invalid `chunk_text` overlap configurations with explicit `ValueError` exceptions before scoring.
3. **Empty Filter Intersection:** When `MetadataFilter.matches` eliminates every indexed document, retrieval and `format_rag_context` return `[]` and a clear empty-context notice without division-by-zero errors in normalization or re-ranking.
4. **Atomic Index Persistence:** `MultimodalVectorIndex.save()` writes to a sibling `.tmp` file before calling `os.replace`, preventing corrupt partial vector JSON files on interrupted local runs.
5. **Vector-Store Portability:** `MetadataFilter.to_chroma_where()` mirrors pre-filter rules into standard ChromaDB `$and` / `$eq` / `$gte` / `$lte` predicates so downstream vector backends preserve identical filtering semantics.

---

## 5. Local Verification Commands

Run these three commands from your local macOS checkout (`~/dev/ibm_rag_c10_connoisseur`, preserving local `.venv`, `.env`, and downloaded `data/raw/`):

```bash
# 1. Sync main or feature branch cleanly while preserving local environment artifacts
git fetch origin && git status -sb

# 2. Verify Ruff lint and all 31 offline Module 1 + Module 2 unit tests
.venv/bin/ruff check src tests scripts && .venv/bin/pytest -v

# 3. Build a sample multimodal index and execute a filtered RRF fusion query in offline mock mode
.venv/bin/connoisseur build-index --restaurants data/processed/sample_restaurants.json --recipes tests/fixtures/sample_recipes.json --reviews tests/fixtures/sample_user_reviews.json --output data/processed/sample_index.json --mock && .venv/bin/connoisseur rag-search --index data/processed/sample_index.json --query "coastal seafood tacos" --max-price 2 --fusion rrf --mock
```

---

## 6. Enterprise Banking Architecture Talking Points

1. **Entitlement & Policy Pre-Filtering Before Vector Scoring:**
   "In Module 2, metadata filters across entity type, region, price cap, and rating run strictly before vector similarity and top-K truncation, and mirror cleanly to vector-database `where` clauses. In regulated financial-services RAG platforms, pre-filtering by customer segment, jurisdiction, or document access tier ensures unauthorized records never enter ranking pools or prompt context windows, rather than relying on fragile post-retrieval filtering."
2. **Dual-Index Fusion Across Text Policy & Visual Artifacts:**
   "Instead of collapsing text descriptions and image captions into a single vector, Connoisseur indexes them in separate vectors and supports both weighted convex fusion and Reciprocal Rank Fusion before cross-modal re-ranking. Banking assistants frequently search across policy prose alongside scanned forms, fee tables, or check images; keeping modalities decoupled lets teams calibrate fusion weights or apply RRF when score scales diverge across embedding models."
3. **Deterministic Grounding & Audit Provenance:**
   "Every `RetrievalHit` preserves separate text, visual, fused, and re-ranked scores alongside `[doc_id]` citation labels in `format_rag_context()`. In high-scrutiny enterprise advisory workflows, emitting explicit score provenance and record identifiers lets compliance reviewers trace exactly why a specific document was surfaced and verify that downstream recommendations stay grounded in retrieved evidence."
