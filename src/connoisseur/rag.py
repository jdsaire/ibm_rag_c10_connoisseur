"""Module 2: Multimodal vector index, metadata filtering, similarity fusion, and re-ranking."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from connoisseur.embeddings import EmbeddingProtocol, cosine_similarity, watsonx_embed_texts
from connoisseur.store import RestaurantDataStore


def chunk_text(text: str, max_chars: int = 600, overlap: int = 80) -> list[str]:
    """Split text along word boundaries into overlapping chunks."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must satisfy 0 <= overlap < max_chars")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            boundary = cleaned.rfind(" ", start, end)
            if boundary > start + max_chars // 3:
                end = boundary
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
        while start < total and cleaned[start] == " ":
            start += 1
    return chunks


class DocumentMetadata(BaseModel):
    """Structured metadata attached to each indexed restaurant or recipe document."""

    source_type: Literal["restaurant", "recipe"]
    item_id: int
    name: str
    location: str | None = None
    cuisine_or_style: str
    restaurant_type: str | None = None
    rating: float | None = None
    price_range: int | None = None
    has_visual_evidence: bool = False
    review_count: int = 0


class MultimodalDocument(BaseModel):
    """Unified text and visual caption document stored inside MultimodalVectorIndex."""

    doc_id: str
    source_type: Literal["restaurant", "recipe"]
    item_id: int
    name: str
    text_content: str
    visual_content: str = ""
    metadata: DocumentMetadata
    text_embedding: list[float] = Field(default_factory=list)
    visual_embedding: list[float] = Field(default_factory=list)


class MetadataFilter(BaseModel):
    """Pre-retrieval metadata predicate aligned with vector store where-clauses."""

    source_type: Literal["restaurant", "recipe"] | None = None
    location: str | None = None
    cuisine_or_style: str | None = None
    restaurant_type: str | None = None
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    max_price_range: int | None = Field(default=None, ge=1, le=5)
    require_visual_evidence: bool = False

    def matches(self, meta: DocumentMetadata) -> bool:
        """Evaluate whether document metadata satisfies all configured predicates."""
        if self.source_type is not None and meta.source_type != self.source_type:
            return False
        if self.location:
            if not meta.location or self.location.strip().lower() not in meta.location.lower():
                return False
        if self.cuisine_or_style:
            if self.cuisine_or_style.strip().lower() not in meta.cuisine_or_style.lower():
                return False
        if self.restaurant_type:
            if (
                not meta.restaurant_type
                or self.restaurant_type.strip().lower() not in meta.restaurant_type.lower()
            ):
                return False
        if self.min_rating is not None:
            if meta.rating is None or meta.rating < self.min_rating:
                return False
        if self.max_price_range is not None:
            if meta.price_range is None or meta.price_range > self.max_price_range:
                return False
        if self.require_visual_evidence and not meta.has_visual_evidence:
            return False
        return True

    def to_chroma_where(self) -> dict[str, Any]:
        """Export equivalent ChromaDB metadata filter dictionary."""
        clauses: list[dict[str, Any]] = []
        if self.source_type is not None:
            clauses.append({"source_type": {"$eq": self.source_type}})
        if self.location:
            clauses.append({"location": {"$eq": self.location.strip()}})
        if self.cuisine_or_style:
            clauses.append({"cuisine_or_style": {"$eq": self.cuisine_or_style.strip()}})
        if self.restaurant_type:
            clauses.append({"restaurant_type": {"$eq": self.restaurant_type.strip()}})
        if self.min_rating is not None:
            clauses.append({"rating": {"$gte": self.min_rating}})
        if self.max_price_range is not None:
            clauses.append({"price_range": {"$lte": self.max_price_range}})
        if self.require_visual_evidence:
            clauses.append({"has_visual_evidence": {"$eq": True}})

        if not clauses:
            return {}
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}


class RetrievalHit(BaseModel):
    """Ranked search result carrying modality scores, metadata, and score provenance."""

    doc_id: str
    item_id: int
    source_type: Literal["restaurant", "recipe"]
    name: str
    text_score: float
    visual_score: float
    fused_score: float
    rerank_score: float | None = None
    final_score: float
    rank: int
    metadata: DocumentMetadata
    text_snippet: str
    visual_snippet: str = ""
    explanation: str


def build_multimodal_documents(
    store: RestaurantDataStore,
    include_recipes: bool = True,
) -> list[MultimodalDocument]:
    """Synthesize multimodal documents from Module 1 restaurants, reviews, and recipes."""
    docs: list[MultimodalDocument] = []

    for idx, restaurant in enumerate(store.list_restaurants()):
        item_id = restaurant.item_id if restaurant.item_id is not None else 1000001 + idx
        reviews = store.get_reviews_for_restaurant(item_id)

        signatures_str = (
            ", ".join(restaurant.signatures) if restaurant.signatures else "none listed"
        )
        shortcomings_str = (
            ", ".join(restaurant.shortcomings) if restaurant.shortcomings else "none noted"
        )
        review_snippets = [f"{rev.title}: {rev.text}" for rev in reviews if rev.text or rev.title]
        text_parts = [
            f"{restaurant.name} is a {restaurant.type} in {restaurant.location}.",
            f"Food style: {restaurant.food_style}.",
            f"Signatures: {signatures_str}.",
            f"Vibe: {restaurant.vibe or 'unspecified'}.",
            f"Environment: {restaurant.environment}",
            f"Shortcomings: {shortcomings_str}.",
        ]
        if review_snippets:
            text_parts.append("Diner reviews: " + " | ".join(review_snippets))

        visual_captions = [
            caption.strip()
            for rev in reviews
            for caption in rev.image_captions
            if caption and caption.strip()
        ]
        visual_text = " ".join(visual_captions)

        metadata = DocumentMetadata(
            source_type="restaurant",
            item_id=item_id,
            name=restaurant.name,
            location=restaurant.location,
            cuisine_or_style=restaurant.food_style,
            restaurant_type=restaurant.type,
            rating=restaurant.rating,
            price_range=restaurant.price_range,
            has_visual_evidence=bool(visual_text),
            review_count=len(reviews),
        )
        docs.append(
            MultimodalDocument(
                doc_id=f"restaurant:{item_id}",
                source_type="restaurant",
                item_id=item_id,
                name=restaurant.name,
                text_content=" ".join(text_parts),
                visual_content=visual_text,
                metadata=metadata,
            )
        )

    if include_recipes:
        for recipe in store.list_recipes():
            ingredients_str = ", ".join(recipe.ingredients)
            directions_str = " ".join(recipe.directions)
            text_content = (
                f"{recipe.name} ({recipe.cuisine} recipe, {recipe.total_time}). "
                f"Ingredients: {ingredients_str}. Directions: {directions_str}"
            )
            visual_text = (recipe.image_description or "").strip()
            metadata = DocumentMetadata(
                source_type="recipe",
                item_id=recipe.id,
                name=recipe.name,
                location=None,
                cuisine_or_style=recipe.cuisine,
                restaurant_type=None,
                rating=None,
                price_range=None,
                has_visual_evidence=bool(visual_text),
                review_count=0,
            )
            docs.append(
                MultimodalDocument(
                    doc_id=f"recipe:{recipe.id}",
                    source_type="recipe",
                    item_id=recipe.id,
                    name=recipe.name,
                    text_content=text_content,
                    visual_content=visual_text,
                    metadata=metadata,
                )
            )

    return docs


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}", text.lower()))


def rerank_hits(
    query: str,
    visual_query: str | None,
    hits: Sequence[RetrievalHit],
    docs_by_id: dict[str, MultimodalDocument] | None = None,
    top_k: int | None = None,
) -> list[RetrievalHit]:
    """Re-rank fused candidates via cross-modal lexical overlap and rating tie-break."""
    if not hits:
        return []

    query_tokens = _word_set(query)
    visual_tokens = _word_set(visual_query or query)
    combined_tokens = query_tokens | visual_tokens

    max_fused = max(hit.fused_score for hit in hits)
    min_fused = min(hit.fused_score for hit in hits)
    span = max_fused - min_fused

    rescored: list[RetrievalHit] = []
    for hit in hits:
        norm_fused = (hit.fused_score - min_fused) / span if span > 1e-12 else 1.0
        doc = docs_by_id.get(hit.doc_id) if docs_by_id else None
        full_text = doc.text_content if doc else hit.text_snippet
        full_visual = doc.visual_content if doc else hit.visual_snippet

        doc_text_tokens = _word_set(
            f"{hit.name} {hit.metadata.location or ''} {hit.metadata.cuisine_or_style} {full_text}"
        )
        doc_visual_tokens = _word_set(full_visual)
        all_doc_tokens = doc_text_tokens | doc_visual_tokens

        overlap_ratio = (
            len(combined_tokens & all_doc_tokens) / len(combined_tokens)
            if combined_tokens
            else 0.0
        )
        visual_bonus = (
            0.10 * (len(visual_tokens & doc_visual_tokens) / len(visual_tokens))
            if visual_tokens and doc_visual_tokens
            else 0.0
        )
        rating_tiebreak = 0.02 * ((hit.metadata.rating or 0.0) / 5.0)
        rerank_score = round(
            0.75 * norm_fused + 0.25 * overlap_ratio + visual_bonus + rating_tiebreak,
            6,
        )
        explanation = (
            f"{hit.explanation}; rerank={rerank_score:.4f} "
            f"(overlap={overlap_ratio:.2f}, norm_fusion={norm_fused:.2f})"
        )
        rescored.append(
            hit.model_copy(
                update={
                    "rerank_score": rerank_score,
                    "final_score": rerank_score,
                    "explanation": explanation,
                }
            )
        )

    rescored.sort(key=lambda item: (-item.final_score, item.doc_id))
    limit = top_k if top_k is not None else len(rescored)
    final_hits: list[RetrievalHit] = []
    for idx, hit in enumerate(rescored[:limit], start=1):
        final_hits.append(hit.model_copy(update={"rank": idx}))
    return final_hits


def _snippet(text: str, limit: int = 180) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


class MultimodalVectorIndex:
    """Offline-capable multimodal vector index supporting metadata filtering and fusion."""

    def __init__(
        self,
        documents: Sequence[MultimodalDocument] | None = None,
        embed_fn: EmbeddingProtocol | None = None,
    ) -> None:
        self._embed_fn: EmbeddingProtocol = embed_fn or watsonx_embed_texts
        self._docs: dict[str, MultimodalDocument] = {}
        if documents:
            self.add_documents(documents)

    @property
    def documents(self) -> list[MultimodalDocument]:
        """Return indexed documents in insertion order."""
        return list(self._docs.values())

    def add_documents(self, docs: Sequence[MultimodalDocument]) -> None:
        """Embed missing text and visual vectors and upsert documents by doc_id."""
        if not docs:
            return
        pending_text_idx: list[int] = []
        pending_texts: list[str] = []
        pending_visual_idx: list[int] = []
        pending_visuals: list[str] = []

        staged = [doc.model_copy() for doc in docs]
        for idx, doc in enumerate(staged):
            if not doc.text_embedding and doc.text_content.strip():
                pending_text_idx.append(idx)
                pending_texts.append(doc.text_content)
            if not doc.visual_embedding and doc.visual_content.strip():
                pending_visual_idx.append(idx)
                pending_visuals.append(doc.visual_content)

        if pending_texts:
            text_vecs = self._embed_fn(pending_texts)
            for idx, vec in zip(pending_text_idx, text_vecs, strict=True):
                staged[idx] = staged[idx].model_copy(update={"text_embedding": list(vec)})

        if pending_visuals:
            visual_vecs = self._embed_fn(pending_visuals)
            for idx, vec in zip(pending_visual_idx, visual_vecs, strict=True):
                staged[idx] = staged[idx].model_copy(update={"visual_embedding": list(vec)})

        for doc in staged:
            self._docs[doc.doc_id] = doc

    @classmethod
    def from_store(
        cls,
        store: RestaurantDataStore,
        embed_fn: EmbeddingProtocol | None = None,
        include_recipes: bool = True,
    ) -> MultimodalVectorIndex:
        """Construct and embed a MultimodalVectorIndex directly from a RestaurantDataStore."""
        docs = build_multimodal_documents(store, include_recipes=include_recipes)
        return cls(documents=docs, embed_fn=embed_fn)

    def stats(self) -> dict[str, Any]:
        """Summarize indexed document counts and embedding dimensionality."""
        docs = self.documents
        dims = [len(d.text_embedding) for d in docs if d.text_embedding]
        return {
            "total_documents": len(docs),
            "restaurant_documents": sum(1 for d in docs if d.source_type == "restaurant"),
            "recipe_documents": sum(1 for d in docs if d.source_type == "recipe"),
            "visual_documents": sum(1 for d in docs if bool(d.visual_embedding)),
            "embedding_dim": dims[0] if dims else 0,
        }

    def save(self, index_path: str | Path) -> Path:
        """Atomically persist documents and vectors to JSON on disk."""
        target = Path(index_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.tmp")
        payload = [doc.model_dump() for doc in self._docs.values()]
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load(
        cls,
        index_path: str | Path,
        embed_fn: EmbeddingProtocol | None = None,
    ) -> MultimodalVectorIndex:
        """Load persisted index documents and vectors from JSON."""
        raw = json.loads(Path(index_path).read_text(encoding="utf-8"))
        docs = [MultimodalDocument.model_validate(item) for item in raw]
        return cls(documents=docs, embed_fn=embed_fn)

    def _filtered_docs(self, filters: MetadataFilter | None) -> list[MultimodalDocument]:
        if filters is None:
            return self.documents
        return [doc for doc in self._docs.values() if filters.matches(doc.metadata)]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        modality: Literal["text", "visual"] = "text",
    ) -> list[RetrievalHit]:
        """Retrieve top-k single-modality matches after applying metadata pre-filters."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not query.strip():
            raise ValueError("query must not be empty")

        candidates = self._filtered_docs(filters)
        if modality == "visual":
            candidates = [doc for doc in candidates if doc.visual_embedding]
        if not candidates:
            return []

        query_vec = self._embed_fn([query])[0]
        scored: list[tuple[float, MultimodalDocument]] = []
        for doc in candidates:
            target_vec = doc.text_embedding if modality == "text" else doc.visual_embedding
            sim = cosine_similarity(query_vec, target_vec)
            scored.append((sim, doc))

        scored.sort(key=lambda pair: (-pair[0], pair[1].doc_id))
        hits: list[RetrievalHit] = []
        for rank_idx, (sim, doc) in enumerate(scored[:top_k], start=1):
            t_score = round(sim, 6) if modality == "text" else 0.0
            v_score = round(sim, 6) if modality == "visual" else 0.0
            hits.append(
                RetrievalHit(
                    doc_id=doc.doc_id,
                    item_id=doc.item_id,
                    source_type=doc.source_type,
                    name=doc.name,
                    text_score=t_score,
                    visual_score=v_score,
                    fused_score=round(sim, 6),
                    rerank_score=None,
                    final_score=round(sim, 6),
                    rank=rank_idx,
                    metadata=doc.metadata,
                    text_snippet=_snippet(doc.text_content),
                    visual_snippet=_snippet(doc.visual_content),
                    explanation=f"single-modality={modality} cosine={sim:.4f}",
                )
            )
        return hits

    def search_multimodal(
        self,
        query: str,
        *,
        visual_query: str | None = None,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
        fusion_method: Literal["weighted", "rrf"] = "weighted",
        alpha: float = 0.65,
        rrf_k: int = 60,
        rerank: bool = True,
        candidate_multiplier: int = 3,
    ) -> list[RetrievalHit]:
        """Run pre-filtered multimodal similarity fusion search with optional re-ranking."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be between 0.0 and 1.0")
        if rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be >= 1")

        clean_text_query = query.strip()
        clean_visual_query = (visual_query or query).strip()
        if not clean_text_query and not clean_visual_query:
            raise ValueError("query or visual_query must not be empty")

        candidates = self._filtered_docs(filters)
        if not candidates:
            return []

        effective_text_query = clean_text_query or clean_visual_query
        if clean_visual_query == effective_text_query:
            text_q_vec = self._embed_fn([effective_text_query])[0]
            visual_q_vec = text_q_vec
        else:
            text_q_vec, visual_q_vec = self._embed_fn([effective_text_query, clean_visual_query])

        raw_scores: dict[str, tuple[float, float]] = {}
        for doc in candidates:
            t_score = cosine_similarity(text_q_vec, doc.text_embedding)
            v_score = (
                cosine_similarity(visual_q_vec, doc.visual_embedding)
                if doc.visual_embedding
                else 0.0
            )
            raw_scores[doc.doc_id] = (t_score, v_score)

        text_ranked = sorted(
            candidates,
            key=lambda doc: (-raw_scores[doc.doc_id][0], doc.doc_id),
        )
        text_ranks = {doc.doc_id: rank for rank, doc in enumerate(text_ranked, start=1)}

        visual_candidates = [doc for doc in candidates if doc.visual_embedding]
        visual_ranked = sorted(
            visual_candidates,
            key=lambda doc: (-raw_scores[doc.doc_id][1], doc.doc_id),
        )
        visual_ranks = {doc.doc_id: rank for rank, doc in enumerate(visual_ranked, start=1)}

        fused_hits: list[RetrievalHit] = []
        for doc in candidates:
            t_score, v_score = raw_scores[doc.doc_id]
            has_visual = bool(doc.visual_embedding)

            if fusion_method == "weighted":
                if has_visual:
                    fused = alpha * t_score + (1.0 - alpha) * v_score
                    detail = f"weighted(alpha={alpha:.2f}) text={t_score:.4f} visual={v_score:.4f}"
                else:
                    fused = t_score
                    detail = f"weighted(text-fallback) text={t_score:.4f} visual=none"
            else:
                t_rank = text_ranks[doc.doc_id]
                v_rank = visual_ranks.get(doc.doc_id)
                fused = alpha / (rrf_k + t_rank)
                if v_rank is not None:
                    fused += (1.0 - alpha) / (rrf_k + v_rank)
                    detail = f"rrf(k={rrf_k}) text_rank={t_rank} visual_rank={v_rank}"
                else:
                    detail = f"rrf(k={rrf_k}) text_rank={t_rank} visual_rank=none"

            fused_rounded = round(fused, 6)
            fused_hits.append(
                RetrievalHit(
                    doc_id=doc.doc_id,
                    item_id=doc.item_id,
                    source_type=doc.source_type,
                    name=doc.name,
                    text_score=round(t_score, 6),
                    visual_score=round(v_score, 6),
                    fused_score=fused_rounded,
                    rerank_score=None,
                    final_score=fused_rounded,
                    rank=0,
                    metadata=doc.metadata,
                    text_snippet=_snippet(doc.text_content),
                    visual_snippet=_snippet(doc.visual_content),
                    explanation=detail,
                )
            )

        fused_hits.sort(key=lambda hit: (-hit.fused_score, hit.doc_id))
        pool = fused_hits[: top_k * candidate_multiplier]
        if rerank:
            return rerank_hits(
                query=effective_text_query,
                visual_query=clean_visual_query,
                hits=pool,
                docs_by_id=self._docs,
                top_k=top_k,
            )

        return [
            hit.model_copy(update={"rank": idx})
            for idx, hit in enumerate(pool[:top_k], start=1)
        ]


def format_rag_context(hits: Sequence[RetrievalHit]) -> str:
    """Format ranked retrieval hits into numbered grounded context citations."""
    if not hits:
        return "No matching multimodal context found."

    blocks: list[str] = []
    for hit in hits:
        meta = hit.metadata
        price_label = "$" * meta.price_range if meta.price_range else "N/A"
        rating_label = f"{meta.rating:.1f}/5" if meta.rating is not None else "N/A"
        loc_part = f" | Location: {meta.location}" if meta.location else ""
        visual_part = hit.visual_snippet or "No visual caption recorded."
        blocks.append(
            f"{hit.rank}. [{hit.doc_id}] {hit.name} ({hit.source_type}, "
            f"Style: {meta.cuisine_or_style}{loc_part}, Rating: {rating_label}, "
            f"Price: {price_label}, Score: {hit.final_score:.4f})\n"
            f"   Text: {hit.text_snippet}\n"
            f"   Visual: {visual_part}"
        )
    return "\n".join(blocks)
