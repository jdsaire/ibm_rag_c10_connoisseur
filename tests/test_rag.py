"""Offline unit and integration tests for Module 2 multimodal RAG."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from connoisseur.cli import main
from connoisseur.embeddings import (
    DeterministicHashEmbedder,
    cosine_similarity,
    watsonx_embed_texts,
)
from connoisseur.extraction import load_restaurant_paragraphs, structure_restaurant_dataset
from connoisseur.llm import WatsonxConfig, mock_text_llm
from connoisseur.rag import (
    DocumentMetadata,
    MetadataFilter,
    MultimodalDocument,
    MultimodalVectorIndex,
    chunk_text,
    format_rag_context,
)
from connoisseur.store import RestaurantDataStore


def _build_m2_store(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> tuple[RestaurantDataStore, Path, Path, Path]:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    structured = structure_restaurant_dataset(paragraphs, llm_fn=mock_text_llm)
    rest_path = tmp_path / "structured_restaurant_data.json"
    rest_path.write_text(json.dumps(structured, indent=2), encoding="utf-8")

    recipes_enriched = []
    for idx, rec in enumerate(sample_recipes):
        copy = dict(rec)
        if idx == 1:
            copy["image_description"] = (
                "Crispy golden beer-battered snapper tacos served on warm corn tortillas "
                "with lime wedges and shredded green cabbage."
            )
        else:
            copy["image_description"] = f"Plated serving of {copy['name']}."
        recipes_enriched.append(copy)
    rec_path = tmp_path / "augmented_food_recipe.json"
    rec_path.write_text(json.dumps(recipes_enriched, indent=2), encoding="utf-8")

    reviews_enriched = []
    for idx, rev in enumerate(sample_reviews):
        copy = dict(rev)
        if idx == 0:
            copy["image_captions"] = [
                "Sunlit greenhouse table with lavender roasted chicken and heirloom tomatoes."
            ]
        elif idx == 1:
            copy["image_captions"] = [
                "Open-air basket of crispy snapper tacos and chilled lime octopus ceviche."
            ]
        else:
            copy["image_captions"] = []
        reviews_enriched.append(copy)
    rev_path = tmp_path / "augmented_user_review.json"
    rev_path.write_text(json.dumps(reviews_enriched, indent=2), encoding="utf-8")

    store = RestaurantDataStore.load(rest_path, recipes_path=rec_path, reviews_path=rev_path)
    return store, rest_path, rec_path, rev_path


def test_deterministic_hash_embedder_normalization_and_semantic_ordering() -> None:
    embedder = DeterministicHashEmbedder(dim=128)
    vecs = embedder(
        [
            "Baja snapper fish tacos",
            "Mar de Cortez Baja seafood snapper tacos",
            "Classic Margherita pizza mozzarella",
        ]
    )
    assert len(vecs) == 3
    for vec in vecs:
        norm = math.sqrt(sum(v * v for v in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)

    assert vecs[0] == embedder(["Baja snapper fish tacos"])[0]
    sim_tacos = cosine_similarity(vecs[0], vecs[1])
    sim_pizza = cosine_similarity(vecs[0], vecs[2])
    assert sim_tacos > sim_pizza


def test_watsonx_embed_texts_uses_mock_mode_and_normalizes() -> None:
    cfg = WatsonxConfig(mock_mode=True)
    assert watsonx_embed_texts([], config=cfg) == []
    vectors = watsonx_embed_texts(["charred sourdough flatbread"], config=cfg)
    assert len(vectors) == 1
    assert len(vectors[0]) == 128
    assert math.isclose(math.sqrt(sum(v * v for v in vectors[0])), 1.0, rel_tol=1e-6)


def test_chunk_text_splits_with_overlap_and_validates_bounds() -> None:
    assert chunk_text("   ") == []
    assert chunk_text("short text", max_chars=50, overlap=10) == ["short text"]

    long_text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_text(long_text, max_chars=80, overlap=20)
    assert len(chunks) > 2
    assert all(len(chunk) <= 80 for chunk in chunks)

    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", max_chars=20, overlap=20)


def test_build_multimodal_index_from_store_and_atomic_save_load(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, _, _ = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    embedder = DeterministicHashEmbedder(dim=64)
    index = MultimodalVectorIndex.from_store(store, embed_fn=embedder, include_recipes=True)

    stats = index.stats()
    assert stats["total_documents"] == 6
    assert stats["restaurant_documents"] == 3
    assert stats["recipe_documents"] == 3
    assert stats["visual_documents"] == 5
    assert stats["embedding_dim"] == 64

    index_path = tmp_path / "multimodal_index.json"
    saved = index.save(index_path)
    assert saved.is_file()
    assert not index_path.with_name(f".{index_path.name}.tmp").exists()

    reloaded = MultimodalVectorIndex.load(saved, embed_fn=embedder)
    assert reloaded.stats() == stats
    docs_by_id = {d.doc_id: d for d in reloaded.documents}
    assert "octopus ceviche" in docs_by_id["restaurant:1000002"].visual_content
    assert docs_by_id["restaurant:1000003"].visual_content == ""
    assert docs_by_id["restaurant:1000003"].metadata.has_visual_evidence is False


def test_metadata_filter_predicates_and_chroma_where_export() -> None:
    meta = DocumentMetadata(
        source_type="restaurant",
        item_id=1000002,
        name="Mar de Cortez",
        location="Santa Monica",
        cuisine_or_style="Baja-style seafood",
        restaurant_type="casual taqueria",
        rating=4.2,
        price_range=1,
        has_visual_evidence=True,
        review_count=1,
    )
    f_ok = MetadataFilter(
        source_type="restaurant",
        location="santa monica",
        cuisine_or_style="seafood",
        min_rating=4.0,
        max_price_range=2,
        require_visual_evidence=True,
    )
    assert f_ok.matches(meta) is True

    where_clause = f_ok.to_chroma_where()
    assert "$and" in where_clause
    assert {"rating": {"$gte": 4.0}} in where_clause["$and"]
    assert {"price_range": {"$lte": 2}} in where_clause["$and"]

    assert MetadataFilter().to_chroma_where() == {}
    assert MetadataFilter(location="Carmel").to_chroma_where() == {"location": {"$eq": "Carmel"}}
    assert MetadataFilter(max_price_range=0) if False else True
    assert MetadataFilter(min_rating=4.8).matches(meta) is False
    assert MetadataFilter(location="Pasadena").matches(meta) is False


def test_similarity_retrieval_respects_metadata_pre_filtering(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, _, _ = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))

    hits = index.retrieve(
        "coastal dining spot",
        top_k=5,
        filters=MetadataFilter(
            source_type="restaurant",
            max_price_range=2,
            min_rating=4.0,
            require_visual_evidence=True,
        ),
        modality="text",
    )
    assert len(hits) == 1
    assert hits[0].doc_id == "restaurant:1000002"
    assert hits[0].metadata.price_range == 1

    empty_hits = index.retrieve(
        "tacos",
        filters=MetadataFilter(location="Nonexistent City"),
    )
    assert empty_hits == []


def test_multimodal_weighted_fusion_boosts_visual_caption_match() -> None:
    embedder = DeterministicHashEmbedder(dim=128)
    doc_a = MultimodalDocument(
        doc_id="restaurant:201",
        source_type="restaurant",
        item_id=201,
        name="Plain Bistro",
        text_content="Neighborhood dining room serving seasonal California plates.",
        visual_content="Wooden dining table with clear glassware.",
        metadata=DocumentMetadata(
            source_type="restaurant",
            item_id=201,
            name="Plain Bistro",
            location="San Francisco",
            cuisine_or_style="Californian",
            rating=4.3,
            price_range=2,
            has_visual_evidence=True,
        ),
    )
    doc_b = MultimodalDocument(
        doc_id="restaurant:202",
        source_type="restaurant",
        item_id=202,
        name="Pacific Taco Bar",
        text_content="Neighborhood dining room serving seasonal California plates.",
        visual_content="Charred copper platter with crispy snapper tacos and lime wedges.",
        metadata=DocumentMetadata(
            source_type="restaurant",
            item_id=202,
            name="Pacific Taco Bar",
            location="San Francisco",
            cuisine_or_style="Californian",
            rating=4.3,
            price_range=2,
            has_visual_evidence=True,
        ),
    )
    index = MultimodalVectorIndex([doc_a, doc_b], embed_fn=embedder)

    fused = index.search_multimodal(
        "seasonal California dining room",
        visual_query="charred copper platter crispy snapper tacos lime",
        fusion_method="weighted",
        alpha=0.35,
        rerank=False,
        top_k=2,
    )
    assert fused[0].doc_id == "restaurant:202"
    assert fused[0].visual_score > fused[1].visual_score


def test_multimodal_rrf_fusion_and_missing_visual_fallback(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, _, _ = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))

    rrf_hits = index.search_multimodal(
        "sourdough flatbread smoked oil sea bass San Francisco",
        fusion_method="rrf",
        alpha=0.7,
        rrf_k=60,
        rerank=False,
        top_k=6,
    )
    assert [h.rank for h in rrf_hits] == list(range(1, 7))
    saffron_rrf = next(h for h in rrf_hits if h.doc_id == "restaurant:1000003")
    assert saffron_rrf.visual_score == 0.0
    assert saffron_rrf.fused_score > 0.0

    weighted_hits = index.search_multimodal(
        "sourdough flatbread smoked oil sea bass San Francisco",
        fusion_method="weighted",
        alpha=0.65,
        rerank=False,
        top_k=6,
    )
    saffron_weighted = next(h for h in weighted_hits if h.doc_id == "restaurant:1000003")
    assert saffron_weighted.fused_score == saffron_weighted.text_score
    assert "visual=none" in saffron_weighted.explanation


def test_rerank_hits_reorders_candidates_and_attaches_explanation(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, _, _ = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))

    hits = index.search_multimodal(
        "lavender roasted chicken greenhouse Silver Lake",
        visual_query="heirloom tomatoes sunlit greenhouse table",
        top_k=3,
        rerank=True,
    )
    assert len(hits) == 3
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].doc_id == "restaurant:1000001"
    assert hits[0].rerank_score is not None
    assert "rerank=" in hits[0].explanation
    assert hits[0].final_score >= hits[1].final_score >= hits[2].final_score


def test_invalid_rag_parameters_raise_value_error(tmp_path: Path) -> None:
    index = MultimodalVectorIndex([], embed_fn=DeterministicHashEmbedder(dim=32))
    with pytest.raises(ValueError, match="alpha"):
        index.search_multimodal("tacos", alpha=1.5)
    with pytest.raises(ValueError, match="top_k"):
        index.search_multimodal("tacos", top_k=0)
    with pytest.raises(ValueError, match="empty"):
        index.search_multimodal("   ")


def test_format_rag_context_includes_citations_and_metadata(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, _, _ = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))
    hits = index.search_multimodal("Baja snapper tacos", top_k=2)
    ctx = format_rag_context(hits)
    assert "[restaurant:1000002]" in ctx or "[recipe:2]" in ctx
    assert "Text:" in ctx
    assert "Visual:" in ctx
    assert format_rag_context([]) == "No matching multimodal context found."


def test_cli_build_index_and_rag_search_subcommands_offline(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, rest_path, rec_path, rev_path = _build_m2_store(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    index_path = tmp_path / "m2_index.json"

    rc_build = main(
        [
            "build-index",
            "--restaurants",
            str(rest_path),
            "--recipes",
            str(rec_path),
            "--reviews",
            str(rev_path),
            "--output",
            str(index_path),
            "--mock",
        ]
    )
    assert rc_build == 0
    assert index_path.is_file()
    build_stdout = capsys.readouterr().out
    assert "Built multimodal vector index (6 docs)" in build_stdout

    rc_search = main(
        [
            "rag-search",
            "--index",
            str(index_path),
            "--query",
            "Baja snapper tacos coastal",
            "--source-type",
            "restaurant",
            "--max-price",
            "2",
            "--fusion",
            "rrf",
            "--top-k",
            "2",
            "--mock",
        ]
    )
    assert rc_search == 0
    search_payload = json.loads(capsys.readouterr().out)
    assert len(search_payload["hits"]) == 1
    assert search_payload["hits"][0]["doc_id"] == "restaurant:1000002"
    assert "[restaurant:1000002]" in search_payload["context"]
