"""Offline unit and integration tests for Module 3 roles, orchestrator, and chatbot."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from connoisseur.chatbot import ConversationSession, RecommendationChatbot
from connoisseur.cli import main
from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.extraction import load_restaurant_paragraphs, structure_restaurant_dataset
from connoisseur.llm import mock_text_llm
from connoisseur.orchestration import (
    ConciergeAdvisorAgent,
    CritiqueAssessment,
    CulinaryCriticAgent,
    DinerPreferenceProfile,
    MultiAgentOrchestrator,
    PreferenceProfilerAgent,
    list_agent_roles,
)
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex
from connoisseur.store import RestaurantDataStore


def _build_m3_index(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> tuple[MultimodalVectorIndex, Path, Path, Path]:
    paragraphs = load_restaurant_paragraphs(sample_culinary_map_path)
    structured = structure_restaurant_dataset(paragraphs, llm_fn=mock_text_llm)
    rest_path = tmp_path / "structured_restaurant_data.json"
    rest_path.write_text(json.dumps(structured, indent=2), encoding="utf-8")

    recipes_enriched = []
    for rec in sample_recipes:
        copy = dict(rec)
        copy["image_description"] = f"Plated serving of {copy['name']}."
        recipes_enriched.append(copy)
    rec_path = tmp_path / "augmented_food_recipe.json"
    rec_path.write_text(json.dumps(recipes_enriched, indent=2), encoding="utf-8")

    reviews_enriched = []
    for idx, rev in enumerate(sample_reviews):
        copy = dict(rev)
        if idx == 0:
            copy["image_captions"] = ["Sunlit greenhouse table with lavender roasted chicken."]
        elif idx == 1:
            copy["image_captions"] = ["Open-air basket of crispy snapper tacos and lime ceviche."]
        else:
            copy["image_captions"] = []
        reviews_enriched.append(copy)
    rev_path = tmp_path / "augmented_user_review.json"
    rev_path.write_text(json.dumps(reviews_enriched, indent=2), encoding="utf-8")

    store = RestaurantDataStore.load(rest_path, recipes_path=rec_path, reviews_path=rev_path)
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))
    return index, rest_path, rec_path, rev_path


def test_list_agent_roles_exposes_four_distinct_contracts() -> None:
    roles = list_agent_roles()
    assert [r.role_id for r in roles] == ["profiler", "retriever", "critic", "concierge"]
    assert len({r.title for r in roles}) == 4
    assert all(r.goal and r.system_prompt and r.output_contract for r in roles)


def test_preference_profiler_extracts_location_budget_intent_and_dietary_notes() -> None:
    profiler = PreferenceProfilerAgent(
        known_locations=["Santa Monica", "Silver Lake", "San Francisco"],
        known_styles=["Baja-style seafood", "Italian", "Californian"],
    )
    prof = profiler.profile(
        "Find a casual seafood restaurant in Santa Monica under $$ rating 4.0+ "
        "that works for vegetarian diners using rrf"
    )
    assert prof.intent == "restaurant"
    assert prof.location == "Santa Monica"
    assert prof.cuisine_or_style == "seafood"
    assert prof.max_price_range == 2
    assert prof.min_rating == 4.0
    assert prof.dietary_notes == ["vegetarian"]
    assert prof.preferred_fusion == "rrf"

    recipe_prof = profiler.profile("How do I cook homemade Italian pizza?")
    assert recipe_prof.intent == "recipe"
    assert recipe_prof.cuisine_or_style == "italian"


def test_preference_profile_merge_turn_update_preserves_and_overrides_slots() -> None:
    turn1 = DinerPreferenceProfile(
        intent="restaurant",
        query_focus="seafood in Santa Monica",
        location="Santa Monica",
        cuisine_or_style="seafood",
        dietary_notes=["dairy-free"],
    )
    turn2 = DinerPreferenceProfile(
        intent="mixed",
        query_focus="make it budget $$",
        max_price_range=2,
        dietary_notes=["gluten-free"],
        preferred_fusion="rrf",
    )
    merged = turn1.merge_turn_update(turn2)
    assert merged.intent == "restaurant"
    assert merged.location == "Santa Monica"
    assert merged.cuisine_or_style == "seafood"
    assert merged.max_price_range == 2
    assert merged.dietary_notes == ["dairy-free", "gluten-free"]
    assert merged.preferred_fusion == "rrf"
    assert "Santa Monica" in merged.query_focus


def test_culinary_critic_flags_dairy_warning_and_requests_relaxation_on_empty_hits(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    critic = CulinaryCriticAgent()

    empty_assessment = critic.evaluate(
        DinerPreferenceProfile(location="Sacramento"),
        hits=[],
        active_filter=MetadataFilter(location="Sacramento"),
    )
    assert empty_assessment.relaxed_filter_needed is True
    assert empty_assessment.approved_doc_ids == []

    pizza_hits = index.search_multimodal("Classic Margherita pizza mozzarella", top_k=1)
    dairy_assessment = critic.evaluate(
        DinerPreferenceProfile(dietary_notes=["dairy-free"]),
        hits=pizza_hits,
        active_filter=MetadataFilter(),
    )
    assert dairy_assessment.relaxed_filter_needed is False
    assert dairy_assessment.approved_doc_ids == [pizza_hits[0].doc_id]
    assert len(dairy_assessment.dietary_warnings) == 1
    assert "mozzarella" in dairy_assessment.dietary_warnings[0]


def test_orchestrator_returns_grounded_citations_and_four_step_trace(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    orchestrator = MultiAgentOrchestrator(index)
    result = orchestrator.recommend(
        "Recommend a casual Baja seafood restaurant in Santa Monica under $$",
        top_k=2,
    )
    assert result.iterations_used == 1
    assert result.citations == ["restaurant:1000002"]
    assert "[restaurant:1000002]" in result.response_text
    assert "Mar de Cortez" in result.response_text
    assert [step.role_id for step in result.trace] == [
        "profiler",
        "retriever",
        "critic",
        "concierge",
    ]


def test_orchestrator_relaxes_strict_filters_within_bounded_rounds(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    orchestrator = MultiAgentOrchestrator(index, max_retrieval_rounds=2)
    result = orchestrator.recommend(
        "Find a seafood restaurant in Sacramento under $",
        top_k=2,
    )
    assert result.iterations_used == 2
    assert len(result.hits) >= 1
    assert "filter relaxation" in result.critique.rationale.lower()
    assert "Note: No exact match under strict filters" in result.response_text
    assert len(result.trace) == 6


def test_orchestrator_handles_empty_index_without_hallucinating() -> None:
    empty_index = MultimodalVectorIndex([], embed_fn=DeterministicHashEmbedder(dim=32))
    orchestrator = MultiAgentOrchestrator(empty_index)
    result = orchestrator.recommend("Find Baja tacos", top_k=3)
    assert result.hits == []
    assert result.citations == []
    assert "No matching restaurants or recipes were found" in result.response_text


def test_concierge_advisor_uses_llm_when_citations_preserved(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    hits = index.search_multimodal("Mar de Cortez", top_k=1)

    advisor = ConciergeAdvisorAgent(
        llm_fn=lambda _s, _p: f"Try [{hits[0].doc_id}] Mar de Cortez for coastal tacos.",
        use_llm=True,
    )
    out = advisor.synthesize(
        "coastal tacos",
        DinerPreferenceProfile(),
        hits,
        CritiqueAssessment(approved_doc_ids=[hits[0].doc_id]),
    )
    assert out.startswith(f"Try [{hits[0].doc_id}]")

    fallback_advisor = ConciergeAdvisorAgent(
        llm_fn=lambda _s, _p: "Uncited hallucination without bracket id",
        use_llm=True,
    )
    fallback_out = fallback_advisor.synthesize(
        "coastal tacos",
        DinerPreferenceProfile(),
        hits,
        CritiqueAssessment(approved_doc_ids=[hits[0].doc_id]),
    )
    assert f"[{hits[0].doc_id}]" in fallback_out


def test_chatbot_multi_turn_memory_and_slash_commands(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    bot = RecommendationChatbot(MultiAgentOrchestrator(index), top_k=2)

    assert "No orchestration trace recorded yet" in bot.handle_turn("/trace")
    assert "/profile" in bot.handle_turn("/help")

    reply1 = bot.handle_turn("Looking for a seafood restaurant in Santa Monica")
    assert "[restaurant:1000002]" in reply1

    reply2 = bot.handle_turn("Keep it under $")
    assert "[restaurant:1000002]" in reply2

    profile_json = json.loads(bot.handle_turn("/profile"))
    assert profile_json["location"] == "Santa Monica"
    assert profile_json["max_price_range"] == 1
    assert len(bot.session.messages) == 4

    trace_output = bot.handle_turn("/trace")
    assert "[profiler]" in trace_output
    assert "[concierge]" in trace_output

    reset_msg = bot.handle_turn("/reset")
    assert "reset" in reset_msg.lower()
    assert bot.session.messages == []
    assert bot.session.preference_profile.location is None


def test_chatbot_interactive_loop_and_eof_handling(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    prompts = iter(["Find Italian pizza recipe", "/quit"])
    outputs: list[str] = []
    bot = RecommendationChatbot(
        MultiAgentOrchestrator(index),
        input_fn=lambda _p: next(prompts),
        output_fn=outputs.append,
    )
    bot.run_interactive()
    joined = "\n".join(outputs)
    assert "[recipe:1]" in joined
    assert "Goodbye." in joined

    eof_outputs: list[str] = []

    def raise_eof(_p: str) -> str:
        raise EOFError

    RecommendationChatbot(
        MultiAgentOrchestrator(index),
        input_fn=raise_eof,
        output_fn=eof_outputs.append,
    ).run_interactive()
    assert any("Chat session ended." in line for line in eof_outputs)


def test_chatbot_enforces_sliding_history_window(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    index, _, _, _ = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    bot = RecommendationChatbot(
        MultiAgentOrchestrator(index),
        session=ConversationSession(max_history_turns=2),
    )
    bot.handle_turn("Baja tacos")
    bot.handle_turn("Margherita pizza")
    bot.handle_turn("Sourdough flatbread")
    assert len(bot.session.messages) == 4
    assert bot.session.messages[0].content == "Margherita pizza"


def test_cli_chat_subcommand_single_message_and_fallback_store_offline(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, rest_path, rec_path, rev_path = _build_m3_index(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    missing_index = tmp_path / "does_not_exist_yet.json"

    rc = main(
        [
            "chat",
            "--index",
            str(missing_index),
            "--restaurants",
            str(rest_path),
            "--recipes",
            str(rec_path),
            "--reviews",
            str(rev_path),
            "--message",
            "Recommend a seafood restaurant in Santa Monica under $$",
            "--show-trace",
            "--top-k",
            "2",
            "--mock",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "[restaurant:1000002]" in stdout
    assert "Mar de Cortez" in stdout
    assert "--- Trace ---" in stdout
    assert "[concierge]" in stdout
