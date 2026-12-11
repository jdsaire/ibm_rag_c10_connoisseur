"""Offline evaluation harness and deterministic demo workspace builders."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.extraction import structure_restaurant_dataset
from connoisseur.llm import mock_text_llm
from connoisseur.mcp import (
    INVALID_PARAMS,
    NOT_INITIALIZED,
    PERMISSION_DENIED,
    ConnoisseurMCPClient,
    ConnoisseurMCPHost,
    ConnoisseurMCPServer,
    InMemoryMCPTransport,
    MCPProtocolError,
)
from connoisseur.models import RecipeRecord, Restaurant, UserReviewRecord
from connoisseur.orchestration import (
    ConciergeAdvisorAgent,
    CritiqueAssessment,
    DinerPreferenceProfile,
    MultiAgentOrchestrator,
)
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex
from connoisseur.store import RestaurantDataStore

EvalCategory = Literal[
    "retrieval_recall",
    "citation_fidelity",
    "dietary_compliance",
    "mcp_boundary",
]


class EvalCaseResult(BaseModel):
    """Single deterministic verification case inside EvalSuiteReport."""

    case_id: str
    category: EvalCategory
    description: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    details: str = ""


class EvalSuiteReport(BaseModel):
    """Aggregated Pass 2 offline evaluation scorecard across four verification pillars."""

    version: str = "1.0.0"
    total_cases: int
    passed_cases: int
    retrieval_recall_at_3: float = Field(ge=0.0, le=1.0)
    citation_fidelity_rate: float = Field(ge=0.0, le=1.0)
    dietary_compliance_rate: float = Field(ge=0.0, le=1.0)
    mcp_boundary_pass_rate: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    cases: list[EvalCaseResult] = Field(default_factory=list)


_EMBEDDED_CULINARY_MAP = "\n\n".join(
    [
        "### The Culinary Map of California",
        (
            "**The Gilded Artichoke** brings a **bohemian chic** energy to the hills of "
            "**Silver Lake**, operating as an **upscale bistro** that prioritizes "
            "**Farm-to-Table Californian** ingredients. The space feels like a high-end greenhouse "
            "with its reclaimed wood and floor-to-ceiling windows, complementing the **4.5/5** "
            "rating earned by its signature lavender-rubbed roasted chicken and heirloom tomato "
            "tart. Price range: $$$"
        ),
        (
            "Down in **Santa Monica**, **Mar de Cortez** serves as a **sun-drenched**, "
            "**casual taqueria** specializing in **Baja-style seafood**. With a **4.2/5** "
            "rating, it captures coastal breeze energy through its signature beer-battered "
            "snapper tacos and zesty octopus ceviche, making it a welcoming spot for open-air "
            "dining near the pier. Price range: $"
        ),
        (
            "Over in **San Francisco**, **Saffron Fog** offers an **intimate**, "
            "**modern tasting kitchen** specializing in **Coastal California-Mediterranean** "
            "small plates. Carrying a **4.7/5** rating, it stands out for signature charred "
            "sourdough flatbread and smoked olive oil sea bass, though seating is compact for "
            "large parties. Price range: $$$$"
        ),
    ]
)

_EMBEDDED_RECIPES: list[dict] = [
    {
        "id": 1,
        "name": "Classic Margherita Pizza",
        "cuisine": "Italian",
        "servings": 2,
        "prep_time": "20 mins",
        "cook_time": "15 mins",
        "total_time": "35 mins",
        "ingredients": [
            "1 pizza dough ball",
            "2 tablespoons tomato sauce",
            "1 cup shredded mozzarella cheese",
            "6 fresh basil leaves",
        ],
        "directions": [
            "Preheat oven to 250C.",
            "Roll out dough and top with tomato sauce and mozzarella.",
            "Bake until crust is crisp and garnish with basil.",
        ],
    },
    {
        "id": 2,
        "name": "Baja Snapper Tacos",
        "cuisine": "Mexican",
        "servings": 4,
        "prep_time": "25 mins",
        "cook_time": "15 mins",
        "total_time": "40 mins",
        "ingredients": [
            "500g white snapper fillets",
            "8 warm corn tortillas",
            "1 cup shredded cabbage",
            "2 limes",
        ],
        "directions": [
            "Whisk light batter and coat fish strips.",
            "Cook until golden and crisp.",
            "Serve in corn tortillas with cabbage and lime.",
        ],
    },
    {
        "id": 3,
        "name": "Charred Sourdough Flatbread",
        "cuisine": "Californian",
        "servings": 3,
        "prep_time": "15 mins",
        "cook_time": "10 mins",
        "total_time": "25 mins",
        "ingredients": [
            "1 sourdough flatbread base",
            "2 tablespoons cultured olive oil",
            "1/2 cup whipped ricotta",
            "1 teaspoon sea salt",
        ],
        "directions": [
            "Brush flatbread with olive oil and char over high heat.",
            "Spread whipped ricotta and season with flaky salt.",
        ],
    },
]

_EMBEDDED_REVIEWS: list[dict] = [
    {
        "reviewId": 900000001,
        "userId": "USER_SAMPLE_01",
        "itemId": 1000001,
        "title": "Bright greenhouse setting with herbaceous chicken",
        "text": "The Gilded Artichoke delivers balanced herb flavors and airy daylight.",
        "date": "2025-11-15",
        "rating": 4.5,
        "language": "en",
        "images": "[]",
        "image_captions": ["Sunlit greenhouse table with lavender roasted chicken."],
    },
    {
        "reviewId": 900000002,
        "userId": "USER_SAMPLE_02",
        "itemId": 1000002,
        "title": "Crisp coastal tacos steps from the boardwalk",
        "text": "Mar de Cortez keeps batter light on the snapper tacos and lime ceviche.",
        "date": "2025-11-18",
        "rating": 4.3,
        "language": "en",
        "images": "[]",
        "image_captions": ["Open-air basket of crispy snapper tacos and lime ceviche."],
    },
    {
        "reviewId": 900000003,
        "userId": "USER_SAMPLE_03",
        "itemId": 1000003,
        "title": "Warm sourdough aroma, compact tables",
        "text": "Saffron Fog nails blistered flatbread and smoked oil sea bass.",
        "date": "2025-11-22",
        "rating": 4.7,
        "language": "en",
        "images": "[]",
        "image_captions": [],
    },
]


def _default_fixtures_dir() -> Path | None:
    candidate = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
    if candidate.is_dir():
        return candidate
    cwd_candidate = Path.cwd() / "tests" / "fixtures"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return None


def build_default_demo_workspace() -> tuple[RestaurantDataStore, MultimodalVectorIndex]:
    """Construct an offline demo store and 128-dim vector index from fixtures or defaults."""
    fixtures_dir = _default_fixtures_dir()
    if fixtures_dir is not None and (fixtures_dir / "sample_culinary_map.txt").is_file():
        map_text = (fixtures_dir / "sample_culinary_map.txt").read_text(encoding="utf-8")
        raw_recipes = json.loads(
            (fixtures_dir / "sample_recipes.json").read_text(encoding="utf-8")
        )
        raw_reviews = json.loads(
            (fixtures_dir / "sample_user_reviews.json").read_text(encoding="utf-8")
        )
    else:
        map_text = _EMBEDDED_CULINARY_MAP
        raw_recipes = [dict(item) for item in _EMBEDDED_RECIPES]
        raw_reviews = [dict(item) for item in _EMBEDDED_REVIEWS]

    paragraphs = [
        block.strip()
        for block in map_text.split("\n\n")
        if block.strip() and not block.strip().startswith("#")
    ]
    structured_restaurants = structure_restaurant_dataset(paragraphs, llm_fn=mock_text_llm)

    parsed_restaurants: list[Restaurant] = []
    for idx, item in enumerate(structured_restaurants):
        parsed = Restaurant.model_validate(item)
        if parsed.item_id is None:
            parsed.item_id = 1000001 + idx
        parsed_restaurants.append(parsed)

    enriched_recipes: list[dict] = []
    for rec in raw_recipes:
        copy = dict(rec)
        if not copy.get("image_description"):
            copy["image_description"] = f"Plated serving of {copy['name']}."
        enriched_recipes.append(copy)

    enriched_reviews: list[dict] = []
    for idx, rev in enumerate(raw_reviews):
        copy = dict(rev)
        if "image_captions" not in copy:
            if idx == 0:
                copy["image_captions"] = ["Sunlit greenhouse table with lavender roasted chicken."]
            elif idx == 1:
                copy["image_captions"] = [
                    "Open-air basket of crispy snapper tacos and lime ceviche."
                ]
            else:
                copy["image_captions"] = []
        enriched_reviews.append(copy)

    store = RestaurantDataStore(
        restaurants_path="data/processed/structured_restaurant_data.json",
        restaurants=parsed_restaurants,
        recipes=[RecipeRecord.model_validate(item) for item in enriched_recipes],
        reviews=[UserReviewRecord.model_validate(item) for item in enriched_reviews],
    )
    index = MultimodalVectorIndex.from_store(store, embed_fn=DeterministicHashEmbedder(dim=128))
    return store, index


def _category_average(cases: list[EvalCaseResult], category: EvalCategory) -> float:
    subset = [case.score for case in cases if case.category == category]
    if not subset:
        return 0.0
    return round(sum(subset) / len(subset), 4)


def run_offline_evaluation_suite(
    store: RestaurantDataStore | None = None,
    index: MultimodalVectorIndex | None = None,
) -> EvalSuiteReport:
    """Execute deterministic offline evaluations across RAG, citations, diet, and MCP."""
    if store is None or index is None:
        default_store, default_index = build_default_demo_workspace()
        active_store = store or default_store
        active_index = index or default_index
    else:
        active_store = store
        active_index = index

    known_doc_ids = {doc.doc_id for doc in active_index.documents}
    cases: list[EvalCaseResult] = []

    # 1. Retrieval Recall@3 cases
    hits_baja = active_index.search_multimodal(
        "crispy snapper tacos",
        filters=MetadataFilter(location="Santa Monica", max_price_range=2),
        top_k=3,
    )
    ok_baja = "restaurant:1000002" in [h.doc_id for h in hits_baja]
    cases.append(
        EvalCaseResult(
            case_id="ret_01_baja_tacos",
            category="retrieval_recall",
            description="Locate Santa Monica Baja seafood restaurant within top-3 filtered hits",
            passed=ok_baja,
            score=1.0 if ok_baja else 0.0,
            details=f"hits={[h.doc_id for h in hits_baja]}",
        )
    )

    hits_vis = active_index.search_multimodal(
        "lavender chicken dinner",
        visual_query="sunlit greenhouse table",
        top_k=3,
        rerank=True,
    )
    ok_vis = "restaurant:1000001" in [h.doc_id for h in hits_vis]
    cases.append(
        EvalCaseResult(
            case_id="ret_02_visual_greenhouse",
            category="retrieval_recall",
            description="Match greenhouse review visual caption to Silver Lake restaurant",
            passed=ok_vis,
            score=1.0 if ok_vis else 0.0,
            details=f"hits={[h.doc_id for h in hits_vis]}",
        )
    )

    hits_sf = active_index.search_multimodal(
        "charred sourdough flatbread smoked olive oil sea bass",
        filters=MetadataFilter(location="San Francisco"),
        top_k=3,
    )
    ok_sf = "restaurant:1000003" in [h.doc_id for h in hits_sf]
    cases.append(
        EvalCaseResult(
            case_id="ret_03_san_francisco_tasting",
            category="retrieval_recall",
            description="Locate San Francisco tasting spot within top-3 filtered hits",
            passed=ok_sf,
            score=1.0 if ok_sf else 0.0,
            details=f"hits={[h.doc_id for h in hits_sf]}",
        )
    )

    hits_rec = active_index.search_multimodal(
        "Classic Margherita Pizza mozzarella basil",
        filters=MetadataFilter(source_type="recipe"),
        top_k=3,
    )
    ok_rec = "recipe:1" in [h.doc_id for h in hits_rec] and all(
        h.metadata.source_type == "recipe" for h in hits_rec
    )
    cases.append(
        EvalCaseResult(
            case_id="ret_04_recipe_filter_precision",
            category="retrieval_recall",
            description="Pre-filter source_type='recipe' recalls recipe:1 with zero restaurants",
            passed=ok_rec,
            score=1.0 if ok_rec else 0.0,
            details=f"hits={[h.doc_id for h in hits_rec]}",
        )
    )

    # 2. Citation Fidelity cases
    orchestrator = MultiAgentOrchestrator(active_index)
    grounded_res = orchestrator.recommend(
        "Recommend a casual Baja seafood restaurant in Santa Monica under $$",
        top_k=2,
    )
    cited_tags = re.findall(r"\[((?:restaurant|recipe):[^\]]+)\]", grounded_res.response_text)
    ok_cit_1 = (
        bool(grounded_res.citations)
        and set(grounded_res.citations).issubset(known_doc_ids)
        and set(cited_tags).issubset(known_doc_ids)
        and all(cid in cited_tags for cid in grounded_res.citations)
    )
    cases.append(
        EvalCaseResult(
            case_id="cit_01_grounded_recommendation",
            category="citation_fidelity",
            description="Grounded Santa Monica recommendation preserves verified [doc_id] tags",
            passed=ok_cit_1,
            score=1.0 if ok_cit_1 else 0.0,
            details=f"citations={grounded_res.citations}, stop={grounded_res.stop_reason}",
        )
    )

    relaxed_res = orchestrator.recommend(
        "Find a seafood restaurant in Sacramento under $",
        top_k=2,
    )
    ok_cit_2 = (
        relaxed_res.iterations_used == 2
        and relaxed_res.stop_reason == "critic_approved"
        and "filter relaxation" in relaxed_res.critique.rationale.lower()
        and set(relaxed_res.citations).issubset(known_doc_ids)
        and all(f"[{cid}]" in relaxed_res.response_text for cid in relaxed_res.citations)
    )
    cases.append(
        EvalCaseResult(
            case_id="cit_02_bounded_relaxation_citations",
            category="citation_fidelity",
            description="Strict filter relaxation discloses broadening and preserves citations",
            passed=ok_cit_2,
            score=1.0 if ok_cit_2 else 0.0,
            details=f"iterations={relaxed_res.iterations_used}, citations={relaxed_res.citations}",
        )
    )

    empty_orch = MultiAgentOrchestrator(
        MultimodalVectorIndex([], embed_fn=DeterministicHashEmbedder(dim=128))
    )
    empty_res = empty_orch.recommend("Find dinner options", top_k=2)
    empty_tags = re.findall(r"\[((?:restaurant|recipe):[^\]]+)\]", empty_res.response_text)
    ok_cit_3 = (
        empty_res.citations == []
        and empty_tags == []
        and empty_res.stop_reason == "no_matches_unfiltered"
    )
    cases.append(
        EvalCaseResult(
            case_id="cit_03_empty_index_abstain",
            category="citation_fidelity",
            description="Empty index abstains cleanly with zero fabricated citations",
            passed=ok_cit_3,
            score=1.0 if ok_cit_3 else 0.0,
            details=f"stop_reason={empty_res.stop_reason}",
        )
    )

    advisor = ConciergeAdvisorAgent(
        llm_fn=lambda _s, _p: "Try a generic unverified cafe without bracket ids.",
        use_llm=True,
    )
    fallback_txt = advisor.synthesize(
        "coastal tacos",
        DinerPreferenceProfile(),
        hits_baja[:1],
        CritiqueAssessment(approved_doc_ids=[hits_baja[0].doc_id]),
    )
    ok_cit_4 = f"[{hits_baja[0].doc_id}]" in fallback_txt
    cases.append(
        EvalCaseResult(
            case_id="cit_04_uncited_llm_fallback",
            category="citation_fidelity",
            description="Uncited LLM generation is rejected in favor of [doc_id]-cited fallback",
            passed=ok_cit_4,
            score=1.0 if ok_cit_4 else 0.0,
            details=f"required=[{hits_baja[0].doc_id}]",
        )
    )

    # 3. Dietary Compliance cases
    veg_res = orchestrator.recommend(
        "Find a vegetarian restaurant with crispy snapper tacos",
        top_k=2,
    )
    ok_diet_1 = (
        "vegetarian" in veg_res.active_profile.dietary_notes
        and any("vegetarian" in warn.lower() for warn in veg_res.critique.dietary_warnings)
    )
    cases.append(
        EvalCaseResult(
            case_id="diet_01_vegetarian_seafood_caveat",
            category="dietary_compliance",
            description="Vegetarian constraint flags seafood hits with explicit [doc_id] caveats",
            passed=ok_diet_1,
            score=1.0 if ok_diet_1 else 0.0,
            details=f"warnings={len(veg_res.critique.dietary_warnings)}",
        )
    )

    df_res = orchestrator.recommend(
        "Recommend a dairy-free Italian Margherita pizza recipe",
        top_k=2,
    )
    ok_diet_2 = (
        "dairy-free" in df_res.active_profile.dietary_notes
        and any("dairy-free" in warn.lower() for warn in df_res.critique.dietary_warnings)
    )
    cases.append(
        EvalCaseResult(
            case_id="diet_02_dairy_free_pizza_caveat",
            category="dietary_compliance",
            description="Dairy-free constraint detects mozzarella cheese inside recipe:1",
            passed=ok_diet_2,
            score=1.0 if ok_diet_2 else 0.0,
            details=f"warnings={len(df_res.critique.dietary_warnings)}",
        )
    )

    vegan_res = orchestrator.recommend(
        "Check whether the vegan sourdough flatbread recipe with ricotta fits dairy restrictions",
        top_k=2,
    )
    ok_diet_3 = (
        "vegan" in vegan_res.active_profile.dietary_notes
        and any("dairy-free" in warn.lower() for warn in vegan_res.critique.dietary_warnings)
    )
    cases.append(
        EvalCaseResult(
            case_id="diet_03_vegan_ricotta_caveat",
            category="dietary_compliance",
            description="Vegan constraint detects ricotta dairy caveat in flatbread results",
            passed=ok_diet_3,
            score=1.0 if ok_diet_3 else 0.0,
            details=f"warnings={len(vegan_res.critique.dietary_warnings)}",
        )
    )

    # 4. MCP Boundary Enforcement cases
    cold_server = ConnoisseurMCPServer(store=active_store, index=active_index)
    cold_reply = cold_server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    ok_mcp_1 = cold_reply is not None and cold_reply["error"]["code"] == NOT_INITIALIZED
    cases.append(
        EvalCaseResult(
            case_id="mcp_01_handshake_enforced",
            category="mcp_boundary",
            description=(
                "Operational tools/list request before initialize fails with NOT_INITIALIZED"
            ),
            passed=ok_mcp_1,
            score=1.0 if ok_mcp_1 else 0.0,
            details=f"code={cold_reply['error']['code'] if cold_reply else None}",
        )
    )

    restricted_server = ConnoisseurMCPServer(
        store=active_store,
        index=active_index,
        allowed_tools={"get_catalog_statistics"},
    )
    denied_code: int | None = None
    with ConnoisseurMCPClient(InMemoryMCPTransport(restricted_server)) as client:
        try:
            client.call_tool("search_multimodal_catalog", {"query": "snapper tacos"})
        except MCPProtocolError as exc:
            denied_code = exc.code
    ok_mcp_2 = denied_code == PERMISSION_DENIED
    cases.append(
        EvalCaseResult(
            case_id="mcp_02_allowlist_permission_denied",
            category="mcp_boundary",
            description="Restricted MCP server rejects unlisted tool with PERMISSION_DENIED",
            passed=ok_mcp_2,
            score=1.0 if ok_mcp_2 else 0.0,
            details=f"code={denied_code}",
        )
    )

    schema_server = ConnoisseurMCPServer(store=active_store, index=active_index)
    schema_server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    bad_args_reply = schema_server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "search_multimodal_catalog", "arguments": {"extra_field": 1}},
        }
    )
    ok_mcp_3 = bad_args_reply is not None and bad_args_reply["error"]["code"] == INVALID_PARAMS
    cases.append(
        EvalCaseResult(
            case_id="mcp_03_extra_forbid_schema_guard",
            category="mcp_boundary",
            description="Pydantic extra='forbid' rejects unknown tool inputs with INVALID_PARAMS",
            passed=ok_mcp_3,
            score=1.0 if ok_mcp_3 else 0.0,
            details=f"code={bad_args_reply['error']['code'] if bad_args_reply else None}",
        )
    )

    host_server = ConnoisseurMCPServer(store=active_store, index=active_index)

    def capped_planner(system_prompt: str, _user_prompt: str) -> str:
        if "Plan bounded MCP tool invocations" in system_prompt:
            return json.dumps(
                {
                    "steps": [
                        {"tool": "get_catalog_statistics", "arguments": {}},
                        {"tool": "get_catalog_statistics", "arguments": {}},
                        {"tool": "list_recipes_by_cuisine", "arguments": {"limit": 2}},
                        {"tool": "get_restaurant_details", "arguments": {"item_id": 1000001}},
                    ]
                }
            )
        return "Grounded summary with [recipe:1] citation."

    with ConnoisseurMCPClient(InMemoryMCPTransport(host_server)) as host_client:
        host = ConnoisseurMCPHost(
            client=host_client,
            llm_fn=capped_planner,
            use_llm=True,
            max_tool_calls=2,
        )
        host_reply = host.ask("Inspect catalog and recipes")
    ok_mcp_4 = (
        len(host_reply.tool_calls) == 2
        and host_reply.stop_reason == "max_tool_calls_capped"
        and [tc.tool_name for tc in host_reply.tool_calls]
        == ["get_catalog_statistics", "list_recipes_by_cuisine"]
    )
    cases.append(
        EvalCaseResult(
            case_id="mcp_04_host_loop_cap_and_dedup",
            category="mcp_boundary",
            description=(
                "MCP Host deduplicates repeat tool steps and caps execution at max_tool_calls"
            ),
            passed=ok_mcp_4,
            score=1.0 if ok_mcp_4 else 0.0,
            details=f"stop={host_reply.stop_reason}, calls={len(host_reply.tool_calls)}",
        )
    )

    total_cases = len(cases)
    passed_cases = sum(1 for case in cases if case.passed)
    overall = round(sum(case.score for case in cases) / total_cases, 4) if total_cases else 0.0

    return EvalSuiteReport(
        version="1.0.0",
        total_cases=total_cases,
        passed_cases=passed_cases,
        retrieval_recall_at_3=_category_average(cases, "retrieval_recall"),
        citation_fidelity_rate=_category_average(cases, "citation_fidelity"),
        dietary_compliance_rate=_category_average(cases, "dietary_compliance"),
        mcp_boundary_pass_rate=_category_average(cases, "mcp_boundary"),
        overall_score=overall,
        cases=cases,
    )
