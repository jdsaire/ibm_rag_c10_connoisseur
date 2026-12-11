"""Module 3 Lessons 1-2: Specialized recommendation roles and multi-agent orchestrator."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from connoisseur.llm import TextLLMProtocol
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex, RetrievalHit
from connoisseur.resilience import CircuitBreaker, CircuitState

if TYPE_CHECKING:
    from connoisseur.chatbot import ChatMessage

_KNOWN_CUISINE_TOKENS = (
    "seafood",
    "baja",
    "italian",
    "mexican",
    "californian",
    "farm-to-table",
    "mediterranean",
)

_MEAT_SEAFOOD_KEYWORDS = (
    "chicken",
    "snapper",
    "fish",
    "octopus",
    "ceviche",
    "seafood",
    "sea bass",
    "beef",
    "pork",
    "lamb",
    "bacon",
)

_DAIRY_KEYWORDS = (
    "cheese",
    "mozzarella",
    "parmesan",
    "ricotta",
    "cream",
    "butter",
    "dairy",
)


class AgentRoleSpec(BaseModel):
    """Explicit role contract defining goal, prompt guidance, and output boundaries."""

    role_id: Literal["profiler", "retriever", "critic", "concierge"]
    title: str
    goal: str
    system_prompt: str
    output_contract: str


def list_agent_roles() -> list[AgentRoleSpec]:
    """Return the four specialized role specifications for Connoisseur Companion."""
    return [
        AgentRoleSpec(
            role_id="profiler",
            title="Preference Profiler",
            goal=(
                "Extract structured diner intent, location, cuisine style, budget tier, "
                "rating threshold, visual cues, and dietary notes from conversation turns."
            ),
            system_prompt=(
                "Extract structured dining or recipe preferences into DinerPreferenceProfile "
                "without inventing unstated constraints."
            ),
            output_contract="DinerPreferenceProfile",
        ),
        AgentRoleSpec(
            role_id="retriever",
            title="Multimodal RAG Retriever",
            goal=(
                "Query the pre-indexed text and visual caption vectors under metadata "
                "constraints using weighted or reciprocal rank similarity fusion."
            ),
            system_prompt=(
                "Retrieve grounded candidates from MultimodalVectorIndex matching the active "
                "MetadataFilter."
            ),
            output_contract="list[RetrievalHit]",
        ),
        AgentRoleSpec(
            role_id="critic",
            title="Culinary Grounding Critic",
            goal=(
                "Verify retrieval sufficiency, request bounded filter relaxation on empty "
                "matches, and flag dietary constraint conflicts."
            ),
            system_prompt=(
                "Audit candidate hits against dietary notes and metadata bounds; flag empty "
                "result sets for constraint relaxation."
            ),
            output_contract="CritiqueAssessment",
        ),
        AgentRoleSpec(
            role_id="concierge",
            title="Concierge Recommendation Advisor",
            goal=(
                "Synthesize clear, cited dining and recipe recommendations strictly grounded "
                "in verified RetrievalHit records."
            ),
            system_prompt=(
                "Present ranked recommendations citing [doc_id] identifiers and disclosing any "
                "filter adjustments or dietary caveats."
            ),
            output_contract="Grounded natural-language recommendation with [doc_id] citations",
        ),
    ]


class DinerPreferenceProfile(BaseModel):
    """Structured multi-turn preference memory merged across user chat turns."""

    intent: Literal["restaurant", "recipe", "mixed"] = "mixed"
    query_focus: str = ""
    visual_preference: str | None = None
    location: str | None = None
    cuisine_or_style: str | None = None
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    max_price_range: int | None = Field(default=None, ge=1, le=5)
    dietary_notes: list[str] = Field(default_factory=list)
    preferred_fusion: Literal["weighted", "rrf"] = "weighted"

    def merge_turn_update(self, turn_profile: DinerPreferenceProfile) -> DinerPreferenceProfile:
        """Merge newly inferred turn slots onto prior session preferences."""
        merged_intent = turn_profile.intent if turn_profile.intent != "mixed" else self.intent
        merged_location = turn_profile.location or self.location
        merged_cuisine = turn_profile.cuisine_or_style or self.cuisine_or_style
        merged_rating = (
            turn_profile.min_rating if turn_profile.min_rating is not None else self.min_rating
        )
        merged_price = (
            turn_profile.max_price_range
            if turn_profile.max_price_range is not None
            else self.max_price_range
        )
        merged_visual = turn_profile.visual_preference or self.visual_preference
        merged_fusion = (
            "rrf"
            if (turn_profile.preferred_fusion == "rrf" or self.preferred_fusion == "rrf")
            else "weighted"
        )

        combined_dietary: list[str] = []
        for note in [*self.dietary_notes, *turn_profile.dietary_notes]:
            if note not in combined_dietary:
                combined_dietary.append(note)

        focus_parts: list[str] = []
        base_focus = turn_profile.query_focus.strip() or self.query_focus.strip()
        if base_focus:
            focus_parts.append(base_focus)
        for extra in (merged_cuisine, merged_location):
            if extra and extra.lower() not in base_focus.lower():
                focus_parts.append(extra)

        return DinerPreferenceProfile(
            intent=merged_intent,
            query_focus=" ".join(focus_parts).strip(),
            visual_preference=merged_visual,
            location=merged_location,
            cuisine_or_style=merged_cuisine,
            min_rating=merged_rating,
            max_price_range=merged_price,
            dietary_notes=combined_dietary,
            preferred_fusion=merged_fusion,
        )

    def to_metadata_filter(self) -> MetadataFilter:
        """Translate active profile constraints into a Module 2 MetadataFilter."""
        source_type: Literal["restaurant", "recipe"] | None = None
        if self.intent in {"restaurant", "recipe"}:
            source_type = self.intent
        return MetadataFilter(
            source_type=source_type,
            location=self.location,
            cuisine_or_style=self.cuisine_or_style,
            min_rating=self.min_rating,
            max_price_range=self.max_price_range,
        )


class AgentStepTrace(BaseModel):
    """Structured execution trace entry for one role handoff step."""

    step_index: int
    role_id: str
    action: str
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class CritiqueAssessment(BaseModel):
    """Validation output from CulinaryCriticAgent governing approval and fallback."""

    approved_doc_ids: list[str] = Field(default_factory=list)
    relaxed_filter_needed: bool = False
    rationale: str = ""
    dietary_warnings: list[str] = Field(default_factory=list)


OrchestrationStopReason = Literal[
    "critic_approved",
    "max_rounds_reached",
    "no_matches_unfiltered",
    "score_floor_unmet",
    "duplicate_filter_cycle",
]


class OrchestrationResult(BaseModel):
    """End-to-end result returned by MultiAgentOrchestrator."""

    user_message: str
    active_profile: DinerPreferenceProfile
    hits: list[RetrievalHit] = Field(default_factory=list)
    critique: CritiqueAssessment
    response_text: str
    citations: list[str] = Field(default_factory=list)
    trace: list[AgentStepTrace] = Field(default_factory=list)
    iterations_used: int = 1
    stop_reason: OrchestrationStopReason = "critic_approved"
    circuit_breaker_state: CircuitState = "closed"


class PreferenceProfilerAgent:
    """Specialized role that parses user messages into DinerPreferenceProfile slots."""

    def __init__(
        self,
        known_locations: Sequence[str] = (),
        known_styles: Sequence[str] = (),
        llm_fn: TextLLMProtocol | None = None,
        use_llm: bool = False,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.known_locations = [loc for loc in known_locations if loc]
        self.known_styles = [style for style in known_styles if style]
        self._llm_fn = llm_fn
        self._use_llm = use_llm
        self._circuit_breaker = circuit_breaker

    def profile(self, user_message: str) -> DinerPreferenceProfile:
        """Extract turn preferences deterministically or via optional structured LLM."""
        if self._use_llm and self._llm_fn is not None:
            allowed = (
                True
                if self._circuit_breaker is None
                else self._circuit_breaker.allow_request()
            )
            if allowed:
                try:
                    sys_msg = (
                        "Extract JSON matching DinerPreferenceProfile keys: intent, query_focus, "
                        "visual_preference, location, cuisine_or_style, min_rating, "
                        "max_price_range, dietary_notes, preferred_fusion."
                    )
                    raw = self._llm_fn(sys_msg, user_message).strip()
                    parsed = DinerPreferenceProfile.model_validate_json(raw)
                    if self._circuit_breaker is not None:
                        self._circuit_breaker.record_success()
                    return parsed
                except Exception:  # noqa: BLE001
                    if self._circuit_breaker is not None:
                        self._circuit_breaker.record_failure()

        return self._parse_deterministic(user_message)

    def _parse_deterministic(self, user_message: str) -> DinerPreferenceProfile:
        text = user_message.strip()
        lower = text.lower()

        recipe_cues = any(
            tok in lower for tok in ("recipe", "cook", "homemade", "ingredients", "prepare")
        )
        rest_cues = any(
            tok in lower
            for tok in (
                "restaurant",
                "bistro",
                "taqueria",
                "cafe",
                "dine",
                "dining",
                "dinner",
                "lunch",
                "spot",
            )
        )
        intent: Literal["restaurant", "recipe", "mixed"] = "mixed"
        if recipe_cues and not rest_cues:
            intent = "recipe"
        elif rest_cues and not recipe_cues:
            intent = "restaurant"

        location: str | None = None
        for known in sorted(self.known_locations, key=len, reverse=True):
            if known.lower() in lower:
                location = known
                break
        if location is None:
            loc_match = re.search(
                r"\b(?:in|near|around)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
                text,
            )
            if loc_match:
                location = loc_match.group(1).strip()

        cuisine_or_style: str | None = None
        for token in _KNOWN_CUISINE_TOKENS:
            if token in lower:
                cuisine_or_style = token
                break
        if cuisine_or_style is None:
            for known_style in sorted(self.known_styles, key=len, reverse=True):
                if known_style.lower() in lower:
                    cuisine_or_style = known_style
                    break

        max_price_range: int | None = None
        dollar_match = re.search(r"(\${1,5})", text)
        if dollar_match:
            max_price_range = len(dollar_match.group(1))
        elif any(word in lower for word in ("inexpensive", "cheap")):
            max_price_range = 1
        elif any(word in lower for word in ("budget", "affordable", "casual")):
            max_price_range = 2
        elif "mid-range" in lower or "moderate" in lower:
            max_price_range = 3

        min_rating: float | None = None
        rating_match = re.search(
            r"(?:rating\s*(?:of|>=|>)?\s*|above\s+|at\s+least\s+)(\d(?:\.\d)?)|(\d\.\d)\s*\+",
            lower,
        )
        if rating_match:
            raw_val = rating_match.group(1) or rating_match.group(2)
            parsed_val = float(raw_val)
            if 0.0 <= parsed_val <= 5.0:
                min_rating = parsed_val
        elif "highly rated" in lower or "top rated" in lower:
            min_rating = 4.3

        dietary_notes: list[str] = []
        for tag in ("vegetarian", "vegan", "gluten-free", "dairy-free", "pescatarian"):
            if tag in lower:
                dietary_notes.append(tag)

        visual_cues = [
            cue
            for cue in (
                "plating",
                "photo",
                "visual",
                "sunlit",
                "greenhouse",
                "patio",
                "open-air",
                "crispy",
                "golden",
                "blistered",
                "candlelit",
            )
            if cue in lower
        ]
        visual_preference = ", ".join(visual_cues) if visual_cues else None

        preferred_fusion: Literal["weighted", "rrf"] = (
            "rrf" if ("rrf" in lower or "reciprocal" in lower) else "weighted"
        )

        return DinerPreferenceProfile(
            intent=intent,
            query_focus=text,
            visual_preference=visual_preference,
            location=location,
            cuisine_or_style=cuisine_or_style,
            min_rating=min_rating,
            max_price_range=max_price_range,
            dietary_notes=dietary_notes,
            preferred_fusion=preferred_fusion,
        )


class MultimodalRetrieverAgent:
    """Specialized role executing Module 2 multimodal retrieval with metadata filters."""

    def __init__(self, index: MultimodalVectorIndex) -> None:
        self.index = index

    def retrieve(
        self,
        profile: DinerPreferenceProfile,
        filters: MetadataFilter,
        top_k: int = 3,
    ) -> list[RetrievalHit]:
        """Run pre-filtered multimodal similarity fusion search against the index."""
        query = profile.query_focus.strip() or profile.cuisine_or_style or "dining recommendation"
        return self.index.search_multimodal(
            query=query,
            visual_query=profile.visual_preference,
            top_k=top_k,
            filters=filters,
            fusion_method=profile.preferred_fusion,
            rerank=True,
        )


class CulinaryCriticAgent:
    """Specialized role auditing retrieval sufficiency and dietary compatibility."""

    def evaluate(
        self,
        profile: DinerPreferenceProfile,
        hits: Sequence[RetrievalHit],
        active_filter: MetadataFilter,
    ) -> CritiqueAssessment:
        """Assess whether retrieved hits satisfy user constraints or need relaxation."""
        if not hits:
            has_tight_filters = any(
                [
                    active_filter.location is not None,
                    active_filter.cuisine_or_style is not None,
                    active_filter.max_price_range is not None,
                    active_filter.min_rating is not None,
                ]
            )
            if has_tight_filters:
                return CritiqueAssessment(
                    approved_doc_ids=[],
                    relaxed_filter_needed=True,
                    rationale=(
                        "Strict metadata constraints returned zero matches; "
                        "bounded filter relaxation requested."
                    ),
                )
            return CritiqueAssessment(
                approved_doc_ids=[],
                relaxed_filter_needed=False,
                rationale="No indexed restaurant or recipe matched the query.",
            )

        warnings: list[str] = []
        dietary_set = set(profile.dietary_notes)
        for hit in hits:
            combined_lower = (
                f"{hit.name} {hit.metadata.cuisine_or_style} "
                f"{hit.text_snippet} {hit.visual_snippet}"
            ).lower()
            if {"vegetarian", "vegan"} & dietary_set:
                matched_meat = [kw for kw in _MEAT_SEAFOOD_KEYWORDS if kw in combined_lower]
                if matched_meat:
                    warnings.append(
                        f"[{hit.doc_id}] mentions {', '.join(matched_meat)} "
                        "(verify vegetarian/vegan alternatives)."
                    )
            if {"dairy-free", "vegan"} & dietary_set:
                matched_dairy = [kw for kw in _DAIRY_KEYWORDS if kw in combined_lower]
                if matched_dairy:
                    warnings.append(
                        f"[{hit.doc_id}] mentions {', '.join(matched_dairy)} "
                        "(check dairy-free preparation)."
                    )

        return CritiqueAssessment(
            approved_doc_ids=[hit.doc_id for hit in hits],
            relaxed_filter_needed=False,
            rationale=f"Approved {len(hits)} grounded candidate(s) for recommendation synthesis.",
            dietary_warnings=warnings,
        )


class ConciergeAdvisorAgent:
    """Specialized role producing cited recommendations grounded in RetrievalHit records."""

    def __init__(
        self,
        llm_fn: TextLLMProtocol | None = None,
        use_llm: bool = False,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._llm_fn = llm_fn
        self._use_llm = use_llm
        self._circuit_breaker = circuit_breaker

    def synthesize(
        self,
        user_message: str,
        profile: DinerPreferenceProfile,
        hits: Sequence[RetrievalHit],
        critique: CritiqueAssessment,
        relaxed_note: str | None = None,
        history: Sequence[ChatMessage] = (),
    ) -> str:
        """Compose grounded response citing [doc_id] references and any caveats."""
        if not hits:
            return (
                "No matching restaurants or recipes were found for your current request. "
                "Try widening the location, cuisine style, or price ceiling so I can search "
                "across more options."
            )

        if self._use_llm and self._llm_fn is not None:
            allowed = (
                True
                if self._circuit_breaker is None
                else self._circuit_breaker.allow_request()
            )
            if allowed:
                context_lines = [
                    f"[{h.doc_id}] {h.name} ({h.metadata.cuisine_or_style}) - {h.text_snippet}"
                    for h in hits
                ]
                history_lines = [f"{msg.role}: {msg.content}" for msg in history[-4:]]
                sys_msg = (
                    "You are a culinary concierge advisor. Recommend only candidates present in "
                    "the provided context and cite each using its exact [doc_id] tag."
                )
                prompt_txt = (
                    f"User message: {user_message}\n"
                    f"Active profile: {profile.model_dump_json()}\n"
                    f"Recent history: {' | '.join(history_lines)}\n"
                    f"Candidates:\n" + "\n".join(context_lines)
                )
                try:
                    generated = self._llm_fn(sys_msg, prompt_txt).strip()
                    if any(f"[{h.doc_id}]" in generated for h in hits):
                        if self._circuit_breaker is not None:
                            self._circuit_breaker.record_success()
                        return generated
                except Exception:  # noqa: BLE001
                    if self._circuit_breaker is not None:
                        self._circuit_breaker.record_failure()

        lines: list[str] = []
        if relaxed_note:
            lines.append(f"Note: {relaxed_note}")

        lines.append(f"Top grounded matches ({len(hits)}) for your request:")
        for hit in hits:
            meta = hit.metadata
            price = "$" * meta.price_range if meta.price_range else "N/A"
            rating = f"{meta.rating:.1f}/5" if meta.rating is not None else "N/A"
            loc = f" in {meta.location}" if meta.location else ""
            lines.append(
                f"{hit.rank}. [{hit.doc_id}] {hit.name}{loc} "
                f"({meta.cuisine_or_style}, rating: {rating}, price: {price}, "
                f"score: {hit.final_score:.3f})"
            )
            lines.append(f"   Details: {hit.text_snippet}")
            if hit.visual_snippet:
                lines.append(f"   Visual note: {hit.visual_snippet}")

        if critique.dietary_warnings:
            lines.append("Dietary notes:")
            for warning in critique.dietary_warnings:
                lines.append(f"- {warning}")

        return "\n".join(lines)


class MultiAgentOrchestrator:
    """Coordinator executing Profiler -> Retriever -> Critic (bounded retry) -> Concierge."""

    def __init__(
        self,
        index: MultimodalVectorIndex,
        *,
        llm_fn: TextLLMProtocol | None = None,
        use_llm: bool = False,
        max_retrieval_rounds: int = 2,
        min_score_threshold: float = 0.0,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        if max_retrieval_rounds < 1:
            raise ValueError("max_retrieval_rounds must be >= 1")
        if not 0.0 <= min_score_threshold <= 1.0:
            raise ValueError("min_score_threshold must be between 0.0 and 1.0")
        self.index = index
        self.max_retrieval_rounds = max_retrieval_rounds
        self.min_score_threshold = min_score_threshold
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

        known_locations = sorted(
            {doc.metadata.location for doc in index.documents if doc.metadata.location}
        )
        known_styles = sorted(
            {
                doc.metadata.cuisine_or_style
                for doc in index.documents
                if doc.metadata.cuisine_or_style
            }
        )
        self.profiler = PreferenceProfilerAgent(
            known_locations=known_locations,
            known_styles=known_styles,
            llm_fn=llm_fn,
            use_llm=use_llm,
            circuit_breaker=self.circuit_breaker,
        )
        self.retriever = MultimodalRetrieverAgent(index)
        self.critic = CulinaryCriticAgent()
        self.concierge = ConciergeAdvisorAgent(
            llm_fn=llm_fn,
            use_llm=use_llm,
            circuit_breaker=self.circuit_breaker,
        )

    def recommend(
        self,
        user_message: str,
        *,
        session_profile: DinerPreferenceProfile | None = None,
        history: Sequence[ChatMessage] = (),
        top_k: int = 3,
    ) -> OrchestrationResult:
        """Execute multi-role recommendation pipeline with bounded filter relaxation."""
        if not user_message.strip():
            raise ValueError("user_message must not be empty")

        trace: list[AgentStepTrace] = []
        turn_profile = self.profiler.profile(user_message)
        active_profile = (
            session_profile.merge_turn_update(turn_profile)
            if session_profile is not None
            else turn_profile
        )
        trace.append(
            AgentStepTrace(
                step_index=len(trace) + 1,
                role_id="profiler",
                action="extract_preferences",
                summary=(
                    f"intent={active_profile.intent}, location={active_profile.location}, "
                    f"style={active_profile.cuisine_or_style}, "
                    f"max_price={active_profile.max_price_range}, "
                    f"min_rating={active_profile.min_rating}"
                ),
                metadata=active_profile.model_dump(),
            )
        )

        active_filter = active_profile.to_metadata_filter()
        hits: list[RetrievalHit] = []
        critique = CritiqueAssessment()
        iterations_used = 0
        relaxed_note: str | None = None
        seen_filters: set[str] = set()
        duplicate_cycle = False
        dropped_by_score_floor = False

        for round_idx in range(1, self.max_retrieval_rounds + 1):
            filter_key = active_filter.model_dump_json()
            if filter_key in seen_filters:
                duplicate_cycle = True
                break
            seen_filters.add(filter_key)

            iterations_used = round_idx
            raw_hits = self.retriever.retrieve(active_profile, filters=active_filter, top_k=top_k)
            hits = [h for h in raw_hits if h.final_score >= self.min_score_threshold]
            if raw_hits and not hits:
                dropped_by_score_floor = True
            filter_summary = active_filter.model_dump(exclude_none=True)
            trace.append(
                AgentStepTrace(
                    step_index=len(trace) + 1,
                    role_id="retriever",
                    action=f"multimodal_search_round_{round_idx}",
                    summary=f"retrieved {len(hits)} candidate(s) with filter={filter_summary}",
                    metadata={"round": round_idx, "hit_count": len(hits)},
                )
            )

            critique = self.critic.evaluate(active_profile, hits, active_filter)
            trace.append(
                AgentStepTrace(
                    step_index=len(trace) + 1,
                    role_id="critic",
                    action=f"critique_round_{round_idx}",
                    summary=critique.rationale,
                    metadata=critique.model_dump(),
                )
            )

            if not critique.relaxed_filter_needed or round_idx >= self.max_retrieval_rounds:
                break

            next_filter = MetadataFilter(source_type=active_filter.source_type)
            if next_filter.model_dump_json() in seen_filters:
                duplicate_cycle = True
                break

            relaxed_note = (
                "No exact match under strict filters; broadened search by relaxing "
                "location, style, rating, and price constraints."
            )
            active_filter = next_filter

        if relaxed_note and hits:
            critique = critique.model_copy(
                update={"rationale": f"{critique.rationale} (after filter relaxation)"}
            )

        response_text = self.concierge.synthesize(
            user_message=user_message,
            profile=active_profile,
            hits=hits,
            critique=critique,
            relaxed_note=relaxed_note,
            history=history,
        )
        citations = [hit.doc_id for hit in hits]
        trace.append(
            AgentStepTrace(
                step_index=len(trace) + 1,
                role_id="concierge",
                action="synthesize_response",
                summary=f"produced response citing {len(citations)} candidate(s)",
                metadata={"citations": citations},
            )
        )

        if hits:
            stop_reason: OrchestrationStopReason = "critic_approved"
        elif duplicate_cycle:
            stop_reason = "duplicate_filter_cycle"
        elif dropped_by_score_floor:
            stop_reason = "score_floor_unmet"
        elif iterations_used >= self.max_retrieval_rounds and relaxed_note is not None:
            stop_reason = "max_rounds_reached"
        else:
            stop_reason = "no_matches_unfiltered"

        return OrchestrationResult(
            user_message=user_message,
            active_profile=active_profile,
            hits=hits,
            critique=critique,
            response_text=response_text,
            citations=citations,
            trace=trace,
            iterations_used=iterations_used,
            stop_reason=stop_reason,
            circuit_breaker_state=self.circuit_breaker.state,
        )
