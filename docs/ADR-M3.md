# Architecture Decision Record: Module 3 (Multi-Agent Recommendation System & Chatbot)

**Milestone:** `M3` (`v0.3.0`) | **Issue:** `#3` | **Scope:** Lessons `L1`, `L2`, `L3` | **Status:** Proposed for PR review

---

## 1. Rubric Checklist Traceability

| Course Lesson & Requirement | Module Implementation | Automated Offline Verification |
|---|---|---|
| **L1 · Specialized Role Definitions** (explicit role specs, preference extraction, retriever wrapper, culinary grounding critic, concierge synthesizer) | [`AgentRoleSpec`](../src/connoisseur/orchestration.py), [`list_agent_roles`](../src/connoisseur/orchestration.py), [`PreferenceProfilerAgent`](../src/connoisseur/orchestration.py), [`MultimodalRetrieverAgent`](../src/connoisseur/orchestration.py), [`CulinaryCriticAgent`](../src/connoisseur/orchestration.py), [`ConciergeAdvisorAgent`](../src/connoisseur/orchestration.py) | `test_list_agent_roles_exposes_four_distinct_contracts`, `test_preference_profiler_extracts_location_budget_intent_and_dietary_notes`, `test_culinary_critic_flags_dairy_warning_and_requests_relaxation_on_empty_hits`, `test_concierge_advisor_uses_llm_when_citations_preserved` |
| **L2 · Multi-Agent Recommendation Orchestration** (stateful slot merging, M2 RAG invocation, bounded filter relaxation, traceable handoffs) | [`DinerPreferenceProfile`](../src/connoisseur/orchestration.py), [`AgentStepTrace`](../src/connoisseur/orchestration.py), [`CritiqueAssessment`](../src/connoisseur/orchestration.py), [`MultiAgentOrchestrator`](../src/connoisseur/orchestration.py) | `test_preference_profile_merge_turn_update_preserves_and_overrides_slots`, `test_orchestrator_returns_grounded_citations_and_four_step_trace`, `test_orchestrator_relaxes_strict_filters_within_bounded_rounds`, `test_orchestrator_handles_empty_index_without_hallucinating` |
| **L3 · Stateful Chatbot Interface & CLI** (multi-turn memory, slash inspection commands, sliding window, `connoisseur chat`) | [`ChatMessage`](../src/connoisseur/chatbot.py), [`ConversationSession`](../src/connoisseur/chatbot.py), [`RecommendationChatbot`](../src/connoisseur/chatbot.py), [`main`](../src/connoisseur/cli.py) | `test_chatbot_multi_turn_memory_and_slash_commands`, `test_chatbot_interactive_loop_and_eof_handling`, `test_chatbot_enforces_sliding_history_window`, `test_cli_chat_subcommand_single_message_and_fallback_store_offline` |

---

## 2. Data and Control Flow Diagram

```text
[User Turn / Slash Command]
  |
  v
[RecommendationChatbot (L3)] -- (/help, /profile, /trace, /reset, /quit) --> [Session State]
  |
  | (conversational turn + prior DinerPreferenceProfile + bounded history)
  v
[MultiAgentOrchestrator (L2)]
  |
  +--> 1. [PreferenceProfilerAgent (L1)]  --> merge_turn_update() --> active DinerPreferenceProfile
  |
  +--> 2. [MultimodalRetrieverAgent (L1)] --> search_multimodal(active MetadataFilter)
  |
  +--> 3. [CulinaryCriticAgent (L1)]
  |         |-- 0 hits & strict filters & round < max_retrieval_rounds (2)
  |         |     --> relax MetadataFilter -> retry step 2 + step 3
  |         |-- hits present -> check dietary_notes conflicts -> approved_doc_ids + warnings
  |
  +--> 4. [ConciergeAdvisorAgent (L1)]    --> cited response [doc_id] + relaxation/dietary notes
  |
  v
[OrchestrationResult + AgentStepTrace] --> update ConversationSession (max_history_turns * 2)
```

---

## 3. Key Architectural Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Explicit 4-stage pipeline graph (`Profiler -> Retriever -> Critic -> Concierge`)** | Unconstrained autonomous peer chat between roles | Deterministic control flow eliminates circular handoffs, guarantees predictable latency, and produces auditable step-by-step traces. | Adding new specialist branches requires wiring an explicit transition rather than free-form message routing. |
| **Typed `DinerPreferenceProfile` slot merging across turns** | Re-summarizing raw conversation text on every turn | Keeps structured filters (`location`, `max_price_range`, `min_rating`, `dietary_notes`) explicit, inspectable via `/profile`, and immune to transcript drift. | Follow-up negation requires explicit reset (`/reset`) or slot override rather than implicit sentiment reversal. |
| **Bounded `max_retrieval_rounds=2` filter relaxation** | Silent empty failure or iterative heuristic retries | Guarantees termination within at most two retrieval passes while surfacing transparent relaxation disclosures whenever strict filters match nothing. | Broadening drops optional constraints all at once in round 2 rather than stepwise ablation across 4+ rounds. |
| **Citation-locked concierge synthesis (`[doc_id]` verification)** | Unchecked free-form LLM generation | Ensures optional live LLM synthesis falls back to deterministic grounded summaries if the model omits `[doc_id]` source citations. | Live LLM outputs must retain bracketed `[doc_id]` markers to pass verification. |

---

## 4. Failure Modes and Guardrails

1. **Zero Matches Under Over-Constrained Filters:** When round 1 returns zero candidates with active `location`, `cuisine_or_style`, `min_rating`, or `max_price_range` filters, `CulinaryCriticAgent` triggers one bounded relaxation round (`max_retrieval_rounds=2`) and explicitly prepends a relaxation note in the final answer.
2. **Empty Vector Index or Unanswerable Query:** When round 2 or an unfiltered query still yields zero hits, `ConciergeAdvisorAgent` refuses to invent venues and outputs a clear prompt asking the user to broaden constraints.
3. **Dietary Conflicts:** `CulinaryCriticAgent` scans candidate names, styles, text snippets, and visual captions against `dietary_notes` (`vegetarian`, `vegan`, `dairy-free`) and attaches explicit `[doc_id]` dietary warnings before final rendering.
4. **Unbounded Transcript Growth & Input Stream Errors:** `ConversationSession` trims stored turns to `max_history_turns * 2`, and `RecommendationChatbot.run_interactive()` handles blank prompts, `EOFError`, and `KeyboardInterrupt` cleanly.
5. **Malformed Optional Live LLM Output:** Both `PreferenceProfilerAgent` and `ConciergeAdvisorAgent` wrap optional live LLM calls with schema/citation checks and deterministic local fallbacks when offline or when parsing fails.

---

## 5. Local Verification Commands

Run these three commands from your local macOS checkout (`~/dev/ibm_rag_c10_connoisseur`, preserving local `.venv`, `.env`, and downloaded `data/raw/`):

```bash
# 1. Sync main or feature branch cleanly while keeping ignored local artifacts intact
git fetch origin && git status -sb

# 2. Verify Ruff lint and all 43 offline Module 1, Module 2, and Module 3 unit tests
.venv/bin/ruff check src tests scripts && .venv/bin/pytest -v

# 3. Run a single-turn recommendation chat turn with full role trace in offline mock mode
.venv/bin/connoisseur chat --restaurants tests/fixtures/sample_culinary_map.txt --message "Find a casual seafood spot in Santa Monica" --show-trace --mock
```

*(Note: when passing `--index` omitted or nonexistent, pass `--restaurants data/processed/sample_restaurants.json` so `chat` builds the in-memory index directly from structured JSON.)*

---

## 6. Enterprise Banking Architecture Talking Points

1. **Supervisor-Directed Pipelines vs. Open-Ended Loops:**
   "In Module 3, four distinct roles collaborate inside a bounded `Profiler -> Retriever -> Critic -> Concierge` workflow capped at two retrieval rounds. In regulated financial-services assistants, explicit state transitions and iteration caps prevent runaway token loops and let compliance teams inspect exact `AgentStepTrace` handoffs for every recommendation."
2. **Typed Preference Memory for Multi-Turn Advisory Compliance:**
   "Conversation state is stored inside a typed Pydantic `DinerPreferenceProfile` alongside a bounded sliding message history rather than relying purely on unvalidated chat context. Banking advisory bots need that same structured slot separation so eligibility limits, risk tiers, and product exclusions remain deterministic across follow-up turns."
3. **Critic-Gated Grounding Before User Output:**
   "A dedicated critic inspects retrieval sufficiency and dietary compatibility before the concierge renders an answer, and optional live LLM synthesis is rejected in favor of a deterministic cited fallback whenever `[doc_id]` citations are dropped. Separating verification from phrasing directly mitigates hallucination risk in customer-facing financial guidance."
