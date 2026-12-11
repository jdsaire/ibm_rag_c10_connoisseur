"""Offline evaluation harness, circuit breaker, and loop stop-criteria tests."""

from __future__ import annotations

import json

from connoisseur.cli import main
from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.evals import build_default_demo_workspace, run_offline_evaluation_suite
from connoisseur.mcp import (
    ConnoisseurMCPClient,
    ConnoisseurMCPHost,
    ConnoisseurMCPServer,
    InMemoryMCPTransport,
)
from connoisseur.orchestration import CritiqueAssessment, MultiAgentOrchestrator
from connoisseur.rag import MultimodalVectorIndex
from connoisseur.resilience import CircuitBreaker


def test_offline_evaluation_suite_passes_all_four_pillars() -> None:
    store, index = build_default_demo_workspace()
    report = run_offline_evaluation_suite(store=store, index=index)

    assert report.version == "1.0.0"
    assert report.total_cases == 15
    assert report.passed_cases == report.total_cases
    assert report.retrieval_recall_at_3 == 1.0
    assert report.citation_fidelity_rate == 1.0
    assert report.dietary_compliance_rate == 1.0
    assert report.mcp_boundary_pass_rate == 1.0
    assert report.overall_score == 1.0
    assert all(case.passed for case in report.cases)


def test_circuit_breaker_lifecycle_and_recovery() -> None:
    now = [100.0]
    breaker = CircuitBreaker(
        failure_threshold=3,
        recovery_timeout_seconds=15.0,
        clock_fn=lambda: now[0],
    )

    assert breaker.state == "closed"
    assert breaker.allow_request() is True

    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == "closed"
    breaker.record_failure()

    assert breaker.state == "open"
    assert breaker.total_trips == 1
    assert breaker.allow_request() is False

    now[0] += 10.0
    assert breaker.state == "open"
    assert breaker.allow_request() is False

    now[0] += 5.0
    assert breaker.state == "half_open"
    assert breaker.allow_request() is True
    assert breaker.allow_request() is False

    breaker.record_failure()
    assert breaker.state == "open"
    assert breaker.total_trips == 2

    now[0] += 20.0
    assert breaker.state == "half_open"
    assert breaker.allow_request() is True
    breaker.record_success()

    snap = breaker.snapshot()
    assert snap.state == "closed"
    assert snap.consecutive_failures == 0
    assert snap.total_trips == 2


def test_orchestrator_loop_stop_reasons_and_circuit_breaker_fallback() -> None:
    _, index = build_default_demo_workspace()

    ok_orch = MultiAgentOrchestrator(index)
    ok_res = ok_orch.recommend("Baja seafood in Santa Monica under $$", top_k=2)
    assert ok_res.stop_reason == "critic_approved"
    assert ok_res.circuit_breaker_state == "closed"

    floor_orch = MultiAgentOrchestrator(index, min_score_threshold=0.999)
    floor_res = floor_orch.recommend("Find Baja tacos", top_k=2)
    assert floor_res.hits == []
    assert floor_res.stop_reason == "score_floor_unmet"

    empty_index = MultimodalVectorIndex([], embed_fn=DeterministicHashEmbedder(dim=128))
    empty_orch = MultiAgentOrchestrator(empty_index, max_retrieval_rounds=2)
    unfiltered_empty = empty_orch.recommend("Find tacos", top_k=2)
    assert unfiltered_empty.stop_reason == "no_matches_unfiltered"

    capped_empty = empty_orch.recommend("Find seafood in Sacramento under $", top_k=2)
    assert capped_empty.iterations_used == 2
    assert capped_empty.stop_reason == "max_rounds_reached"

    cycle_orch = MultiAgentOrchestrator(index, max_retrieval_rounds=4)
    cycle_orch.retriever.retrieve = lambda *_args, **_kwargs: []  # type: ignore[method-assign]
    cycle_orch.critic.evaluate = lambda *_args, **_kwargs: CritiqueAssessment(  # type: ignore[method-assign]
        approved_doc_ids=[],
        relaxed_filter_needed=True,
        rationale="Force repeat filter check.",
    )
    cycle_res = cycle_orch.recommend("Find seafood in Sacramento under $", top_k=2)
    assert cycle_res.stop_reason == "duplicate_filter_cycle"
    assert cycle_res.iterations_used == 2

    call_count = 0

    def failing_llm(_sys: str, _prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        raise RuntimeError("Upstream timeout")

    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60.0)
    resilient_orch = MultiAgentOrchestrator(
        index,
        llm_fn=failing_llm,
        use_llm=True,
        circuit_breaker=breaker,
    )
    first_res = resilient_orch.recommend("Recommend Baja seafood in Santa Monica", top_k=2)
    assert first_res.circuit_breaker_state == "open"
    assert first_res.citations
    assert call_count == 2

    second_res = resilient_orch.recommend("Recommend Baja seafood in Santa Monica", top_k=2)
    assert second_res.circuit_breaker_state == "open"
    assert call_count == 2


def test_mcp_host_loop_stop_criteria_and_circuit_breaker() -> None:
    store, index = build_default_demo_workspace()

    blocked_server = ConnoisseurMCPServer(
        store=store,
        index=index,
        allowed_tools={"get_restaurant_details"},
    )
    with ConnoisseurMCPClient(InMemoryMCPTransport(blocked_server)) as client:
        host = ConnoisseurMCPHost(client=client, use_llm=False)
        failed_reply = host.ask("How many restaurants are in stats?")
        assert failed_reply.stop_reason == "all_tools_failed"

    open_server = ConnoisseurMCPServer(store=store, index=index)

    def duplicate_planner(system_prompt: str, _query: str) -> str:
        if "Plan bounded MCP tool invocations" in system_prompt:
            return json.dumps(
                {
                    "steps": [
                        {"tool": "get_catalog_statistics", "arguments": {}},
                        {"tool": "get_catalog_statistics", "arguments": {}},
                    ]
                }
            )
        return "Summary answer."

    with ConnoisseurMCPClient(InMemoryMCPTransport(open_server)) as client:
        dup_host = ConnoisseurMCPHost(
            client=client,
            llm_fn=duplicate_planner,
            use_llm=True,
            max_tool_calls=3,
        )
        dup_reply = dup_host.ask("Check catalog inventory")
        assert dup_reply.stop_reason == "duplicate_call_skipped"
        assert len(dup_reply.tool_calls) == 1

    llm_calls = 0

    def always_failing_planner(_sys: str, _q: str) -> str:
        nonlocal llm_calls
        llm_calls += 1
        raise RuntimeError("Planner outage")

    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout_seconds=60.0)
    with ConnoisseurMCPClient(InMemoryMCPTransport(open_server)) as client:
        resilient_host = ConnoisseurMCPHost(
            client=client,
            llm_fn=always_failing_planner,
            use_llm=True,
            circuit_breaker=breaker,
        )
        first = resilient_host.ask("How many items are in stats?")
        assert first.circuit_breaker_state == "open"
        assert llm_calls == 2

        second = resilient_host.ask("How many items are in stats?")
        assert second.circuit_breaker_state == "open"
        assert llm_calls == 2


def test_cli_eval_subcommand_runs_offline_and_exits_zero(capsys: object) -> None:
    rc = main(["eval", "--restaurants", "nonexistent_fallback_path.json", "--mock"])
    assert rc == 0
    captured = capsys.readouterr().out  # type: ignore[attr-defined]
    payload = json.loads(captured)
    assert payload["passed_cases"] == payload["total_cases"]
    assert payload["overall_score"] == 1.0
