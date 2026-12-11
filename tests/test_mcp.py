"""Offline unit, stdio subprocess, and host tests for Module 4 MCP integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from connoisseur.cli import main
from connoisseur.embeddings import DeterministicHashEmbedder
from connoisseur.extraction import load_restaurant_paragraphs, structure_restaurant_dataset
from connoisseur.llm import mock_text_llm
from connoisseur.mcp import (
    INVALID_PARAMS,
    INVALID_REQUEST,
    MCP_PROTOCOL_VERSION,
    METHOD_NOT_FOUND,
    NOT_INITIALIZED,
    PARSE_ERROR,
    PERMISSION_DENIED,
    ConnoisseurMCPClient,
    ConnoisseurMCPHost,
    ConnoisseurMCPServer,
    InMemoryMCPTransport,
    MCPProtocolError,
    StdioSubprocessMCPTransport,
)
from connoisseur.orchestration import MultiAgentOrchestrator
from connoisseur.rag import MultimodalVectorIndex
from connoisseur.store import RestaurantDataStore


def _build_m4_workspace(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> tuple[RestaurantDataStore, MultimodalVectorIndex, Path, Path, Path, Path]:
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
    idx_path = tmp_path / "multimodal_vector_index.json"
    index.save(idx_path)
    return store, index, rest_path, rec_path, rev_path, idx_path


def test_mcp_server_enforces_handshake_and_jsonrpc_errors(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, index, *_ = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    server = ConnoisseurMCPServer(store=store, index=index)

    uninit_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert uninit_resp is not None
    assert uninit_resp["error"]["code"] == NOT_INITIALIZED

    bad_json = json.loads(server.handle_json_line("{not-valid-json") or "{}")
    assert bad_json["error"]["code"] == PARSE_ERROR

    bad_rpc = server.handle_message({"jsonrpc": "1.0", "id": 2, "method": "ping"})
    assert bad_rpc is not None
    assert bad_rpc["error"]["code"] == INVALID_REQUEST

    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = server.handle_message({"jsonrpc": "2.0", "id": 4, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 4, "result": {}}

    unknown_method = server.handle_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/nonexistent"}
    )
    assert unknown_method is not None
    assert unknown_method["error"]["code"] == METHOD_NOT_FOUND

    bad_params = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "search_multimodal_catalog", "arguments": {"unknown_arg": 1}},
        }
    )
    assert bad_params is not None
    assert bad_params["error"]["code"] == INVALID_PARAMS


def test_mcp_server_manifest_capabilities_and_permission_allowlist(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, index, *_ = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    server = ConnoisseurMCPServer(
        store=store,
        index=index,
        allowed_tools={"get_catalog_statistics"},
    )
    manifest = server.manifest()
    assert manifest["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert len(manifest["tools"]) == 5
    assert len(manifest["resources"]) == 4
    assert len(manifest["resourceTemplates"]) == 1
    assert len(manifest["prompts"]) == 2

    with ConnoisseurMCPClient(InMemoryMCPTransport(server)) as client:
        stats_res = client.call_tool("get_catalog_statistics")
        assert stats_res.is_error is False
        assert stats_res.structured_content is not None
        assert stats_res.structured_content["store"]["restaurant_count"] == len(
            store.list_restaurants()
        )

        with pytest.raises(MCPProtocolError) as exc_info:
            client.call_tool("search_multimodal_catalog", {"query": "snapper tacos"})
        assert exc_info.value.code == PERMISSION_DENIED


def test_mcp_client_in_memory_exercises_all_tools_resources_and_prompts(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, index, *_ = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    orchestrator = MultiAgentOrchestrator(index=index, llm_fn=mock_text_llm, use_llm=False)
    server = ConnoisseurMCPServer(store=store, index=index, orchestrator=orchestrator)
    first_id = store.list_restaurants()[0].item_id

    with ConnoisseurMCPClient(InMemoryMCPTransport(server)) as client:
        ping_out = client.ping()
        assert ping_out == {}

        tools = client.list_tools()
        assert {t.name for t in tools} == {
            "search_multimodal_catalog",
            "get_restaurant_details",
            "list_recipes_by_cuisine",
            "recommend_with_specialists",
            "get_catalog_statistics",
        }

        resources = client.list_resources()
        assert {r.uri for r in resources} == {
            "connoisseur://catalog/summary",
            "connoisseur://catalog/restaurants",
            "connoisseur://catalog/recipes",
            "connoisseur://roles/specs",
        }

        templates = client.list_resource_templates()
        assert [t.uri_template for t in templates] == ["connoisseur://restaurants/{item_id}"]

        prompts = client.list_prompts()
        assert {p.name for p in prompts} == {
            "culinary_concierge_brief",
            "dish_visual_comparison",
        }

        search_res = client.call_tool(
            "search_multimodal_catalog",
            {"query": "crispy snapper tacos", "top_k": 2},
        )
        assert search_res.is_error is False
        assert search_res.structured_content is not None
        assert len(search_res.structured_content["hits"]) >= 1

        detail_res = client.call_tool("get_restaurant_details", {"item_id": first_id})
        assert detail_res.is_error is False
        assert detail_res.structured_content is not None
        assert detail_res.structured_content["restaurant"]["itemId"] == first_id

        missing_res = client.call_tool("get_restaurant_details", {"item_id": 9999999})
        assert missing_res.is_error is True

        recipes_res = client.call_tool("list_recipes_by_cuisine", {"limit": 5})
        assert recipes_res.is_error is False
        assert recipes_res.structured_content is not None
        assert len(recipes_res.structured_content["recipes"]) == len(store.list_recipes())

        spec_res = client.call_tool(
            "recommend_with_specialists",
            {"user_message": "Coastal seafood in Santa Monica", "top_k": 2},
        )
        assert spec_res.is_error is False
        assert spec_res.structured_content is not None
        assert spec_res.structured_content["citations"]

        for spec in resources:
            body = client.read_resource(spec.uri)
            assert json.loads(body)

        dynamic_body = json.loads(client.read_resource(f"connoisseur://restaurants/{first_id}"))
        assert dynamic_body["restaurant"]["itemId"] == first_id

        prompt_brief = client.get_prompt(
            "culinary_concierge_brief",
            {"query": "light lunch", "dietary_notes": "pescatarian"},
        )
        assert "light lunch" in prompt_brief["messages"][0]["content"]["text"]

        prompt_vis = client.get_prompt(
            "dish_visual_comparison",
            {"dish_query": "tacos", "location": "Santa Monica"},
        )
        assert "Santa Monica" in prompt_vis["messages"][0]["content"]["text"]


def test_mcp_stdio_subprocess_transport_end_to_end(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, _, rest_path, rec_path, rev_path, idx_path = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "-m",
        "connoisseur",
        "mcp-server",
        "--index",
        str(idx_path),
        "--restaurants",
        str(rest_path),
        "--recipes",
        str(rec_path),
        "--reviews",
        str(rev_path),
        "--mock",
    ]
    transport = StdioSubprocessMCPTransport(cmd, cwd=repo_root, read_timeout=15.0)
    with ConnoisseurMCPClient(transport) as client:
        assert client.protocol_version == MCP_PROTOCOL_VERSION
        assert client.server_info["name"] == "connoisseur-mcp"
        tools = client.list_tools()
        assert len(tools) == 5
        stats = client.call_tool("get_catalog_statistics")
        assert stats.structured_content is not None
        assert stats.structured_content["store"]["restaurant_count"] == len(
            store.list_restaurants()
        )
        first_id = store.list_restaurants()[0].item_id
        rec = json.loads(client.read_resource(f"connoisseur://restaurants/{first_id}"))
        assert rec["restaurant"]["itemId"] == first_id


def test_mcp_host_deterministic_routing_and_custom_llm_cap(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
) -> None:
    store, index, *_ = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    server = ConnoisseurMCPServer(store=store, index=index)
    first_id = store.list_restaurants()[0].item_id

    with ConnoisseurMCPClient(InMemoryMCPTransport(server)) as client:
        host = ConnoisseurMCPHost(client=client, use_llm=False, max_tool_calls=3)

        stats_reply = host.ask("How many restaurants are in the catalog statistics?")
        assert stats_reply.resources_read == ["connoisseur://catalog/summary"]
        assert [tc.tool_name for tc in stats_reply.tool_calls] == ["get_catalog_statistics"]
        assert "Catalog inventory:" in stats_reply.answer

        id_reply = host.ask(f"Show details for restaurant {first_id}")
        assert [tc.tool_name for tc in id_reply.tool_calls] == ["get_restaurant_details"]
        assert f"restaurant:{first_id}" in id_reply.citations

        recipe_reply = host.ask("Show me all recipes you have")
        assert [tc.tool_name for tc in recipe_reply.tool_calls] == ["list_recipes_by_cuisine"]
        assert any(c.startswith("recipe:") for c in recipe_reply.citations)

        raw_reply = host.ask("Run raw search for crisp snapper tacos", top_k=2)
        assert [tc.tool_name for tc in raw_reply.tool_calls] == ["search_multimodal_catalog"]
        assert raw_reply.citations

        spec_reply = host.ask("Recommend seafood dinner in Santa Monica", top_k=2)
        assert [tc.tool_name for tc in spec_reply.tool_calls] == ["recommend_with_specialists"]
        assert spec_reply.citations

        calls: list[str] = []

        def fake_planner_and_synth(system_prompt: str, user_prompt: str) -> str:
            calls.append(system_prompt)
            if "Plan bounded MCP tool invocations" in system_prompt:
                return json.dumps(
                    {
                        "steps": [
                            {"tool": "get_catalog_statistics", "arguments": {}},
                            {"tool": "get_restaurant_details", "arguments": {"item_id": first_id}},
                            {"tool": "list_recipes_by_cuisine", "arguments": {"limit": 2}},
                        ]
                    }
                )
            return f"Synthesized answer preserving [restaurant:{first_id}] citation."

        llm_host = ConnoisseurMCPHost(
            client=client,
            llm_fn=fake_planner_and_synth,
            use_llm=True,
            max_tool_calls=2,
        )
        capped = llm_host.ask("Give inventory and inspect top restaurant")
        assert len(capped.tool_calls) == 2
        assert [tc.tool_name for tc in capped.tool_calls] == [
            "get_catalog_statistics",
            "get_restaurant_details",
        ]
        assert f"[restaurant:{first_id}]" in capped.answer
        assert len(calls) == 2


def test_mcp_host_records_permission_error_gracefully_and_cli_commands(
    sample_culinary_map_path: Path,
    sample_recipes: list[dict],
    sample_reviews: list[dict],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store, index, rest_path, rec_path, rev_path, idx_path = _build_m4_workspace(
        sample_culinary_map_path, sample_recipes, sample_reviews, tmp_path
    )
    restricted_server = ConnoisseurMCPServer(
        store=store,
        index=index,
        allowed_tools={"get_restaurant_details"},
    )
    with ConnoisseurMCPClient(InMemoryMCPTransport(restricted_server)) as client:
        host = ConnoisseurMCPHost(client=client, use_llm=False)
        res = host.ask("How many items are in catalog stats?")
        assert res.resources_read == ["connoisseur://catalog/summary"]
        assert res.tool_calls[0].is_error is True
        assert "allowlist" in res.tool_calls[0].summary
        assert "Resource connoisseur://catalog/summary:" in res.answer

    rc_inspect = main(
        [
            "mcp-server",
            "--index",
            str(idx_path),
            "--restaurants",
            str(rest_path),
            "--recipes",
            str(rec_path),
            "--reviews",
            str(rev_path),
            "--inspect",
            "--mock",
        ]
    )
    assert rc_inspect == 0
    manifest_out = json.loads(capsys.readouterr().out)
    assert manifest_out["serverInfo"]["version"] == "1.0.0"
    assert len(manifest_out["tools"]) == 5

    rc_ask = main(
        [
            "mcp-ask",
            "--index",
            str(idx_path),
            "--restaurants",
            str(rest_path),
            "--recipes",
            str(rec_path),
            "--reviews",
            str(rev_path),
            "--query",
            "Recommend Baja seafood in Santa Monica",
            "--top-k",
            "2",
            "--show-tools",
            "--mock",
        ]
    )
    assert rc_ask == 0
    ask_stdout = capsys.readouterr().out
    assert "--- MCP Tool Audit ---" in ask_stdout
    audit_json = json.loads(ask_stdout.split("--- MCP Tool Audit ---", 1)[1].strip())
    assert audit_json["tool_calls"][0]["tool_name"] == "recommend_with_specialists"
    assert audit_json["citations"]
