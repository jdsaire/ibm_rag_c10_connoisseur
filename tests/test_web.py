"""Offline FastAPI HTTP route and HTML workspace verification tests."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient

from connoisseur.evals import build_default_demo_workspace
from connoisseur.web import create_app


def _make_client() -> TestClient:
    store, index = build_default_demo_workspace()
    return TestClient(create_app(store=store, index=index, use_mock=True))


def test_web_home_html_metadata_colophon_and_accessibility_hooks() -> None:
    client = _make_client()
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.text

    title_match = re.search(r"<title>(.*?)</title>", body, re.DOTALL)
    assert title_match is not None
    assert len(title_match.group(1).strip()) <= 60

    desc_match = re.search(
        r'<meta\s+name="description"\s+content="([^"]+)"',
        body,
    )
    assert desc_match is not None
    assert len(desc_match.group(1)) <= 160

    assert len(re.findall(r"<h1\b", body)) == 1
    assert 'href="/ai-lab-favicon.svg"' in body
    assert 'aria-live="polite"' in body
    assert 'class="lab-colophon__version">v1.0.0<' in body
    assert "[restaurant:1000002]" in body

    icon_resp = client.get("/ai-lab-favicon.svg")
    assert icon_resp.status_code == 200
    assert "image/svg+xml" in icon_resp.headers["content-type"]
    assert "<svg" in icon_resp.text


def test_web_api_health_catalog_manifest_and_evals() -> None:
    client = _make_client()

    health = client.get("/api/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["version"] == "1.0.0"
    assert health_data["circuit_breaker"]["state"] == "closed"

    cat = client.get("/api/catalog")
    assert cat.status_code == 200
    cat_data = cat.json()
    assert len(cat_data["restaurants"]) == 3
    assert len(cat_data["recipes"]) == 3

    man = client.get("/api/mcp/manifest")
    assert man.status_code == 200
    man_data = man.json()
    assert man_data["serverInfo"]["version"] == "1.0.0"
    assert len(man_data["tools"]) == 5
    assert len(man_data["agent_roles"]) == 4

    ev = client.get("/api/evals")
    assert ev.status_code == 200
    ev_data = ev.json()
    assert ev_data["passed_cases"] == ev_data["total_cases"]
    assert ev_data["overall_score"] == 1.0


def test_web_api_recommend_mcp_ask_rag_search_and_validation() -> None:
    client = _make_client()

    rec = client.post(
        "/api/recommend",
        json={"message": "Casual seafood spot in Santa Monica under $$", "top_k": 2},
    )
    assert rec.status_code == 200
    rec_data = rec.json()
    assert "restaurant:1000002" in rec_data["citations"]
    assert rec_data["stop_reason"] == "critic_approved"

    mcp_res = client.post(
        "/api/mcp/ask",
        json={"query": "How many items are in catalog statistics?", "max_tool_calls": 2},
    )
    assert mcp_res.status_code == 200
    mcp_data = mcp_res.json()
    assert mcp_data["tool_calls"][0]["tool_name"] == "get_catalog_statistics"
    assert mcp_data["resources_read"] == ["connoisseur://catalog/summary"]

    rag_res = client.post(
        "/api/rag/search",
        json={
            "query": "crispy snapper tacos",
            "location": "Santa Monica",
            "fusion_method": "rrf",
            "top_k": 2,
        },
    )
    assert rag_res.status_code == 200
    rag_data = rag_res.json()
    assert rag_data["hits"][0]["doc_id"] == "restaurant:1000002"

    bad_rec = client.post("/api/recommend", json={"message": "   "})
    assert bad_rec.status_code == 422

    bad_mcp = client.post("/api/mcp/ask", json={"query": ""})
    assert bad_mcp.status_code == 422
