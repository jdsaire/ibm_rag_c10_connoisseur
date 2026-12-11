"""Pass 2 FastAPI web workspace serving Connoisseur RAG, orchestration, MCP, and evals."""

from __future__ import annotations

import html
import json
from functools import partial
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator

from connoisseur.embeddings import DeterministicHashEmbedder, watsonx_embed_texts
from connoisseur.evals import build_default_demo_workspace, run_offline_evaluation_suite
from connoisseur.llm import WatsonxConfig, llm_model, mock_text_llm
from connoisseur.mcp import (
    ConnoisseurMCPClient,
    ConnoisseurMCPHost,
    ConnoisseurMCPServer,
    InMemoryMCPTransport,
)
from connoisseur.orchestration import (
    DinerPreferenceProfile,
    MultiAgentOrchestrator,
    list_agent_roles,
)
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex, format_rag_context
from connoisseur.resilience import CircuitBreaker
from connoisseur.store import RestaurantDataStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
APP_VERSION = "1.0.0"
REPO_URL = "https://github.com/jdsaire/ibm_rag_c10_connoisseur"
PAGE_TITLE = "Connoisseur Companion | JD·SAIRE AI LAB"
PAGE_DESCRIPTION = (
    "Multimodal RAG, 4-role culinary recommendation orchestrator, and JSON-RPC 2.0 MCP "
    "workspace with citation-locked offline verification."
)


class RecommendRequest(BaseModel):
    """Request payload for 4-role recommendation orchestration."""

    message: str = Field(min_length=1)
    location: str | None = None
    max_price_range: int | None = Field(default=None, ge=1, le=5)
    preferred_fusion: Literal["weighted", "rrf"] = "weighted"
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message must not be blank")
        return cleaned


class MCPAskRequest(BaseModel):
    """Request payload routed through the Connoisseur MCP host and client."""

    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    max_tool_calls: int = Field(default=3, ge=1, le=6)

    @field_validator("query")
    @classmethod
    def _strip_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


class RAGSearchRequest(BaseModel):
    """Request payload for direct multimodal similarity fusion retrieval."""

    query: str = Field(min_length=1)
    visual_query: str | None = None
    source_type: Literal["restaurant", "recipe"] | None = None
    location: str | None = None
    max_price_range: int | None = Field(default=None, ge=1, le=5)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    fusion_method: Literal["weighted", "rrf"] = "weighted"
    top_k: int = Field(default=3, ge=1, le=10)

    @field_validator("query")
    @classmethod
    def _strip_search_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be blank")
        return cleaned


def _resolve_workspace(
    store: RestaurantDataStore | None,
    index: MultimodalVectorIndex | None,
    *,
    use_mock: bool,
) -> tuple[RestaurantDataStore, MultimodalVectorIndex]:
    if store is not None and index is not None:
        return store, index

    rest_file = Path("data/processed/structured_restaurant_data.json")
    rec_file = Path("data/processed/augmented_food_recipe.json")
    rev_file = Path("data/processed/augmented_user_review.json")
    idx_file = Path("data/processed/multimodal_vector_index.json")

    if store is None and rest_file.is_file():
        loaded_store = RestaurantDataStore.load(
            restaurants_path=rest_file,
            recipes_path=rec_file if rec_file.is_file() else None,
            reviews_path=rev_file if rev_file.is_file() else None,
        )
        if index is not None:
            return loaded_store, index
        embed_fn = (
            DeterministicHashEmbedder(dim=128)
            if use_mock
            else partial(watsonx_embed_texts, config=WatsonxConfig.from_env())
        )
        if idx_file.is_file():
            loaded_idx = MultimodalVectorIndex.load(idx_file, embed_fn=embed_fn)
        else:
            loaded_idx = MultimodalVectorIndex.from_store(loaded_store, embed_fn=embed_fn)
        return loaded_store, loaded_idx

    return build_default_demo_workspace()


def _render_initial_verdict_html(initial_rec: dict[str, Any]) -> str:
    citations = initial_rec.get("citations", [])
    citation_badges = "".join(
        f'<span class="pill pill--cite">[{html.escape(cid)}]</span>' for cid in citations
    )
    hits_html = "".join(
        '<article class="match-card">'
        f'<div class="match-card__head"><strong>{html.escape(str(h["name"]))}</strong>'
        f'<span class="pill pill--cite">[{html.escape(str(h["doc_id"]))}]</span></div>'
        f'<p class="match-card__meta">{html.escape(str(h["metadata"].get("location") or ""))} '
        f'| {html.escape(str(h["metadata"].get("cuisine_or_style") or ""))} | '
        f'rating {h["metadata"].get("rating") or "N/A"} | '
        f'score {float(h["final_score"]):.3f}</p>'
        f'<p class="match-card__snippet">{html.escape(str(h["text_snippet"]))}</p>'
        "</article>"
        for h in initial_rec.get("hits", [])
    )
    steps_html = "".join(
        '<li class="trace-step">'
        f'<span class="trace-step__role">{html.escape(str(s["role_id"]))}</span> '
        f'<span>{html.escape(str(s["summary"]))}</span>'
        "</li>"
        for s in initial_rec.get("trace", [])
    )
    stop_reason = html.escape(str(initial_rec.get("stop_reason", "critic_approved")))
    breaker_state = html.escape(str(initial_rec.get("circuit_breaker_state", "closed")))
    answer_txt = html.escape(str(initial_rec.get("response_text", "")))
    return (
        f'<div class="verdict-meta">'
        f'<span class="pill pill--olive">stop: {stop_reason}</span>'
        f'<span class="pill pill--olive">circuit: {breaker_state}</span>'
        f"{citation_badges}</div>"
        f'<pre class="answer-box">{answer_txt}</pre>'
        f'<div class="match-grid">{hits_html}</div>'
        f'<details class="trace-details" open><summary>Role Execution Trace</summary>'
        f'<ol class="trace-list">{steps_html}</ol></details>'
    )


def _build_html_page(
    *,
    mode_label: str,
    store_stats: dict[str, int],
    initial_rec: dict[str, Any],
    initial_catalog: dict[str, Any],
    initial_manifest: dict[str, Any],
    initial_evals: dict[str, Any],
) -> str:
    verdict_html = _render_initial_verdict_html(initial_rec)
    boot_json = json.dumps(
        {
            "catalog": initial_catalog,
            "manifest": initial_manifest,
            "evals": initial_evals,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    rest_count = int(store_stats.get("restaurant_count", 0))
    recipe_count = int(store_stats.get("recipe_count", 0))
    review_count = int(store_stats.get("review_count", 0))
    overall_pct = int(round(float(initial_evals.get("overall_score", 1.0)) * 100))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{PAGE_TITLE}</title>
  <meta name="description" content="{PAGE_DESCRIPTION}">
  <meta property="og:type" content="website">
  <meta property="og:title" content="{PAGE_TITLE}">
  <meta property="og:description" content="{PAGE_DESCRIPTION}">
  <meta property="og:url" content="{REPO_URL}">
  <link rel="canonical" href="{REPO_URL}">
  <link rel="icon" type="image/svg+xml" href="/ai-lab-favicon.svg">
  <style>
    :root {{
      --paper: #FAF7F2;
      --card: #FFFFFF;
      --linen: #F3EFE8;
      --border: #DDD4C4;
      --ink: #1C1917;
      --stone: #57534E;
      --accent: #9A3412;
      --accent-hover: #7C2D12;
      --olive: #166534;
      --olive-bg: #ECFDF5;
      --amber: #92400E;
      --amber-bg: #FEF3C7;
      --serif: "Georgia", "Charter", "Times New Roman", serif;
      --sans: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    *, *::before, *::after {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 16px;
      line-height: 1.5;
    }}
    .skip-link {{
      position: absolute;
      left: -9999px;
      top: 0;
      background: var(--accent);
      color: #FFFFFF;
      padding: 10px 16px;
      font-weight: 600;
      z-index: 100;
    }}
    .skip-link:focus {{ left: 12px; top: 12px; }}
    :focus-visible {{
      outline: 3px solid var(--accent);
      outline-offset: 2px;
    }}
    .topbar {{
      background: var(--card);
      border-bottom: 1px solid var(--border);
      padding: 12px 20px;
    }}
    .topbar__inner {{
      max-width: 1120px;
      margin: 0 auto;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      color: var(--ink);
      text-decoration: none;
    }}
    .brand__badge {{
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      background: var(--amber-bg);
      color: var(--amber);
      border: 1px solid #F59E0B;
      border-radius: 6px;
      font-size: 12px;
      font-weight: 700;
      letter-spacing: 0.02em;
    }}
    .tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .tab-btn {{
      min-height: 44px;
      padding: 8px 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--linen);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }}
    .tab-btn[aria-selected="true"] {{
      background: var(--accent);
      border-color: var(--accent);
      color: #FFFFFF;
    }}
    .container {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 20px 20px 32px;
    }}
    .hero {{
      margin-bottom: 18px;
    }}
    h1 {{
      font-family: var(--serif);
      font-size: clamp(1.5rem, 3vw, 2.1rem);
      line-height: 1.2;
      margin: 0 0 8px;
      font-weight: 700;
    }}
    .hero__lead {{
      margin: 0 0 12px;
      color: var(--stone);
      max-width: 72ch;
    }}
    .stats-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      font-size: 13px;
      color: var(--stone);
    }}
    .stat-chip {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 4px 10px;
      font-family: var(--mono);
      color: var(--ink);
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 18px;
    }}
    .panel[hidden] {{ display: none; }}
    .form-grid {{
      display: grid;
      grid-template-columns: minmax(0, 2fr) repeat(3, minmax(0, 1fr));
      gap: 12px;
      align-items: end;
    }}
    .field {{
      display: flex;
      flex-direction: column;
      gap: 4px;
    }}
    label {{
      font-size: 13px;
      font-weight: 600;
      color: var(--ink);
    }}
    input, select {{
      min-height: 44px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 15px;
      width: 100%;
    }}
    .actions-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 12px;
      align-items: center;
    }}
    .btn-primary {{
      min-height: 44px;
      padding: 10px 18px;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: #FFFFFF;
      font-family: var(--sans);
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }}
    .btn-primary:hover {{ background: var(--accent-hover); }}
    .chip-btn {{
      min-height: 44px;
      padding: 8px 12px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--linen);
      color: var(--ink);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }}
    .verdict-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .pill {{
      display: inline-flex;
      align-items: center;
      padding: 4px 10px;
      border-radius: 6px;
      font-family: var(--mono);
      font-size: 12px;
      font-weight: 600;
    }}
    .pill--olive {{
      background: var(--olive-bg);
      color: var(--olive);
      border: 1px solid #A7F3D0;
    }}
    .pill--cite {{
      background: var(--linen);
      color: var(--ink);
      border: 1px solid var(--border);
    }}
    .answer-box {{
      margin: 0 0 14px;
      padding: 12px 14px;
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 8px;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: var(--mono);
      font-size: 13px;
    }}
    .match-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
      margin-bottom: 12px;
    }}
    .match-card {{
      background: var(--paper);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }}
    .match-card__head {{
      display: flex;
      justify-content: space-between;
      gap: 8px;
      align-items: center;
      margin-bottom: 6px;
    }}
    .match-card__meta {{
      margin: 0 0 6px;
      font-size: 13px;
      color: var(--stone);
    }}
    .match-card__snippet {{
      margin: 0;
      font-size: 14px;
    }}
    .trace-details summary {{
      cursor: pointer;
      font-weight: 600;
      padding: 6px 0;
    }}
    .trace-list {{
      margin: 8px 0 0;
      padding-left: 20px;
      font-size: 14px;
    }}
    .trace-step {{ margin-bottom: 4px; }}
    .trace-step__role {{
      font-family: var(--mono);
      font-weight: 700;
      color: var(--accent);
    }}
    .lab-colophon {{
      max-width: 1120px;
      margin: 8px auto 24px;
      padding: 14px 20px 0;
      border-top: 1px solid var(--border);
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: center;
      gap: 8px;
      font-size: 13px;
      color: var(--stone);
    }}
    .lab-colophon__version {{
      font-family: var(--mono);
      font-weight: 700;
      color: var(--ink);
    }}
    .lab-colophon a {{
      color: var(--accent);
      font-weight: 600;
    }}
    @media (max-width: 780px) {{
      .topbar {{ padding: 10px 14px; }}
      .topbar__inner {{ gap: 8px; }}
      .tabs {{ gap: 6px; }}
      .tab-btn {{ padding: 6px 10px; font-size: 13px; }}
      .container {{ padding: 14px 14px 28px; }}
      .hero {{ margin-bottom: 12px; }}
      h1 {{ font-size: 1.4rem; margin-bottom: 6px; }}
      .hero__lead {{ font-size: 14px; margin-bottom: 8px; }}
      .stats-strip {{ gap: 6px; }}
      .panel {{ padding: 14px; }}
      .form-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px;
      }}
      .field:first-child {{ grid-column: 1 / -1; }}
      .field:nth-child(2) {{ grid-column: 1 / -1; }}
      .btn-primary {{ width: 100%; }}
      .match-grid {{ grid-template-columns: minmax(0, 1fr); }}
    }}
  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main workspace</a>
  <header class="topbar">
    <div class="topbar__inner">
      <a class="brand" href="/">
        <span>Connoisseur Companion</span>
        <span class="brand__badge">HOSTED LAB CAPSTONE · {html.escape(mode_label)}</span>
      </a>
      <nav class="tabs" role="tablist" aria-label="Workspace views">
        <button class="tab-btn" role="tab" type="button" id="tab-workspace"
          aria-selected="true" data-panel="panel-workspace">Workspace</button>
        <button class="tab-btn" role="tab" type="button" id="tab-catalog"
          aria-selected="false" data-panel="panel-catalog">Catalog</button>
        <button class="tab-btn" role="tab" type="button" id="tab-mcp"
          aria-selected="false" data-panel="panel-mcp">MCP Manifest</button>
        <button class="tab-btn" role="tab" type="button" id="tab-evals"
          aria-selected="false" data-panel="panel-evals">Offline Evals</button>
      </nav>
    </div>
  </header>

  <main id="main-content" class="container">
    <section class="hero">
      <h1>Grounded Culinary Discovery Across Text, Visual Captions, and MCP</h1>
      <p class="hero__lead">
        Ask dining or recipe questions through a 4-role orchestrator or JSON-RPC 2.0 MCP Host.
        Every answer enforces metadata pre-filters, bounded retries, dietary warnings, and
        <code>[doc_id]</code> citations verified offline.
      </p>
      <div class="stats-strip">
        <span class="stat-chip">{rest_count} restaurants</span>
        <span class="stat-chip">{recipe_count} recipes</span>
        <span class="stat-chip">{review_count} reviews</span>
        <span class="stat-chip">Offline Eval: {overall_pct}%</span>
      </div>
    </section>

    <section id="panel-workspace" class="panel" role="tabpanel" aria-labelledby="tab-workspace">
      <form id="query-form">
        <div class="form-grid">
          <div class="field">
            <label for="query-input">Dining or recipe request</label>
            <input id="query-input" name="query" type="text"
              value="Recommend a casual Baja seafood restaurant in Santa Monica under $$">
          </div>
          <div class="field">
            <label for="mode-select">Execution mode</label>
            <select id="mode-select" name="mode">
              <option value="orchestrator">4-Role Orchestrator</option>
              <option value="mcp">MCP Host (Client/Server)</option>
              <option value="rag">Direct Multimodal RAG</option>
            </select>
          </div>
          <div class="field">
            <label for="location-select">City filter (optional)</label>
            <select id="location-select" name="location">
              <option value="">Any city</option>
              <option value="Santa Monica">Santa Monica</option>
              <option value="Silver Lake">Silver Lake</option>
              <option value="San Francisco">San Francisco</option>
            </select>
          </div>
          <div class="field">
            <label for="fusion-select">Similarity fusion</label>
            <select id="fusion-select" name="fusion">
              <option value="weighted">Weighted cosine (0.65 / 0.35)</option>
              <option value="rrf">Reciprocal Rank Fusion (RRF)</option>
            </select>
          </div>
        </div>
        <div class="actions-row">
          <button id="run-query-btn" class="btn-primary" type="submit">Run Grounded Search</button>
          <button class="chip-btn preset-btn" type="button"
            data-query="Find a vegetarian option with snapper tacos"
            data-mode="orchestrator">Dietary Conflict Demo</button>
          <button class="chip-btn preset-btn" type="button"
            data-query="Find a seafood restaurant in Sacramento under $"
            data-mode="orchestrator">Filter Relaxation Demo</button>
          <button class="chip-btn preset-btn" type="button"
            data-query="How many restaurants and recipes are in catalog statistics?"
            data-mode="mcp">MCP Tool &amp; Resource Demo</button>
        </div>
      </form>
      <hr style="border: 0; border-top: 1px solid var(--border); margin: 16px 0;">
      <div id="verdict-output" aria-live="polite">{verdict_html}</div>
    </section>

    <section id="panel-catalog" class="panel" role="tabpanel" aria-labelledby="tab-catalog" hidden>
      <div id="catalog-content"></div>
    </section>

    <section id="panel-mcp" class="panel" role="tabpanel" aria-labelledby="tab-mcp" hidden>
      <div id="mcp-content"></div>
    </section>

    <section id="panel-evals" class="panel" role="tabpanel" aria-labelledby="tab-evals" hidden>
      <div id="evals-content"></div>
    </section>
  </main>

  <footer class="lab-colophon" aria-label="Lab attribution">
    <span>JD·SAIRE AI LAB</span>
    <span aria-hidden="true">·</span>
    <span class="lab-colophon__version">v{APP_VERSION}</span>
    <span aria-hidden="true">·</span>
    <a href="{REPO_URL}" target="_blank" rel="noopener noreferrer">Architecture &amp; ADRs</a>
    <span aria-hidden="true">·</span>
    <a href="https://jdsaire.com" target="_blank" rel="noopener noreferrer">jdsaire.com</a>
  </footer>

  <script id="boot-data" type="application/json">{boot_json}</script>
  <script>
    (function () {{
      var boot = JSON.parse(document.getElementById("boot-data").textContent || "{{}}");

      function esc(text) {{
        var div = document.createElement("div");
        div.textContent = text == null ? "" : String(text);
        return div.innerHTML;
      }}

      function renderCatalog() {{
        var cat = boot.catalog || {{}};
        var rests = cat.restaurants || [];
        var recipes = cat.recipes || [];
        var html = "<h2>Structured Restaurants (" + rests.length + ")</h2><div class='match-grid'>";
        rests.forEach(function (r) {{
          html += "<article class='match-card'><div class='match-card__head'><strong>" +
            esc(r.name) + "</strong><span class='pill pill--cite'>[restaurant:" + esc(r.itemId) +
            "]</span></div><p class='match-card__meta'>" + esc(r.location) + " | " +
            esc(r.food_style) + " | rating " + esc(r.rating) + "</p>" +
            "<p class='match-card__snippet'>" + esc(r.environment) + "</p></article>";
        }});
        html += "</div><h2>Augmented Recipes (" + recipes.length + ")</h2><div class='match-grid'>";
        recipes.forEach(function (rec) {{
          html += "<article class='match-card'><div class='match-card__head'><strong>" +
            esc(rec.name) + "</strong><span class='pill pill--cite'>[recipe:" + esc(rec.id) +
            "]</span></div><p class='match-card__meta'>" + esc(rec.cuisine) + "</p>" +
            "<p class='match-card__snippet'>" + esc(rec.image_description || "") +
            "</p></article>";
        }});
        html += "</div>";
        document.getElementById("catalog-content").innerHTML = html;
      }}

      function renderManifest() {{
        var man = boot.manifest || {{}};
        var tools = man.tools || [];
        var resources = man.resources || [];
        var prompts = man.prompts || [];
        var html = "<h2>MCP Server Manifest (" + esc((man.serverInfo || {{}}).version || "1.0.0") +
          ")</h2><p class='match-card__meta'>JSON-RPC 2.0 protocol " +
          esc(man.protocolVersion || "2024-11-05") + "</p><div class='match-grid'>";
        tools.forEach(function (t) {{
          html += "<article class='match-card'><strong>" + esc(t.name) +
            "</strong><p class='match-card__snippet'>" + esc(t.description) + "</p></article>";
        }});
        html += "</div><h3>Static Resources &amp; Prompts</h3><ul class='trace-list'>";
        resources.forEach(function (res) {{
          html += "<li><code>" + esc(res.uri) + "</code>: " + esc(res.description) + "</li>";
        }});
        prompts.forEach(function (p) {{
          html += "<li>Prompt <code>" + esc(p.name) + "</code>: " + esc(p.description) + "</li>";
        }});
        html += "</ul>";
        document.getElementById("mcp-content").innerHTML = html;
      }}

      function renderEvals() {{
        var ev = boot.evals || {{}};
        var cases = ev.cases || [];
        var html = "<h2>Offline Pass 2 Evaluation Harness (" + esc(ev.passed_cases) + "/" +
          esc(ev.total_cases) + " passed)</h2><div class='verdict-meta'>" +
          "<span class='pill pill--olive'>Recall@3: " + esc(ev.retrieval_recall_at_3) + "</span>" +
          "<span class='pill pill--olive'>Citations: " +
          esc(ev.citation_fidelity_rate) + "</span>" +
          "<span class='pill pill--olive'>Diet: " + esc(ev.dietary_compliance_rate) + "</span>" +
          "<span class='pill pill--olive'>MCP Boundary: " + esc(ev.mcp_boundary_pass_rate) +
          "</span></div><div class='match-grid'>";
        cases.forEach(function (c) {{
          html += "<article class='match-card'><div class='match-card__head'><strong>" +
            esc(c.case_id) + "</strong><span class='pill pill--olive'>" +
            (c.passed ? "PASS" : "FAIL") + "</span></div><p class='match-card__meta'>" +
            esc(c.category) + "</p><p class='match-card__snippet'>" + esc(c.description) +
            "</p></article>";
        }});
        html += "</div>";
        document.getElementById("evals-content").innerHTML = html;
      }}

      renderCatalog();
      renderManifest();
      renderEvals();

      document.querySelectorAll(".tab-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          document.querySelectorAll(".tab-btn").forEach(function (b) {{
            b.setAttribute("aria-selected", "false");
          }});
          document.querySelectorAll("[role='tabpanel']").forEach(function (p) {{
            p.hidden = true;
          }});
          btn.setAttribute("aria-selected", "true");
          document.getElementById(btn.dataset.panel).hidden = false;
        }});
      }});

      function renderResponse(mode, data) {{
        var container = document.getElementById("verdict-output");
        var citations = (data.citations || []).map(function (c) {{
          return "<span class='pill pill--cite'>[" + esc(c) + "]</span>";
        }}).join("");
        if (mode === "rag") {{
          var hits = data.hits || [];
          container.innerHTML = "<div class='verdict-meta'><span class='pill pill--olive'>" +
            hits.length + " multimodal hits</span></div><pre class='answer-box'>" +
            esc(data.context || "") + "</pre>";
          return;
        }}
        if (mode === "mcp") {{
          var calls = (data.tool_calls || []).map(function (tc) {{
            return "<li class='trace-step'><span class='trace-step__role'>" + esc(tc.tool_name) +
              "</span> " + esc(tc.summary) + "</li>";
          }}).join("");
          container.innerHTML = "<div class='verdict-meta'><span class='pill pill--olive'>stop: " +
            esc(data.stop_reason) + "</span><span class='pill pill--olive'>circuit: " +
            esc(data.circuit_breaker_state) + "</span>" + citations +
            "</div><pre class='answer-box'>" + esc(data.answer || "") +
            "</pre><details class='trace-details' open><summary>MCP Tool Audit</summary>" +
            "<ol class='trace-list'>" + calls + "</ol></details>";
          return;
        }}
        var cards = (data.hits || []).map(function (h) {{
          return "<article class='match-card'><div class='match-card__head'><strong>" +
            esc(h.name) + "</strong><span class='pill pill--cite'>[" + esc(h.doc_id) +
            "]</span></div><p class='match-card__meta'>" +
            esc((h.metadata || {{}}).location || "") + " | " +
            esc((h.metadata || {{}}).cuisine_or_style || "") + " | score " +
            Number(h.final_score || 0).toFixed(3) + "</p><p class='match-card__snippet'>" +
            esc(h.text_snippet || "") + "</p></article>";
        }}).join("");
        var steps = (data.trace || []).map(function (s) {{
          return "<li class='trace-step'><span class='trace-step__role'>" + esc(s.role_id) +
            "</span> " + esc(s.summary) + "</li>";
        }}).join("");
        container.innerHTML = "<div class='verdict-meta'><span class='pill pill--olive'>stop: " +
          esc(data.stop_reason) + "</span><span class='pill pill--olive'>circuit: " +
          esc(data.circuit_breaker_state) + "</span>" + citations +
          "</div><pre class='answer-box'>" + esc(data.response_text || "") +
          "</pre><div class='match-grid'>" + cards +
          "</div><details class='trace-details' open><summary>Role Execution Trace</summary>" +
          "<ol class='trace-list'>" + steps + "</ol></details>";
      }}

      async function submitQuery() {{
        var query = document.getElementById("query-input").value.trim();
        var mode = document.getElementById("mode-select").value;
        var location = document.getElementById("location-select").value || null;
        var fusion = document.getElementById("fusion-select").value;
        if (!query) {{ return; }}
        var url = mode === "mcp" ? "/api/mcp/ask"
          : (mode === "rag" ? "/api/rag/search" : "/api/recommend");
        var body = mode === "mcp"
          ? {{ query: query, top_k: 3, max_tool_calls: 3 }}
          : (mode === "rag"
            ? {{ query: query, location: location, fusion_method: fusion, top_k: 3 }}
            : {{ message: query, location: location, preferred_fusion: fusion, top_k: 3 }});
        var resp = await fetch(url, {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(body)
        }});
        var payload = await resp.json();
        renderResponse(mode, payload);
      }}

      document.getElementById("query-form").addEventListener("submit", function (ev) {{
        ev.preventDefault();
        submitQuery();
      }});

      document.querySelectorAll(".preset-btn").forEach(function (btn) {{
        btn.addEventListener("click", function () {{
          document.getElementById("query-input").value = btn.dataset.query;
          document.getElementById("mode-select").value = btn.dataset.mode;
          submitQuery();
        }});
      }});
    }})();
  </script>
</body>
</html>"""


def create_app(
    store: RestaurantDataStore | None = None,
    index: MultimodalVectorIndex | None = None,
    *,
    use_mock: bool = True,
) -> FastAPI:
    """Construct the Pass 2 FastAPI web application around an offline or live workspace."""
    active_store, active_index = _resolve_workspace(store, index, use_mock=use_mock)
    breaker = CircuitBreaker()
    text_fn = mock_text_llm if use_mock else partial(llm_model, config=WatsonxConfig.from_env())

    orchestrator = MultiAgentOrchestrator(
        index=active_index,
        llm_fn=text_fn,
        use_llm=not use_mock,
        circuit_breaker=breaker,
    )
    mcp_server = ConnoisseurMCPServer(
        store=active_store,
        index=active_index,
        orchestrator=orchestrator,
        server_version=APP_VERSION,
    )

    app = FastAPI(title="Connoisseur Companion", version=APP_VERSION)

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        initial_rec = orchestrator.recommend(
            "Recommend a casual Baja seafood restaurant in Santa Monica under $$",
            top_k=2,
        ).model_dump()
        initial_catalog = {
            "restaurants": [r.to_record_dict() for r in active_store.list_restaurants()],
            "recipes": [rec.to_record_dict() for rec in active_store.list_recipes()],
        }
        initial_manifest = {
            **mcp_server.manifest(),
            "agent_roles": [role.model_dump() for role in list_agent_roles()],
        }
        initial_evals = run_offline_evaluation_suite(active_store, active_index).model_dump()
        rendered = _build_html_page(
            mode_label="OFFLINE MOCK" if use_mock else "WATSONX LIVE",
            store_stats=active_store.summary_stats(),
            initial_rec=initial_rec,
            initial_catalog=initial_catalog,
            initial_manifest=initial_manifest,
            initial_evals=initial_evals,
        )
        return HTMLResponse(content=rendered)

    @app.get("/ai-lab-favicon.svg")
    def favicon() -> FileResponse:
        icon_path = STATIC_DIR / "ai-lab-favicon.svg"
        if not icon_path.is_file():
            raise HTTPException(status_code=404, detail="Favicon SVG missing")
        return FileResponse(icon_path, media_type="image/svg+xml")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": APP_VERSION,
            "mode": "mock" if use_mock else "live",
            "store": active_store.summary_stats(),
            "index": active_index.stats(),
            "circuit_breaker": breaker.snapshot().model_dump(),
        }

    @app.get("/api/catalog")
    def catalog() -> dict[str, Any]:
        restaurants_out = []
        for rest in active_store.list_restaurants():
            item = rest.to_record_dict()
            if rest.item_id is not None:
                item["reviews"] = [
                    rev.to_record_dict()
                    for rev in active_store.get_reviews_for_restaurant(rest.item_id)
                ]
            else:
                item["reviews"] = []
            restaurants_out.append(item)
        return {
            "stats": active_store.summary_stats(),
            "restaurants": restaurants_out,
            "recipes": [rec.to_record_dict() for rec in active_store.list_recipes()],
        }

    @app.get("/api/mcp/manifest")
    def mcp_manifest() -> dict[str, Any]:
        return {
            **mcp_server.manifest(),
            "agent_roles": [role.model_dump() for role in list_agent_roles()],
        }

    @app.post("/api/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        session_profile = (
            DinerPreferenceProfile(
                location=req.location,
                max_price_range=req.max_price_range,
                preferred_fusion=req.preferred_fusion,
            )
            if (req.location or req.max_price_range or req.preferred_fusion != "weighted")
            else None
        )
        result = orchestrator.recommend(
            req.message,
            session_profile=session_profile,
            top_k=req.top_k,
        )
        return result.model_dump()

    @app.post("/api/mcp/ask")
    def mcp_ask(req: MCPAskRequest) -> dict[str, Any]:
        with ConnoisseurMCPClient(InMemoryMCPTransport(mcp_server)) as client:
            host = ConnoisseurMCPHost(
                client=client,
                llm_fn=text_fn,
                use_llm=not use_mock,
                max_tool_calls=req.max_tool_calls,
                circuit_breaker=breaker,
            )
            reply = host.ask(req.query, top_k=req.top_k)
        return reply.model_dump()

    @app.post("/api/rag/search")
    def rag_search(req: RAGSearchRequest) -> dict[str, Any]:
        filters = MetadataFilter(
            source_type=req.source_type,
            location=req.location,
            max_price_range=req.max_price_range,
            min_rating=req.min_rating,
        )
        hits = active_index.search_multimodal(
            req.query,
            visual_query=req.visual_query,
            top_k=req.top_k,
            filters=filters,
            fusion_method=req.fusion_method,
            rerank=True,
        )
        return {
            "hits": [h.model_dump() for h in hits],
            "context": format_rag_context(hits),
        }

    @app.get("/api/evals")
    def evals() -> dict[str, Any]:
        return run_offline_evaluation_suite(active_store, active_index).model_dump()

    return app
