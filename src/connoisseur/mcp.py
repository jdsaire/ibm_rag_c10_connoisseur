"""Module 4: Model Context Protocol (MCP) server, client transports, and LLM host."""

from __future__ import annotations

import json
import re
import selectors
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TextIO

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from connoisseur.llm import TextLLMProtocol
from connoisseur.orchestration import MultiAgentOrchestrator, list_agent_roles
from connoisseur.rag import MetadataFilter, MultimodalVectorIndex, format_rag_context
from connoisseur.resilience import CircuitBreaker, CircuitState
from connoisseur.store import RestaurantDataStore

MCP_PROTOCOL_VERSION = "2024-11-05"

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
PERMISSION_DENIED = -32001
NOT_INITIALIZED = -32002

MCPHostStopReason = Literal[
    "completed",
    "max_tool_calls_capped",
    "duplicate_call_skipped",
    "all_tools_failed",
]


class MCPProtocolError(RuntimeError):
    """Structured JSON-RPC 2.0 / MCP protocol error raised by server or client."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.data = data


class MCPToolSpec(BaseModel):
    """Metadata and JSON schema describing an MCP-exposed tool."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str
    input_schema: dict[str, Any] = Field(alias="inputSchema")


class MCPResourceSpec(BaseModel):
    """Metadata describing a static MCP resource endpoint."""

    model_config = ConfigDict(populate_by_name=True)

    uri: str
    name: str
    description: str
    mime_type: str = Field(default="application/json", alias="mimeType")


class MCPResourceTemplate(BaseModel):
    """Parameterized URI template exposed via MCP resources/templates/list."""

    model_config = ConfigDict(populate_by_name=True)

    uri_template: str = Field(alias="uriTemplate")
    name: str
    description: str
    mime_type: str = Field(default="application/json", alias="mimeType")


class MCPPromptArgument(BaseModel):
    """Single argument slot for an MCP prompt template."""

    name: str
    description: str
    required: bool = True


class MCPPromptSpec(BaseModel):
    """Prompt template descriptor exposed via MCP prompts/list."""

    name: str
    description: str
    arguments: list[MCPPromptArgument] = Field(default_factory=list)


class MCPToolResult(BaseModel):
    """Standard MCP tools/call response payload."""

    model_config = ConfigDict(populate_by_name=True)

    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: dict[str, Any] | None = Field(default=None, alias="structuredContent")
    is_error: bool = Field(default=False, alias="isError")


class MCPHostToolCall(BaseModel):
    """Audit record of one tool invocation executed by ConnoisseurMCPHost."""

    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False
    summary: str = ""


class MCPHostResponse(BaseModel):
    """End-to-end host output uniting discovered tools, resource reads, and citations."""

    query: str
    answer: str
    citations: list[str] = Field(default_factory=list)
    tool_calls: list[MCPHostToolCall] = Field(default_factory=list)
    resources_read: list[str] = Field(default_factory=list)
    discovered_tools: list[str] = Field(default_factory=list)
    stop_reason: MCPHostStopReason = "completed"
    circuit_breaker_state: CircuitState = "closed"


class _SearchCatalogArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    visual_query: str | None = None
    source_type: Literal["restaurant", "recipe"] | None = None
    location: str | None = None
    cuisine_or_style: str | None = None
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    max_price_range: int | None = Field(default=None, ge=1, le=5)
    fusion_method: Literal["weighted", "rrf"] = "weighted"
    alpha: float = Field(default=0.65, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=20)


class _GetRestaurantArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: int = Field(ge=1)


class _ListRecipesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cuisine: str | None = None
    limit: int = Field(default=10, ge=1, le=100)


class _RecommendSpecialistsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_message: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)


class _CatalogStatsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConnoisseurMCPServer:
    """JSON-RPC 2.0 MCP server exposing Connoisseur tools, resources, and prompts."""

    def __init__(
        self,
        store: RestaurantDataStore,
        index: MultimodalVectorIndex,
        orchestrator: MultiAgentOrchestrator | None = None,
        *,
        allowed_tools: set[str] | None = None,
        enforce_handshake: bool = True,
        server_name: str = "connoisseur-mcp",
        server_version: str = "1.0.0",
    ) -> None:
        self.store = store
        self.index = index
        self.orchestrator = orchestrator or MultiAgentOrchestrator(index)
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.enforce_handshake = enforce_handshake
        self.server_name = server_name
        self.server_version = server_version
        self._initialized = False

    def tool_specs(self) -> list[MCPToolSpec]:
        """Return schema specifications for all registered MCP tools."""
        return [
            MCPToolSpec(
                name="search_multimodal_catalog",
                description=(
                    "Run metadata-filtered multimodal vector search with weighted or RRF fusion "
                    "and cross-modal re-ranking across restaurants and recipes."
                ),
                input_schema=_SearchCatalogArgs.model_json_schema(),
            ),
            MCPToolSpec(
                name="get_restaurant_details",
                description=(
                    "Look up a structured restaurant record and its linked user reviews and "
                    "image captions by integer item_id."
                ),
                input_schema=_GetRestaurantArgs.model_json_schema(),
            ),
            MCPToolSpec(
                name="list_recipes_by_cuisine",
                description=(
                    "List stored recipes and their multimodal image captions, optionally "
                    "filtered by cuisine substring."
                ),
                input_schema=_ListRecipesArgs.model_json_schema(),
            ),
            MCPToolSpec(
                name="recommend_with_specialists",
                description=(
                    "Execute the four-role recommendation orchestrator (profiler, retriever, "
                    "critic, concierge) and return grounded citations plus step traces."
                ),
                input_schema=_RecommendSpecialistsArgs.model_json_schema(),
            ),
            MCPToolSpec(
                name="get_catalog_statistics",
                description=(
                    "Return inventory statistics across restaurants, recipes, reviews, "
                    "vector index dimensions, and registered recommendation role contracts."
                ),
                input_schema=_CatalogStatsArgs.model_json_schema(),
            ),
        ]

    def resource_specs(self) -> list[MCPResourceSpec]:
        """Return static MCP data resources."""
        return [
            MCPResourceSpec(
                uri="connoisseur://catalog/summary",
                name="Catalog Summary",
                description="Combined store inventory and multimodal vector index statistics.",
            ),
            MCPResourceSpec(
                uri="connoisseur://catalog/restaurants",
                name="Structured Restaurants",
                description="Structured restaurant JSON records loaded in the catalog store.",
            ),
            MCPResourceSpec(
                uri="connoisseur://catalog/recipes",
                name="Multimodal Recipes",
                description="Food recipe JSON records including image_description captions.",
            ),
            MCPResourceSpec(
                uri="connoisseur://roles/specs",
                name="Recommendation Role Specifications",
                description="Contracts for profiler, retriever, critic, and concierge roles.",
            ),
        ]

    def resource_templates(self) -> list[MCPResourceTemplate]:
        """Return parameterized URI templates for dynamic resource reads."""
        return [
            MCPResourceTemplate(
                uri_template="connoisseur://restaurants/{item_id}",
                name="Restaurant Record by ID",
                description="Structured restaurant record and linked reviews for item_id.",
            )
        ]

    def prompt_specs(self) -> list[MCPPromptSpec]:
        """Return registered MCP prompt templates."""
        return [
            MCPPromptSpec(
                name="culinary_concierge_brief",
                description="Prepare a structured dining recommendation prompt with dietary rules.",
                arguments=[
                    MCPPromptArgument(name="query", description="User dining request"),
                    MCPPromptArgument(
                        name="dietary_notes",
                        description="Optional comma-separated dietary notes",
                        required=False,
                    ),
                ],
            ),
            MCPPromptSpec(
                name="dish_visual_comparison",
                description="Compare visual dish plating cues across matching restaurants.",
                arguments=[
                    MCPPromptArgument(name="dish_query", description="Dish or visual style query"),
                    MCPPromptArgument(
                        name="location",
                        description="Optional city or neighborhood filter",
                        required=False,
                    ),
                ],
            ),
        ]

    def manifest(self) -> dict[str, Any]:
        """Return full inspectable server capability manifest."""
        return {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "serverInfo": {"name": self.server_name, "version": self.server_version},
            "tools": [spec.model_dump(by_alias=True) for spec in self.tool_specs()],
            "resources": [spec.model_dump(by_alias=True) for spec in self.resource_specs()],
            "resourceTemplates": [
                tpl.model_dump(by_alias=True) for tpl in self.resource_templates()
            ],
            "prompts": [spec.model_dump() for spec in self.prompt_specs()],
        }

    def _require_initialized(self) -> None:
        if self.enforce_handshake and not self._initialized:
            raise MCPProtocolError(
                NOT_INITIALIZED,
                "Server not initialized; invoke initialize before operational MCP requests.",
            )

    def _dispatch_tool(self, name: str, raw_arguments: dict[str, Any]) -> MCPToolResult:
        if self.allowed_tools is not None and name not in self.allowed_tools:
            raise MCPProtocolError(
                PERMISSION_DENIED,
                f"Tool '{name}' is blocked by server permission allowlist.",
            )

        try:
            if name == "search_multimodal_catalog":
                args = _SearchCatalogArgs.model_validate(raw_arguments)
                filters = MetadataFilter(
                    source_type=args.source_type,
                    location=args.location,
                    cuisine_or_style=args.cuisine_or_style,
                    min_rating=args.min_rating,
                    max_price_range=args.max_price_range,
                )
                hits = self.index.search_multimodal(
                    args.query,
                    visual_query=args.visual_query,
                    top_k=args.top_k,
                    filters=filters,
                    fusion_method=args.fusion_method,
                    alpha=args.alpha,
                    rerank=True,
                )
                payload = {
                    "hits": [hit.model_dump() for hit in hits],
                    "citations": [hit.doc_id for hit in hits],
                    "context": format_rag_context(hits),
                }
                return MCPToolResult(
                    content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    structured_content=payload,
                    is_error=False,
                )

            if name == "get_restaurant_details":
                args = _GetRestaurantArgs.model_validate(raw_arguments)
                restaurant = self.store.get_by_id(args.item_id)
                if restaurant is None:
                    err_payload = {"error": f"Restaurant {args.item_id} not found"}
                    return MCPToolResult(
                        content=[
                            {"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}
                        ],
                        structured_content=err_payload,
                        is_error=True,
                    )
                reviews = self.store.get_reviews_for_restaurant(args.item_id)
                payload = {
                    "restaurant": restaurant.to_record_dict(),
                    "reviews": [rev.to_record_dict() for rev in reviews],
                    "citations": [f"restaurant:{args.item_id}"],
                }
                return MCPToolResult(
                    content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    structured_content=payload,
                    is_error=False,
                )

            if name == "list_recipes_by_cuisine":
                args = _ListRecipesArgs.model_validate(raw_arguments)
                recipes = self.store.list_recipes(cuisine=args.cuisine)[: args.limit]
                payload = {
                    "recipes": [rec.to_record_dict() for rec in recipes],
                    "citations": [f"recipe:{rec.id}" for rec in recipes],
                }
                return MCPToolResult(
                    content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    structured_content=payload,
                    is_error=False,
                )

            if name == "recommend_with_specialists":
                args = _RecommendSpecialistsArgs.model_validate(raw_arguments)
                result = self.orchestrator.recommend(args.user_message, top_k=args.top_k)
                payload = {
                    "response_text": result.response_text,
                    "citations": result.citations,
                    "active_profile": result.active_profile.model_dump(),
                    "critique": result.critique.model_dump(),
                    "trace": [step.model_dump() for step in result.trace],
                    "iterations_used": result.iterations_used,
                }
                return MCPToolResult(
                    content=[{"type": "text", "text": result.response_text}],
                    structured_content=payload,
                    is_error=False,
                )

            if name == "get_catalog_statistics":
                _CatalogStatsArgs.model_validate(raw_arguments)
                payload = {
                    "store": self.store.summary_stats(),
                    "index": self.index.stats(),
                    "roles": [role.role_id for role in list_agent_roles()],
                }
                return MCPToolResult(
                    content=[{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                    structured_content=payload,
                    is_error=False,
                )
        except ValidationError as exc:
            raise MCPProtocolError(
                INVALID_PARAMS,
                f"Invalid arguments for tool '{name}': {exc}",
            ) from exc

        raise MCPProtocolError(INVALID_PARAMS, f"Unknown tool: {name}")

    def _read_resource_payload(self, uri: str) -> str:
        if uri == "connoisseur://catalog/summary":
            payload = {
                "store": self.store.summary_stats(),
                "index": self.index.stats(),
            }
            return json.dumps(payload, indent=2, ensure_ascii=False)

        if uri == "connoisseur://catalog/restaurants":
            payload = [item.to_record_dict() for item in self.store.list_restaurants()]
            return json.dumps(payload, indent=2, ensure_ascii=False)

        if uri == "connoisseur://catalog/recipes":
            payload = [rec.to_record_dict() for rec in self.store.list_recipes()]
            return json.dumps(payload, indent=2, ensure_ascii=False)

        if uri == "connoisseur://roles/specs":
            payload = [role.model_dump() for role in list_agent_roles()]
            return json.dumps(payload, indent=2, ensure_ascii=False)

        match = re.fullmatch(r"connoisseur://restaurants/(\d+)", uri)
        if match:
            item_id = int(match.group(1))
            restaurant = self.store.get_by_id(item_id)
            if restaurant is None:
                raise MCPProtocolError(INVALID_PARAMS, f"Restaurant {item_id} not found")
            reviews = self.store.get_reviews_for_restaurant(item_id)
            payload = {
                "restaurant": restaurant.to_record_dict(),
                "reviews": [rev.to_record_dict() for rev in reviews],
            }
            return json.dumps(payload, indent=2, ensure_ascii=False)

        raise MCPProtocolError(INVALID_PARAMS, f"Unknown resource URI: {uri}")

    def _get_prompt_payload(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "culinary_concierge_brief":
            query = str(arguments.get("query") or "").strip()
            if not query:
                raise MCPProtocolError(INVALID_PARAMS, "Prompt 'query' argument is required")
            dietary = str(arguments.get("dietary_notes") or "").strip()
            extra = f" Dietary notes: {dietary}." if dietary else ""
            return {
                "description": "Structured dining recommendation prompt",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Find grounded culinary matches for: {query}.{extra} "
                                "Cite each recommendation using its [doc_id]."
                            ),
                        },
                    }
                ],
            }

        if name == "dish_visual_comparison":
            dish_query = str(arguments.get("dish_query") or "").strip()
            if not dish_query:
                raise MCPProtocolError(INVALID_PARAMS, "Prompt 'dish_query' argument is required")
            loc = str(arguments.get("location") or "").strip()
            loc_suffix = f" in {loc}" if loc else ""
            return {
                "description": "Multimodal visual dish comparison prompt",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Compare dish plating and review captions for {dish_query}"
                                f"{loc_suffix} using multimodal retrieval evidence."
                            ),
                        },
                    }
                ],
            }

        raise MCPProtocolError(INVALID_PARAMS, f"Unknown prompt: {name}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a decoded JSON-RPC 2.0 request or notification dictionary."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": message.get("id") if isinstance(message, dict) else None,
                "error": {"code": INVALID_REQUEST, "message": "Invalid JSON-RPC 2.0 request"},
            }

        method = message.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": message.get("id"),
                "error": {"code": INVALID_REQUEST, "message": "Missing request method"},
            }

        is_notification = "id" not in message
        req_id = message.get("id")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": INVALID_PARAMS, "message": "Request params must be an object"},
            }

        try:
            if method == "initialize":
                self._initialized = True
                result: dict[str, Any] = {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                    "serverInfo": {"name": self.server_name, "version": self.server_version},
                }
            elif method == "notifications/initialized":
                self._initialized = True
                return None if is_notification else {"jsonrpc": "2.0", "id": req_id, "result": {}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                self._require_initialized()
                result = {"tools": [spec.model_dump(by_alias=True) for spec in self.tool_specs()]}
            elif method == "tools/call":
                self._require_initialized()
                tool_name = params.get("name")
                if not isinstance(tool_name, str) or not tool_name:
                    raise MCPProtocolError(INVALID_PARAMS, "Missing tool name")
                tool_args = params.get("arguments") or {}
                if not isinstance(tool_args, dict):
                    raise MCPProtocolError(INVALID_PARAMS, "Tool arguments must be an object")
                tool_result = self._dispatch_tool(tool_name, tool_args)
                result = tool_result.model_dump(by_alias=True)
            elif method == "resources/list":
                self._require_initialized()
                result = {
                    "resources": [spec.model_dump(by_alias=True) for spec in self.resource_specs()]
                }
            elif method == "resources/templates/list":
                self._require_initialized()
                result = {
                    "resourceTemplates": [
                        tpl.model_dump(by_alias=True) for tpl in self.resource_templates()
                    ]
                }
            elif method == "resources/read":
                self._require_initialized()
                uri = params.get("uri")
                if not isinstance(uri, str) or not uri:
                    raise MCPProtocolError(INVALID_PARAMS, "Missing resource uri")
                text_body = self._read_resource_payload(uri)
                result = {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": "application/json",
                            "text": text_body,
                        }
                    ]
                }
            elif method == "prompts/list":
                self._require_initialized()
                result = {"prompts": [spec.model_dump() for spec in self.prompt_specs()]}
            elif method == "prompts/get":
                self._require_initialized()
                prompt_name = params.get("name")
                if not isinstance(prompt_name, str) or not prompt_name:
                    raise MCPProtocolError(INVALID_PARAMS, "Missing prompt name")
                prompt_args = params.get("arguments") or {}
                if not isinstance(prompt_args, dict):
                    raise MCPProtocolError(INVALID_PARAMS, "Prompt arguments must be an object")
                result = self._get_prompt_payload(prompt_name, prompt_args)
            else:
                raise MCPProtocolError(METHOD_NOT_FOUND, f"Method not found: {method}")
        except MCPProtocolError as exc:
            if is_notification:
                return None
            err_obj: dict[str, Any] = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                err_obj["data"] = exc.data
            return {"jsonrpc": "2.0", "id": req_id, "error": err_obj}
        except Exception as exc:  # noqa: BLE001
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": INTERNAL_ERROR, "message": str(exc)},
            }

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def handle_json_line(self, raw_line: str) -> str | None:
        """Decode a single JSON-RPC line and serialize any response as compact JSON."""
        try:
            decoded = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": PARSE_ERROR, "message": f"Parse error: {exc}"},
                },
                ensure_ascii=False,
            )

        response = self.handle_message(decoded)
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False)

    def serve_stdio(
        self,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
    ) -> None:
        """Serve line-delimited JSON-RPC 2.0 MCP requests over standard streams."""
        in_io = input_stream or sys.stdin
        out_io = output_stream or sys.stdout
        for raw_line in in_io:
            stripped = raw_line.strip()
            if not stripped:
                continue
            reply = self.handle_json_line(stripped)
            if reply is not None:
                out_io.write(reply + "\n")
                out_io.flush()


class InMemoryMCPTransport:
    """In-process JSON-RPC transport serializing every call over wire encoding."""

    def __init__(self, server: ConnoisseurMCPServer) -> None:
        self.server = server

    def send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Encode request as JSON, pass through server.handle_json_line, and decode reply."""
        wire_line = json.dumps(payload, ensure_ascii=False)
        reply_line = self.server.handle_json_line(wire_line)
        if reply_line is None:
            return None
        return json.loads(reply_line)

    def close(self) -> None:
        """No-op close hook matching transport contract."""


class StdioSubprocessMCPTransport:
    """Subprocess stdin/stdout JSON-RPC 2.0 MCP transport with bounded read timeouts."""

    def __init__(
        self,
        command: Sequence[str],
        cwd: str | Path | None = None,
        read_timeout: float = 10.0,
    ) -> None:
        self.command = list(command)
        self.cwd = str(cwd) if cwd is not None else None
        self.read_timeout = read_timeout
        self._proc: subprocess.Popen[str] | None = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is None:
            self._proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=self.cwd,
            )
        return self._proc

    def send(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Write one JSON-RPC line to child stdin and read response if request has id."""
        proc = self._ensure_started()
        assert proc.stdin is not None
        assert proc.stdout is not None

        if proc.poll() is not None:
            stderr_txt = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"MCP stdio server exited early ({proc.returncode}): {stderr_txt}")

        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

        if "id" not in payload:
            return None

        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        try:
            events = selector.select(timeout=self.read_timeout)
        finally:
            selector.close()

        if not events:
            raise TimeoutError(
                f"Timed out after {self.read_timeout}s waiting for MCP stdio response"
            )

        reply_line = proc.stdout.readline()
        if not reply_line:
            stderr_txt = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"MCP stdio server closed stdout unexpectedly: {stderr_txt}")
        return json.loads(reply_line)

    def close(self) -> None:
        """Terminate child MCP server subprocess cleanly."""
        if self._proc is None:
            return
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None


class ConnoisseurMCPClient:
    """Typed JSON-RPC 2.0 MCP client supporting in-memory and stdio transports."""

    def __init__(self, transport: InMemoryMCPTransport | StdioSubprocessMCPTransport) -> None:
        self.transport = transport
        self._next_id = 1
        self.server_info: dict[str, Any] = {}
        self.protocol_version: str | None = None

    def __enter__(self) -> ConnoisseurMCPClient:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        response = self.transport.send(payload)
        if response is None:
            raise MCPProtocolError(INTERNAL_ERROR, f"Empty response for MCP request '{method}'")
        if "error" in response:
            err = response["error"]
            raise MCPProtocolError(
                int(err.get("code", INTERNAL_ERROR)),
                str(err.get("message", "Unknown MCP error")),
                data=err.get("data"),
            )
        return dict(response.get("result") or {})

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.transport.send(payload)

    def connect(self) -> dict[str, Any]:
        """Run initialize handshake and send notifications/initialized."""
        result = self._request(
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "connoisseur-mcp-client", "version": "1.0.0"},
            },
        )
        self.protocol_version = result.get("protocolVersion")
        self.server_info = dict(result.get("serverInfo") or {})
        self._notify("notifications/initialized")
        return result

    def ping(self) -> dict[str, Any]:
        """Verify server liveness."""
        return self._request("ping")

    def list_tools(self) -> list[MCPToolSpec]:
        """Discover available MCP tools."""
        result = self._request("tools/list")
        return [MCPToolSpec.model_validate(item) for item in result.get("tools", [])]

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> MCPToolResult:
        """Invoke a named MCP tool with schema-checked arguments."""
        result = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        return MCPToolResult.model_validate(result)

    def list_resources(self) -> list[MCPResourceSpec]:
        """List static MCP resources."""
        result = self._request("resources/list")
        return [MCPResourceSpec.model_validate(item) for item in result.get("resources", [])]

    def list_resource_templates(self) -> list[MCPResourceTemplate]:
        """List parameterized MCP resource URI templates."""
        result = self._request("resources/templates/list")
        return [
            MCPResourceTemplate.model_validate(item)
            for item in result.get("resourceTemplates", [])
        ]

    def read_resource(self, uri: str) -> str:
        """Read JSON/text content from a static or templated MCP resource URI."""
        result = self._request("resources/read", {"uri": uri})
        contents = result.get("contents", [])
        if not contents:
            raise MCPProtocolError(INTERNAL_ERROR, f"Resource '{uri}' returned empty contents")
        return str(contents[0].get("text", ""))

    def list_prompts(self) -> list[MCPPromptSpec]:
        """List prompt templates exposed by the MCP server."""
        result = self._request("prompts/list")
        return [MCPPromptSpec.model_validate(item) for item in result.get("prompts", [])]

    def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Render a parameterized MCP prompt template."""
        return self._request("prompts/get", {"name": name, "arguments": arguments or {}})

    def close(self) -> None:
        """Close underlying transport cleanly."""
        self.transport.close()


class ConnoisseurMCPHost:
    """LLM-based MCP host unifying tool discovery, RAG search, and specialist orchestration."""

    def __init__(
        self,
        client: ConnoisseurMCPClient,
        *,
        llm_fn: TextLLMProtocol | None = None,
        use_llm: bool = False,
        max_tool_calls: int = 3,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls must be >= 1")
        self.client = client
        self._llm_fn = llm_fn
        self._use_llm = use_llm
        self.max_tool_calls = max_tool_calls
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

    def _plan_steps(
        self,
        query: str,
        discovered_tools: list[str],
        top_k: int,
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[str], bool, bool]:
        if self._use_llm and self._llm_fn is not None and self.circuit_breaker.allow_request():
            sys_msg = (
                "Plan bounded MCP tool invocations as JSON: "
                '{"steps": [{"tool": "<tool_name>", "arguments": {...}}]}. '
                f"Available tools: {', '.join(discovered_tools)}. Return at most "
                f"{self.max_tool_calls} step(s)."
            )
            try:
                raw = self._llm_fn(sys_msg, query).strip()
                parsed = json.loads(raw)
                raw_steps = parsed.get("steps", [])
                deduped: list[tuple[str, dict[str, Any]]] = []
                seen_calls: set[tuple[str, str]] = set()
                skipped_duplicate = False
                for step in raw_steps:
                    tool_name = str(step.get("tool", ""))
                    args = step.get("arguments") or {}
                    if tool_name in discovered_tools and isinstance(args, dict):
                        call_key = (tool_name, json.dumps(args, sort_keys=True))
                        if call_key in seen_calls:
                            skipped_duplicate = True
                            continue
                        seen_calls.add(call_key)
                        deduped.append((tool_name, args))
                if deduped:
                    self.circuit_breaker.record_success()
                    was_capped = len(deduped) > self.max_tool_calls
                    return (
                        deduped[: self.max_tool_calls],
                        [],
                        was_capped,
                        skipped_duplicate,
                    )
            except Exception:  # noqa: BLE001
                self.circuit_breaker.record_failure()

        det_steps, resources_to_read = self._deterministic_plan(
            query, discovered_tools, top_k=top_k
        )
        return det_steps, resources_to_read, False, False

    def _deterministic_plan(
        self,
        query: str,
        discovered_tools: list[str],
        *,
        top_k: int,
    ) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
        lower = query.lower()
        steps: list[tuple[str, dict[str, Any]]] = []
        resources_to_read: list[str] = []

        if any(
            kw in lower
            for kw in ("how many", "statistics", "stats", "catalog summary", "inventory")
        ):
            resources_to_read.append("connoisseur://catalog/summary")
            if "get_catalog_statistics" in discovered_tools:
                steps.append(("get_catalog_statistics", {}))
            return steps[: self.max_tool_calls], resources_to_read

        id_match = re.search(r"\b(1\d{6})\b", query)
        if id_match:
            item_id = int(id_match.group(1))
            if "get_restaurant_details" in discovered_tools:
                steps.append(("get_restaurant_details", {"item_id": item_id}))
            return steps[: self.max_tool_calls], resources_to_read

        if "recipe" in lower and not any(
            kw in lower for kw in ("recommend", "restaurant", "dining", "spot")
        ):
            cuisine: str | None = None
            for candidate in ("italian", "mexican", "californian"):
                if candidate in lower:
                    cuisine = candidate
                    break
            if "list_recipes_by_cuisine" in discovered_tools:
                args: dict[str, Any] = {"limit": max(top_k, 5)}
                if cuisine:
                    args["cuisine"] = cuisine
                steps.append(("list_recipes_by_cuisine", args))
                return steps[: self.max_tool_calls], resources_to_read

        if "raw search" in lower or "vector hits" in lower:
            if "search_multimodal_catalog" in discovered_tools:
                steps.append(("search_multimodal_catalog", {"query": query, "top_k": top_k}))
            return steps[: self.max_tool_calls], resources_to_read

        if "recommend_with_specialists" in discovered_tools:
            steps.append(("recommend_with_specialists", {"user_message": query, "top_k": top_k}))
        elif "search_multimodal_catalog" in discovered_tools:
            steps.append(("search_multimodal_catalog", {"query": query, "top_k": top_k}))
        return steps[: self.max_tool_calls], resources_to_read

    def ask(self, query: str, *, top_k: int = 3) -> MCPHostResponse:
        """Discover server capabilities, execute bounded MCP calls, and synthesize answer."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("query must not be empty")

        specs = self.client.list_tools()
        discovered_tools = [spec.name for spec in specs]
        planned_steps, resources_to_read, was_capped, skipped_duplicate = self._plan_steps(
            cleaned, discovered_tools, top_k=top_k
        )

        resources_read: list[str] = []
        resource_notes: list[str] = []
        for uri in resources_to_read:
            try:
                content = self.client.read_resource(uri)
                resources_read.append(uri)
                resource_notes.append(f"Resource {uri}: {content}")
            except MCPProtocolError as exc:
                resource_notes.append(f"Resource {uri} error: {exc.message}")

        tool_calls: list[MCPHostToolCall] = []
        citations: list[str] = []
        answer_sections: list[str] = []
        seen_runtime_calls: set[tuple[str, str]] = set()

        for tool_name, arguments in planned_steps[: self.max_tool_calls]:
            call_key = (tool_name, json.dumps(arguments, sort_keys=True))
            if call_key in seen_runtime_calls:
                skipped_duplicate = True
                continue
            seen_runtime_calls.add(call_key)
            try:
                result = self.client.call_tool(tool_name, arguments)
            except MCPProtocolError as exc:
                tool_calls.append(
                    MCPHostToolCall(
                        tool_name=tool_name,
                        arguments=arguments,
                        is_error=True,
                        summary=exc.message,
                    )
                )
                continue

            structured = result.structured_content or {}
            for cit in structured.get("citations", []):
                if cit not in citations:
                    citations.append(cit)

            text_out = (
                str(result.content[0].get("text", ""))
                if result.content
                else json.dumps(structured, ensure_ascii=False)
            )
            summary = self._summarize_tool_output(tool_name, structured, text_out)
            tool_calls.append(
                MCPHostToolCall(
                    tool_name=tool_name,
                    arguments=arguments,
                    is_error=result.is_error,
                    summary=summary,
                )
            )
            answer_sections.append(summary)

        if not answer_sections and resource_notes:
            answer_sections.extend(resource_notes)
        elif not answer_sections:
            answer_sections.append(
                "No MCP tools succeeded for this query. Check server permissions and inputs."
            )

        answer = "\n\n".join(answer_sections)
        if (
            self._use_llm
            and self._llm_fn is not None
            and answer_sections
            and self.circuit_breaker.allow_request()
        ):
            synth_sys = (
                "Summarize the verified MCP tool outputs below for the user. Preserve every "
                "[doc_id] citation intact."
            )
            try:
                llm_answer = self._llm_fn(synth_sys, f"Query: {cleaned}\n\n{answer}").strip()
                if llm_answer and (not citations or any(f"[{c}]" in llm_answer for c in citations)):
                    self.circuit_breaker.record_success()
                    answer = llm_answer
            except Exception:  # noqa: BLE001
                self.circuit_breaker.record_failure()

        if tool_calls and all(tc.is_error for tc in tool_calls):
            stop_reason: MCPHostStopReason = "all_tools_failed"
        elif was_capped:
            stop_reason = "max_tool_calls_capped"
        elif skipped_duplicate:
            stop_reason = "duplicate_call_skipped"
        else:
            stop_reason = "completed"

        return MCPHostResponse(
            query=cleaned,
            answer=answer,
            citations=citations,
            tool_calls=tool_calls,
            resources_read=resources_read,
            discovered_tools=discovered_tools,
            stop_reason=stop_reason,
            circuit_breaker_state=self.circuit_breaker.state,
        )

    def _summarize_tool_output(
        self,
        tool_name: str,
        structured: dict[str, Any],
        fallback_text: str,
    ) -> str:
        if tool_name == "recommend_with_specialists" and structured.get("response_text"):
            return str(structured["response_text"])
        if tool_name == "search_multimodal_catalog" and structured.get("context"):
            return str(structured["context"])
        if tool_name == "get_restaurant_details":
            if "error" in structured:
                return str(structured["error"])
            rest = structured.get("restaurant", {})
            reviews = structured.get("reviews", [])
            item_id = rest.get("itemId")
            return (
                f"[restaurant:{item_id}] {rest.get('name')} in {rest.get('location')} "
                f"({rest.get('food_style')}, rating={rest.get('rating')}, "
                f"price={'$' * int(rest.get('price_range') or 1)}). "
                f"Linked reviews: {len(reviews)}."
            )
        if tool_name == "list_recipes_by_cuisine":
            recipes = structured.get("recipes", [])
            if not recipes:
                return "No matching recipes found."
            lines = [
                f"- [recipe:{r['id']}] {r['name']} ({r['cuisine']}): "
                f"{r.get('image_description') or 'No visual caption'}"
                for r in recipes
            ]
            return "Matching recipes:\n" + "\n".join(lines)
        if tool_name == "get_catalog_statistics":
            store_stats = structured.get("store", {})
            idx_stats = structured.get("index", {})
            return (
                f"Catalog inventory: {store_stats.get('restaurant_count', 0)} restaurant(s), "
                f"{store_stats.get('recipe_count', 0)} recipe(s), "
                f"{store_stats.get('review_count', 0)} review(s); "
                f"vector index holds {idx_stats.get('total_documents', 0)} document(s) "
                f"(dim={idx_stats.get('embedding_dim', 0)})."
            )
        return fallback_text
