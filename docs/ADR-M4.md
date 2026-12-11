# Architecture Decision Record: Module 4 (Integrate Agents, RAG, and Tools with MCP)

**Milestone:** `M4` (`v0.4.0`) | **Issue:** `#4` | **Scope:** Lessons `L1`, `L2`, `L3` | **Status:** Proposed for PR review

---

## 1. Rubric Checklist Traceability

| Course Lesson & Requirement | Module Implementation | Automated Offline Verification |
|---|---|---|
| **L1 · Organize Tools and Data in an MCP Server** (JSON-RPC 2.0 server, tools, static resources, dynamic URI templates, prompt templates, permission allowlist) | [`ConnoisseurMCPServer`](../src/connoisseur/mcp.py), [`MCPToolSpec`](../src/connoisseur/mcp.py), [`MCPResourceSpec`](../src/connoisseur/mcp.py), [`MCPResourceTemplate`](../src/connoisseur/mcp.py), [`MCPPromptSpec`](../src/connoisseur/mcp.py), [`MCPToolResult`](../src/connoisseur/mcp.py) | `test_mcp_server_enforces_handshake_and_jsonrpc_errors`, `test_mcp_server_manifest_capabilities_and_permission_allowlist` |
| **L2 · Implement an MCP Client for Server Communication** (handshake lifecycle `initialize` -> `notifications/initialized`, discovery & invocations over wire-encoded in-memory and subprocess stdio transports) | [`ConnoisseurMCPClient`](../src/connoisseur/mcp.py), [`InMemoryMCPTransport`](../src/connoisseur/mcp.py), [`StdioSubprocessMCPTransport`](../src/connoisseur/mcp.py), [`MCPProtocolError`](../src/connoisseur/mcp.py) | `test_mcp_client_in_memory_exercises_all_tools_resources_and_prompts`, `test_mcp_stdio_subprocess_transport_end_to_end` |
| **L3 · Design an LLM-Based MCP Host** (dynamic tool discovery, bounded `max_tool_calls` planner + deterministic routing, grounded citation audit, `mcp-server` & `mcp-ask` CLI subcommands) | [`ConnoisseurMCPHost`](../src/connoisseur/mcp.py), [`MCPHostToolCall`](../src/connoisseur/mcp.py), [`MCPHostResponse`](../src/connoisseur/mcp.py), [`main`](../src/connoisseur/cli.py) | `test_mcp_host_deterministic_routing_and_custom_llm_cap`, `test_mcp_host_records_permission_error_gracefully_and_cli_commands` |

---

## 2. Data and Control Flow Diagram

```text
[User Prompt / connoisseur mcp-ask]
  |
  v
[ConnoisseurMCPHost (L3)]
  |-- 1. Discovery: tools/list --------------------------+
  |-- 2. Planning: LLM planner (or deterministic router) |
  |      capped at max_tool_calls (default 3)            |
  v                                                      v
[ConnoisseurMCPClient (L2)] <--- JSON-RPC 2.0 ---> [Transport Layer]
  |-- initialize + notifications/initialized           |-- InMemoryMCPTransport
  |-- ping / resources/read / prompts/get              |-- StdioSubprocessMCPTransport
  |-- tools/call (tool name + JSON args)                   (select()-bounded read_timeout)
  |                                                        |
  v                                                        v
[MCPHostResponse]                                  [ConnoisseurMCPServer (L1)]
  |-- answer + citations [doc_id]                    |-- Handshake guard (NOT_INITIALIZED -32002)
  |-- discovered_tools + resources_read              |-- allowed_tools allowlist (PERMISSION_DENIED -32001)
  |-- MCPHostToolCall audit trail                    |-- Pydantic extra="forbid" arg schemas (-32602)
                                                     |-- Dispatches to M1 Store / M2 RAG / M3 Orchestrator
```

---

## 3. Key Architectural Decisions and Trade-Offs

| Decision | Alternative Considered | Rationale | Trade-Off |
|---|---|---|---|
| **Zero-dependency JSON-RPC 2.0 protocol core** | Adding heavy third-party framework runtime dependencies inside core library paths | Keeps package installation lightweight, maintains 100% Python 3.11+ standard-library portability over stdio and in-memory transports, and avoids transitive dependency drift. | Only the core MCP subset needed here (`initialize`, `ping`, `tools/*`, `resources/*`, `prompts/*`) is implemented rather than full SSE/WebSocket transports. |
| **Dual wire-serialized `InMemoryMCPTransport` & `StdioSubprocessMCPTransport`** | Calling server Python methods directly in tests or relying solely on subprocess IPC | Passing every in-memory request through JSON encode/decode exercises the same protocol serializer and error handling path while subprocess stdio verifies full `connoisseur mcp-server` process isolation. | Subprocess startup adds a brief Python interpreter initialization cost compared with in-memory calls. |
| **Strict Pydantic argument models with `ConfigDict(extra="forbid")`** | Permissive dictionary `**kwargs` unpacking inside handlers | Rejects typos, unknown fields, and out-of-range inputs with standard JSON-RPC `-32602` (`INVALID_PARAMS`) before touching the store, vector index, or orchestrator. | Adding new optional tool parameters requires updating both the tool schema dictionary and its paired Pydantic argument model. |
| **Server-side `allowed_tools` allowlist + explicit `enforce_handshake` state machine** | Client-side tool filtering only | Enforces least-privilege authorization at the server boundary (`PERMISSION_DENIED = -32001`) and rejects pre-initialization operational calls (`NOT_INITIALIZED = -32002`). | Restricted clients receive explicit JSON-RPC permission errors rather than silent omissions if they invoke blocked tools. |
| **Bounded `ConnoisseurMCPHost` (`max_tool_calls`, deterministic fallback, citation audit)** | Unbounded ReAct-style tool loop | Guarantees predictable execution bounds, runs identically in `--mock` offline CI or live watsonx.ai mode, and preserves every `[doc_id]` citation inside `MCPHostResponse`. | Complex multi-hop prompts needing more than `max_tool_calls` steps require increasing `--max-tool-calls` explicitly. |

---

## 4. Failure Modes and Guardrails

1. **Operational Calls Before Handshake:** Calling `tools/*`, `resources/*`, or `prompts/*` before `initialize` triggers JSON-RPC error `-32002` (`NOT_INITIALIZED`) when `enforce_handshake=True`.
2. **Unauthorized Tool Invocation:** Restricting `ConnoisseurMCPServer(allowed_tools=...)` rejects blocked tools with `-32001` (`PERMISSION_DENIED`); `ConnoisseurMCPHost` captures the error cleanly inside `MCPHostToolCall(is_error=True)` and surfaces any resource context instead of crashing.
3. **Malformed JSON-RPC & Invalid Arguments:** Bad JSON strings return `-32700` (`PARSE_ERROR`), missing `jsonrpc: "2.0"` returns `-32600` (`INVALID_REQUEST`), unknown methods return `-32601` (`METHOD_NOT_FOUND`), and extra or out-of-bounds tool arguments raise `-32602` (`INVALID_PARAMS`).
4. **Hung or Crashed Stdio Subprocesses:** `StdioSubprocessMCPTransport` monitors child stdout via `selectors.DefaultSelector` with an explicit `read_timeout`, surfaces stderr diagnostics if a child exits early, and terminates/kills child processes cleanly inside `close()`.
5. **Runaway Host Planning or Dropped Citations:** `ConnoisseurMCPHost` caps tool execution at `max_tool_calls` (minimum `1`) and discards live LLM synthesis if verified `[doc_id]` citations from tool outputs are omitted.

---

## 5. Local Verification Commands

Run these three commands from your local macOS checkout (`~/dev/ibm_rag_c10_connoisseur`, preserving local `.venv`, `.env`, and downloaded `data/raw/`):

```bash
# 1. Sync main or feature branch cleanly while keeping ignored local artifacts intact
git fetch origin && git status -sb

# 2. Verify Ruff lint and all 49 offline Modules 1-4 unit, stdio, and governance tests
.venv/bin/ruff check src tests scripts && .venv/bin/pytest -v

# 3. Inspect the MCP capability manifest and query the MCP host in offline mock mode
.venv/bin/connoisseur mcp-server --restaurants data/processed/sample_restaurants.json --inspect --mock && \
.venv/bin/connoisseur mcp-ask --restaurants data/processed/sample_restaurants.json --query "Recommend a Baja seafood restaurant in Santa Monica" --show-tools --mock
```

*(Note: when `--index` points to a nonexistent path, `mcp-server` and `mcp-ask` automatically construct the in-memory `MultimodalVectorIndex` from the `--restaurants`, `--recipes`, and `--reviews` JSON inputs.)*

---

## 6. Enterprise Banking Architecture Talking Points

1. **Tool Governance and Least-Privilege Allowlists Across Domain Microservices:**
   "In Module 4, `ConnoisseurMCPServer` isolates capability exposure behind an explicit handshake gate (`NOT_INITIALIZED`), a per-server `allowed_tools` allowlist (`PERMISSION_DENIED`), and `extra="forbid"` Pydantic argument checks (`INVALID_PARAMS`). In enterprise banking assistants, different advisory tiers (read-only teller lookup vs. wealth concierge vs. customer-facing chat) connect over the same protocol while enforcing strict capability scoping at the server boundary."
2. **Protocol Transport Decoupling for Auditability and Zero-Trust Deployment:**
   "By testing identical wire JSON-RPC payloads across `InMemoryMCPTransport` and isolated `StdioSubprocessMCPTransport` child processes with bounded `select()` timeouts, business logic stays independent of transport hosting. Financial institutions can deploy sensitive risk or customer-profile tools in isolated processes or containers without rewriting assistant orchestration logic."
3. **Bounded Host Planning with Grounded Tool-Call Audit Trails:**
   "`ConnoisseurMCPHost` separates capability discovery (`tools/list`), bounded invocation (`max_tool_calls`), and citation-checked synthesis, emitting structured `MCPHostToolCall` and `resources_read` audit records for every answer. Regulated financial workflows rely on that exact structured telemetry so model behavior remains cost-capped, reproducible, and reviewable."
