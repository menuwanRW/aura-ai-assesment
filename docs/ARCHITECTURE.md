# Architecture

## 1. System context
```mermaid
flowchart LR
  U[User: viewer / analyst / admin] --> UI[Streamlit UI<br/>chat + Agent Activity panel]
  UI -- "JWT, SSE stream" --> API[FastAPI async API<br/>auth - token bucket - validation]
  API --> G[LangGraph multi-agent graph]
  G --> LLM[(LLM: Claude Sonnet / Haiku<br/>fallback chain)]
  G --> R[Hybrid retriever<br/>dense + sparse + rerank]
  R --> P[(Pinecone<br/>namespace per department<br/>metadata filters)]
  R -. "failure: degrade" .-> L[(Local hybrid index)]
  G --> T[Tool registry<br/>RBAC + validation + approval + timeout]
  T --> M[MCP server<br/>employees - services - incidents]
  T --> A[Python analysis tool]
  G --> MEM[(Memory: session + long-term)]
  G -. traces .-> LS[LangSmith]
  API -. traces / feedback .-> LS
```

## 2. LangGraph topology
```mermaid
flowchart TD
  S([START]) --> GI[guard_input]
  GI -- blocked --> FIN[finalize]
  GI --> LM[load_memory] --> SUP[supervisor<br/>intent - decomposition - routing]
  SUP --> RT{{router: next_hop}}
  RT --> RA[retrieval_agent<br/>hybrid RAG + filter relaxation]
  RT --> RS[research_agent<br/>RLM recursive exploration]
  RT --> TA[tool_agent<br/>MCP - analysis - search]
  TA -- "write tool" --> HI[hitl_approval<br/>interrupt]
  RA --> RT
  RS --> RT
  TA --> RT
  HI --> RT
  RT --> RESP[response_agent<br/>streams draft]
  RESP --> V[validator<br/>citations - leak - PII - brand]
  V -- "retry once" --> RESP
  V --> MU[memory_update] --> FIN --> E([END])
```
The supervisor emits an ordered `plan` (e.g. `["research","tools"]`); after each worker the router chooses the next step. Workers never call each other, they only read/write `AgentState`.

## 3. RLM flow (Recursive Language Model)
1. `research_agent` gives the model only a **catalog summary** (counts by department/type/date, no text).
2. The model writes a short **Python plan** (`search`, `batches`, `llm_map`, `ask_sub`, `count_by`, `FINAL`).
3. The plan is AST-validated and executed in a restricted sandbox (no imports/while/dunder; budgets for depth, LLM calls, searches; timeout).
4. `search` returns targeted chunks (RBAC-filtered, injection-sanitised); `llm_map` is a **sub-agent over one batch** (bounded context).
5. `ask_sub` **recurses** into the same runner for a narrower question (per department) when a pass is too large.
6. Partial results are aggregated bottom-up; every consulted document is returned as evidence so citations can be validated.
If the planner is unavailable or its plan is rejected, a deterministic fallback plan with the same shape runs.

## 4. RBAC matrix
| | Viewer | Analyst | Admin |
|---|---|---|---|
| Chat, knowledge search | yes | yes | yes |
| Python analytics tool | no | yes | yes |
| MCP read tools (directory, catalog, incidents) | no | yes | yes |
| Admin tools (create ticket, reindex) | no | no | yes + **human approval** |
| Document clearance | public, internal | + confidential | + restricted |

Enforced in four places: (1) tools shown to the LLM are role-filtered, (2) the registry re-checks every call, (3) the vector query carries `access_level $in [...]`, (4) memory stores document ids only.

## 5. Failure handling ("butterfly effect" containment)
| Failure | Behaviour |
|---|---|
| LLM error | primary -> fallback model; if both fail: supervisor default route, extractive answer from evidence |
| Pinecone / embedding failure | automatic fallback to local hybrid index, flagged `degraded` in UI and answer |
| MCP crash / timeout | structured tool error recorded in state; answer states the limitation |
| Any agent exception | caught by `agent_node`: error appended to state, plan advances, graph continues |
| No evidence | response agent refuses to improvise (deterministic "not found" message) |
| Bad LLM output | validator strips fake citations, retries once, else delivers sanitised answer / safe fallback |
