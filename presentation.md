# Agentic AI Workshop: Tool Calling, MCP & Multi-Agent Architectures
> **Hands-on Progression:** `06-campus-vehicle-tracker.py` → `campus_mcp_server.py` + `07-campus-tools-mcp.py` → `08-campus-multi-agent.py`

---

### From Single-Agent Flows to Multi-Agent Campus Security Operations

**What we will cover & demonstrate live:**
1. **Tool Calling** — Giving agents autonomy to invoke vision, RAG, and memory on demand
2. **Model Context Protocol (MCP)** — Decoupling external databases and gate hardware via a standard protocol
3. **Multi-Agent Architectures** — Splitting responsibilities across least-privilege specialist agents
4. **Agent Collaboration & Communication** — Typed handoffs, shared memory, and peer questioning
5. **Sequential vs. Hierarchical Processes** — Fixed assembly lines vs. dynamic manager routing
6. **Task Delegation & Coordination** — Coordinating edge cases (OCR errors & unregistered vehicles)

> **Speaker Notes:** Emphasize that we are keeping the exact same domain (university main gate cameras `motorcycle01.jpg` / `motorcycle02.jpg`, SQLite `campus_vehicles.db`, Moondream vision + Gemini 2.5 Flash) so the audience can focus 100% on architectural upgrades rather than learning a new problem.

---

## Where We Started — Baseline (`06-campus-vehicle-tracker.py`)
### What `06` Already Does Well—and Where It Hits Limits

- **Baseline capabilities:** CrewAI `Flow` (`@start`, `@listen`, `@router`), Pydantic state, SQLite logs, CrewAI `Memory`, and Gemini-embedding RAG.
- **Architectural limits in `06`:**
  - Python hardcodes *every* call to Moondream, SQLite, and RAG.
  - Only **one** CrewAI `Agent` (`Campus Gate Vehicle Investigator`), and it has **zero tools**—everything is pasted into its prompt.
  - Database and gate logic are tightly coupled inside one monolithic script.
  - No policy enforcement, no barrier control, and no escalation path for unregistered visitors.

```mermaid
flowchart LR
    Img[Gate Image] --> MD[Moondream OCR]
    MD --> DB{Hardcoded SQLite Lookup}
    DB -- Exact --> Log[Python Logs Event]
    DB -- Miss --> RAG[Python Vision + RAG] --> A1[Single Tool-less Agent] --> Log
```

> **Speaker Notes:** Frame the transition cleanly: "In `06`, Python was the brain and the LLM was a helper function. In `07` and `08`, we promote agents to active tool-users and collaborators."

---

## Part 1 — Tool Calling (`07-campus-tools-mcp.py`)
### Turning Hardcoded Python Functions into Agent Tools

- Using CrewAI's `@tool` decorator, we expose in-process capabilities with clear docstrings and typed arguments:
  - `describe_vehicle_vision(image_path, position_hint)` — queries Moondream **only when needed**
  - `rag_search_registry(query, top_k)` — semantic vector search over registered vehicles
  - `check_ocr_memory(raw_plate)` / `save_ocr_correction_tool(...)` — learns recurring OCR typos
- **Key shift:** Instead of Python running `if/else` branches, the LLM inspects tool results and decides the next tool call at runtime.
  - Clean plate → skips Moondream visual inspection & RAG entirely.
  - Noisy plate → checks OCR memory, inspects image, runs RAG, and saves the fix.

> **Speaker Notes:** Point out how docstrings act as the "API documentation for the LLM"—a clear docstring like *"Use this ONLY when exact plate lookup fails"* directly controls cost and latency.

---

## Part 2 — Model Context Protocol (MCP) (`campus_mcp_server.py`)
### Standardizing External Service & Hardware Boundaries

- **Why MCP?**
  - Without MCP, every agent framework requires custom database/API wrapper code.
  - With MCP, we wrap our campus backend once in a standalone `campus_mcp_server.py` (over `stdio` transport) and connect CrewAI via `MCPServerStdio`.
- **What `campus_mcp_server.py` exposes:**
  - **MCP Tools:** `lookup_plate`, `get_last_gate_event`, `get_campus_gate_policy`, `log_gate_event`, `operate_gate_barrier`, `send_security_alert`
  - **MCP Resource:** `campus://policy/gate-rules`

| Local `@tool` (In-Process) | MCP Tool (`campus_mcp_server.py`) |
|---|---|
| Tightly bound to the Python script | Runs as an independent process/service |
| Best for local compute (RAG index, custom helpers) | Best for shared backends, DBs, and hardware |
| Only usable by this script | Reusable by CrewAI, IDEs, or any MCP client |

> **Speaker Notes:** Highlight the `🔌 MCP Connection` banner CrewAI prints at runtime—it proves the agent dynamically discovers the tool schemas from `campus_mcp_server.py` over JSON-RPC stdio.

---

## Live Demo #1 — Tool Calling + MCP (`07-campus-tools-mcp.py`)
### Watch One Agent Choose Between Local Tools and MCP Tools

**Command to run:**
```bash
.venv/bin/python 07-campus-tools-mcp.py \
  --single-capture --simulate-ocr-error --inject-unknown-plate --reset-db
```

**What to point out live in the terminal:**
1. **MCP Discovery:** CrewAI connects to `campus_mcp_server.py` and discovers all 6 MCP tools.
2. **Adaptive Tool Calling:**
   - Agent calls MCP `lookup_plate` first.
   - On miss/OCR noise, it calls local `check_ocr_memory` → `describe_vehicle_vision` → `rag_search_registry`.
3. **Policy Execution via MCP:**
   - Registered match → MCP `log_gate_event` + `operate_gate_barrier("OPEN")`.
   - Unregistered `MH12ZZ9999` → MCP `operate_gate_barrier("HOLD")` + `send_security_alert("HIGH")`.

> **Speaker Notes:** Pause at the summary table at the end (`GATE LOGS`, `BARRIER ACTIONS`, `SECURITY ALERTS`) and note: "All three tables were written through MCP, not by `07-campus-tools-mcp.py` directly."

---

## Why Move to Multi-Agent Architecture? (`08-campus-multi-agent.py`)
### The "God Agent" Problem in `07`

In `07-campus-tools-mcp.py`, a single agent holds **10 tools** (vision, RAG, OCR memory, DB reads, DB writes, barrier control, security alerts). As systems grow, one monolithic agent suffers from:
- **Tool overload:** Confused tool selection as tool counts grow.
- **No separation of privilege:** The same agent that guesses fuzzy OCR matches can also open the physical gate barrier!
- **Prompt bloat:** Vision instructions, RAG matching rules, security policy, and dispatch formatting all compete in one prompt.

**Solution:** Split into a **4-Specialist Multi-Agent Team** with **least-privilege MCP filtering** (`create_static_tool_filter`).

---

## The 4-Specialist Campus Security Team (`08-campus-multi-agent.py`)
### Role Specialization & Least-Privilege Tool Scoping

```mermaid
flowchart LR
    V["1. Vision & OCR Analyst\n(Local: Moondream, OCR Memory)"]
    R["2. Registry & RAG Investigator\n(Local: RAG | MCP: lookup_plate)"]
    S["3. Security & Policy Officer\n(MCP: get_last_gate_event, policy)"]
    D["4. Gate Operations Dispatcher\n(MCP: log, barrier, security_alert)"]

    V -->|VisionReport| R
    R -->|RegistryMatchReport| S
    S -->|SecurityDecisionReport| D
```

- **Vision & OCR Analyst:** Zero MCP access—cannot touch DB or gate hardware.
- **Registry & RAG Investigator:** Read-only MCP `lookup_plate` + local RAG.
- **Security & Policy Officer:** Read-only MCP policy + history; decides `OPEN` vs `HOLD`.
- **Gate Operations Dispatcher:** The **only** agent with write/actuation MCP tools.

> **Speaker Notes:** Emphasize `create_static_tool_filter(allowed_tool_names=[...])` in `08-campus-multi-agent.py`—least-privilege tool scoping is enforced by code, not just by prompt instructions.

---

## Agent Collaboration & Communication Patterns
### Three Mechanisms Working Together in `08-campus-multi-agent.py`

1. **Structured Handoffs (`Task(context=[...], output_pydantic=...)`)**
   - Agents exchange validated Pydantic schemas (`VisionReport` → `RegistryMatchReport` → `SecurityDecisionReport` → `GateDispatchReport`) instead of ambiguous free-text blobs.
2. **Shared Persistent Memory (SQLite `ocr_memory` + MCP `gate_logs`)**
   - OCR corrections saved by the Vision Analyst and gate history written by the Dispatcher are shared across all specialists and persist across runs.
3. **Active Peer Collaboration (`allow_delegation=True`)**
   - The `Registry Investigator` and `Security Officer` can delegate follow-up questions to the `Vision & OCR Analyst` when a plate is noisy or unregistered.

---

## Sequential vs. Hierarchical Processes
### Fixed Assembly Line vs. Dynamic Manager Coordination

```mermaid
flowchart TD
    subgraph Sequential ["Process.sequential (Fixed Pipeline)"]
        direction LR
        SV[Vision] --> SR[Registry] --> SS[Security] --> SD[Dispatcher]
    end

    subgraph Hierarchical ["Process.hierarchical (Dynamic Manager)"]
        M[Gate Operations Manager]
        M -.->|1. Always first| HR[Registry]
        M -.->|2. Only on OCR miss| HV[Vision]
        M -.->|3. Policy check| HS[Security]
        M -.->|4. Actuate MCP| HD[Dispatcher]
    end
```

| Dimension | `Process.sequential` | `Process.hierarchical` |
|---|---|---|
| **Control Flow** | Fixed, deterministic task order | Dynamic delegation by `manager_agent` |
| **Efficiency** | Runs every step even on clean plates | Skips Vision/RAG when exact lookup succeeds |
| **Predictability** | High (easy to audit & budget) | Adaptive (handles unexpected escalations) |
| **Best Use Case** | Well-defined multi-stage pipelines | Triage, exception handling, ops coordination |

---

## Live Demo #2 — Sequential Multi-Agent Pipeline
### Fixed 4-Agent Handoff & Typed Collaboration

**Command to run:**
```bash
.venv/bin/python 08-campus-multi-agent.py \
  --process sequential --single-capture --reset-db
```

**What to point out live:**
- Every vehicle traverses all 4 specialists in strict order: `Vision` → `Registry` → `Security` → `Dispatcher`.
- Notice each agent only sees its filtered subset of MCP tools.
- Highlight the typed JSON handoffs (`VisionReport` → `RegistryMatchReport` → `SecurityDecisionReport` → `GateDispatchReport`).

---

## Live Demo #3 — Hierarchical Delegation & Escalation
### Dynamic Manager Coordination on Clean, Noisy, and Unknown Vehicles

**Command to run:**
```bash
.venv/bin/python 08-campus-multi-agent.py \
  --process hierarchical --single-capture --inject-unknown-plate
```

**What to point out live:**
1. **Manager Has Zero Tools:** `Campus Gate Operations Manager` coordinates purely through delegation.
2. **Dynamic Routing:**
   - Manager delegates exact lookup to `Registry & RAG Investigator` first.
   - When OCR is noisy or plate is `MH12ZZ9999`, Manager delegates to `Vision & OCR Analyst`, escalates to `Security & Policy Officer`, and instructs `Gate Operations Dispatcher` to `HOLD` the barrier and send a `HIGH` security alert.
3. **Compare with Demo #2:** Same 4 specialists, same MCP server—completely different orchestration strategy via one parameter (`Process.sequential` vs `Process.hierarchical`).

---

## Architectural Takeaways & Production Blueprint
### Combining Everything from `06`, `07`, and `08`

- **Use `Flow` (`06`)** for deterministic outer state, routing, and cost guardrails.
- **Use `@tool` + MCP (`07`)** to decouple capabilities and share external systems cleanly across agents and apps.
- **Use Multi-Agent Teams (`08`)** when you need role specialization and least-privilege access control:
  - Choose **`Process.sequential`** for predictable, auditable pipelines.
  - Choose **`Process.hierarchical`** when a coordinator must dynamically triage, skip steps, or escalate anomalies.

> **Final Q&A Prompt:** *"If you had to add a 5th specialist agent (e.g., Visitor Pre-Registration Notifier via Email/Slack MCP), which existing files would change?"* (Answer: Only add the MCP server + 1 agent; none of the other specialists need to change!)
