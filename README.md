# Agentic AI Workshop (AAIW 2026)

Hands-on Python and Bash scripts from the **Agentic AI Workshop**, progressing from basic LLM & Vision API calls to CrewAI Flows, RAG, Tool Calling, Model Context Protocol (MCP), and Multi-Agent Architectures.

---

## Repository Overview

| # | Script(s) | Topic Demonstrated |
|---|---|---|
| 00 | `00-llm-api-setup.py` / `.sh` | Basic Gemini LLM API setup & text generation |
| 01 | `01-structured-json.py` / `.sh` | Structured JSON output with Pydantic schema (PDF assignment grading) |
| 02 | `02-vision-query.py` / `.sh` | Moondream Vision VQA (`query` endpoint) on `motorcycle01.jpg` / `motorcycle02.jpg` |
| 03 | `03-vision-caption.py` / `.sh` | Moondream image captioning (`caption` endpoint) |
| 04 | `04-vision-point.py` / `.sh` | Moondream object pointing (`point` endpoint) |
| 05 | `05-vision-detect.py` / `.sh` | Moondream object detection (`detect`) + targeted OCR (`query`) |
| 06 | `06-campus-vehicle-tracker.py` | CrewAI Flows (`@start`, `@listen`, `@router`), Pydantic State, SQLite + CrewAI Memory, Gemini-embedding RAG |
| 07 | `07-campus-tools-mcp.py` + `campus_mcp_server.py` | Local CrewAI `@tool` calling + standalone MCP server (`MCPServerStdio`) |
| 08 | `08-campus-multi-agent.py` + `campus_mcp_server.py` | Multi-agent architecture (4 least-privilege specialists), agent collaboration, `Process.sequential` vs `Process.hierarchical`, task delegation |

Additional files:
- `presentation.md` — Slide-by-slide presentation outline matching demos `06` → `07` → `08`.
- `campus-tracker.sh`, `campus-tracker-error.sh`, `tool-call-mcp.sh`, `multi-agent-seq.sh`, `multi-agent-heir.sh` — Quick-run shell wrappers for live demos.

---

## Prerequisites

- **Python 3.11+** (recommended: [`uv`](https://docs.astral.sh/uv/) or standard `python3 -m venv`)
- **Bash & `curl`** (only needed if running the `.sh` versions of `00`–`05`)
- **Google AI Studio (Gemini) API Key**
- **Moondream Cloud API Key**

---

## 1. Setup Virtual Environment & Dependencies

### Option A: Using `uv` (Recommended)
```bash
uv venv .venv
uv pip install --python .venv/bin/python \
  google-genai requests pillow numpy pydantic crewai mcp
```

### Option B: Using standard `venv` + `pip`
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install google-genai requests pillow numpy pydantic crewai mcp
```

---

## 2. Getting & Configuring API Keys

All scripts read your API keys from two plain-text files in the project root: `./GEMINI_API` and `./MOONDREAM_API`. Both files are listed in `.gitignore` so they are never accidentally committed.

### A. Google AI Studio (Gemini API Key)
1. Go to [Google AI Studio](https://aistudio.google.com/) and sign in with your Google account.
2. In the left navigation bar, click **Get API key** (or open [aistudio.google.com/apikey](https://aistudio.google.com/apikey)).
3. Click **Create API key**, select or create a Google Cloud project, and copy the generated key (starts with `AIza...`).
4. Save it to `./GEMINI_API` (single line, no quotes):
   ```bash
   printf '%s\n' "YOUR_GEMINI_API_KEY" > ./GEMINI_API
   chmod 600 ./GEMINI_API
   ```

### B. Moondream API Key
1. Go to the [Moondream Cloud Console](https://console.moondream.ai/) and sign in / create a free account.
2. Navigate to **API Keys** in the dashboard and click **Create API Key** (give it a label such as `aaiw-workshop`).
3. Copy the generated key and save it to `./MOONDREAM_API` (single line, no quotes):
   ```bash
   printf '%s\n' "YOUR_MOONDREAM_API_KEY" > ./MOONDREAM_API
   chmod 600 ./MOONDREAM_API
   ```

---

## 3. Running the Scripts

### Fundamentals: LLM, Structured Output & Vision (`00`–`05`)
Run either the Python scripts or the equivalent `curl`-based Bash scripts:

```bash
# 00 - Basic Gemini LLM API call
.venv/bin/python 00-llm-api-setup.py
# or: ./00-llm-api-setup.sh

# 01 - Structured JSON grading of student-assignment.pdf
.venv/bin/python 01-structured-json.py
# Note: 01-structured-json.sh expects a PDF path configured at the top of the script.

# 02–05 - Moondream Vision APIs (query, caption, point, detect)
.venv/bin/python 02-vision-query.py
.venv/bin/python 03-vision-caption.py
.venv/bin/python 04-vision-point.py
.venv/bin/python 05-vision-detect.py
```

### Campus Vehicle Tracker: Flows, State, Memory & RAG (`06`)
```bash
# Normal run + generate interactive HTML flow graph (campus_gate_flow.html)
./campus-tracker.sh
# Equivalent:
.venv/bin/python 06-campus-vehicle-tracker.py --reset-db --plot

# Inject a simulated OCR typo to guarantee the Vision + RAG fuzzy-match branch runs
./campus-tracker-error.sh
# Equivalent:
.venv/bin/python 06-campus-vehicle-tracker.py --reset-db --simulate-ocr-error
```

### Tool Calling & Model Context Protocol (`07`)
`07-campus-tools-mcp.py` automatically launches `campus_mcp_server.py` over `stdio` via CrewAI's `MCPServerStdio`—you do not need to start the MCP server manually.

```bash
# Quick workshop demo (single capture + OCR error + unregistered visitor plate)
./tool-call-mcp.sh
# Equivalent:
.venv/bin/python 07-campus-tools-mcp.py \
  --single-capture --simulate-ocr-error --inject-unknown-plate --reset-db
```

### Multi-Agent Operations: Sequential vs. Hierarchical (`08`)
```bash
# Sequential process (fixed 4-agent assembly line with typed Pydantic handoffs)
./multi-agent-seq.sh
# Equivalent:
.venv/bin/python 08-campus-multi-agent.py \
  --process sequential --single-capture --reset-db

# Hierarchical process (Gate Operations Manager dynamically delegates & escalates)
./multi-agent-heir.sh
# Equivalent:
.venv/bin/python 08-campus-multi-agent.py \
  --process hierarchical --single-capture --inject-unknown-plate
```

### Useful CLI Flags (`06`, `07`, `08`)
- `--reset-db` — Clears `campus_vehicles.db` (and `.campus_memory/` in `06`) and re-seeds the 8 sample campus vehicles.
- `--simulate-ocr-error` — Corrupts a clean license plate by 1 character to trigger Vision + RAG recovery.
- `--inject-unknown-plate` (`07`, `08`) — Appends synthetic plate `MH12ZZ9999` to demonstrate barrier `HOLD` + `HIGH` security alerts.
- `--single-capture` (`07`, `08`) — Runs only `motorcycle01.jpg` instead of both `motorcycle01.jpg` and `motorcycle02.jpg` for faster runs.
- `--quiet` (`07`, `08`) — Suppresses verbose CrewAI agent reasoning logs.
- `--plot` (`06`) — Exports CrewAI's interactive flow diagram to `campus_gate_flow.html`.

---

## Troubleshooting

- **Missing API key error (`FileNotFoundError: 'GEMINI_API'` or `'MOONDREAM_API'`):** Follow Section 2 to create both key files in the repository root.
- **Stale SQLite state across demos:** Pass `--reset-db` to recreate a clean `campus_vehicles.db`.
- **Rate limits on free-tier Gemini keys:** Add `--single-capture` when running `07` or `08` to minimize LLM calls per run.
