#!/usr/bin/env python3
"""08 - Multi-Agent Campus Gate Security Operations.

Builds on 06-campus-vehicle-tracker.py and 07-campus-tools-mcp.py to demonstrate:
1. Multi-Agent Architecture     : 4 specialist agents with least-privilege tool scoping
                                  (local @tools + filtered MCPServerStdio tools).
2. Agent Collaboration & Comms  : Typed Pydantic handoffs (Task context + output_pydantic),
                                  shared CrewAI Memory, and peer delegation/questioning.
3. Sequential vs Hierarchical   : Compare `--process sequential` (fixed assembly line)
                                  against `--process hierarchical` (dynamic Manager).
4. Task Delegation & Coordination: In hierarchical mode, the Gate Operations Manager
                                  dynamically decides which specialists to invoke and
                                  skips unnecessary Vision/RAG work on clean plates.

Reuses the standalone `campus_mcp_server.py` created for 07.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from crewai import Agent, Crew, LLM, Process, Task
from crewai.mcp import MCPServerStdio, create_static_tool_filter
from crewai.tools import tool
from google import genai
from pydantic import BaseModel, Field

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Configuration & API Keys (matches 06 / 07)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = Path("./GEMINI_API").read_text().strip()
MOONDREAM_API_KEY = Path("./MOONDREAM_API").read_text().strip()

os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
os.environ["GOOGLE_API_KEY"] = GEMINI_API_KEY
os.environ["CREWAI_TRACING_ENABLED"] = "false"

GEMINI_MODEL = "gemini/gemini-2.5-flash"
GEMINI_EMBED_MODEL = "gemini-embedding-001"
MOONDREAM_ENDPOINT = "https://api.moondream.ai/v1/query"

DB_PATH = Path("./campus_vehicles.db")
MEMORY_DIR = Path("./.campus_memory_08")
MCP_SERVER_SCRIPT = Path(__file__).resolve().parent / "campus_mcp_server.py"

SAMPLE_VEHICLES = [
    (
        "OD02BN8811",
        "Annada Behera",
        "Faculty",
        "Computer Science",
        "Motorcycle",
        "Suzuki",
        "Gixxer SF",
        "Blue",
        "Sporty blue fairing with GIXXER decal, twin-barrel exhaust, dark windscreen",
    ),
    (
        "OD22X9701",
        "Virat Kohli",
        "Staff",
        "Campus Administration",
        "Motorcycle",
        "Hero",
        "Glamour",
        "Red and Black",
        "Red fuel tank, black tail, Steelbird SB-50 side utility box mounted on right rear",
    ),
    (
        "OD02BN8871",
        "Prof. Vikram Mohanty",
        "Faculty",
        "Mechanical Engineering",
        "Motorcycle",
        "Yamaha",
        "R15 V4",
        "Racing Blue",
        "Blue sports bike with single exhaust and gold front forks (similar plate to OD02BN8811)",
    ),
    (
        "OD22X9791",
        "Sunita Das",
        "Staff",
        "Central Library",
        "Motorcycle",
        "Honda",
        "Shine",
        "Red",
        "Red commuter motorcycle, chrome grab rail, no side storage box",
    ),
    (
        "OD02BN8111",
        "Dr. Priya Sen",
        "Faculty",
        "Physics",
        "Motorcycle",
        "TVS",
        "Apache RTR 160",
        "Matte Blue",
        "Naked street bike, matte blue tank, white racing stripe",
    ),
    (
        "OD02CB4420",
        "Dr. Meera Nair",
        "Faculty",
        "Electrical Engineering",
        "Car",
        "Hyundai",
        "i20",
        "White",
        "White hatchback with green faculty parking sticker on windshield",
    ),
    (
        "OD02AK1905",
        "Suresh Panda",
        "Staff",
        "Security & Estates",
        "Car",
        "Tata",
        "Nexon",
        "Grey",
        "Grey compact SUV with roof rails and campus security pass on dashboard",
    ),
    (
        "OD02DM5512",
        "Prof. Debasis Sahoo",
        "Faculty",
        "Mathematics",
        "Motorcycle",
        "Royal Enfield",
        "Classic 350",
        "Matte Black",
        "Retro cruiser, round headlamp, long chrome exhaust",
    ),
]


# ---------------------------------------------------------------------------
# Database Seeding & Helpers
# ---------------------------------------------------------------------------
def normalize_plate(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def init_db(reset: bool = False) -> None:
    if reset and DB_PATH.exists():
        DB_PATH.unlink()
    if reset and MEMORY_DIR.exists():
        shutil.rmtree(MEMORY_DIR)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS vehicles (
                plate TEXT PRIMARY KEY,
                owner_name TEXT NOT NULL,
                role TEXT NOT NULL,
                department TEXT NOT NULL,
                vehicle_type TEXT NOT NULL,
                make TEXT NOT NULL,
                model TEXT NOT NULL,
                color TEXT NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gate_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                image_file TEXT NOT NULL,
                raw_plate TEXT NOT NULL,
                matched_plate TEXT NOT NULL,
                owner_name TEXT NOT NULL,
                direction TEXT NOT NULL,
                match_method TEXT NOT NULL,
                confidence TEXT NOT NULL,
                reasoning TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ocr_memory (
                raw_plate TEXT PRIMARY KEY,
                corrected_plate TEXT NOT NULL,
                vehicle_desc TEXT NOT NULL,
                seen_count INTEGER NOT NULL DEFAULT 1,
                last_seen TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gate_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                plate TEXT NOT NULL,
                action TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS security_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                plate TEXT NOT NULL,
                severity TEXT NOT NULL,
                reason TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO vehicles
            (plate, owner_name, role, department, vehicle_type, make, model, color, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            SAMPLE_VEHICLES,
        )


def fetch_all_vehicles() -> list[dict]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM vehicles ORDER BY plate").fetchall()
        return [dict(row) for row in rows]


def make_gemini_embedder(genai_client: genai.Client):
    def embed(texts: list[str]) -> list[list[float]]:
        response = genai_client.models.embed_content(
            model=GEMINI_EMBED_MODEL,
            contents=texts,
        )
        return [list(e.values) for e in response.embeddings]

    return embed


# ---------------------------------------------------------------------------
# Vector RAG Retriever & Moondream Helper
# ---------------------------------------------------------------------------
class VehicleRegistryRAG:
    def __init__(self, genai_client: genai.Client, vehicles: list[dict]) -> None:
        self.client = genai_client
        self.vehicles = vehicles
        self.documents = [self._format_doc(v) for v in vehicles]
        self.embeddings = self._embed_texts(self.documents)

    @staticmethod
    def _format_doc(v: dict) -> str:
        return (
            f"Plate: {v['plate']} | {v['color']} {v['make']} {v['model']} {v['vehicle_type']} | "
            f"Features: {v['notes']} | Owner: {v['owner_name']} ({v['role']}, {v['department']})"
        )

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        response = self.client.models.embed_content(
            model=GEMINI_EMBED_MODEL,
            contents=texts,
        )
        vectors = np.array([e.values for e in response.embeddings], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.clip(norms, 1e-12, None)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_vec = self._embed_texts([query])[0]
        scores = self.embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "score": round(float(scores[idx]), 4),
                "vehicle": self.vehicles[int(idx)],
                "document": self.documents[int(idx)],
            }
            for idx in top_indices
        ]


def image_to_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def moondream_query(image_path: Path, question: str) -> str:
    payload = {"image_url": image_to_data_url(image_path), "question": question}
    headers = {
        "Content-Type": "application/json",
        "X-Moondream-Auth": MOONDREAM_API_KEY,
    }
    for attempt in range(2):
        try:
            response = requests.post(
                MOONDREAM_ENDPOINT,
                headers=headers,
                json=payload,
                timeout=45,
            )
            response.raise_for_status()
            return response.json().get("answer", "").strip()
        except requests.exceptions.RequestException:
            if attempt == 1:
                raise
    return ""


class DetectedPlate(BaseModel):
    raw_plate: str
    position_hint: str


class DetectedPlateList(BaseModel):
    vehicles: list[DetectedPlate] = Field(default_factory=list)


def detect_vehicles_with_moondream(
    image_path: Path, genai_client: genai.Client
) -> list[DetectedPlate]:
    raw_answer = moondream_query(
        image_path,
        "Read all motorcycle license plate numbers visible in this image.",
    )
    print(f"  [Moondream raw OCR] {raw_answer}")

    parsed = genai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=(
            "Extract each distinct license plate string from this vision-model text. "
            "Indian motorcycle license plates are printed on two lines and often appear "
            "with a space in the middle (e.g. 'OD02B N8811' or 'OD22 X9701' is ONE plate). "
            "Preserve plate characters verbatim (do not fix OCR typos). "
            "Set position_hint to 'motorcycle with plate <plate>':\n\n"
            f"{raw_answer}"
        ),
        config={
            "response_mime_type": "application/json",
            "response_schema": DetectedPlateList,
        },
    )
    vehicles = DetectedPlateList.model_validate_json(parsed.text).vehicles
    seen: set[str] = set()
    unique: list[DetectedPlate] = []
    for v in vehicles:
        norm = normalize_plate(v.raw_plate)
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(v)
    return unique


def inject_realistic_ocr_error(plate: str) -> str:
    swaps = [("B", "8"), ("X", "K"), ("0", "O"), ("8", "B"), ("1", "I")]
    for old, new in swaps:
        if old in plate[2:]:
            return plate[:2] + plate[2:].replace(old, new, 1)
    return plate[:-1] + ("0" if plate[-1] != "0" else "8")


# ---------------------------------------------------------------------------
# Local Tools (@tool) — Scoped to Specific Specialists
# ---------------------------------------------------------------------------
_RAG_INSTANCE: VehicleRegistryRAG | None = None


@tool("describe_vehicle_vision")
def describe_vehicle_vision(image_path: str, position_hint: str) -> str:
    """Query Moondream for color, make/model, and distinguishing features of the vehicle."""
    question = (
        f"Describe the color, brand or model, and distinguishing features of the "
        f"{position_hint} in one short sentence."
    )
    answer = moondream_query(Path(image_path), question)
    return json.dumps({"image_path": image_path, "visual_description": answer})


@tool("rag_search_registry")
def rag_search_registry(query: str, top_k: int = 3) -> str:
    """Semantically search the campus vehicle registry using Gemini embeddings."""
    assert _RAG_INSTANCE is not None, "RAG index not initialized"
    return json.dumps(_RAG_INSTANCE.retrieve(query, top_k=top_k))


@tool("check_ocr_memory")
def check_ocr_memory(raw_plate: str) -> str:
    """Check SQLite ocr_memory for previously corrected noisy OCR plate readings."""
    norm = normalize_plate(raw_plate)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM ocr_memory WHERE raw_plate = ?", (norm,)
        ).fetchone()
    if row:
        return json.dumps({"found": True, "record": dict(row)})
    return json.dumps({"found": False, "raw_plate": norm})


@tool("save_ocr_correction_tool")
def save_ocr_correction_tool(
    raw_plate: str, corrected_plate: str, vehicle_desc: str, timestamp: str
) -> str:
    """Save a verified noisy-plate -> registered-plate correction into SQLite ocr_memory."""
    norm_raw = normalize_plate(raw_plate)
    norm_corr = normalize_plate(corrected_plate)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO ocr_memory (raw_plate, corrected_plate, vehicle_desc, seen_count, last_seen)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(raw_plate) DO UPDATE SET
                corrected_plate = excluded.corrected_plate,
                vehicle_desc = excluded.vehicle_desc,
                seen_count = ocr_memory.seen_count + 1,
                last_seen = excluded.last_seen
            """,
            (norm_raw, norm_corr, vehicle_desc, timestamp),
        )
    return json.dumps({"saved": True, "raw_plate": norm_raw, "corrected_plate": norm_corr})


# ---------------------------------------------------------------------------
# Structured Inter-Agent Communication Contracts (Pydantic Handoff Schemas)
# ---------------------------------------------------------------------------
class VisionReport(BaseModel):
    raw_plate: str
    ocr_memory_hit: str = Field(description="Prior OCR correction if found, else 'none'")
    visual_description: str = Field(description="Vehicle appearance from Moondream")


class RegistryMatchReport(BaseModel):
    matched_plate: str = Field(description="Matched registered plate or 'UNKNOWN'")
    owner_name: str = Field(description="Registered owner name or 'Unregistered Visitor'")
    match_method: Literal["exact_db", "rag_fuzzy_match", "unregistered"]
    confidence: Literal["high", "medium", "low"]
    reasoning: str


class SecurityDecisionReport(BaseModel):
    direction: Literal["ENTRY", "EXIT", "ALERT"]
    barrier_action: Literal["OPEN", "HOLD"]
    alert_required: bool
    alert_severity: Literal["NONE", "LOW", "MEDIUM", "HIGH"]
    policy_reasoning: str


class GateDispatchReport(BaseModel):
    raw_plate: str
    matched_plate: str
    owner_name: str
    direction: Literal["ENTRY", "EXIT", "ALERT"]
    barrier_action: Literal["OPEN", "HOLD"]
    alert_sent: bool
    match_method: Literal["exact_db", "rag_fuzzy_match", "unregistered"]
    coordination_summary: str = Field(
        description="Which specialist agents collaborated and what actions were executed."
    )


# ---------------------------------------------------------------------------
# Least-Privilege MCP Server Configurations (1 filtered view per role)
# ---------------------------------------------------------------------------
def make_scoped_mcp(allowed_tools: list[str]) -> MCPServerStdio:
    return MCPServerStdio(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env={"CAMPUS_DB_PATH": str(DB_PATH.resolve())},
        tool_filter=create_static_tool_filter(allowed_tool_names=allowed_tools),
    )


def build_specialist_team(llm: LLM, verbose: bool) -> dict[str, Agent]:
    """Create the 4 specialized agents with strict least-privilege tool scoping."""
    vision_analyst = Agent(
        role="Vision & OCR Analyst",
        goal="Inspect gate camera images and OCR memory to describe vehicles and spot OCR quirks.",
        backstory=(
            "You specialize in computer vision analysis using Moondream and historical OCR memory. "
            "You never access the campus database or gate hardware directly; you provide crisp "
            "visual evidence to fellow agents."
        ),
        llm=llm,
        tools=[describe_vehicle_vision, check_ocr_memory, save_ocr_correction_tool],
        allow_delegation=False,
        verbose=verbose,
    )

    registry_investigator = Agent(
        role="Registry & RAG Investigator",
        goal="Identify whether a vehicle plate matches a registered campus vehicle via exact lookup or RAG.",
        backstory=(
            "You own the campus vehicle registry lookup (via MCP) and semantic RAG search. "
            "When exact plate lookup misses, you cross-check noisy plates (1-2 char OCR swaps like "
            "B/8, 0/O, 1/I, X/K) against visual cues and top RAG candidates."
        ),
        llm=llm,
        tools=[rag_search_registry],
        mcps=[make_scoped_mcp(["lookup_plate"])],
        allow_delegation=True,
        verbose=verbose,
    )

    security_officer = Agent(
        role="Campus Security & Policy Officer",
        goal="Enforce campus main gate policy, determine ENTRY/EXIT/ALERT, and flag anomalies.",
        backstory=(
            "You review vehicle identity reports against prior gate logs and campus policy (via MCP). "
            "You decide whether to OPEN or HOLD the barrier and whether a security alert is required. "
            "If an unregistered or low-confidence vehicle arrives without a visual description, "
            "collaborate with the Vision & OCR Analyst to get one."
        ),
        llm=llm,
        mcps=[make_scoped_mcp(["get_last_gate_event", "get_campus_gate_policy"])],
        allow_delegation=True,
        verbose=verbose,
    )

    gate_dispatcher = Agent(
        role="Gate Operations Dispatcher",
        goal="Execute approved gate barrier commands, log gate events, and dispatch security alerts via MCP.",
        backstory=(
            "You are the ONLY agent authorized to write gate logs, operate the physical gate barrier, "
            "and send security alerts via the Campus Gate MCP Server. Always execute the exact "
            "actions authorized by the Security Officer or Gate Operations Manager."
        ),
        llm=llm,
        mcps=[
            make_scoped_mcp(
                ["log_gate_event", "operate_gate_barrier", "send_security_alert"]
            )
        ],
        allow_delegation=False,
        verbose=verbose,
    )

    return {
        "vision": vision_analyst,
        "registry": registry_investigator,
        "security": security_officer,
        "dispatcher": gate_dispatcher,
    }


# ---------------------------------------------------------------------------
# Mode A: Sequential Process (Fixed 4-Agent Assembly Line)
# ---------------------------------------------------------------------------
def run_sequential_crew(
    llm: LLM,
    image_path: Path,
    position_hint: str,
    raw_plate: str,
    timestamp: str,
    verbose: bool,
) -> GateDispatchReport:
    team = build_specialist_team(llm, verbose=verbose)

    task_vision = Task(
        description=(
            f"Inspect vehicle '{raw_plate}' ({position_hint}) in image '{image_path}'. "
            "Check OCR memory (`check_ocr_memory`) and call `describe_vehicle_vision` "
            "to produce a concise VisionReport."
        ),
        expected_output="Structured VisionReport with ocr_memory_hit and visual_description.",
        agent=team["vision"],
        output_pydantic=VisionReport,
    )

    task_registry = Task(
        description=(
            f"Identify the vehicle with raw plate '{raw_plate}' using the VisionReport context. "
            "1) Call MCP `lookup_plate` first. "
            "2) If not found, call `rag_search_registry` combining the raw plate and visual description. "
            "3) Return RegistryMatchReport (use 'UNKNOWN' / 'Unregistered Visitor' if no candidate fits)."
        ),
        expected_output="Structured RegistryMatchReport.",
        agent=team["registry"],
        context=[task_vision],
        output_pydantic=RegistryMatchReport,
    )

    task_security = Task(
        description=(
            f"Evaluate gate security policy for this vehicle at timestamp '{timestamp}' using "
            "VisionReport and RegistryMatchReport. "
            "Call MCP `get_campus_gate_policy` and (if matched_plate != 'UNKNOWN') MCP `get_last_gate_event`. "
            "Decide direction (ENTRY/EXIT/ALERT), barrier_action (OPEN/HOLD), and alert_required/severity."
        ),
        expected_output="Structured SecurityDecisionReport.",
        agent=team["security"],
        context=[task_vision, task_registry],
        output_pydantic=SecurityDecisionReport,
    )

    task_dispatch = Task(
        description=(
            f"Execute final gate operations for raw_plate='{raw_plate}', image_file='{image_path}', "
            f"timestamp='{timestamp}' based on RegistryMatchReport and SecurityDecisionReport:\n"
            "1) Call MCP `log_gate_event`.\n"
            "2) Call MCP `operate_gate_barrier` with the approved OPEN or HOLD action.\n"
            "3) If alert_required is true, call MCP `send_security_alert`.\n"
            "Return GateDispatchReport summarizing which agents collaborated and what MCP tools ran."
        ),
        expected_output="Structured GateDispatchReport after executing all MCP actions.",
        agent=team["dispatcher"],
        context=[task_registry, task_security],
        output_pydantic=GateDispatchReport,
    )

    crew = Crew(
        agents=[team["vision"], team["registry"], team["security"], team["dispatcher"]],
        tasks=[task_vision, task_registry, task_security, task_dispatch],
        process=Process.sequential,
        verbose=verbose,
    )
    return crew.kickoff().pydantic


# ---------------------------------------------------------------------------
# Mode B: Hierarchical Process (Dynamic Manager Delegation & Coordination)
# ---------------------------------------------------------------------------
def run_hierarchical_crew(
    llm: LLM,
    image_path: Path,
    position_hint: str,
    raw_plate: str,
    timestamp: str,
    verbose: bool,
) -> GateDispatchReport:
    team = build_specialist_team(llm, verbose=verbose)

    manager = Agent(
        role="Campus Gate Operations Manager",
        goal=(
            "Coordinate specialist agents efficiently to verify vehicles, enforce security policy, "
            "and execute gate barrier/logging actions without wasting unnecessary vision calls."
        ),
        backstory=(
            "You manage the university main gate multi-agent team: Vision & OCR Analyst, "
            "Registry & RAG Investigator, Campus Security & Policy Officer, and Gate Operations Dispatcher. "
            "You have NO tools of your own—you coordinate purely by delegating targeted subtasks:\n"
            "- ALWAYS delegate exact plate lookup to the Registry & RAG Investigator first.\n"
            "- If exact lookup succeeds, SKIP the Vision & OCR Analyst entirely!\n"
            "- If exact lookup fails, delegate to the Vision & OCR Analyst for visual evidence & OCR memory, "
            "  then have the Registry & RAG Investigator run RAG fuzzy matching (and have Vision Analyst save "
            "  verified OCR corrections).\n"
            "- Next, delegate policy & ENTRY/EXIT/ALERT review to the Campus Security & Policy Officer.\n"
            "- Finally, delegate `log_gate_event`, `operate_gate_barrier`, and (if needed) `send_security_alert` "
            "  to the Gate Operations Dispatcher."
        ),
        llm=llm,
        allow_delegation=True,
        verbose=verbose,
    )

    coordination_task = Task(
        description=(
            f"Coordinate end-to-end gate processing for this detected vehicle:\n"
            f"- Timestamp: {timestamp}\n"
            f"- Image Path: {image_path}\n"
            f"- Raw Plate: {raw_plate}\n"
            f"- Position Hint: {position_hint}\n\n"
            "Delegate tasks to your specialist agents in the most efficient order, ensure the "
            "Gate Operations Dispatcher actually invokes the required MCP tools (`log_gate_event`, "
            "`operate_gate_barrier`, and `send_security_alert` if UNKNOWN/anomalous), and return "
            "the final structured GateDispatchReport including which specialists were delegated to."
        ),
        expected_output="Structured GateDispatchReport after all delegated actions are completed.",
        output_pydantic=GateDispatchReport,
    )

    crew = Crew(
        agents=[team["vision"], team["registry"], team["security"], team["dispatcher"]],
        tasks=[coordination_task],
        process=Process.hierarchical,
        manager_agent=manager,
        verbose=verbose,
    )
    return crew.kickoff().pydantic


# ---------------------------------------------------------------------------
# Summary Printer & CLI
# ---------------------------------------------------------------------------
def print_summary() -> None:
    print("\n" + "=" * 78)
    print("MULTI-AGENT CAMPUS GATE OPS SUMMARY (SQLite via MCP: campus_vehicles.db)")
    print("=" * 78)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        print("GATE LOGS:")
        for row in conn.execute("SELECT * FROM gate_logs ORDER BY id").fetchall():
            print(
                f"  [{row['timestamp']}] {row['direction']:5s} | "
                f"raw={row['raw_plate']:10s} -> matched={row['matched_plate']:10s} | "
                f"{row['owner_name']:20s} | via={row['match_method']}"
            )

        print("\nBARRIER ACTIONS:")
        for row in conn.execute("SELECT * FROM gate_actions ORDER BY id").fetchall():
            print(f"  [{row['timestamp']}] {row['action']:4s} | plate={row['plate']:10s} | {row['reason']}")

        alerts = conn.execute("SELECT * FROM security_alerts ORDER BY id").fetchall()
        print("\nSECURITY ALERTS:")
        if not alerts:
            print("  (none)")
        for row in alerts:
            print(
                f"  [{row['timestamp']}] [{row['severity']:6s}] plate={row['plate']:10s} | {row['reason']}"
            )


def main() -> None:
    global _RAG_INSTANCE

    parser = argparse.ArgumentParser(
        description="08 - Multi-Agent Campus Gate Security Ops (Sequential vs Hierarchical)."
    )
    parser.add_argument(
        "--process",
        choices=["sequential", "hierarchical"],
        default="hierarchical",
        help="CrewAI process architecture to run (default: hierarchical).",
    )
    parser.add_argument(
        "--simulate-ocr-error",
        action="store_true",
        help="Inject a 1-char OCR typo on vehicle #1 to trigger Vision + RAG collaboration.",
    )
    parser.add_argument(
        "--inject-unknown-plate",
        action="store_true",
        help="Append an unregistered plate (MH12ZZ9999) to trigger HOLD + HIGH Security Alert.",
    )
    parser.add_argument(
        "--single-capture",
        action="store_true",
        help="Process only motorcycle01.jpg for a quicker live demo.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Reset SQLite database and CrewAI memory before running.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce CrewAI verbose trace output.",
    )
    args = parser.parse_args()

    init_db(reset=args.reset_db)
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    vehicles = fetch_all_vehicles()
    _RAG_INSTANCE = VehicleRegistryRAG(genai_client, vehicles)
    print(f"Loaded {len(vehicles)} vehicles into SQLite & built Gemini-embedding RAG index.")
    print(f"Process Mode: {args.process.upper()} | MCP Server: {MCP_SERVER_SCRIPT.name}")

    llm = LLM(model=GEMINI_MODEL, api_key=GEMINI_API_KEY)

    gate_captures = [("2026-12-30 08:45:00", Path("./motorcycle01.jpg"))]
    if not args.single_capture:
        gate_captures.append(("2026-12-30 17:15:00", Path("./motorcycle02.jpg")))

    vehicle_counter = 0
    for cap_idx, (timestamp, image_path) in enumerate(gate_captures):
        print("\n" + "-" * 78)
        print(f"GATE CAPTURE @ {timestamp} | Image: {image_path} | Process: {args.process}")
        print("-" * 78)

        detected = detect_vehicles_with_moondream(image_path, genai_client)
        if args.inject_unknown_plate and cap_idx == 0:
            detected.append(
                DetectedPlate(
                    raw_plate="MH12ZZ9999",
                    position_hint="unknown visitor motorcycle near the gate",
                )
            )
        print(f"  Detected {len(detected)} vehicle(s) in {image_path.name}.")

        for det in detected:
            vehicle_counter += 1
            plate = normalize_plate(det.raw_plate)
            registered_plates = {v["plate"] for v in vehicles}
            if args.simulate_ocr_error and vehicle_counter == 1:
                if plate in registered_plates:
                    corrupted = inject_realistic_ocr_error(plate)
                    print(f"\n  >>> Vehicle #{vehicle_counter}: Simulating OCR error {plate} -> {corrupted}")
                    plate = corrupted
                else:
                    print(
                        f"\n  >>> Vehicle #{vehicle_counter}: Moondream already produced noisy OCR "
                        f"'{plate}' (no extra corruption needed)"
                    )
            else:
                print(f"\n  >>> Vehicle #{vehicle_counter}: '{plate}' ({det.position_hint})")

            runner = (
                run_sequential_crew
                if args.process == "sequential"
                else run_hierarchical_crew
            )
            report = runner(
                llm=llm,
                image_path=image_path,
                position_hint=det.position_hint,
                raw_plate=plate,
                timestamp=timestamp,
                verbose=not args.quiet,
            )
            print(
                f"  [Dispatch] {report.raw_plate} -> {report.matched_plate} ({report.owner_name}) | "
                f"{report.direction} | Barrier={report.barrier_action} | Alert={report.alert_sent}"
            )
            print(f"  [Coordination] {report.coordination_summary}")

    print_summary()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
