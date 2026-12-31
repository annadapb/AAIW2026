#!/usr/bin/env python3
"""07 - Campus Vehicle Tracker with Tool Calling & MCP.

Builds directly on 06-campus-vehicle-tracker.py by replacing hardcoded Python
control flow with agentic Tool Calling + Model Context Protocol (MCP):

1. Local Tool Calling (@tool) :
   - describe_vehicle_vision : Calls Moondream on demand when a plate is noisy/unknown.
   - rag_search_registry     : Semantic vector search over campus vehicles (Gemini embeddings).
   - check_ocr_memory        : Recalls prior Moondream OCR typos from SQLite.
   - save_ocr_correction_tool: Saves newly learned OCR typo -> plate mappings.

2. External MCP Server (campus_mcp_server.py via MCPServerStdio) :
   - lookup_plate, get_last_gate_event, get_campus_gate_policy
   - log_gate_event, operate_gate_barrier, send_security_alert

Contrast with 06:
- In 06, Python decided when to call Moondream, RAG, and SQLite and stuffed
  results into the prompt of a tool-less agent.
- In 07, the agent autonomously chooses which local @tools and MCP tools to
  invoke—skipping Moondream/RAG on clean plates and escalating on OCR errors
  or unregistered vehicles.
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
from crewai import Agent, Crew, LLM, Task
from crewai.mcp import MCPServerStdio
from crewai.tools import tool
from google import genai
from pydantic import BaseModel, Field

logging.getLogger("crewai.llms.base_llm").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Configuration & API Keys (matches 06-campus-vehicle-tracker.py)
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


# ---------------------------------------------------------------------------
# Vector RAG Retriever (same transparent Gemini-embedding index as 06)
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


# ---------------------------------------------------------------------------
# Moondream Vision Helper
# ---------------------------------------------------------------------------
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
# 1. Local CrewAI Tools (@tool) — In-Process Vision, RAG, and OCR Memory
# ---------------------------------------------------------------------------
_RAG_INSTANCE: VehicleRegistryRAG | None = None


@tool("describe_vehicle_vision")
def describe_vehicle_vision(image_path: str, position_hint: str) -> str:
    """Query the Moondream vision model for color, make/model, and features of a vehicle.

    Use this ONLY when exact plate lookup fails or visual verification is needed.
    """
    question = (
        f"Describe the color, brand or model, and distinguishing features of the "
        f"{position_hint} in one short sentence."
    )
    answer = moondream_query(Path(image_path), question)
    return json.dumps({"image_path": image_path, "visual_description": answer})


@tool("rag_search_registry")
def rag_search_registry(query: str, top_k: int = 3) -> str:
    """Semantically search the campus vehicle registry using Gemini embeddings.

    Pass the noisy plate and visual description to retrieve the top-K closest registered vehicles.
    """
    assert _RAG_INSTANCE is not None, "RAG index not initialized"
    results = _RAG_INSTANCE.retrieve(query, top_k=top_k)
    return json.dumps(results)


@tool("check_ocr_memory")
def check_ocr_memory(raw_plate: str) -> str:
    """Check if a noisy OCR plate string was previously corrected and saved in ocr_memory."""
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
# Structured Output Schema
# ---------------------------------------------------------------------------
class GateDecisionReport(BaseModel):
    raw_plate: str
    matched_plate: str = Field(description="Registered plate or 'UNKNOWN'")
    owner_name: str
    direction: Literal["ENTRY", "EXIT", "ALERT"]
    barrier_action: Literal["OPEN", "HOLD"]
    match_method: Literal["exact_db", "rag_fuzzy_match", "unregistered"]
    confidence: Literal["high", "medium", "low"]
    tools_used_summary: str = Field(
        description="Short list of local tools and MCP tools invoked."
    )
    reasoning: str


# ---------------------------------------------------------------------------
# 2. Single Tool-Calling + MCP Agent Runner
# ---------------------------------------------------------------------------
def process_vehicle_with_tools_and_mcp(
    llm: LLM,
    mcp_server: MCPServerStdio,
    image_path: Path,
    position_hint: str,
    raw_plate: str,
    timestamp: str,
    verbose: bool = True,
) -> GateDecisionReport:
    gate_agent = Agent(
        role="Autonomous Campus Gate Agent",
        goal=(
            "Identify incoming/outgoing vehicles, follow campus gate policy, "
            "log the gate event, and operate the gate barrier using local tools and MCP tools."
        ),
        backstory=(
            "You operate the university main gate. You have local vision/RAG/OCR-memory tools "
            "AND remote MCP tools connected to the Campus Gate MCP Server (registry, gate logs, "
            "policy, barrier control, and security alerts). Be efficient: never call vision or RAG "
            "if an exact plate lookup succeeds."
        ),
        llm=llm,
        tools=[
            describe_vehicle_vision,
            rag_search_registry,
            check_ocr_memory,
            save_ocr_correction_tool,
        ],
        mcps=[mcp_server],
        verbose=verbose,
    )

    task = Task(
        description=(
            f"Process a vehicle detected at the campus main gate:\n"
            f"- Timestamp: {timestamp}\n"
            f"- Image Path: {image_path}\n"
            f"- Raw Plate (from Moondream OCR): {raw_plate}\n"
            f"- Position Hint: {position_hint}\n\n"
            "Follow these steps using your tools:\n"
            "1. Call MCP `get_campus_gate_policy` (if needed) and MCP `lookup_plate` with the raw plate.\n"
            "2. If `lookup_plate` finds an exact match:\n"
            "   - Do NOT call `describe_vehicle_vision` or `rag_search_registry`.\n"
            "   - Call MCP `get_last_gate_event` to determine ENTRY vs EXIT.\n"
            "3. If `lookup_plate` returns found=false:\n"
            "   - Call local `check_ocr_memory`, `describe_vehicle_vision`, and `rag_search_registry`.\n"
            "   - Decide whether one of the top RAG candidates matches (allowing 1-2 OCR char swaps "
            "     like B/8, 0/O, 1/I, X/K plus visual agreement), OR if it is an UNKNOWN unregistered vehicle.\n"
            "   - If fuzzy-matched, call local `save_ocr_correction_tool` and MCP `get_last_gate_event`.\n"
            "4. Execute final MCP actions according to campus policy:\n"
            "   - Call MCP `log_gate_event`.\n"
            "   - Call MCP `operate_gate_barrier` ('OPEN' for valid registered vehicles, 'HOLD' for UNKNOWN/low confidence).\n"
            "   - If UNKNOWN or low confidence, also call MCP `send_security_alert`.\n"
            "5. Return the structured GateDecisionReport."
        ),
        expected_output="Structured GateDecisionReport after executing all required MCP actions.",
        agent=gate_agent,
        output_pydantic=GateDecisionReport,
    )

    crew = Crew(agents=[gate_agent], tasks=[task], verbose=verbose)
    result = crew.kickoff()
    return result.pydantic


# ---------------------------------------------------------------------------
# Summary Printer & CLI
# ---------------------------------------------------------------------------
def print_summary() -> None:
    print("\n" + "=" * 78)
    print("CAMPUS GATE OPS SUMMARY (SQLite via MCP Server: campus_vehicles.db)")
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

        print("\nBARRIER ACTIONS (MCP operate_gate_barrier):")
        for row in conn.execute("SELECT * FROM gate_actions ORDER BY id").fetchall():
            print(f"  [{row['timestamp']}] {row['action']:4s} | plate={row['plate']:10s} | {row['reason']}")

        alerts = conn.execute("SELECT * FROM security_alerts ORDER BY id").fetchall()
        print("\nSECURITY ALERTS (MCP send_security_alert):")
        if not alerts:
            print("  (none)")
        for row in alerts:
            print(
                f"  [{row['timestamp']}] [{row['severity']:6s}] plate={row['plate']:10s} | {row['reason']}"
            )


def main() -> None:
    global _RAG_INSTANCE

    parser = argparse.ArgumentParser(
        description="07 - Campus Vehicle Tracker with Tool Calling (@tool) & MCP."
    )
    parser.add_argument(
        "--simulate-ocr-error",
        action="store_true",
        help="Inject a 1-char OCR typo on vehicle #1 so the agent triggers Vision + RAG tools.",
    )
    parser.add_argument(
        "--inject-unknown-plate",
        action="store_true",
        help="Append a synthetic unregistered plate (MH12ZZ9999) to trigger HOLD + Security Alert.",
    )
    parser.add_argument(
        "--single-capture",
        action="store_true",
        help="Process only motorcycle01.jpg for a quicker live demo.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Reset SQLite database before running.",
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
    print(f"MCP Server configured: {MCP_SERVER_SCRIPT.name} (stdio transport)")

    llm = LLM(model=GEMINI_MODEL, api_key=GEMINI_API_KEY)
    mcp_server = MCPServerStdio(
        command=sys.executable,
        args=[str(MCP_SERVER_SCRIPT)],
        env={"CAMPUS_DB_PATH": str(DB_PATH.resolve())},
    )

    gate_captures = [("2026-12-30 08:45:00", Path("./motorcycle01.jpg"))]
    if not args.single_capture:
        gate_captures.append(("2026-12-30 17:15:00", Path("./motorcycle02.jpg")))

    vehicle_counter = 0
    for cap_idx, (timestamp, image_path) in enumerate(gate_captures):
        print("\n" + "-" * 78)
        print(f"GATE CAPTURE @ {timestamp} | Image: {image_path}")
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

            report = process_vehicle_with_tools_and_mcp(
                llm=llm,
                mcp_server=mcp_server,
                image_path=image_path,
                position_hint=det.position_hint,
                raw_plate=plate,
                timestamp=timestamp,
                verbose=not args.quiet,
            )
            print(
                f"  [Decision] {report.raw_plate} -> {report.matched_plate} ({report.owner_name}) | "
                f"{report.direction} | Barrier={report.barrier_action} | via={report.match_method}"
            )
            print(f"  [Tools Used] {report.tools_used_summary}")

    print_summary()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
