#!/usr/bin/env python3
"""06 - Campus Vehicle Tracker (CrewAI Flows, State, Memory, and RAG).

Demonstrates four core agentic AI concepts in one self-contained script:
1. Graph-based Flows  : CrewAI Flow with @start, @listen, @router, and or_().
2. State Management   : Typed Pydantic Flow state + SQLite gate entry/exit log.
3. Agent Memory       : CrewAI Memory (Gemini embeddings) + SQLite OCR/gate memory.
4. Intro to RAG       : Semantic vehicle-registry retrieval using Gemini embeddings
                        and cosine similarity when Moondream misreads a plate.

Pipeline:
    Gate Image -> Moondream (cheap vision model reads plates)
      -> CampusGateFlow:
         [ingest_plate] -> [exact_db_lookup] -> <router>
             ├── "exact_match"     -> [handle_exact_match]     ──┐
             └── "rag_fuzzy_match" -> [handle_rag_fuzzy_match] ──┴-> [record_gate_event]
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from crewai import Agent, Crew, LLM, Memory, Task
from crewai.flow.flow import Flow, listen, or_, router, start
from google import genai
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration & API Keys (matches 00-llm-api-setup.py / 02-vision-query.py)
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
MEMORY_DIR = Path("./.campus_memory")


# ---------------------------------------------------------------------------
# 1. Sample Campus Vehicle Database & Persistent State (SQLite)
# ---------------------------------------------------------------------------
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


def normalize_plate(raw: str) -> str:
    """Strip spaces/punctuation and uppercase for consistent plate matching."""
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def init_db(reset: bool = False) -> None:
    """Create and seed the sample campus vehicle SQLite database."""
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


def exact_plate_lookup(plate: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM vehicles WHERE plate = ?", (plate,)).fetchone()
        return dict(row) if row else None


def get_last_gate_event(plate: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM gate_logs WHERE matched_plate = ? ORDER BY id DESC LIMIT 1",
            (plate,),
        ).fetchone()
        return dict(row) if row else None


def insert_gate_log(
    timestamp: str,
    image_file: str,
    raw_plate: str,
    matched_plate: str,
    owner_name: str,
    direction: str,
    match_method: str,
    confidence: str,
    reasoning: str,
) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO gate_logs
            (timestamp, image_file, raw_plate, matched_plate, owner_name,
             direction, match_method, confidence, reasoning)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                image_file,
                raw_plate,
                matched_plate,
                owner_name,
                direction,
                match_method,
                confidence,
                reasoning,
            ),
        )


def recall_ocr_correction(raw_plate: str) -> dict | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM ocr_memory WHERE raw_plate = ?", (raw_plate,)
        ).fetchone()
        return dict(row) if row else None


def save_ocr_correction(
    raw_plate: str, corrected_plate: str, vehicle_desc: str, timestamp: str
) -> None:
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
            (raw_plate, corrected_plate, vehicle_desc, timestamp),
        )


# ---------------------------------------------------------------------------
# 2. Introduction to RAG (Gemini Embeddings + Cosine Similarity)
# ---------------------------------------------------------------------------
class VehicleRegistryRAG:
    """Minimal, transparent vector retriever over the campus vehicle registry."""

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
        """Return top-K semantically similar vehicles for a visual/plate query."""
        query_vec = self._embed_texts([query])[0]
        scores = self.embeddings @ query_vec
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append(
                {
                    "score": round(float(scores[idx]), 4),
                    "vehicle": self.vehicles[int(idx)],
                    "document": self.documents[int(idx)],
                }
            )
        return results


# ---------------------------------------------------------------------------
# 3. Cheap Vision Model Helper (Moondream Cloud API)
# ---------------------------------------------------------------------------
def image_to_data_url(image_path: Path) -> str:
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def moondream_query(image_path: Path, question: str) -> str:
    """Call Moondream VQA API on a gate camera image (with 1 automatic retry)."""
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
    raw_plate: str = Field(description="License plate text exactly as Moondream read it")
    position_hint: str = Field(
        description="Short position/color cue, e.g. 'left red motorcycle' or 'right blue motorcycle'"
    )


class DetectedPlateList(BaseModel):
    vehicles: list[DetectedPlate] = Field(default_factory=list)


def make_gemini_embedder(genai_client: genai.Client):
    """Callable embedder for CrewAI Memory using Gemini (no OpenAI/Chroma needed)."""

    def embed(texts: list[str]) -> list[list[float]]:
        response = genai_client.models.embed_content(
            model=GEMINI_EMBED_MODEL,
            contents=texts,
        )
        return [list(e.values) for e in response.embeddings]

    return embed


def detect_vehicles_with_moondream(
    image_path: Path, genai_client: genai.Client
) -> list[DetectedPlate]:
    """Use Moondream to read all visible plates, then parse its text into JSON."""
    raw_answer = moondream_query(
        image_path,
        "Read all motorcycle license plate numbers visible in this image.",
    )
    print(f"  [Moondream raw OCR] {raw_answer}")

    # Gemini parses Moondream's text ONLY (Gemini does NOT see the image).
    parsed = genai_client.models.generate_content(
        model="gemini-2.5-flash",
        contents=(
            "Extract each distinct license plate string from this vision-model text. "
            "IMPORTANT: Indian motorcycle license plates are printed on two lines and often "
            "appear with a space in the middle (e.g. 'OD02B N8811' or 'OD8ZB1 N8S1' or "
            "'OD22 X9701' is ONE single plate, NOT two plates). Only treat text as separate "
            "plates when separated by a comma/conjunction or when a new 2-letter state code "
            "(like 'OD') begins. Preserve plate characters verbatim (do not fix OCR typos). "
            "Set position_hint to 'motorcycle with plate <plate>':\n\n"
            f"{raw_answer}"
        ),
        config={
            "response_mime_type": "application/json",
            "response_schema": DetectedPlateList,
        },
    )
    vehicles = DetectedPlateList.model_validate_json(parsed.text).vehicles

    # Deduplicate by normalized plate within a single frame
    seen: set[str] = set()
    unique: list[DetectedPlate] = []
    for v in vehicles:
        norm = normalize_plate(v.raw_plate)
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(v)
    return unique


def describe_vehicle_with_moondream(image_path: Path, position_hint: str) -> str:
    """Ask Moondream for make/model/color/features when exact plate lookup fails."""
    question = (
        f"Describe the color, brand or model, and distinguishing features of the "
        f"{position_hint} in one short sentence."
    )
    return moondream_query(image_path, question)


def inject_realistic_ocr_error(plate: str) -> str:
    """Simulate a realistic cheap-vision OCR confusion (e.g., B->8, O->0, 1->I)."""
    swaps = [("B", "8"), ("X", "K"), ("0", "O"), ("8", "B"), ("1", "I")]
    for old, new in swaps:
        if old in plate[2:]:  # keep state prefix intact
            return plate[:2] + plate[2:].replace(old, new, 1)
    return plate[:-1] + ("0" if plate[-1] != "0" else "8")


# ---------------------------------------------------------------------------
# 4. Typed Flow State & CrewAI Agent Output Schema
# ---------------------------------------------------------------------------
class GateEventState(BaseModel):
    """Pydantic state passed through every node of CampusGateFlow."""

    image_path: str = ""
    position_hint: str = "vehicle"
    timestamp: str = ""
    raw_plate: str = ""
    normalized_plate: str = ""
    simulate_ocr_error: bool = False

    exact_match: dict | None = None
    visual_description: str = ""
    rag_candidates: list[dict] = Field(default_factory=list)
    memory_notes: list[str] = Field(default_factory=list)

    matched_vehicle: dict | None = None
    match_method: str = ""
    confidence: str = ""
    reasoning: str = ""
    direction: str = ""


class FuzzyMatchDecision(BaseModel):
    """Structured output returned by the Gemini CrewAI Investigator agent."""

    matched_plate: str = Field(
        description="Matched plate from the RAG candidates, or 'UNKNOWN' if none match."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence in the fuzzy match."
    )
    reasoning: str = Field(
        description="Brief explanation combining plate character similarity, visual cues, and memory."
    )


# ---------------------------------------------------------------------------
# 5. Graph-Based Flow (CrewAI Flow + Agent Memory + RAG Fallback)
# ---------------------------------------------------------------------------
class CampusGateFlow(Flow[GateEventState]):
    """Graph-based CrewAI Flow for processing a single detected vehicle at the gate."""

    def __init__(
        self,
        llm: LLM,
        rag: VehicleRegistryRAG,
        crew_memory: Memory,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.llm = llm
        self.rag = rag
        self.crew_memory = crew_memory

    @start()
    def ingest_plate(self) -> str:
        """Node 1: Normalize Moondream's plate reading (optionally inject OCR typo)."""
        normalized = normalize_plate(self.state.raw_plate)
        if self.state.simulate_ocr_error:
            corrupted = inject_realistic_ocr_error(normalized)
            print(
                f"  [Node: ingest_plate] Simulating Moondream OCR error: "
                f"{normalized} -> {corrupted}"
            )
            normalized = corrupted
        else:
            print(f"  [Node: ingest_plate] Normalized plate: {normalized}")

        self.state.normalized_plate = normalized
        return normalized

    @listen(ingest_plate)
    def exact_db_lookup(self) -> str:
        """Node 2: Try exact SQLite lookup and recall any relevant memories."""
        plate = self.state.normalized_plate

        # Recall from CrewAI semantic memory
        try:
            recalled = self.crew_memory.recall(
                f"vehicle plate {plate} or {self.state.position_hint}", limit=3
            )
            for item in recalled:
                self.state.memory_notes.append(item.record.content)
        except Exception:
            pass

        # Recall from explicit SQLite OCR correction memory
        prior_fix = recall_ocr_correction(plate)
        if prior_fix:
            self.state.memory_notes.append(
                f"Previously corrected noisy plate {plate} -> {prior_fix['corrected_plate']} "
                f"({prior_fix['seen_count']}x, last seen {prior_fix['last_seen']})."
            )

        if self.state.memory_notes:
            print(f"  [Memory Recall] {self.state.memory_notes[0]}")

        match = exact_plate_lookup(plate)
        self.state.exact_match = match
        status = "FOUND" if match else "MISS"
        print(f"  [Node: exact_db_lookup] SQLite lookup for '{plate}': {status}")
        return status

    @router(exact_db_lookup)
    def route_on_lookup(self) -> Literal["exact_match", "rag_fuzzy_match"]:
        """Router: Branch to fast exact-match path OR agentic RAG fuzzy-match path."""
        if self.state.exact_match is not None:
            print("  [Router] -> exact_match")
            return "exact_match"
        print("  [Router] -> rag_fuzzy_match (vision OCR error suspected)")
        return "rag_fuzzy_match"

    @listen("exact_match")
    def handle_exact_match(self) -> None:
        """Fast path: Exact plate matched in SQLite without calling Gemini."""
        v = self.state.exact_match
        self.state.matched_vehicle = v
        self.state.match_method = "exact_db"
        self.state.confidence = "high"
        self.state.reasoning = f"Exact license plate match for {v['plate']} in campus registry."
        print(
            f"  [Node: handle_exact_match] Matched {v['plate']} -> "
            f"{v['owner_name']} ({v['color']} {v['make']} {v['model']})"
        )

    @listen("rag_fuzzy_match")
    def handle_rag_fuzzy_match(self) -> None:
        """Fallback path: Moondream appearance query -> Vector RAG -> Gemini CrewAI Agent."""
        # Step A: Ask Moondream for visual make/model/color/features
        desc = describe_vehicle_with_moondream(
            Path(self.state.image_path), self.state.position_hint
        )
        self.state.visual_description = desc
        print(f"  [Node: rag_fuzzy_match] Moondream visual description: {desc}")

        # Step B: Retrieve top-3 candidate vehicles via semantic RAG
        rag_query = (
            f"Plate near {self.state.normalized_plate}. "
            f"Vehicle appearance: {self.state.position_hint}. {desc}"
        )
        candidates = self.rag.retrieve(rag_query, top_k=3)
        self.state.rag_candidates = candidates
        print("  [RAG Top-3 Retrieved Candidates]")
        for c in candidates:
            v = c["vehicle"]
            print(
                f"     score={c['score']:.3f} | {v['plate']} | "
                f"{v['color']} {v['make']} {v['model']} ({v['owner_name']})"
            )

        # Step C: Gemini CrewAI Agent fuzzy-matches noisy plate + visual cues + RAG candidates
        investigator = Agent(
            role="Campus Gate Vehicle Investigator",
            goal="Resolve noisy license plate readings using visual cues, RAG candidates, and memory.",
            backstory=(
                "You monitor the university main gate. The cheap vision model (Moondream) "
                "occasionally confuses characters like B/8, 0/O, 1/I, or X/K. You carefully "
                "compare the noisy plate and visual description against the retrieved campus "
                "registry candidates to identify the registered faculty or staff vehicle."
            ),
            llm=self.llm,
            verbose=False,
        )

        candidates_text = "\n".join(
            f"- [similarity={c['score']}] {c['document']}" for c in candidates
        )
        memory_text = (
            "\n".join(f"- {m}" for m in self.state.memory_notes)
            if self.state.memory_notes
            else "None"
        )

        task = Task(
            description=(
                f"Noisy plate from Moondream: {self.state.normalized_plate}\n"
                f"Position hint: {self.state.position_hint}\n"
                f"Moondream visual description: {desc}\n\n"
                f"Recalled agent memory:\n{memory_text}\n\n"
                f"Top-3 RAG candidates from campus vehicle registry:\n{candidates_text}\n\n"
                "Determine which candidate plate matches this vehicle (considering 1-2 character "
                "OCR errors AND make/model/color/feature agreement). Return 'UNKNOWN' only if "
                "no candidate is plausible."
            ),
            expected_output="Structured FuzzyMatchDecision with matched_plate, confidence, and reasoning.",
            agent=investigator,
            output_pydantic=FuzzyMatchDecision,
        )

        crew = Crew(
            agents=[investigator],
            tasks=[task],
            memory=self.crew_memory,
            verbose=False,
        )
        result = crew.kickoff()
        decision: FuzzyMatchDecision = result.pydantic

        matched_plate = normalize_plate(decision.matched_plate)
        vehicle = exact_plate_lookup(matched_plate) if matched_plate != "UNKNOWN" else None

        self.state.matched_vehicle = vehicle
        self.state.match_method = "rag_fuzzy_match"
        self.state.confidence = decision.confidence
        self.state.reasoning = decision.reasoning

        if vehicle:
            save_ocr_correction(
                self.state.normalized_plate,
                vehicle["plate"],
                desc,
                self.state.timestamp,
            )
            self.crew_memory.remember(
                f"Moondream OCR quirk: noisy plate '{self.state.normalized_plate}' "
                f"belongs to {vehicle['plate']} ({vehicle['owner_name']}'s "
                f"{vehicle['color']} {vehicle['make']} {vehicle['model']})."
            )
            print(
                f"  [CrewAI Agent] Resolved '{self.state.normalized_plate}' -> "
                f"{vehicle['plate']} ({vehicle['owner_name']}, confidence={decision.confidence})"
            )
            print(f"  [Reasoning] {decision.reasoning}")
        else:
            print(f"  [CrewAI Agent] Could not match '{self.state.normalized_plate}': {decision.reasoning}")

    @listen(or_(handle_exact_match, handle_rag_fuzzy_match))
    def record_gate_event(self) -> dict:
        """Merge node: Determine ENTRY vs EXIT from state/memory and log to SQLite."""
        v = self.state.matched_vehicle
        if not v:
            insert_gate_log(
                timestamp=self.state.timestamp,
                image_file=self.state.image_path,
                raw_plate=self.state.normalized_plate,
                matched_plate="UNKNOWN",
                owner_name="Unregistered Visitor",
                direction="ALERT",
                match_method=self.state.match_method,
                confidence=self.state.confidence,
                reasoning=self.state.reasoning,
            )
            return self.state.model_dump()

        # Stateful ENTRY/EXIT toggling based on prior gate log
        last_event = get_last_gate_event(v["plate"])
        if last_event and last_event["direction"] == "ENTRY":
            direction = "EXIT"
            note = (
                f"State & Memory: {v['owner_name']} ({v['plate']}) previously entered "
                f"at {last_event['timestamp']} -> logging EXIT."
            )
        else:
            direction = "ENTRY"
            note = f"State & Memory: {v['owner_name']} ({v['plate']}) not currently on campus -> logging ENTRY."

        self.state.direction = direction
        print(f"  [Node: record_gate_event] {note}")

        insert_gate_log(
            timestamp=self.state.timestamp,
            image_file=self.state.image_path,
            raw_plate=self.state.normalized_plate,
            matched_plate=v["plate"],
            owner_name=v["owner_name"],
            direction=direction,
            match_method=self.state.match_method,
            confidence=self.state.confidence,
            reasoning=self.state.reasoning,
        )
        self.crew_memory.remember(
            f"Gate event at {self.state.timestamp}: {v['owner_name']} ({v['role']}, {v['department']}) "
            f"with {v['color']} {v['make']} {v['model']} ({v['plate']}) recorded {direction}."
        )
        return self.state.model_dump()


# ---------------------------------------------------------------------------
# 6. Demo Runner
# ---------------------------------------------------------------------------
def print_summary() -> None:
    print("\n" + "=" * 78)
    print("CAMPUS GATE LOG SUMMARY (SQLite: campus_vehicles.db)")
    print("=" * 78)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        logs = conn.execute("SELECT * FROM gate_logs ORDER BY id").fetchall()
        for row in logs:
            print(
                f"  [{row['timestamp']}] {row['direction']:5s} | "
                f"raw={row['raw_plate']:10s} -> matched={row['matched_plate']:10s} | "
                f"{row['owner_name']:18s} | via={row['match_method']}"
            )

        print("\nCURRENT CAMPUS STATUS:")
        seen_plates = conn.execute(
            "SELECT DISTINCT matched_plate, owner_name FROM gate_logs WHERE matched_plate != 'UNKNOWN'"
        ).fetchall()
        for item in seen_plates:
            last = get_last_gate_event(item["matched_plate"])
            status = "ON CAMPUS" if last and last["direction"] == "ENTRY" else "EXITED"
            print(
                f"  - {item['matched_plate']} ({item['owner_name']}): "
                f"{status} (last: {last['direction']} at {last['timestamp']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Campus Vehicle Tracker demo (CrewAI Flows, State, Memory, RAG)."
    )
    parser.add_argument(
        "--simulate-ocr-error",
        action="store_true",
        help="Inject a 1-char OCR typo on the first detected vehicle to guarantee the RAG/fuzzy-match branch runs.",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help="Reset SQLite database and CrewAI memory before running.",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate CrewAI's interactive HTML flow graph (campus_gate_flow.html).",
    )
    args = parser.parse_args()

    # 1. Initialize sample SQLite DB & vector RAG index
    init_db(reset=args.reset_db)
    genai_client = genai.Client(api_key=GEMINI_API_KEY)
    vehicles = fetch_all_vehicles()
    rag = VehicleRegistryRAG(genai_client, vehicles)
    print(f"Loaded {len(vehicles)} vehicles into SQLite & built Gemini-embedding RAG index.")

    # 2. Initialize Gemini LLM & CrewAI Memory (no OpenAI key needed)
    llm = LLM(model=GEMINI_MODEL, api_key=GEMINI_API_KEY)
    crew_memory = Memory(
        llm=llm,
        storage=str(MEMORY_DIR),
        embedder=make_gemini_embedder(genai_client),
    )

    if args.plot:
        plot_flow = CampusGateFlow(llm=llm, rag=rag, crew_memory=crew_memory)
        tmp_plot_path = Path(plot_flow.plot(filename="campus_gate_flow.html", show=False))
        local_plot_path = Path("./campus_gate_flow.html")
        shutil.copy2(tmp_plot_path, local_plot_path)
        print(f"Saved CrewAI flow graph to: {local_plot_path.resolve()}")

    # 3. Process two gate camera captures
    gate_captures = [
        ("2026-12-30 08:45:00", Path("./motorcycle01.jpg")),
        ("2026-12-30 17:15:00", Path("./motorcycle02.jpg")),
    ]

    vehicle_counter = 0
    for timestamp, image_path in gate_captures:
        print("\n" + "-" * 78)
        print(f"GATE CAPTURE @ {timestamp} | Image: {image_path}")
        print("-" * 78)

        detected = detect_vehicles_with_moondream(image_path, genai_client)
        print(f"  Detected {len(detected)} vehicle(s) in {image_path.name}.")

        for det in detected:
            vehicle_counter += 1
            print(f"\n  >>> Processing vehicle #{vehicle_counter}: '{det.raw_plate}' ({det.position_hint})")
            flow = CampusGateFlow(llm=llm, rag=rag, crew_memory=crew_memory)
            flow.kickoff(
                inputs={
                    "image_path": str(image_path),
                    "position_hint": det.position_hint,
                    "timestamp": timestamp,
                    "raw_plate": det.raw_plate,
                    "simulate_ocr_error": args.simulate_ocr_error and vehicle_counter == 1,
                }
            )

    crew_memory.drain_writes()
    crew_memory.close()
    print_summary()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
