#!/usr/bin/env python3
"""Standalone Campus Gate MCP Server (stdio transport).

Exposes the campus SQLite vehicle registry, gate logs, security policy, and
simulated physical gate hardware (barrier + security alerts) over the Model
Context Protocol (MCP).

Any MCP-compatible client (CrewAI agents in 07/08, IDE assistants, or other
frameworks) can connect to this server over stdio without importing SQLite
or database logic directly.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # pragma: no cover - fallback for mcp v1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

DB_PATH = Path(os.environ.get("CAMPUS_DB_PATH", "./campus_vehicles.db"))

CAMPUS_GATE_POLICY = """Campus Main Gate Security Policy:
1. REGISTERED VEHICLE (high/medium confidence):
   - Toggle direction based on last gate event (no prior event or last=EXIT -> ENTRY; last=ENTRY -> EXIT).
   - Log the gate event and command barrier action: OPEN.
2. DUPLICATE DIRECTION / ANOMALY (e.g., same vehicle already ON CAMPUS entering again within short window, or low-confidence fuzzy match):
   - Log event with clear reasoning, command barrier action: HOLD (manual verification), and send a MEDIUM security alert.
3. UNREGISTERED / UNKNOWN VEHICLE:
   - Never open the barrier automatically.
   - Log event as matched_plate='UNKNOWN', owner_name='Unregistered Visitor', direction='ALERT'.
   - Command barrier action: HOLD and send a HIGH security alert with the vehicle's visual description.
"""

mcp = MCPServer("campus-gate-mcp")


def normalize_plate(raw: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", raw.upper())


def ensure_tables() -> None:
    """Ensure base tables (compatible with 06) and ops tables exist."""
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


# ---------------------------------------------------------------------------
# MCP Resource
# ---------------------------------------------------------------------------
@mcp.resource("campus://policy/gate-rules")
def campus_policy_resource() -> str:
    """Read-only campus main gate security policy document."""
    return CAMPUS_GATE_POLICY


# ---------------------------------------------------------------------------
# MCP Tools
# ---------------------------------------------------------------------------
@mcp.tool()
def lookup_plate(plate: str) -> str:
    """Look up a vehicle by exact license plate in the campus SQLite registry.

    Args:
        plate: License plate string (spaces/dashes are stripped automatically).

    Returns:
        JSON string with {"found": true, "vehicle": {...}} or {"found": false, "plate": "..."}.
    """
    ensure_tables()
    norm = normalize_plate(plate)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM vehicles WHERE plate = ?", (norm,)).fetchone()
    if row:
        return json.dumps({"found": True, "vehicle": dict(row)})
    return json.dumps({"found": False, "plate": norm})


@mcp.tool()
def get_last_gate_event(plate: str) -> str:
    """Fetch the most recent gate log entry for a matched license plate.

    Args:
        plate: Registered license plate number.

    Returns:
        JSON string with {"has_history": bool, "last_event": {...} | null}.
    """
    ensure_tables()
    norm = normalize_plate(plate)
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM gate_logs WHERE matched_plate = ? ORDER BY id DESC LIMIT 1",
            (norm,),
        ).fetchone()
    if row:
        return json.dumps({"has_history": True, "last_event": dict(row)})
    return json.dumps({"has_history": False, "last_event": None})


@mcp.tool()
def get_campus_gate_policy() -> str:
    """Return the official campus main gate security policy and decision rules."""
    return CAMPUS_GATE_POLICY


@mcp.tool()
def log_gate_event(
    timestamp: str,
    image_file: str,
    raw_plate: str,
    matched_plate: str,
    owner_name: str,
    direction: str,
    match_method: str,
    confidence: str,
    reasoning: str,
) -> str:
    """Record a vehicle gate event (ENTRY, EXIT, or ALERT) in the SQLite gate_logs table."""
    ensure_tables()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO gate_logs
            (timestamp, image_file, raw_plate, matched_plate, owner_name,
             direction, match_method, confidence, reasoning)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                timestamp,
                image_file,
                normalize_plate(raw_plate),
                normalize_plate(matched_plate) if matched_plate != "UNKNOWN" else "UNKNOWN",
                owner_name,
                direction.upper(),
                match_method,
                confidence.lower(),
                reasoning,
            ),
        )
        log_id = cur.lastrowid
    return json.dumps(
        {
            "status": "logged",
            "log_id": log_id,
            "matched_plate": matched_plate,
            "direction": direction.upper(),
        }
    )


@mcp.tool()
def operate_gate_barrier(
    plate: str,
    action: str,
    reason: str,
    timestamp: str = "",
) -> str:
    """Command the physical campus gate barrier to OPEN or HOLD.

    Args:
        plate: License plate associated with the barrier action.
        action: Either 'OPEN' or 'HOLD'.
        reason: Brief justification for the gate command.
        timestamp: Event timestamp (defaults to current ISO time if omitted).
    """
    ensure_tables()
    act = action.strip().upper()
    if act not in {"OPEN", "HOLD"}:
        act = "HOLD"
    ts = timestamp or datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO gate_actions (timestamp, plate, action, reason)
            VALUES (?, ?, ?, ?)
            """,
            (ts, plate, act, reason),
        )
        action_id = cur.lastrowid
    return json.dumps(
        {
            "status": "executed",
            "action_id": action_id,
            "plate": plate,
            "barrier_action": act,
            "reason": reason,
        }
    )


@mcp.tool()
def send_security_alert(
    plate: str,
    severity: str,
    reason: str,
    timestamp: str = "",
) -> str:
    """Dispatch an alert to Campus Security Control for unregistered or anomalous vehicles.

    Args:
        plate: Raw or matched license plate.
        severity: Alert level ('LOW', 'MEDIUM', or 'HIGH').
        reason: Detailed explanation including visual description if unregistered.
        timestamp: Event timestamp (defaults to current ISO time if omitted).
    """
    ensure_tables()
    sev = severity.strip().upper()
    if sev not in {"LOW", "MEDIUM", "HIGH"}:
        sev = "MEDIUM"
    ts = timestamp or datetime.now().isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO security_alerts (timestamp, plate, severity, reason)
            VALUES (?, ?, ?, ?)
            """,
            (ts, plate, sev, reason),
        )
        alert_id = cur.lastrowid
    return json.dumps(
        {
            "status": "dispatched",
            "alert_id": alert_id,
            "plate": plate,
            "severity": sev,
            "reason": reason,
        }
    )


if __name__ == "__main__":
    ensure_tables()
    mcp.run(transport="stdio")
