"""Transactional append-only application ledger (not external notarization)."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def canonical(value: dict) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: dict) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@contextmanager
def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS protocols (
            id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS forecasts (
            id TEXT PRIMARY KEY, protocol_id TEXT NOT NULL REFERENCES protocols(id),
            target_start TEXT NOT NULL, payload TEXT NOT NULL,
            UNIQUE(protocol_id, target_start));
        CREATE TABLE IF NOT EXISTS outcomes (
            forecast_id TEXT PRIMARY KEY REFERENCES forecasts(id),
            payload TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
    """)
    for table in ["protocols", "forecasts", "outcomes", "events"]:
        for action in ["UPDATE", "DELETE"]:
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_no_{action.lower()}
                BEFORE {action} ON {table}
                BEGIN SELECT RAISE(ABORT, 'append-only ledger'); END""")
    db.commit()
    try:
        yield db
        db.commit()
    finally:
        db.close()


def register(path: Path, protocol: dict) -> str:
    key = digest(protocol)
    with connect(path) as db:
        db.execute(
            "INSERT OR IGNORE INTO protocols VALUES (?, ?)", (key, canonical(protocol))
        )
    return key


def records(path: Path, table: str) -> list[dict]:
    if table not in {"forecasts", "outcomes", "events", "protocols"}:
        raise ValueError("Unknown ledger table")
    with connect(path) as db:
        return [
            json.loads(row[0]) for row in db.execute(f"SELECT payload FROM {table}")
        ]


def append_forecast(path: Path, protocol: dict, payload: dict) -> dict:
    """First writer wins: a retry returns the originally committed forecast."""
    protocol_id = register(path, protocol)
    if payload["protocol_id"] != protocol_id:
        raise ValueError("Protocol mismatch")
    if not payload["issued_at"] < payload["target_start"] < payload["target_end"]:
        raise ValueError("Forecast must be issued before its target starts")
    if payload["latest_input_end"] > payload["issued_at"]:
        raise ValueError("Input was not available at issue time")
    key = digest({"protocol_id": protocol_id, "target_start": payload["target_start"]})
    payload = {**payload, "id": key}
    with connect(path) as db:
        db.execute(
            "INSERT OR IGNORE INTO forecasts VALUES (?, ?, ?, ?)",
            (key, protocol_id, payload["target_start"], canonical(payload)),
        )
        return json.loads(
            db.execute("SELECT payload FROM forecasts WHERE id=?", (key,)).fetchone()[0]
        )


def append_outcome(path: Path, forecast: dict, payload: dict) -> dict:
    if payload["evaluated_at"] < forecast["target_end"]:
        raise ValueError("Cannot evaluate an unfinished target")
    payload = {**payload, "forecast_id": forecast["id"]}
    with connect(path) as db:
        db.execute(
            "INSERT OR IGNORE INTO outcomes VALUES (?, ?)",
            (forecast["id"], canonical(payload)),
        )
        return json.loads(
            db.execute(
                "SELECT payload FROM outcomes WHERE forecast_id=?", (forecast["id"],)
            ).fetchone()[0]
        )


def event(path: Path, payload: dict) -> None:
    with connect(path) as db:
        db.execute("INSERT INTO events(payload) VALUES (?)", (canonical(payload),))
